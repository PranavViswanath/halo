"""Kernel task families: shape sampler, input builder, numpy reference, PyTorch statement shown to the model,
naive NKI template (the solvability witness and the speed baseline) and roofline work counts.

Every kernel in this module's contract is `@nki.jit def kernel(<inputs in order>)` returning one output tensor
allocated in `nl.shared_hbm`. Shapes are read from the arguments at trace time, so one kernel serves every shape a
family samples.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

P = 128  # partition dimension of SBUF/PSUM


def _bf16():
    import ml_dtypes

    return ml_dtypes.bfloat16


def np_dtype(name: str):
    return {"float32": np.float32, "bfloat16": _bf16()}[name]


@dataclass(frozen=True)
class Family:
    name: str
    level: int
    inputs: tuple[str, ...]
    torch_src: str  # the reference shown to the model, in PyTorch
    template: str  # naive NKI kernel source defining `kernel`
    sample_dims: Callable[[np.random.Generator], dict]
    shapes: Callable[[dict], dict]  # input name -> shape
    reference: Callable[..., np.ndarray]  # float64 numpy reference on float64 inputs
    work: Callable[[dict], tuple[float, float, float]]  # (matmul flops, vector/scalar flops, elements read+written)
    variants: dict = field(default_factory=dict)  # name -> list of choices substituted into torch_src/template
    dtypes: tuple[str, ...] = ("float32", "bfloat16")


def _choice(rng, xs):
    return xs[int(rng.integers(len(xs)))]


def _rows(rng, lo=1, hi=8):
    return P * int(rng.integers(lo, hi + 1))


# ---------------------------------------------------------------- L1: elementwise binary
EW_OPS = {"add": ("x + y", "nl.add", np.add), "multiply": ("x * y", "nl.multiply", np.multiply),
          "maximum": ("torch.maximum(x, y)", "nl.maximum", np.maximum), "subtract": ("x - y", "nl.subtract", np.subtract)}

EW_BINARY = Family(
    name="ew_binary",
    level=1,
    inputs=("x", "y"),
    torch_src="def reference(x, y):\n    return {expr}\n",
    template='''
@nki.jit
def kernel(x, y):
    M, N = x.shape
    out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(M // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        yt = nl.ndarray((128, N), dtype=y.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        nisa.dma_copy(dst=yt, src=y[i * 128:(i + 1) * 128, 0:N])
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ot, data1=xt, data2=yt, op={nl_op})
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
''',
    sample_dims=lambda rng: {"M": _rows(rng), "N": 128 * int(rng.integers(1, 17))},
    shapes=lambda d: {"x": (d["M"], d["N"]), "y": (d["M"], d["N"])},
    reference=None,  # set per variant
    work=lambda d: (0.0, d["M"] * d["N"], 3 * d["M"] * d["N"]),
    variants={"op": list(EW_OPS)},
)

# ---------------------------------------------------------------- L1: unary activation
ACT_OPS = {
    "exp": ("torch.exp(x)", "nl.exp", lambda x: np.exp(x)),
    "tanh": ("torch.tanh(x)", "nl.tanh", np.tanh),
    "sigmoid": ("torch.sigmoid(x)", "nl.sigmoid", lambda x: 1 / (1 + np.exp(-x))),
    "relu": ("torch.relu(x)", "nl.relu", lambda x: np.maximum(x, 0)),
    "silu": ("torch.nn.functional.silu(x)", "nl.silu", lambda x: x / (1 + np.exp(-x))),
}

ACT_UNARY = Family(
    name="act_unary",
    level=1,
    inputs=("x",),
    torch_src="def reference(x):\n    return {expr}\n",
    template='''
@nki.jit
def kernel(x):
    M, N = x.shape
    out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(M // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.activation(dst=ot, op={nl_op}, data=xt)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
''',
    sample_dims=lambda rng: {"M": _rows(rng), "N": 128 * int(rng.integers(1, 17))},
    shapes=lambda d: {"x": (d["M"], d["N"])},
    reference=None,
    work=lambda d: (0.0, d["M"] * d["N"], 2 * d["M"] * d["N"]),
    variants={"op": list(ACT_OPS)},
)

# ---------------------------------------------------------------- L1: row reduction
RED_OPS = {"sum": ("x.sum(dim=-1, keepdim=True)", "nl.add", lambda x: x.sum(-1, keepdims=True)),
           "max": ("x.amax(dim=-1, keepdim=True)", "nl.maximum", lambda x: x.max(-1, keepdims=True))}

ROW_REDUCE = Family(
    name="row_reduce",
    level=1,
    inputs=("x",),
    torch_src="def reference(x):\n    return {expr}\n",
    template='''
@nki.jit
def kernel(x):
    M, N = x.shape
    out = nl.ndarray((M, 1), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(M // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        rt = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=rt, op={nl_op}, data=xt, axis=1, keepdims=True)
        ot = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ot, src=rt)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:1], src=ot)
    return out
''',
    sample_dims=lambda rng: {"M": _rows(rng), "N": 128 * int(rng.integers(1, 17))},
    shapes=lambda d: {"x": (d["M"], d["N"])},
    reference=None,
    work=lambda d: (0.0, d["M"] * d["N"], d["M"] * d["N"] + d["M"]),
    variants={"op": list(RED_OPS)},
)

# ---------------------------------------------------------------- L1: row softmax
SOFTMAX = Family(
    name="softmax",
    level=1,
    inputs=("x",),
    torch_src="def reference(x):\n    return torch.softmax(x, dim=-1)\n",
    template='''
@nki.jit
def kernel(x):
    M, N = x.shape
    out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(M // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=xt, axis=1, keepdims=True, negate=True)
        e = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=e, op=nl.exp, data=xt, bias=mx)
        s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=s, op=nl.add, data=e, axis=1, keepdims=True)
        r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=r, data=s)
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ot, data=e, op0=nl.multiply, operand0=r)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
''',
    sample_dims=lambda rng: {"M": _rows(rng), "N": 128 * int(rng.integers(1, 17))},
    shapes=lambda d: {"x": (d["M"], d["N"])},
    reference=lambda x: np.exp(x - x.max(-1, keepdims=True)) / np.exp(x - x.max(-1, keepdims=True)).sum(-1, keepdims=True),
    work=lambda d: (0.0, 5 * d["M"] * d["N"], 2 * d["M"] * d["N"]),
)

# ---------------------------------------------------------------- L1: RMSNorm
RMSNORM = Family(
    name="rmsnorm",
    level=1,
    inputs=("x", "g"),
    torch_src=("def reference(x, g):\n    # x: [M, N], g: [N]\n"
               "    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * g\n"),
    template='''
@nki.jit
def kernel(x, g):
    M, N = x.shape
    out = nl.ndarray((M, N), dtype=x.dtype, buffer=nl.shared_hbm)
    gt = nl.ndarray((128, N), dtype=g.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=gt, src=g.reshape((1, N)).broadcast(0, 128))
    for i in nl.affine_range(M // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        sq = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=xt, data2=xt, op=nl.multiply)
        ss = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=ss, op=nl.add, data=sq, axis=1, keepdims=True)
        ms = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ms, data=ss, op0=nl.multiply, operand0=1.0 / N, op1=nl.add, operand1=1e-6)
        rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=ms)
        xn = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xn, data=xt, op0=nl.multiply, operand0=rs)
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ot, data1=xn, data2=gt, op=nl.multiply)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
''',
    sample_dims=lambda rng: {"M": _rows(rng), "N": 128 * int(rng.integers(1, 17))},
    shapes=lambda d: {"x": (d["M"], d["N"]), "g": (d["N"],)},
    reference=lambda x, g: x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * g,
    work=lambda d: (0.0, 4 * d["M"] * d["N"], 2 * d["M"] * d["N"] + d["N"]),
)

# ---------------------------------------------------------------- L1: matmul with transposed left operand
MATMUL_T = Family(
    name="matmul_lhsT",
    level=1,
    inputs=("lhsT", "rhs"),
    torch_src="def reference(lhsT, rhs):\n    # lhsT: [K, M], rhs: [K, N]\n    return lhsT.T @ rhs\n",
    template='''
@nki.jit
def kernel(lhsT, rhs):
    K, M = lhsT.shape
    _, N = rhs.shape
    out = nl.ndarray((M, N), dtype=lhsT.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(M // 128):
        for n in nl.affine_range(N // 512):
            acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(K // 128):
                a = nl.ndarray((128, 128), dtype=lhsT.dtype, buffer=nl.sbuf)
                b = nl.ndarray((128, 512), dtype=rhs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=a, src=lhsT[k * 128:(k + 1) * 128, m * 128:(m + 1) * 128])
                nisa.dma_copy(dst=b, src=rhs[k * 128:(k + 1) * 128, n * 512:(n + 1) * 512])
                nisa.nc_matmul(dst=acc, stationary=a, moving=b)
            res = nl.ndarray((128, 512), dtype=lhsT.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res, src=acc)
            nisa.dma_copy(dst=out[m * 128:(m + 1) * 128, n * 512:(n + 1) * 512], src=res)
    return out
''',
    sample_dims=lambda rng: {"K": _rows(rng, 1, 8), "M": _rows(rng, 1, 8), "N": 512 * int(rng.integers(1, 5))},
    shapes=lambda d: {"lhsT": (d["K"], d["M"]), "rhs": (d["K"], d["N"])},
    reference=lambda lhsT, rhs: lhsT.T @ rhs,
    work=lambda d: (2.0 * d["K"] * d["M"] * d["N"], 0.0, d["K"] * d["M"] + d["K"] * d["N"] + d["M"] * d["N"]),
)

FAMILIES = {f.name: f for f in (EW_BINARY, ACT_UNARY, ROW_REDUCE, SOFTMAX, RMSNORM, MATMUL_T)}
VARIANT_TABLES = {"ew_binary": EW_OPS, "act_unary": ACT_OPS, "row_reduce": RED_OPS}


def instantiate(family: Family, variant: str | None) -> tuple[str, str, Callable]:
    """Return (torch_src, template_src, reference) with the variant substituted."""
    if family.name in VARIANT_TABLES:
        expr, nl_op, ref = VARIANT_TABLES[family.name][variant]
        return family.torch_src.format(expr=expr), family.template.replace("{nl_op}", nl_op), ref
    return family.torch_src, family.template, family.reference
