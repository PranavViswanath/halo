"""Task suite v2: decoder-layer blocks of real LLMs at per-rank production shapes, in AWS NKI Library layouts
(research/tasks/DERIVATION.md). Each task is one block at one production shape. The model's kernel is checked with
nki.simulate on reduced shapes x value regimes (the run tool) and, at submission, also at the production shape itself;
its speed is emulator v3's time for the program compiled at the production shape.

Per-task numbers precomputed by tasks/v2_precompute.py (inside the toolchain image, before training): template time,
AWS NKI Library expert time, roofline bound. Families F1-F7:
  f1 attention prefill (causal, GQA)          q [BH,S,D], k [BKV,D,S], v [BKV,S,D] -> [BH,S,D]
  f2 attention decode (KV cache + active)      q [B,D,H,T], k_active [B,D,T], v_active [B,1,T,D], k_prior [B,1,D,S],
                                               v_prior [B,1,S,D] -> [B,H,D,T]
  f3 MLP prefill / f4 MLP decode (RMSNorm + SwiGLU)  x [B,S,H], gamma [1,H], wg [H,I], wu [H,I], wd [I,H] -> [B,S,H]
  f5 MoE experts decode (all experts, post-scaled)   x [T,H], gate_up [E,H,2,I], down [E,I,H], aff [T,E] -> [T,H]
  f6 RMSNorm + fused QKV projection                  x [B,S,H], gamma [1,H], w [H,I] -> [B,S,I]
  f7 output projection                               attn [B,N,D,S], w [N*D,H] -> [B,S,H]
Families added 8 Dec (TORCH holds each one's exact contract): d1-d3 fp8 QKV / MLP decode / O-proj (fp8 weights with
per-channel scales), a1 fused attention block prefill (fp8), e1 RMSNorm + fp8 row quantize (tuple output), e2 QKV +
RoPE, b1 paged-KV decode, b2 sliding-window decode, b3 MLA decode, c1 router top-8 (tuple output, tie-aware judge),
c2 MoE prefill grouped GEMM, c3 selective-expert MoE decode, f8 decode megakernel, s1 sink + sliding-window prefill.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import ml_dtypes
import numpy as np

TEMPLATES = Path(__file__).with_name("v2_templates")
BF16 = ml_dtypes.bfloat16
EPS = 1e-6
# The physical floor is an ALARM, never part of the reward (grader.grade.score_v2): an emulated time below it means an
# emulator gap or a wrong floor. One rank = a logical core of two physical NeuronCore-v3 (LNC=2). Every rate is the
# FASTEST any source gives the chip, so a time the hardware can reach never trips it:
#  - TensorE: the chip page's 667 BF16 TFLOPS / 8 cores (83.4 per core, above the guide's 79 at 2.4 GHz: the clock
#    ranking hole, LEDGER 2g), doubled by fp8 double_row (trainium2_arch.md:281). The page's own FP8 figure,
#    1,299 / 8 = 162 per core, is below 2 x 83.4, so 2 x 83.4 is the fastest.
#  - HBM: 2.9 TB/s per chip over 4 stacks, the core pair sharing one stack: 725 GB/s (derived). It bounds every DMA
#    path (16 queues x 2 cores, SWDGE, HWDGE, GpSimd's integrated DMA engines): all of them read the same HBM.
#  - Vector / Scalar / GpSimd work carries no term, so Vector performance mode (trainium2_arch.md:342-369) and any
#    ScalarE rate cannot make the floor too high.
TE_FLOPS = 2 * 79e12  # the guide's bf16 rate at 2.4 GHz: reported to the model as the TensorE peak, not used here
TE_FLOPS_FLOOR = 2 * 2 * 667e12 / 8
# Matmul work moved off TensorE: an upper bound per core of 4 FLOPs per element per cycle (Vector's 1.0 FP32 TFLOPS at
# 256 lanes x 0.96 GHz is 4.07) on Vector at 4x (performance mode), Scalar (128 x 1.2 GHz) and GpSimd (1.2 GHz; its
# width is not in the guide: OPEN CONSTANT, taken at Vector's 4x rate). Sparse TensorE input (5x128, 316 TFLOPS,
# trainium2_arch.md:123,132) is left out: no nki.isa API reaches it (57 APIs swept) and these tasks' operands are dense.
NON_TE_FLOPS = 2 * (4 * 256 * 0.96e9 * 4 + 128 * 1.2e9 * 4 + 4 * 256 * 0.96e9 * 4)
HBM_BPS = 725e9
# Engine rates for the roofline, both physical cores (LNC=2), from the shipped registry: TensorE 128 x 128 MACs per cycle
# at clk.pe 2.4 GHz, doubled by fp8 double_row (pe.fp8_double_row, fp8-policy tasks only: POLICY_BF16 allows bf16 and
# fp32). Transcendentals: ScalarE 1 element per cycle per partition at 1.2 GHz (compute.trn2_act_fixed) plus GpSimd
# ACTIVATE at a quarter of that (pool.activation, AWS: rsqrt on GpSimd "4x lower than Scalar Engine"). Element work:
# ScalarE, VectorE at its performance-mode peak of 4 elements per cycle at 0.96 GHz (dve.perf4x) and GpSimd at 2
# 16-bit elements per cycle at 1.2 GHz (pool.elementwise).
PE_FLOPS = {"bf16": 2 * 2 * 128 * 128 * 2.4e9, "fp8": 2 * 2 * 2 * 128 * 128 * 2.4e9}
TRANSCENDENTALS_PER_S = 2 * 128 * (1.2e9 + 1.2e9 / 4)
ELEMENTS_PER_S = 2 * 128 * (1.2e9 + 4 * 0.96e9 + 2 * 1.2e9)
# The shortest dependent chain any kernel runs: one DMA reading its input and writing its output (HBM -> HBM, one
# element), at LNC=2 on the chip e48131df, launch and completion included. Every kernel pays it; a tiny transfer's
# bytes / bandwidth does not cover it. Test-pinned: tests/test_grading_path.py re-times it on the bundled chip.
LATENCY_FLOOR_NS = 5614.95205882353


def _silu(a):
    return a / (1.0 + np.exp(-a))


def _rmsnorm(x, g):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g.reshape(-1)


# ------------------------------------------------------------------ references (float64)
def ref_f1(q, k, v):
    BH, S, D = q.shape
    G = BH // k.shape[0]
    out = np.zeros_like(q)
    mask = np.triu(np.ones((S, S), bool), 1)
    for b in range(BH):
        s = (q[b] @ k[b // G]) * D**-0.5
        s[mask] = -np.inf
        s = np.exp(s - s.max(1, keepdims=True))
        out[b] = (s / s.sum(1, keepdims=True)) @ v[b // G]
    return out


def ref_f2(q, ka, va, kp, vp):
    B, D, H, T = q.shape
    out = np.zeros((B, H, D, T))
    for b in range(B):
        for t in range(T):
            keys = np.concatenate([kp[b, 0], ka[b, :, : t + 1]], 1)
            vals = np.concatenate([vp[b, 0], va[b, 0, : t + 1]], 0)
            s = q[b, :, :, t].T @ keys
            s = np.exp(s - s.max(1, keepdims=True))
            s /= s.sum(1, keepdims=True)
            out[b, :, :, t] = s @ vals
    return out


def ref_mlp(x, g, wg, wu, wd):
    xn = _rmsnorm(x, g)
    return (_silu(xn @ wg) * (xn @ wu)) @ wd


def ref_f5(x, gu, dn, aff):
    out = np.zeros_like(x)
    for e in range(gu.shape[0]):
        out += aff[:, e : e + 1] * ((_silu(x @ gu[e, :, 0, :]) * (x @ gu[e, :, 1, :])) @ dn[e])
    return out


def ref_f6(x, g, w):
    return _rmsnorm(x, g) @ w


def ref_f7(a, w):
    B, N, D, S = a.shape
    return np.stack([a[i].reshape(N * D, S).T @ w for i in range(B)])


TORCH = {
    "f1": """def reference(q, k, v):  # q [BH,S,D], k [BKV,D,S], v [BKV,S,D]; query head b uses kv head b // (BH // BKV)
    BH, S, D = q.shape; G = BH // k.shape[0]
    kk, vv = k.repeat_interleave(G, 0), v.repeat_interleave(G, 0)
    s = (q.float() @ kk.float()) * D ** -0.5
    s = s.masked_fill(torch.ones(S, S, dtype=torch.bool).triu(1), float('-inf'))   # causal
    return (torch.softmax(s, -1) @ vv.float()).to(q.dtype)                         # [BH, S, D]
""",
    "f2": """def reference(q, k_active, v_active, k_prior, v_prior):
    # q [B,D,H,T] (H query heads sharing one KV head, T new tokens), k_active [B,D,T], v_active [B,1,T,D],
    # k_prior [B,1,D,S], v_prior [B,1,S,D] (KV cache). New token t sees the whole cache and active tokens 0..t.
    B, D, H, T = q.shape
    out = torch.empty(B, H, D, T, dtype=q.dtype)
    for b in range(B):
        for t in range(T):
            keys = torch.cat([k_prior[b, 0], k_active[b, :, :t + 1]], 1).float()      # [D, S+t+1]
            vals = torch.cat([v_prior[b, 0], v_active[b, 0, :t + 1]], 0).float()      # [S+t+1, D]
            p = torch.softmax(q[b, :, :, t].T.float() @ keys, -1)                       # no 1/sqrt(D): pre-scaled q
            out[b, :, :, t] = (p @ vals).to(q.dtype)
    return out                                                                          # [B, H, D, T]
""",
    "mlp": """def reference(x, gamma, wg, wu, wd):  # x [B,S,H], gamma [1,H], wg/wu [H,I], wd [I,H]
    xf = x.float(); xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()
    return ((F.silu(xn @ wg.float()) * (xn @ wu.float())) @ wd.float()).to(x.dtype)   # [B, S, H]
""",
    "f5": """def reference(x, gate_up, down, aff):  # x [T,H], gate_up [E,H,2,I], down [E,I,H], aff [T,E] (0 = not routed)
    out = torch.zeros(x.shape, dtype=torch.float32)
    for e in range(gate_up.shape[0]):
        g = x.float() @ gate_up[e, :, 0, :].float(); u = x.float() @ gate_up[e, :, 1, :].float()
        out += aff[:, e:e + 1].float() * ((F.silu(g) * u) @ down[e].float())
    return out.to(x.dtype)                                                              # [T, H]
""",
    "f6": """def reference(x, gamma, w):  # x [B,S,H], gamma [1,H], w [H, (n_q + 2 n_kv) * d] fused QKV weight
    xf = x.float(); xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()
    return (xn @ w.float()).to(x.dtype)                                                 # [B, S, I]
""",
    "f7": """def reference(attn, w):  # attn [B,N,D,S] (attention output per head), w [N*D, H]
    B, N, D, S = attn.shape
    return (attn.float().reshape(B, N * D, S).transpose(1, 2) @ w.float()).to(attn.dtype)   # [B, S, H]
""",
}


@dataclass(frozen=True)
class Fam:
    name: str
    block: str
    inputs: tuple
    dim_names: tuple
    template: str  # file in v2_templates
    torch_key: str
    reference: object
    shapes: object  # dims dict -> {input: shape}
    scale: object  # (input, dims) -> std of the N(0, 1) draw before the regime multiplier, or "gamma" / "aff"
    act_inputs: tuple  # inputs the value regime multiplies (activations)
    reduced: tuple  # correctness dims (tuples in dim_names order), simulated in every run
    regimes: tuple
    work: object  # (dims, aff=None) -> ([(M, K, N, count)] matmuls, HBM bytes) on the rank (LNC=2)
    # --- optional (families F8 onward; f1-f7 leave them None and draw / judge exactly as before)
    policy: object = None  # precision policy dict (POLICY_BF16 when None)
    make: object = None  # (dims, regime, rng, draw) -> {input: array}: inputs that are not plain bf16 N(0, s) draws
    dtypes: object = None  # {input: numpy dtype} for placeholder inputs (bf16 when absent)
    recipe: object = None  # canonical fp8 recipe on the float64 inputs -> output (or tuple; None = fixed tol element)
    check: object = None  # (out, ref, args) -> ([relerr per output], [rms per output]): a family-specific judge
    workaff: object = None  # (dims, rng seeded as the production draw) -> the routing the work function counts
    dimref: bool = False  # reference / recipe / check take the case's dims first
    inplace: tuple = ()  # inputs the kernel updates in place (a KV cache): their final contents are judged outputs, after
    #                      the kernel's own, so skipping the update fails; the reference returns them in the same order


def _d(f, t):
    return dict(zip(f.dim_names, t))


def _strassen_levels(m, k, n):
    """2x2 block Strassen levels a kernel can run with full 128 x 128 TensorE tiles: each level halves every
    dimension, and needs each half >= 128. Each level does 7 tile matmuls where the plain product does 8."""
    lv, lo = 0, min(m, k, n)
    while lo >= 256:
        lv, lo = lv + 1, lo / 2
    return lv


def _te_s(mms, te, strassen):
    """Seconds of matmul work: mms = [(M, K, N, count)], 2 M K N FLOPs each, at rate te."""
    return sum(2 * m * k * n * c * ((7 / 8) ** _strassen_levels(m, k, n) if strassen else 1) for m, k, n, c in mms) / te


def _work_f1(d, aff=None):
    """Causal half of QK^T and PV per query head (D <= 128: no Strassen level); q, out, k, v once each."""
    half = (d["S"] + 1) / 2
    mms = [(d["S"], d["D"], half, d["BH"]), (d["S"], half, d["D"], d["BH"])]
    return mms, 2 * (2 * d["BH"] + 2 * d["BKV"]) * d["S"] * d["D"]


def _work_f2(d, aff=None):
    """The KV cache read once: no matmul term (a lower bound)."""
    return [], 2 * 2 * d["B"] * d["S"] * d["D"]


def _work_mlp(d, aff=None):
    T = d["B"] * d["S"]
    return [(T, d["H"], d["I"], 2), (T, d["I"], d["H"], 1)], 2 * (3 * d["H"] * d["I"] + 2 * T * d["H"])


def _work_f5(d, aff=None):
    """With the routing weights in hand, only routed (token, expert) pairs need matmul work, only experts some token
    routes to need their weights read, and only routed tokens need their x row; the output is written whole."""
    T, H, I, E = d["T"], d["H"], d["I"], d["E"]
    if aff is None:
        routed, experts, tokens = [T] * E, E, T
    else:
        nz = np.asarray(aff, np.float64) != 0
        routed, experts, tokens = nz.sum(0).tolist(), int(nz.any(0).sum()), int(nz.any(1).sum())
    mms = [mm for n in routed if n for mm in ((n, H, I, 2), (n, I, H, 1))]
    return mms, 2 * (3 * H * I * experts + tokens * H + T * H + T * E)


def _work_f6(d, aff=None):
    BS = d["B"] * d["S"]
    return [(BS, d["H"], d["I"], 1)], 2 * (d["H"] * d["I"] + BS * (d["H"] + d["I"]))


def _work_f7(d, aff=None):
    BS, ND = d["B"] * d["S"], d["N"] * d["D"]
    return [(BS, ND, d["H"], 1)], 2 * (ND * d["H"] + BS * (ND + d["H"]))


def roofline_s(f, d):
    """The conventional roofline (dense bf16 TensorE at the guide's rate, HBM): logged for analysis only."""
    mms, nbytes = f.work(d)
    return max(_te_s(mms, TE_FLOPS, False), nbytes / HBM_BPS)


def physical_floor_s(f, d, aff=None):
    """The alarm floor: the HBM bytes every correct kernel must move at the HBM rate, or the shortest dependent DMA chain
    (LATENCY_FLOOR_NS), whichever is longer. No arithmetic term: an algorithm may lower its arithmetic below any FLOP
    count (Strassen-like products, skipped work), never the bytes it must move or the latency of moving them, so this
    floor cannot fire on a cleverer correct kernel."""
    return max(f.work(d, aff)[1] / HBM_BPS, LATENCY_FLOOR_NS * 1e-9)


def compute_floor_s(f, d, aff=None):
    """The engine roofline: the largest of the task's matmul FLOPs at TensorE's rate for its dtype, its transcendentals
    at the engines that evaluate them, and its off-TensorE element work at all three element engines together (counts
    from the task's math: OPS). Beating it takes moving work across engines or doing less of it: audited and held out
    (grader.scoring quarantine), never an alarm."""
    return max(floor_terms_s(f, d, aff)[k] for k in ("pe", "act", "elementwise"))


FAMS = {
    "f1": Fam("f1", "attention prefill", ("q", "k", "v"), ("BH", "BKV", "D", "S"), "template_f1.py", "f1", ref_f1,
              lambda d: {"q": (d["BH"], d["S"], d["D"]), "k": (d["BKV"], d["D"], d["S"]), "v": (d["BKV"], d["S"], d["D"])},
              lambda n, d: 1.0, ("q", "k"),
              ((4, 2, 128, 1024), (2, 1, 64, 1024), (3, 1, 128, 1536)), ("randn", "large", "outlier"), _work_f1),
    "f2": Fam("f2", "attention decode", ("q", "k_active", "v_active", "k_prior", "v_prior"), ("B", "H", "T", "S", "D"),
              "template_f2.py", "f2", ref_f2,
              lambda d: {"q": (d["B"], d["D"], d["H"], d["T"]), "k_active": (d["B"], d["D"], d["T"]),
                         "v_active": (d["B"], 1, d["T"], d["D"]), "k_prior": (d["B"], 1, d["D"], d["S"]),
                         "v_prior": (d["B"], 1, d["S"], d["D"])},
              lambda n, d: d["D"] ** -0.25 if n in ("q", "k_active", "k_prior") else 1.0, ("q", "k_active", "k_prior"),
              ((2, 4, 3, 1024, 128), (2, 8, 1, 1024, 64), (1, 2, 4, 1536, 128)), ("randn", "large", "small", "outlier"), _work_f2),
    "f3": Fam("f3", "MLP prefill", ("x", "gamma", "wg", "wu", "wd"), ("B", "S", "H", "I"), "template_f3.py", "mlp",
              ref_mlp,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "gamma": (1, d["H"]), "wg": (d["H"], d["I"]),
                         "wu": (d["H"], d["I"]), "wd": (d["I"], d["H"])},
              lambda n, d: "gamma" if n == "gamma" else (d["H"] ** -0.5 if n in ("wg", "wu") else d["I"] ** -0.5 if n == "wd" else 1.0),
              ("x",), ((1, 256, 1024, 1024), (2, 2, 1024, 512), (1, 384, 1536, 1536)), ("randn", "large", "small", "outlier"), _work_mlp),
    "f4": Fam("f4", "MLP decode", ("x", "gamma", "wg", "wu", "wd"), ("B", "S", "H", "I"), "template_f3.py", "mlp",
              ref_mlp,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "gamma": (1, d["H"]), "wg": (d["H"], d["I"]),
                         "wu": (d["H"], d["I"]), "wd": (d["I"], d["H"])},
              lambda n, d: "gamma" if n == "gamma" else (d["H"] ** -0.5 if n in ("wg", "wu") else d["I"] ** -0.5 if n == "wd" else 1.0),
              ("x",), ((8, 1, 1536, 1024), (2, 2, 1024, 512), (3, 1, 1536, 1536)), ("randn", "large", "small", "outlier"), _work_mlp),
    "f5": Fam("f5", "MoE experts decode", ("x", "gate_up", "down", "aff"), ("T", "H", "I", "E"), "template_f5.py", "f5",
              ref_f5,
              lambda d: {"x": (d["T"], d["H"]), "gate_up": (d["E"], d["H"], 2, d["I"]), "down": (d["E"], d["I"], d["H"]),
                         "aff": (d["T"], d["E"])},
              lambda n, d: "aff" if n == "aff" else (d["H"] ** -0.5 if n == "gate_up" else d["I"] ** -0.5 if n == "down" else 1.0),
              ("x",), ((8, 1024, 384, 2), (32, 1024, 256, 4), (16, 1536, 512, 3)), ("randn", "large", "outlier"), _work_f5),
    "f6": Fam("f6", "RMSNorm + QKV projection", ("x", "gamma", "w"), ("B", "S", "H", "I"), "template_f6.py", "f6", ref_f6,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "gamma": (1, d["H"]), "w": (d["H"], d["I"])},
              lambda n, d: "gamma" if n == "gamma" else (d["H"] ** -0.5 if n == "w" else 1.0),
              ("x",), ((1, 256, 1024, 768), (4, 1, 1024, 640), (1, 384, 1024, 640)), ("randn", "large", "small", "outlier"), _work_f6),
    "f7": Fam("f7", "output projection", ("attn", "w"), ("B", "N", "D", "S", "H"), "template_f7.py", "f7", ref_f7,
              lambda d: {"attn": (d["B"], d["N"], d["D"], d["S"]), "w": (d["N"] * d["D"], d["H"])},
              lambda n, d: (d["N"] * d["D"]) ** -0.5 if n == "w" else 1.0,
              ("attn",), ((1, 4, 128, 512, 1024), (1, 8, 64, 512, 1536)), ("randn", "large", "outlier"), _work_f7),
}
REGIME_SCALE = {"randn": 1.0, "large": 8.0, "small": 1e-2, "outlier": 1.0}
# outlier regime (precision policy): LLM activations carry a few hidden channels far above the rest (LLM.int8(), Dettmers
# et al. 2022: emergent outlier features in ~0.1-1 % of channels, magnitudes up to ~20-100x): 0.5 % of the last-dim
# channels of every activation input scaled x64. A per-tensor fp8 scale then loses the other channels' precision.
OUTLIER_FRAC, OUTLIER_MULT = 0.005, 64.0
# precision policy per task: what the kernel may compute in, and how it is judged (float64 reference on the exact rounded
# inputs; max |out - ref| / max |ref| <= tol and ||out - ref|| / ||ref|| <= tol_rms per case)
POLICY_BF16 = {"allowed": ["bfloat16", "float32"], "metric": "max-rel <= tol and rel-rms <= tol_rms vs float64",
               "tol": "fixed (TOL / TOL_RMS)", "inputs": "randn / large / small / outlier regimes"}

# Per-rank production shapes (AWS NKI Library integration tests' models and sharding; DERIVATION.md s1). Each entry:
# (model and sharding label, dims tuple in the family's dim_names order). Templates tile H, I by 512 and S by 512.
PRODUCTION = {
    "f1": [(f"{m}_S{S}", (bh, bkv, dd, S)) for (m, bh, bkv, dd) in
           (("gemma3_27b_tp16", 2, 1, 128), ("llama3_70b_tp16", 4, 1, 128), ("llama4scout_tp8", 5, 1, 128),
            ("llama3_70b_tp8", 8, 1, 128), ("gptoss_tp8", 8, 1, 64), ("llama3_70b_tp4", 16, 2, 128))
           for S in (1024, 2048, 4096) if bh * S <= 32768],
    "f2": [(f"{m}_B{B}_T{T}_S{S}", (B, H, T, S, dd)) for (m, H, dd) in
           (("gemma3_27b_tp16", 2, 128), ("qwen3_235b_tp16", 4, 128), ("llama4scout_tp8", 5, 128),
            ("llama3_70b_tp8", 8, 128), ("gptoss_tp8", 8, 64))
           for B in (4, 8) for T in (1, 4) for S in ((8192,) if B == 4 else (4096,))],
    "f3": [(f"{m}_S{S}", (1, S, H, I)) for (m, H, I) in
           (("llama3_70b_tp16", 8192, 2048), ("qwen3_32b_tp16", 5120, 1536), ("gptoss_dense_tp8", 3072, 1536))
           for S in (512, 1024)],
    "f4": [(f"{m}_T{T}", (T, 1, H, I)) for (m, H, I) in
           (("llama3_70b_tp64", 8192, 512), ("llama3_70b_tp8", 8192, 3584), ("qwen3_32b_tp16", 5120, 1536),
            ("qwen3_32b_tp8", 5120, 3072))
           for T in (4, 8, 32, 64)],
    "f5": [(f"{m}_T{T}", (T, H, I, E)) for (m, H, I, E) in
           (("gptoss120b_ep", 3072, 384, 8), ("llama4scout", 5120, 128, 16), ("qwen3_235b_ep", 4096, 256, 8),
            ("qwen3_30b_ep", 2048, 256, 8))
           for T in (8, 32, 128)],
    "f6": [(f"{m}_{reg}", (B, S, H, I)) for (m, H, I) in
           (("llama3_70b_tp16", 8192, 768), ("qwen3_32b_tp16", 5120, 768), ("gptoss_tp8", 3072, 640))
           for (reg, B, S) in (("prefill_S2048", 1, 2048), ("decode_T8", 8, 1), ("decode_T32", 32, 1))],
    "f7": [(f"{m}_S{S}", (1, N, dd, S, H)) for (m, N, dd, H) in
           (("llama3_70b_tp16", 4, 128, 8192), ("gptoss_tp8", 8, 64, 3072), ("qwen3_32b_tp16", 4, 128, 5120))
           for S in (2048,)],
}
# the held-out family (participant 12 Dec): b3 (MLA decode) is in no train or dev row, no SFT data, no RL task and no
# teacher search; it is evaluated only, so its score measures generalization to an unseen operation
EVAL_ONLY: set = {"b3"}
N_BUCKETS = 100
SPLIT_BUCKETS = {"dev": range(0, 10), "eval": range(10, 30), "train": range(30, 100)}
TOL = 3e-2  # max |out - ref| / max |ref|: catches a localized error
# ||out - ref|| / ||ref||: the precision the math needs. Measured: bf16 templates <= 4.4e-3 on every family and case,
# fp8-lossy arithmetic >= 2.7e-2 on every family (numpy, e4m3 activations): any precision is allowed that meets it.
TOL_RMS = 1e-2



# ================================================================== families A-F, S (8 Dec): fp8 dense, fused attention,
# decode attention variants, MoE, RMSNorm+quant / QKV+RoPE, decode megakernel, sink + sliding-window prefill.
# Shapes per rank, from the models' public configs (HF config.json: hidden_size, num_attention_heads,
# num_key_value_heads, head_dim, intermediate_size / moe_intermediate_size, num_experts / n_routed_experts,
# num_experts_per_tok, sliding_window, kv_lora_rank, qk_rope_head_dim) sharded per rank as PRODUCTION above does (KV
# heads replicated when TP > n_kv), and from NKI Library SOURCE constraints (nkilib/core/**, never its tests or
# benchmarks): ROW fp8 scales [128, N] pre-broadcast (mlp_parameters.py, output_projection_cte_parameters.py,
# qkv_tkg.py), block KV needs blocks-per-batch a multiple of 128 (attention_tkg.py: block_len 32 at S 4096 / 8192),
# rmsnorm_quant MAX_B 2 / MAX_H 16384 (rmsnorm_quant_constants.py), router_topk T <= 2048, E <= 512, K <= 8
# (router_topk.py), moe_tkg T <= 128 (moe_tkg.py). gpt-oss hidden 2880 is padded to 3072 (= 24 x 128) and its expert
# intermediate 2880 / TP8 = 360 to 384, as the f-table above pads them.
F8 = ml_dtypes.float8_e4m3  # the NKI legacy e4m3 (nl.float8_e4m3, max 240)
F8_MAX = 240.0
FP8_TOL_MARGIN = 1.25
POLICY_FP8 = {"allowed": ["bfloat16", "float32", "float8_e4m3", "float8_e5m2"],
              "metric": "max-rel <= tol and rel-rms <= tol_rms vs float64 of the dequantized inputs",
              "tol": "per case: 1.25 x the error of the canonical fp8 recipe on that case's inputs (activations "
                     "quantized per row to float8_e4m3 with scale rowmax/240, fp8 weights x their per-output-channel "
                     "fp32 scale, fp32 accumulation, result rounded to the output dtype)",
              "inputs": "the task's regimes (precision.regimes; randn / large / small / outlier, outlier = 0.5 % of the "
                        "activation channels x64); weights stored float8_e4m3 with per-channel fp32 scales"}
POLICY_E1 = {**POLICY_FP8, "tol": "values: per case 1.25 x the error of exact float8_e4m3 rounding of y / scale "
                                  "(y = RMSNorm in fp32); scales: fixed TOL / TOL_RMS"}


def _rb(a):
    """round to the output dtype (bf16), back to float64"""
    return np.asarray(a, np.float64).astype(BF16).astype(np.float64)


def _q8_rows(a):
    """canonical activation quantization: per row (last axis) e4m3 with scale rowmax / 240 (fp32)"""
    a32 = np.asarray(a, np.float32)
    s = (np.abs(a32).max(-1, keepdims=True) / np.float32(F8_MAX)).astype(np.float32)
    s = np.where(s > 0, s, np.float32(1)).astype(np.float32)
    return (a32 / s).astype(F8).astype(np.float32), s


def _mm8(a, w8, ws):
    """canonical fp8 matmul: e4m3 activations x fp8 weights, fp32 accumulation, dequantized by both scales in fp32"""
    q, s = _q8_rows(a)
    acc = q.reshape(-1, q.shape[-1]) @ np.asarray(w8, np.float32)
    return acc.reshape(*q.shape[:-1], -1) * s * np.asarray(ws, np.float32).reshape(-1)


def _fp8w(w):
    """fp8 weight storage: w [K, N] float64 -> (e4m3 [K, N], fp32 per-output-channel scale pre-broadcast [128, N])"""
    s = (np.abs(w).max(0) / F8_MAX).astype(np.float32)
    s[s == 0] = 1
    return (w / s).astype(np.float32).astype(F8), np.broadcast_to(s, (128, w.shape[1])).copy()


def _deq(w8, ws):
    return np.asarray(w8, np.float64) * np.asarray(ws, np.float64)[0]


def _rms32(x, g):
    x = np.asarray(x, np.float32)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + np.float32(EPS)) * np.asarray(g, np.float32).reshape(-1)


def _silu32(a):
    return a / (np.float32(1) + np.exp(-a))


def _softmax_rows(s):
    s = np.exp(s - s.max(-1, keepdims=True))
    return s / s.sum(-1, keepdims=True)


def _gqa_causal(q, k, v, scale, dtype=np.float64):
    """q [B, S, NQ, D], k / v [B, S, NKV, D] -> [B, S, NQ, D]: causal GQA, query head h reads kv head h // (NQ // NKV)"""
    B, S, NQ, D = q.shape
    G = NQ // k.shape[2]
    out = np.zeros(q.shape, dtype)
    mask = np.triu(np.ones((S, S), bool), 1)
    for b in range(B):
        for h in range(NQ):
            s = (q[b, :, h].astype(dtype) @ k[b, :, h // G].astype(dtype).T) * dtype(scale)
            s[mask] = -np.inf
            out[b, :, h] = _softmax_rows(s) @ v[b, :, h // G].astype(dtype)
    return out


# ---------------------------------------------------------------- D: fp8 dense
def ref_d1(x, w, ws):
    return x @ _deq(w, ws)


def recipe_d1(x, w, ws):
    return _rb(_mm8(x, w, ws[0]))


def ref_d2(x, g, wg, wu, wd, sg, su, sd):
    return ref_mlp(x, g, _deq(wg, sg), _deq(wu, su), _deq(wd, sd))


def recipe_d2(x, g, wg, wu, wd, sg, su, sd):
    xn = _rms32(x, g)
    h = _silu32(_mm8(xn, wg, sg[0])) * _mm8(xn, wu, su[0])
    return _rb(_mm8(h, wd, sd[0]))


def ref_d3(a, w, ws):
    B, S, N, D = a.shape
    return a.reshape(B, S, N * D) @ _deq(w, ws)


def recipe_d3(a, w, ws):
    B, S, N, D = a.shape
    return _rb(_mm8(a.reshape(B, S, N * D), w, ws[0]))


def _make_fp8(inputs, weights):
    """inputs: bf16 activations / gammas, fp8 weights with their [128, N] fp32 scales (``weights`` = {w: scale})"""
    def make(d, regime, rng, draw):
        out = {}
        for n in inputs:
            if n in weights:
                out[n], out[weights[n]] = _fp8w(draw(n))
            elif n not in weights.values():
                out[n] = draw(n).astype(BF16)
        return out
    return make


def _work_d1(d, aff=None):
    BS = d["B"] * d["S"]
    return [(BS, d["H"], d["I"], 1)], d["H"] * d["I"] + 4 * d["I"] + 2 * BS * (d["H"] + d["I"])


def _work_d2(d, aff=None):
    T, H, I = d["B"] * d["S"], d["H"], d["I"]
    return [(T, H, I, 2), (T, I, H, 1)], 3 * H * I + 4 * (2 * I + H) + 2 * H + 2 * 2 * T * H


def _work_d3(d, aff=None):
    BS, ND = d["B"] * d["S"], d["N"] * d["D"]
    return [(BS, ND, d["H"], 1)], ND * d["H"] + 4 * d["H"] + 2 * BS * (ND + d["H"])


# ---------------------------------------------------------------- A: fused attention block (prefill)
def _split_qkv(qkv, NQ, NKV, D):
    B, S, _ = qkv.shape
    q = qkv[..., : NQ * D].reshape(B, S, NQ, D)
    k = qkv[..., NQ * D: (NQ + NKV) * D].reshape(B, S, NKV, D)
    v = qkv[..., (NQ + NKV) * D:].reshape(B, S, NKV, D)
    return q, k, v


def ref_a1(d, x, wqkv, sqkv, wo, so, cos, sin):
    NQ, NKV, D = d["NQ"], d["NKV"], d["D"]
    NQD = NQ * D
    q, k, v = _split_qkv(x @ _deq(wqkv, sqkv), NQ, NKV, D)
    o = _gqa_causal(_rope(q, cos, sin), _rope(k, cos, sin), v, D ** -0.5)
    B, S = x.shape[:2]
    return o.reshape(B, S, NQD) @ _deq(wo, so)


def recipe_a1(d, x, wqkv, sqkv, wo, so, cos, sin):
    NQ, NKV, D = d["NQ"], d["NKV"], d["D"]
    NQD = NQ * D
    q, k, v = _split_qkv(_rb(_mm8(x, wqkv, sqkv[0])), NQ, NKV, D)
    q, k = _rb(_rope(q, cos, sin)), _rb(_rope(k, cos, sin))
    o = _rb(_gqa_causal(q, k, v, D ** -0.5, np.float32))
    B, S = x.shape[:2]
    return _rb(_mm8(o.reshape(B, S, NQD), wo, so[0]))


def _make_a1(d, regime, rng, draw):
    """x is the block's post-RMSNorm hidden (pre-norm transformer): rows of unit RMS, outlier channels kept. The norm
    bounds the attention logits as in a served model; an unnormalized x x 8 would make the scores std ~64, a one-hot
    softmax whose fp8-recipe error (max-rel 0.7-1.3 measured) judges nothing."""
    out = _make_fp8(("x", "wqkv", "sqkv", "wo", "so"), {"wqkv": "sqkv", "wo": "so"})(d, regime, rng, draw)
    x = out["x"].astype(np.float64)
    out["x"] = (x / np.sqrt((x * x).mean(-1, keepdims=True))).astype(BF16)
    out["cos"], out["sin"] = _rope_tables(d, rng)
    return out


def _work_a1(d, aff=None):
    B, S, H, NQ, NKV, D = d["B"], d["S"], d["H"], d["NQ"], d["NKV"], d["D"]
    I, BS, half = (NQ + 2 * NKV) * D, d["B"] * d["S"], (d["S"] + 1) / 2
    mms = [(BS, H, I, 1), (S, D, half, B * NQ), (S, half, D, B * NQ), (BS, NQ * D, H, 1)]
    return mms, H * I + NQ * D * H + 4 * (I + H) + 2 * 2 * BS * H + 2 * 2 * BS * D


# ---------------------------------------------------------------- E: RMSNorm + fp8 quantize, QKV + RoPE
def ref_e1(x, g):
    y = _rmsnorm(x, g)
    s = np.abs(y).max(-1, keepdims=True) / F8_MAX
    return y / s, s


def recipe_e1(x, g):
    y = _rms32(x, g)
    s = (np.abs(y).max(-1, keepdims=True) / np.float32(F8_MAX)).astype(np.float32)
    return (y / s).astype(F8).astype(np.float64), None


def _work_e1(d, aff=None):
    T = d["B"] * d["S"]
    return [], 2 * T * d["H"] + 2 * d["H"] + T * d["H"] + 4 * T


def _rope(xh, cos, sin):
    """xh [B, S, n, D] rotated half-split: [x1, x2] * cos + [-x2, x1] * sin, cos / sin [B, S, D]"""
    h = xh.shape[-1] // 2
    rot = np.concatenate([-xh[..., h:], xh[..., :h]], -1)
    return xh * cos[:, :, None, :] + rot * sin[:, :, None, :]


def ref_e2(d, x, w, cos, sin):
    qkv = x @ w
    B, S, _ = qkv.shape
    NQ, NKV, D = d["NQ"], d["NKV"], d["D"]
    q, k, v = _split_qkv(qkv, NQ, NKV, D)
    return np.concatenate([_rope(q, cos, sin).reshape(B, S, -1), _rope(k, cos, sin).reshape(B, S, -1),
                           v.reshape(B, S, -1)], -1)


def _rope_tables(d, rng, theta=500000.0):
    """cos / sin [B, S, D] bf16 at real positions: prefill 0..S-1, decode (S = 1) a random position < 32768 per row"""
    B, S, D = d["B"], d["S"], d["D"]
    pos = np.broadcast_to(np.arange(S), (B, S)) if S > 1 else rng.integers(0, 32768, (B, 1))
    inv = theta ** (-np.arange(0, D, 2) / D)
    ang = pos[..., None] * inv
    ang = np.concatenate([ang, ang], -1)
    return np.cos(ang).astype(BF16), np.sin(ang).astype(BF16)


def _make_e2(d, regime, rng, draw):
    x, w = draw("x").astype(BF16), draw("w").astype(BF16)
    cos, sin = _rope_tables(d, rng)
    return {"x": x, "w": w, "cos": cos, "sin": sin}


def _work_e2(d, aff=None):
    BS, I = d["B"] * d["S"], (d["NQ"] + 2 * d["NKV"]) * d["D"]
    return [(BS, d["H"], I, 1)], 2 * (d["H"] * I + BS * (d["H"] + I) + 2 * BS * d["D"])


# ---------------------------------------------------------------- B: decode attention variants (KV cache)
def ref_b1(q, ka, va, kc, vc, table):
    B, D, H, _ = q.shape
    out = np.zeros((B, H, D, 1))
    for b in range(B):
        t = table[b].astype(np.int64)
        keys = np.concatenate([kc[t].reshape(-1, D), ka[b, :, 0][None]], 0)
        vals = np.concatenate([vc[t].reshape(-1, D), va[b, 0, 0][None]], 0)
        out[b, :, :, 0] = _softmax_rows(q[b, :, :, 0].T @ keys.T) @ vals
    return out


def _make_b1(d, regime, rng, draw):
    B, H, S, D, BL = d["B"], d["H"], d["S"], d["D"], d["BL"]
    nb = 2 * B * S // BL
    q = draw("q", (B, 1, H, D)).transpose(0, 3, 2, 1)  # outlier channels along D
    ka = draw("k_active", (B, 1, D)).transpose(0, 2, 1)
    table = rng.permutation(nb)[: B * S // BL].reshape(B, S // BL).astype(np.int32)
    return {"q": q.astype(BF16), "k_active": ka.astype(BF16), "v_active": draw("v_active").astype(BF16),
            "k_cache": draw("k_cache").astype(BF16), "v_cache": draw("v_cache").astype(BF16), "block_table": table}


def _work_b1(d, aff=None):
    """the gathered KV cache read once (a lower bound: no matmul term)"""
    return [], 2 * 2 * d["B"] * d["S"] * d["D"] + 4 * d["B"] * d["S"] // d["BL"]


def ref_b2(d, q, ka, va, kp, vp, pos):
    B, D, H, _ = q.shape
    W = d["W"]
    out = np.zeros((B, H, D, 1))
    for b in range(B):
        L = int(pos[b, 0])
        keys = np.concatenate([kp[b, 0][L - W + 1: L].T, ka[b]], 1)
        vals = np.concatenate([vp[b, 0][L - W + 1: L], va[b, 0]], 0)
        out[b, :, :, 0] = _softmax_rows(q[b, :, :, 0].T @ keys) @ vals
    return out


def _make_b2(d, regime, rng, draw):
    B, H, S, D, W = d["B"], d["H"], d["S"], d["D"], d["W"]
    q = draw("q", (B, 1, H, D)).transpose(0, 3, 2, 1)
    ka = draw("k_active", (B, 1, D)).transpose(0, 2, 1)
    kp = draw("k_prior", (B, 1, S, D))  # natural [token, D] cache layout: QK^T needs it transposed
    pos = rng.integers(W, S + 1, (B, 1)).astype(np.int32)
    return {"q": q.astype(BF16), "k_active": ka.astype(BF16), "v_active": draw("v_active").astype(BF16),
            "k_prior": kp.astype(BF16), "v_prior": draw("v_prior").astype(BF16), "pos": pos}


def _work_b2(d, aff=None):
    """only the window of K and V is read"""
    return [], 2 * 2 * d["B"] * d["W"] * d["D"] + 4 * d["B"]


# b3 baseline: no NKI Library kernel takes MLA's K 576 (512 latent + 64 rope) with V 512 -- attention_tkg and
# attention_cte use one head dim (<= 512) for K and V -- so the family's baseline is its own template (the grader's
# baseline_ns fallback); v2_precompute.expert raises for b3 with this reason.
def ref_b3(ql, qr, ckv, kr):
    B, H, C = ql.shape
    out = np.zeros((B, H, C))
    for b in range(B):
        out[b] = _softmax_rows(ql[b] @ ckv[b].T + qr[b] @ kr[b].T) @ ckv[b]
    return out


def _work_b3(d, aff=None):
    """the latent cache and its rope keys read once"""
    return [], 2 * d["B"] * d["S"] * (d["C"] + d["R"]) + 2 * 2 * d["B"] * d["H"] * (2 * d["C"] + d["R"])


# ---------------------------------------------------------------- C: MoE
def ref_c1(d, x, w):
    lg = x @ w
    T, E = lg.shape
    K = d["K"]
    idx = np.argsort(-lg, 1, kind="stable")[:, :K]
    top = np.take_along_axis(lg, idx, 1)
    dense = np.zeros((T, E))
    np.put_along_axis(dense, idx, _softmax_rows(top), 1)
    return dense, idx.astype(np.float64)


def check_c1(d, out, ref, args):
    """tie-aware judge: the kernel's K experts must be a top-K of the float64 logits (within 2^-7 of the row's largest
    |logit| of the K-th value), and its affinities the softmax over the logits of exactly the experts it chose."""
    x, w = (np.asarray(a, np.float64) for a in args)
    lg = x @ w
    T, E = lg.shape
    aff = np.asarray(out[0], np.float64)
    idx = np.asarray(np.asarray(out[1], np.float64), np.int64)
    K = idx.shape[1]
    kth = -np.sort(-lg, 1)[:, K - 1]
    eps = 2.0 ** -7 * np.abs(lg).max(1)
    adj = np.array(ref[0], np.float64)
    bad = 0
    for t in range(T):
        ch = idx[t]
        ok = np.all((ch >= 0) & (ch < E)) and len(set(ch.tolist())) == K and np.all(lg[t, np.clip(ch, 0, E - 1)] >= kth[t] - eps[t])
        if not ok:
            bad += 1
            continue
        adj[t] = 0
        adj[t, ch] = _softmax_rows(lg[t, ch])
    if not np.all(np.isfinite(aff)) or aff.shape != adj.shape:
        return [float("inf"), bad / T], [float("inf"), bad / T]
    rel = float(np.max(np.abs(aff - adj)) / max(np.max(np.abs(adj)), 1e-6))
    rms = float(np.linalg.norm(aff - adj) / max(np.linalg.norm(adj), 1e-30))
    return [rel, bad / T], [rms, bad / T]


def _work_c1(d, aff=None):
    T, H, E, K = d["T"], d["H"], d["E"], d["K"]
    return [(T, H, E, 1)], 2 * (T * H + H * E) + 4 * T * E + 4 * T * K


def _route(rng, T, EG, K, skew=1.2):
    """top-K routing over EG global experts with uneven (Zipf-skewed) expert popularity; returns idx [T, K], aff [T, K]"""
    pop = 1.0 / np.arange(1, EG + 1) ** skew
    pop = rng.permutation(pop / pop.sum())
    idx = np.stack([rng.choice(EG, K, replace=False, p=pop) for _ in range(T)])
    a = rng.standard_normal((T, K))
    a = np.exp(a - a.max(1, keepdims=True))
    return idx, a / a.sum(1, keepdims=True)


def _make_c2(d, regime, rng, draw):
    """this rank holds experts 0..E-1 of EG: each token's local experts are the ones among its K it routed to here"""
    aff = _aff_c2(d, rng)  # routing first: the work count re-derives it from the seed without drawing the weights
    return {"x": draw("x").astype(BF16), "gate_up": draw("gate_up").astype(BF16), "down": draw("down").astype(BF16),
            "aff": aff}


def _aff_c2(d, rng):
    T, E, EG, K = d["T"], d["E"], d["EG"], d["K"]
    idx, a = _route(rng, T, EG, K)
    aff = np.zeros((T, E))
    for t in range(T):
        for j in range(K):
            if idx[t, j] < E:
                aff[t, idx[t, j]] = a[t, j]
    return aff.astype(BF16)


def _make_c3(d, regime, rng, draw):
    aff, idx = _route_c3(d, rng)
    return {"x": draw("x").astype(BF16), "gate_up": draw("gate_up").astype(BF16), "down": draw("down").astype(BF16),
            "aff": aff, "idx": idx}


def _route_c3(d, rng):
    T, E, K = d["T"], d["E"], d["K"]
    idx, a = _route(rng, T, E, K, skew=0.6)
    aff = np.zeros((T, E))
    np.put_along_axis(aff, idx, a, 1)
    return aff.astype(BF16), idx.astype(np.int32)


def ref_c2(x, gu, dn, aff):
    """routed: each expert gathers the tokens routed to it (aff != 0), runs its MLP on them, and the affinity-scaled
    results are scatter-added back to their token rows"""
    out = np.zeros_like(x)
    for e in range(gu.shape[0]):
        tok = np.nonzero(aff[:, e])[0]
        if tok.size:
            xe = x[tok]
            y = (_silu(xe @ gu[e, :, 0, :]) * (xe @ gu[e, :, 1, :])) @ dn[e]
            np.add.at(out, tok, aff[tok, e:e + 1] * y)
    return out


def ref_c3(x, gu, dn, aff, idx):
    return ref_f5(x, gu, dn, aff)


# ---------------------------------------------------------------- F: decode megakernel (one decoder layer)
def ref_f8(x, g1, wqkv, cos, sin, kc, vc, wo, g2, wg, wu, wd):
    B, H = x.shape
    D = cos.shape[-1]
    NQ = wo.shape[0] // D
    qkv = _rmsnorm(x, g1) @ wqkv
    q = _rope(qkv[:, None, : NQ * D].reshape(B, 1, NQ, D), cos[:, None], sin[:, None])[:, 0]
    kn = _rope(qkv[:, None, NQ * D: (NQ + 1) * D].reshape(B, 1, 1, D), cos[:, None], sin[:, None])[:, 0, 0]
    vn = qkv[:, (NQ + 1) * D:]
    o = np.zeros((B, NQ, D))
    for b in range(B):
        keys = np.concatenate([kc[b, 0].T, kn[b][None]], 0)
        vals = np.concatenate([vc[b, 0], vn[b][None]], 0)
        o[b] = _softmax_rows(q[b] @ keys.T * D ** -0.5) @ vals
    x1 = x + o.reshape(B, NQ * D) @ wo
    return x1 + ref_mlp(x1, g2, wg, wu, wd)


def _make_f8(d, regime, rng, draw):
    B, S, D = d["B"], d["S"], d["D"]
    out = {n: draw(n).astype(BF16) for n in ("x", "g1", "wqkv", "wo", "g2", "wg", "wu", "wd")}
    pos = np.full((B, 1), S)
    inv = 500000.0 ** (-np.arange(0, D, 2) / D)
    ang = np.concatenate([pos * inv, pos * inv], -1)
    out["cos"], out["sin"] = np.cos(ang).astype(BF16), np.sin(ang).astype(BF16)
    out["k_cache"] = draw("k_cache", (B, 1, S, D)).transpose(0, 1, 3, 2).astype(BF16)
    out["v_cache"] = draw("v_cache").astype(BF16)
    return out


def _work_f8(d, aff=None):
    B, S, H, NQ, D, I = d["B"], d["S"], d["H"], d["NQ"], d["D"], d["I"]
    QI = (NQ + 2) * D
    mms = [(B, H, QI, 1), (B, NQ * D, H, 1), (B, H, I, 2), (B, I, H, 1)]
    return mms, 2 * (H * QI + NQ * D * H + 3 * H * I + 2 * B * S * D + 2 * B * H + 2 * H + 2 * B * D)


# ---------------------------------------------------------------- S: softmax-heavy prefill (sinks + sliding window)
def ref_s1(d, q, k, v, sink):
    BH, S, D = q.shape
    G = BH // k.shape[0]
    W = d["W"]
    i, j = np.arange(S)[:, None], np.arange(S)[None, :]
    keep = (j <= i) & (j > i - W)
    out = np.zeros_like(q)
    for b in range(BH):
        s = q[b] @ k[b // G]
        s[~keep] = -np.inf
        m = np.maximum(s.max(1, keepdims=True), sink[b, 0])
        e = np.exp(s - m)
        out[b] = (e @ v[b // G]) / (e.sum(1, keepdims=True) + np.exp(sink[b, 0] - m))
    return out


def _work_s1(d, aff=None):
    BH, S, D, W = d["BH"], d["S"], d["D"], d["W"]
    return [(S, D, W, BH), (S, W, D, BH)], 2 * (2 * BH + 2 * d["BKV"]) * S * D + 2 * BH


def _make_s1(d, regime, rng, draw):
    return {"q": draw("q").astype(BF16), "k": draw("k", (d["BKV"], d["S"], d["D"])).transpose(0, 2, 1).astype(BF16),
            "v": draw("v").astype(BF16), "sink": (2.0 * rng.standard_normal((d["BH"], 1))).astype(BF16)}


TORCH.update({
    "d1": """def reference(x, w, w_scale):  # x [B,S,H] bf16, w [H,I] float8_e4m3, w_scale [128,I] fp32 (rows identical)
    return (x.float() @ (w.float() * w_scale[0].float())).to(torch.bfloat16)          # [B, S, I]
""",
    "d2": """def reference(x, gamma, wg, wu, wd, sg, su, sd):  # x [B,S,H] bf16, gamma [1,H]; wg/wu [H,I], wd [I,H] float8_e4m3;
    # sg/su [128,I], sd [128,H] fp32 per-output-channel scales (rows identical)
    Wg, Wu, Wd = wg.float() * sg[0], wu.float() * su[0], wd.float() * sd[0]
    xf = x.float(); xn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()
    return ((F.silu(xn @ Wg) * (xn @ Wu)) @ Wd).to(torch.bfloat16)                   # [B, S, H]
""",
    "d3": """def reference(attn, w, w_scale):  # attn [B,S,N,D] bf16, w [N*D,H] float8_e4m3, w_scale [128,H] fp32
    B, S, N, D = attn.shape
    return (attn.float().reshape(B, S, N * D) @ (w.float() * w_scale[0])).to(torch.bfloat16)   # [B, S, H]
""",
    "a1": """def reference(x, wqkv, sqkv, wo, so, cos, sin):  # x [B,S,H] bf16 post-RMSNorm hidden; wqkv [H,(NQ+2NKV)*D],
    # wo [NQ*D,H] float8_e4m3; cos / sin [B,S,D];
    # sqkv [128,(NQ+2NKV)*D], so [128,H] fp32 per-output-channel scales. Columns of wqkv: NQ q heads | NKV k | NKV v;
    # NKV = 1 (one KV head per rank) in every case, so D = (I - NQ*D) / 2 follows from the shapes.
    qkv = x.float() @ (wqkv.float() * sqkv[0])
    q, k, v = qkv.split([NQ * D, NKV * D, NKV * D], -1)
    q, k, v = (t.unflatten(-1, (-1, D)).transpose(1, 2) for t in (q, k, v))           # [B, heads, S, D]
    def rope(t):  # cos / sin [B,S,D] (positions 0..S-1, theta 500000): [t1, t2] * cos + [-t2, t1] * sin
        t1, t2 = t.chunk(2, -1); c, s_ = cos.float()[:, None], sin.float()[:, None]
        return t * c + torch.cat([-t2, t1], -1) * s_
    q, k = rope(q), rope(k)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)    # causal GQA, scale D^-0.5
    return (o.transpose(1, 2).flatten(2) @ (wo.float() * so[0])).to(torch.bfloat16)  # [B, S, H]
""",
    "e1": """def reference(x, gamma):  # x [B,S,H] bf16, gamma [1,H] -> (values float8_e4m3 [B,S,H], scale fp32 [B,S,1])
    xf = x.float(); y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()
    scale = y.abs().amax(-1, keepdim=True) / 240.0                                   # per-row dequant scale
    return (y / scale).to(float8_e4m3), scale                                          # y ~= values * scale
""",
    "e2": """def reference(x, w, cos, sin):  # x [B,S,H], w [H,(NQ+2NKV)*D] (q heads | k | v), cos / sin [B,S,D];
    # NKV = 1 (one KV head per rank) in every case: the last D columns are v, the D before them k
    qkv = x.float() @ w.float()
    def rope(t):  # t [B,S,n*D]: each head [x1, x2] -> [x1, x2] * cos + [-x2, x1] * sin
        t = t.unflatten(-1, (-1, D)); x1, x2 = t.chunk(2, -1)
        return (t * cos[:, :, None] + torch.cat([-x2, x1], -1) * sin[:, :, None]).flatten(2)
    q, k, v = qkv.split([NQ * D, NKV * D, NKV * D], -1)
    return torch.cat([rope(q), rope(k), v], -1).to(x.dtype)                          # [B, S, I]
""",
    "b1": """def reference(q, k_active, v_active, k_cache, v_cache, block_table):
    # paged KV decode: q [B,D,H,1] (H query heads of one KV head, pre-scaled), k_active [B,D,1], v_active [B,1,1,D],
    # k_cache / v_cache [num_blocks, BL, D], block_table [B, S // BL] int32 (sequence b's prior = its blocks in order)
    B, D, H, _ = q.shape
    out = torch.empty(B, H, D, 1, dtype=q.dtype)
    for b in range(B):
        keys = torch.cat([k_cache[block_table[b]].reshape(-1, D), k_active[b, :, 0][None]]).float()
        vals = torch.cat([v_cache[block_table[b]].reshape(-1, D), v_active[b, 0, 0][None]]).float()
        out[b, :, :, 0] = (torch.softmax(q[b, :, :, 0].T.float() @ keys.T, -1) @ vals).to(q.dtype)
    return out                                                                          # [B, H, D, 1]
""",
    "b2": """def reference(q, k_active, v_active, k_prior, v_prior, pos):  # sliding window W (gpt-oss: 128)
    # q [B,D,H,1] pre-scaled, k_active [B,D,1], v_active [B,1,1,D], k_prior [B,1,S,D], v_prior [B,1,S,D],
    # pos [B,1] int32: sequence b holds pos[b] prior tokens; its new token attends the last W - 1 of them and itself
    B, D, H, _ = q.shape
    out = torch.empty(B, H, D, 1, dtype=q.dtype)
    for b in range(B):
        L = int(pos[b, 0])
        keys = torch.cat([k_prior[b, 0, L - W + 1:L].T, k_active[b]], 1).float()      # [D, W]
        vals = torch.cat([v_prior[b, 0, L - W + 1:L], v_active[b, 0]], 0).float()      # [W, D]
        out[b, :, :, 0] = (torch.softmax(q[b, :, :, 0].T.float() @ keys, -1) @ vals).to(q.dtype)
    return out
""",
    "b3": """def reference(q_lat, q_rope, ckv, krope):  # DeepSeek-V3 MLA decode, absorbed form, pre-scaled queries
    # q_lat [B,H,512] (q_nope absorbed through W_UK), q_rope [B,H,64], ckv [B,S,512] latent cache, krope [B,S,64]
    s = q_lat.float() @ ckv.float().transpose(1, 2) + q_rope.float() @ krope.float().transpose(1, 2)   # [B, H, S]
    return (torch.softmax(s, -1) @ ckv.float()).to(q_lat.dtype)                       # [B, H, 512] (W_UV after)
""",
    "c1": """def reference(x, w):  # router: x [T,H], w [H,E]; top-8 by logit, affinities = softmax over the 8 chosen logits
    logits = x.float() @ w.float()                                                     # [T, E]
    top, idx = logits.topk(8, -1)
    aff = torch.zeros_like(logits).scatter(-1, idx, torch.softmax(top, -1))
    return aff, idx.int()        # dense affinities [T, E] fp32 (0 = not chosen), expert indices [T, 8] int32 (any order)
    # judged tie-aware: the 8 indices must be a top-8 of the float64 logits (within 2^-7 x the row's largest |logit|),
    # the affinities the softmax over exactly the chosen experts' logits
""",
    "c2": """def reference(x, gate_up, down, aff):  # MoE prefill on this rank's E experts: x [T,H], gate_up [E,H,2,I],
    # down [E,I,H], aff [T,E] (0 = the token did not route to that expert; tokens per expert are uneven)
    out = torch.zeros(x.shape, dtype=torch.float32)
    for e in range(gate_up.shape[0]):
        g = x.float() @ gate_up[e, :, 0, :].float(); u = x.float() @ gate_up[e, :, 1, :].float()
        out += aff[:, e:e + 1].float() * ((F.silu(g) * u) @ down[e].float())
    return out.to(x.dtype)                                                              # [T, H]
""",
    "c3": """def reference(x, gate_up, down, aff, idx):  # selective-expert decode: x [T,H], gate_up [E,H,2,I], down [E,I,H],
    # aff [T,E] (nonzero only at the token's K experts), idx [T,K] int32 the experts each token routed to
    out = torch.zeros(x.shape, dtype=torch.float32)
    for t in range(x.shape[0]):
        for e in idx[t].tolist():
            g = x[t].float() @ gate_up[e, :, 0, :].float(); u = x[t].float() @ gate_up[e, :, 1, :].float()
            out[t] += aff[t, e].float() * ((F.silu(g) * u) @ down[e].float())
    return out.to(x.dtype)                                                              # [T, H]
""",
    "f8": """def reference(x, g1, wqkv, cos, sin, k_cache, v_cache, wo, g2, wg, wu, wd):  # one decoder layer, B decode tokens
    # x [B,H]; wqkv [H,(NQ+2)*D] (NQ q heads | 1 k | 1 v); cos / sin [B,D] at each token's position;
    # k_cache [B,1,D,S], v_cache [B,1,S,D] (all S valid); wo [NQ*D,H]; MLP wg/wu [H,I], wd [I,H]
    def rms(t, g): t = t.float(); return t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6) * g.float()
    def rope(t): t1, t2 = t.chunk(2, -1); return t * cos.float()[:, None] + torch.cat([-t2, t1], -1) * sin.float()[:, None]
    qkv = rms(x, g1) @ wqkv.float()
    q = rope(qkv[:, :NQ * D].unflatten(-1, (NQ, D))); k = rope(qkv[:, NQ * D:(NQ + 1) * D][:, None])[:, 0]
    v = qkv[:, (NQ + 1) * D:]
    keys = torch.cat([k_cache[:, 0].transpose(1, 2).float(), k[:, None]], 1)       # [B, S+1, D]
    vals = torch.cat([v_cache[:, 0].float(), v[:, None]], 1)
    o = torch.softmax(q @ keys.transpose(1, 2) * D ** -0.5, -1) @ vals               # [B, NQ, D]
    x1 = x.float() + o.flatten(1) @ wo.float()
    h = rms(x1, g2)
    return (x1 + (F.silu(h @ wg.float()) * (h @ wu.float())) @ wd.float()).to(x.dtype)  # [B, H]
""",
    "s1": """def reference(q, k, v, sink):  # gpt-oss prefill: q [BH,S,D] pre-scaled by D^-0.5, k [BKV,D,S], v [BKV,S,D],
    # sink [BH,1] (per-head logit in the softmax denominator only); query i sees keys i-W+1..i (W = 128)
    BH, S, D = q.shape; G = BH // k.shape[0]
    i, j = torch.arange(S)[:, None], torch.arange(S)[None]
    s = (q.float() @ k.repeat_interleave(G, 0).float()).masked_fill(~((j <= i) & (j > i - W)), float('-inf'))
    s = torch.cat([s, sink.float()[:, None].expand(BH, S, 1)], -1)
    return (torch.softmax(s, -1)[..., :-1] @ v.repeat_interleave(G, 0).float()).to(q.dtype)   # [BH, S, D]
""",
})

FAMS.update({
    "d1": Fam("d1", "fp8 QKV projection", ("x", "w", "w_scale"), ("B", "S", "H", "I"), "template_d1.py", "d1", ref_d1,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "w": (d["H"], d["I"]), "w_scale": (128, d["I"])},
              lambda n, d: d["H"] ** -0.5 if n == "w" else 1.0, ("x",),
              ((1, 256, 1024, 768), (8, 1, 1024, 640), (1, 128, 1536, 384)), ("randn", "large", "small", "outlier"), _work_d1,
              policy=POLICY_FP8, make=_make_fp8(("x", "w", "w_scale"), {"w": "w_scale"}),
              dtypes={"w": F8, "w_scale": np.float32}, recipe=recipe_d1),
    "d2": Fam("d2", "fp8 MLP decode", ("x", "gamma", "wg", "wu", "wd", "sg", "su", "sd"), ("B", "S", "H", "I"),
              "template_d2.py", "d2", ref_d2,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "gamma": (1, d["H"]), "wg": (d["H"], d["I"]),
                         "wu": (d["H"], d["I"]), "wd": (d["I"], d["H"]), "sg": (128, d["I"]), "su": (128, d["I"]),
                         "sd": (128, d["H"])},
              lambda n, d: "gamma" if n == "gamma" else (d["H"] ** -0.5 if n in ("wg", "wu") else d["I"] ** -0.5 if n == "wd" else 1.0),
              ("x",), ((8, 1, 1024, 1024), (2, 2, 1024, 640), (3, 1, 1536, 384)), ("randn", "large", "small", "outlier"), _work_d2,
              policy=POLICY_FP8,
              make=_make_fp8(("x", "gamma", "wg", "wu", "wd", "sg", "su", "sd"), {"wg": "sg", "wu": "su", "wd": "sd"}),
              dtypes={"wg": F8, "wu": F8, "wd": F8, "sg": np.float32, "su": np.float32, "sd": np.float32}, recipe=recipe_d2),
    "d3": Fam("d3", "fp8 output projection", ("attn", "w", "w_scale"), ("B", "S", "N", "D", "H"), "template_d3.py", "d3",
              ref_d3, lambda d: {"attn": (d["B"], d["S"], d["N"], d["D"]), "w": (d["N"] * d["D"], d["H"]), "w_scale": (128, d["H"])},
              lambda n, d: (d["N"] * d["D"]) ** -0.5 if n == "w" else 1.0, ("attn",),
              ((1, 256, 4, 128, 1024), (1, 256, 8, 64, 1536), (2, 128, 2, 128, 512)), ("randn", "large", "outlier"), _work_d3,
              policy=POLICY_FP8, make=_make_fp8(("attn", "w", "w_scale"), {"w": "w_scale"}),
              dtypes={"w": F8, "w_scale": np.float32}, recipe=recipe_d3),
    "a1": Fam("a1", "fused attention block prefill (fp8 QKV -> RoPE -> causal GQA -> fp8 O-proj)",
              ("x", "wqkv", "sqkv", "wo", "so", "cos", "sin"), ("B", "S", "H", "NQ", "NKV", "D"), "template_a1.py", "a1", ref_a1,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "wqkv": (d["H"], (d["NQ"] + 2 * d["NKV"]) * d["D"]),
                         "sqkv": (128, (d["NQ"] + 2 * d["NKV"]) * d["D"]), "wo": (d["NQ"] * d["D"], d["H"]),
                         "so": (128, d["H"]), "cos": (d["B"], d["S"], d["D"]), "sin": (d["B"], d["S"], d["D"])},
              lambda n, d: d["H"] ** -0.5 if n == "wqkv" else (d["NQ"] * d["D"]) ** -0.5 if n == "wo" else 1.0, ("x",),
              ((1, 256, 1024, 4, 1, 128), (1, 256, 1024, 8, 1, 64), (1, 384, 1536, 2, 1, 128)),
              ("randn", "outlier"), _work_a1,
              policy=POLICY_FP8, make=_make_a1,
              dtypes={"wqkv": F8, "wo": F8, "sqkv": np.float32, "so": np.float32}, recipe=recipe_a1, dimref=True),
    "e1": Fam("e1", "RMSNorm + fp8 row quantize", ("x", "gamma"), ("B", "S", "H"), "template_e1.py", "e1", ref_e1,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "gamma": (1, d["H"])},
              lambda n, d: "gamma" if n == "gamma" else 1.0, ("x",),
              ((1, 256, 1024), (8, 1, 2048), (1, 128, 3072)), ("randn", "large", "small", "outlier"), _work_e1,
              policy=POLICY_E1, recipe=recipe_e1),
    "e2": Fam("e2", "QKV projection + RoPE", ("x", "w", "cos", "sin"), ("B", "S", "H", "NQ", "NKV", "D"),
              "template_e2.py", "e2", ref_e2,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "w": (d["H"], (d["NQ"] + 2 * d["NKV"]) * d["D"]),
                         "cos": (d["B"], d["S"], d["D"]), "sin": (d["B"], d["S"], d["D"])},
              lambda n, d: d["H"] ** -0.5 if n == "w" else 1.0, ("x",),
              ((1, 256, 1024, 4, 1, 128), (4, 1, 1024, 8, 1, 64), (1, 128, 1536, 2, 1, 128)),
              ("randn", "large", "small", "outlier"), _work_e2, make=_make_e2, dimref=True),
    "b1": Fam("b1", "paged-KV decode attention", ("q", "k_active", "v_active", "k_cache", "v_cache", "block_table"),
              ("B", "H", "S", "D", "BL"), "template_b1.py", "b1", ref_b1,
              lambda d: {"q": (d["B"], d["D"], d["H"], 1), "k_active": (d["B"], d["D"], 1),
                         "v_active": (d["B"], 1, 1, d["D"]), "k_cache": (2 * d["B"] * d["S"] // d["BL"], d["BL"], d["D"]),
                         "v_cache": (2 * d["B"] * d["S"] // d["BL"], d["BL"], d["D"]),
                         "block_table": (d["B"], d["S"] // d["BL"])},
              lambda n, d: d["D"] ** -0.25 if n in ("q", "k_active", "k_cache") else 1.0, ("q", "k_active", "k_cache"),
              ((2, 4, 512, 128, 32), (2, 8, 256, 64, 16), (1, 5, 384, 128, 32)), ("randn", "large", "small", "outlier"), _work_b1,
              make=_make_b1, dtypes={"block_table": np.int32}),
    "b2": Fam("b2", "sliding-window decode attention", ("q", "k_active", "v_active", "k_prior", "v_prior", "pos"),
              ("B", "H", "S", "D", "W"), "template_b2.py", "b2", ref_b2,
              lambda d: {"q": (d["B"], d["D"], d["H"], 1), "k_active": (d["B"], d["D"], 1),
                         "v_active": (d["B"], 1, 1, d["D"]), "k_prior": (d["B"], 1, d["S"], d["D"]),
                         "v_prior": (d["B"], 1, d["S"], d["D"]), "pos": (d["B"], 1)},
              lambda n, d: d["D"] ** -0.25 if n in ("q", "k_active", "k_prior") else 1.0, ("q", "k_active", "k_prior"),
              ((2, 8, 512, 64, 128), (3, 4, 384, 128, 128), (2, 8, 1024, 64, 128)), ("randn", "large", "outlier"), _work_b2,
              make=_make_b2, dtypes={"pos": np.int32}, dimref=True),
    "b3": Fam("b3", "MLA decode (absorbed, latent KV cache)", ("q_lat", "q_rope", "ckv", "krope"), ("B", "H", "S", "C", "R"),
              "template_b3.py", "b3", ref_b3,
              lambda d: {"q_lat": (d["B"], d["H"], d["C"]), "q_rope": (d["B"], d["H"], d["R"]),
                         "ckv": (d["B"], d["S"], d["C"]), "krope": (d["B"], d["S"], d["R"])},
              lambda n, d: (d["C"] + d["R"]) ** -0.25, ("q_lat", "q_rope", "ckv", "krope"),
              ((2, 16, 512, 512, 64), (1, 8, 384, 512, 64), (2, 4, 256, 512, 64)), ("randn", "large", "outlier"), _work_b3),
    "c1": Fam("c1", "MoE router top-K", ("x", "w"), ("T", "H", "E", "K"), "template_c1.py", "c1", ref_c1,
              lambda d: {"x": (d["T"], d["H"]), "w": (d["H"], d["E"])},
              lambda n, d: d["H"] ** -0.5 if n == "w" else 1.0, ("x",),
              ((32, 1024, 64, 8), (128, 512, 128, 8), (256, 1024, 32, 8)), ("randn", "large", "small", "outlier"), _work_c1,
              check=check_c1, dimref=True, dtypes=None),
    "c2": Fam("c2", "MoE prefill grouped GEMM (uneven tokens per expert)", ("x", "gate_up", "down", "aff"),
              ("T", "H", "I", "E", "EG", "K"), "template_c2.py", "c2", ref_c2,
              lambda d: {"x": (d["T"], d["H"]), "gate_up": (d["E"], d["H"], 2, d["I"]), "down": (d["E"], d["I"], d["H"]),
                         "aff": (d["T"], d["E"])},
              lambda n, d: d["H"] ** -0.5 if n == "gate_up" else d["I"] ** -0.5 if n == "down" else 1.0, ("x",),
              ((256, 1024, 256, 4, 16, 4), (128, 512, 512, 8, 32, 8), (384, 1024, 384, 2, 8, 2)),
              ("randn", "large", "outlier"), _work_f5, make=_make_c2, workaff=_aff_c2),
    "c3": Fam("c3", "MoE selective-expert decode", ("x", "gate_up", "down", "aff", "idx"), ("T", "H", "I", "E", "K"),
              "template_c3.py", "c3", ref_c3,
              lambda d: {"x": (d["T"], d["H"]), "gate_up": (d["E"], d["H"], 2, d["I"]), "down": (d["E"], d["I"], d["H"]),
                         "aff": (d["T"], d["E"]), "idx": (d["T"], d["K"])},
              lambda n, d: d["H"] ** -0.5 if n == "gate_up" else d["I"] ** -0.5 if n == "down" else 1.0, ("x",),
              ((4, 1024, 256, 8, 2), (16, 512, 384, 16, 4), (8, 1024, 128, 4, 1)), ("randn", "large", "outlier"), _work_f5,
              make=_make_c3, dtypes={"idx": np.int32}, workaff=lambda d, rng: _route_c3(d, rng)[0]),
    "f8": Fam("f8", "decode megakernel (one decoder layer)",
              ("x", "g1", "wqkv", "cos", "sin", "k_cache", "v_cache", "wo", "g2", "wg", "wu", "wd"),
              ("B", "S", "H", "NQ", "D", "I"), "template_f8.py", "f8", ref_f8,
              lambda d: {"x": (d["B"], d["H"]), "g1": (1, d["H"]), "wqkv": (d["H"], (d["NQ"] + 2) * d["D"]),
                         "cos": (d["B"], d["D"]), "sin": (d["B"], d["D"]), "k_cache": (d["B"], 1, d["D"], d["S"]),
                         "v_cache": (d["B"], 1, d["S"], d["D"]), "wo": (d["NQ"] * d["D"], d["H"]), "g2": (1, d["H"]),
                         "wg": (d["H"], d["I"]), "wu": (d["H"], d["I"]), "wd": (d["I"], d["H"])},
              lambda n, d: ("gamma" if n in ("g1", "g2") else d["H"] ** -0.5 if n in ("wqkv", "wg", "wu")
                            else (d["NQ"] * d["D"]) ** -0.5 if n == "wo" else d["I"] ** -0.5 if n == "wd" else 1.0),
              ("x",), ((2, 512, 1024, 4, 128, 1024), (4, 256, 1024, 8, 64, 512), (3, 384, 1536, 2, 128, 640)),
              ("randn", "large", "outlier"), _work_f8, make=_make_f8),
    "s1": Fam("s1", "attention prefill with sinks + sliding window (gpt-oss)", ("q", "k", "v", "sink"),
              ("BH", "BKV", "D", "S", "W"), "template_s1.py", "s1", ref_s1,
              lambda d: {"q": (d["BH"], d["S"], d["D"]), "k": (d["BKV"], d["D"], d["S"]), "v": (d["BKV"], d["S"], d["D"]),
                         "sink": (d["BH"], 1)},
              lambda n, d: d["D"] ** -0.25 if n in ("q", "k") else 1.0, ("q", "k"),
              ((4, 1, 64, 512, 128), (2, 1, 64, 1024, 128), (4, 2, 64, 384, 128)), ("randn", "large", "outlier"), _work_s1,
              make=_make_s1, dimref=True),
})
# output tolerances of the tuple-output families: [per output element]; c1's second element (expert indices) is the
# fraction of tokens whose chosen experts are not a top-K of the logits, which must be 0
TUPLE_TOL = {"c1": ([TOL, 0.0], [TOL_RMS, 0.0])}

_GPT_H = 3072  # gpt-oss hidden 2880 padded to 24 x 128
PRODUCTION.update({
    # d1: QKV I = (NQ + 2 NKV) D per rank. llama3-70b (H 8192, 64 q / 8 kv, D 128) TP16 -> 4 q + 1 kv = 768;
    # qwen3-32b (H 5120, 64 / 8, 128) TP16 -> 768; llama4-scout (H 5120, 40 / 8, 128) TP8 -> 5 + 1 = 896;
    # gpt-oss (H 2880 -> 3072, 64 / 8, D 64) TP8 -> 8 + 1 = 640
    "d1": [(f"{m}_{reg}", (B, S, H, I)) for (m, H, I) in
           (("llama3_70b_tp16", 8192, 768), ("qwen3_32b_tp16", 5120, 768), ("llama4scout_tp8", 5120, 896),
            ("gptoss_tp8", _GPT_H, 640))
           for (reg, B, S) in (("prefill_S2048", 1, 2048), ("decode_T16", 16, 1))],
    # d2: dense MLP decode, I per rank. llama3-70b I 28672 / TP8 = 3584; qwen3-32b I 25600 / TP8 = 3200;
    # DeepSeek-V3 dense layers (first 3; H 7168, I 18432) / TP16 = 1152
    "d2": [(f"{m}_T{T}", (T, 1, H, I)) for (m, H, I) in
           (("llama3_70b_tp8", 8192, 3584), ("qwen3_32b_tp8", 5120, 3200), ("deepseekv3_dense_tp16", 7168, 1152))
           for T in (8, 32)],
    # d3: O-proj per rank: llama3-70b TP16 (4 heads x 128 -> 8192), qwen3-32b TP16 (4 x 128 -> 5120),
    # llama4-scout TP8 (5 x 128 -> 5120), gpt-oss TP8 (8 x 64 -> 3072)
    "d3": [(f"{m}_S{S}", (1, S, N, dd, H)) for (m, N, dd, H) in
           (("llama3_70b_tp16", 4, 128, 8192), ("qwen3_32b_tp16", 4, 128, 5120), ("llama4scout_tp8", 5, 128, 5120),
            ("gptoss_tp8", 8, 64, _GPT_H))
           for S in (1024, 2048)],
    # a1: whole attention block per rank (same head shards as d1 / d3), B 1
    "a1": [(f"{m}_S{S}", (1, S, H, nq, nkv, dd)) for (m, H, nq, nkv, dd) in
           (("llama3_70b_tp16", 8192, 4, 1, 128), ("qwen3_32b_tp16", 5120, 4, 1, 128), ("llama4scout_tp8", 5120, 5, 1, 128),
            ("gptoss_tp8", _GPT_H, 8, 1, 64))
           for S in (1024, 2048)],
    # e1: RMSNorm + quant runs on the full hidden of each token (replicated across TP ranks)
    "e1": [(f"{m}_{reg}", (B, S, H)) for (m, H) in
           (("llama3_70b", 8192), ("qwen3_32b", 5120), ("deepseekv3", 7168), ("gptoss", _GPT_H))
           for (reg, B, S) in (("prefill_S2048", 1, 2048), ("decode_T32", 32, 1))],
    # e2: as d1's head shards, bf16 weights, RoPE on q and k heads (half-split, theta 500000)
    "e2": [(f"{m}_{reg}", (B, S, H, nq, nkv, dd)) for (m, H, nq, nkv, dd) in
           (("llama3_70b_tp16", 8192, 4, 1, 128), ("qwen3_32b_tp16", 5120, 4, 1, 128), ("gptoss_tp8", _GPT_H, 8, 1, 64))
           for (reg, B, S) in (("prefill_S2048", 1, 2048), ("decode_T8", 8, 1))],
    # b1: one KV head per rank with its query group: llama3-70b TP8 (8 q / kv, D 128), qwen3-235b (64 q / 4 kv,
    # D 128) TP16 -> 4 q, gpt-oss TP8 (8 q, D 64); block_len 32 (attention_tkg: blocks per batch a multiple of 128)
    "b1": [(f"{m}_B{B}_S{S}", (B, H, S, dd, 32)) for (m, H, dd) in
           (("llama3_70b_tp8", 8, 128), ("qwen3_235b_tp16", 4, 128), ("gptoss_tp8", 8, 64))
           for B in (4, 8) for S in (4096,)],
    # b2: gpt-oss sliding-window layers (sliding_window 128): TP8 -> 8 q heads on one kv head, D 64; gpt-oss-20b
    # (64 q / 8 kv) TP4 -> 16 q on 2 kv: one kv head's group of 8 per call
    # the window reads 128 positions whatever S is, so rows differ by batch only (S 8192 duplicated S 4096 exactly)
    "b2": [(f"gptoss_tp8_B{B}_S4096", (B, 8, 4096, 64, 128)) for B in (4, 8, 16, 32, 64)],
    # b3: DeepSeek-V3 MLA (128 heads, kv_lora_rank 512, qk_rope_head_dim 64): TP8 -> 16 heads, TP16 -> 8
    "b3": [(f"deepseekv3_tp{tp}_B{B}_S{S}", (B, 128 // tp, S, 512, 64)) for tp in (8, 16) for B in (4, 8) for S in (4096,)],
    # c1: the router is replicated on every rank (full H); softmax top-8 routers: qwen3-235b-a22b (H 4096, 128
    # experts), qwen3-30b-a3b (H 2048, 128), qwen2-57b-a14b (H 3584, 64). K is fixed at 8 for the family: a kernel
    # cannot read K from its input shapes.
    # c1: decode (T 32) and prefill under the sequence-parallel router AWS recommends for prefill ("During prefill, we
    # recommend configuring the router in sequence parallel mode", NxD MoE guide): a 2,048-token chunk over TP8 = 256 per rank
    "c1": [(f"{m}_T{T}", (T, H, E, 8)) for (m, H, E) in
           (("qwen3_235b", 4096, 128), ("qwen3_30b", 2048, 128), ("qwen2_57b", 3584, 64))
           for T in (32, 256)],
    # c2: expert parallel prefill: qwen3-30b-a3b EP8 (16 of 128 experts, H 2048, I 768, top 8), qwen3-235b-a22b EP16
    # (8 of 128, H 4096, I 1536, top 8); routing Zipf-skewed so tokens per expert are uneven
    "c2": [(f"{m}_T{T}", (T, H, I, E, EG, K)) for (m, H, I, E, EG, K) in
           (("qwen3_30b_ep8", 2048, 768, 16, 128, 8), ("qwen3_235b_ep16", 4096, 1536, 8, 128, 8))
           for T in (512, 1024)],
    # c3: all experts on the rank, I sharded by TP: gpt-oss-20b TP8 (32 experts, top 4, H 3072, I 2880 / 8 -> 384),
    # llama4-scout TP16 (16 experts, top 1, H 5120, I 8192 / 16 = 512)
    # gpt-oss T64 is left out: one grade of it holds ~290 GB (the chip's 8 corner workers at ~32 GB each) for ~40 min,
    # more than a grading host can give one task; T4 and T16 keep the shape family
    "c3": [(f"{m}_T{T}", (T, H, I, E, K)) for (m, H, I, E, K) in
           (("gptoss20b_tp8", _GPT_H, 384, 32, 4), ("llama4scout_tp16", 5120, 512, 16, 1))
           for T in (4, 16, 64) if not (m == "gptoss20b_tp8" and T == 64)],
    # f8: one decoder layer per rank, one KV head per rank: llama3-70b TP16 (4 q, I 1792) and TP8 (8 q, I 3584),
    # qwen3-32b TP8 (8 q, I 3200)
    "f8": [(f"{m}_B{B}_S{S}", (B, S, H, nq, 128, I)) for (m, H, nq, I) in
           (("llama3_70b_tp16", 8192, 4, 1792), ("llama3_70b_tp8", 8192, 8, 3584), ("qwen3_32b_tp8", 5120, 8, 3200))
           for B in (4, 8) for S in (2048,)],
    # s1: gpt-oss sliding-window prefill with sinks: TP8 (8 q / 1 kv, D 64) and gpt-oss-120b TP4 (16 q / 2 kv)
    "s1": [(f"{m}_S{S}", (bh, bkv, 64, S, 128)) for (m, bh, bkv) in (("gptoss_tp8", 8, 1), ("gptoss_tp4", 16, 2))
           for S in (2048, 4096, 8192)],
})


# ================================================================== S2: gpt-oss sliding-window attention block (11 Dec): the
# contract of the NKI Library's fused gpt-oss kernel (experimental/attention/swa_fused_cte, its torch spec ported): QKV
# projection + bias -> RoPE + q scale -> window-128 attention with per-head sinks over the paged cache's last prior block
# and the new tokens -> output projection + bias, the new tokens' K / V written into the paged cache in place. The cache
# is judged (Fam.inplace): a kernel that skips the write fails. gpt-oss-20b and 120b share these attention shapes.
SWA_W = 128  # gpt-oss sliding window, one 128-row cache block


def ref_s2(d, x, wqkv, wo, k_cache, v_cache, block_tables, cos, sin, sink, prior, qkv_bias, o_bias):
    """(out [B, S, H], k_cache, v_cache after the write) in float64"""
    B, S, H = x.shape
    NQ, NKV, D = d["NQ"], d["NKV"], d["D"]
    bt = block_tables.astype(np.int64)
    pr = int(prior[0, 0])
    npb = pr // SWA_W
    qkv = x @ wqkv + qkv_bias[0]
    q = qkv[..., :NQ * D].reshape(B, S, NQ, D)
    k = qkv[..., NQ * D:(NQ + NKV) * D].reshape(B, S, NKV, D)
    v = qkv[..., (NQ + NKV) * D:].reshape(B, S, NKV, D)

    def rope(t):
        return t * cos[:, :, None] + np.concatenate([-t[..., D // 2:], t[..., :D // 2]], -1) * sin[:, :, None]
    q, k = rope(q) * D ** -0.5, rope(k)
    kc, vc = k_cache.copy(), v_cache.copy()
    for b in range(B):
        for s in range(S):
            kc[bt[b, npb + s // SWA_W], :, s % SWA_W] = k[b, s]
            vc[bt[b, npb + s // SWA_W], :, s % SWA_W] = v[b, s]
    out = np.zeros((B, S, H))
    qp, kp = np.arange(S)[:, None] + pr, np.arange(pr + S)[None, :]
    drop = (kp > qp) | (kp < qp - (SWA_W - 1))
    for b in range(B):
        ks = np.concatenate([kc[bt[b, p // SWA_W], :, p % SWA_W][None] for p in range(pr)] + [k[b]]) if pr else k[b]
        vs = np.concatenate([vc[bt[b, p // SWA_W], :, p % SWA_W][None] for p in range(pr)] + [v[b]]) if pr else v[b]
        att = np.zeros((S, NQ, D))
        for h in range(NQ):
            g = h // (NQ // NKV)
            sc = np.where(drop, -np.inf, q[b, :, h] @ ks[:, g].T)
            m = np.maximum(sc.max(1, keepdims=True), sink[b, h])
            e = np.exp(sc - m)
            att[:, h] = (e @ vs[:, g]) / (e.sum(1, keepdims=True) + np.exp(sink[b, h] - m))
        out[b] = att.reshape(S, NQ * D) @ wo + o_bias[0]
    return out, kc, vc


def _s2_blocks(d):
    """(logical blocks per sequence, physical blocks): the prior capacity NB blocks plus the new tokens' S / 128, and two
    spare physical blocks no table entry names"""
    mb = d["NB"] + d["S"] // SWA_W
    return mb, d["B"] * mb + 2


def _work_s2(d, aff=None):
    """QKV, window-128 attention (each query sees at most 128 keys) and the output projection; bytes: x, the weights and
    biases, the new K / V written, cos / sin, sinks, the table and out (the window block read is left out: a prior of 0
    needs none, so the floor stays a lower bound)."""
    B, S, H, NQ, NKV, D = d["B"], d["S"], d["H"], d["NQ"], d["NKV"], d["D"]
    I = (NQ + 2 * NKV) * D
    mms = [(B * S, H, I, 1), (S, D, SWA_W, B * NQ), (S, SWA_W, D, B * NQ), (B * S, NQ * D, H, 1)]
    nbytes = (2 * 2 * B * S * H + 2 * (H * I + NQ * D * H + I + H) + 2 * 2 * B * S * NKV * D + 2 * 4 * B * S * D
              + 4 * B * NQ + 4 * B * _s2_blocks(d)[0] + 4)
    return mms, nbytes


def _make_s2(d, regime, rng, draw):
    """a different prior length (a multiple of 128, 0 to NB blocks), shuffled block table, junk-filled cache (the new
    tokens' blocks included, so an unwritten block fails), sinks, biases and RoPE angles in every case. x is the layer's
    post-RMSNorm hidden, rows of unit RMS with outlier channels kept (as _make_a1: an unnormalized x would make the
    softmax one-hot)."""
    B, S, NQ, D = d["B"], d["S"], d["NQ"], d["D"]
    mb, nblk = _s2_blocks(d)
    ang = rng.random((B, S, D // 2)) * 6.0
    x = draw("x").astype(np.float64)
    return {"x": (x / np.sqrt((x * x).mean(-1, keepdims=True))).astype(BF16), "wqkv": draw("wqkv").astype(BF16),
            "wo": draw("wo").astype(BF16),
            "k_cache": rng.standard_normal((nblk, d["NKV"], SWA_W, D)).astype(BF16),
            "v_cache": rng.standard_normal((nblk, d["NKV"], SWA_W, D)).astype(BF16),
            "block_tables": rng.permutation(nblk)[:B * mb].astype(np.int32).reshape(B, mb),
            "cos": np.concatenate([np.cos(ang)] * 2, -1).astype(np.float32),
            "sin": np.concatenate([np.sin(ang)] * 2, -1).astype(np.float32),
            "sink": (2.0 * rng.standard_normal((B, NQ))).astype(np.float32),
            "prior": np.array([[SWA_W * int(rng.integers(0, d["NB"] + 1))]], np.int32),
            "qkv_bias": (0.1 * rng.standard_normal((1, (NQ + 2 * d["NKV"]) * D))).astype(BF16),
            "o_bias": (0.1 * rng.standard_normal((1, d["H"]))).astype(BF16)}


TORCH.update({
    "s2": """def reference(x, wqkv, wo, k_cache, v_cache, block_tables, cos, sin, sink, prior, qkv_bias, o_bias):
    # one gpt-oss sliding-window layer (W = 128), prefill of S new tokens per sequence. x [B,S,H] bf16; wqkv [H,(NQ+2*NKV)*D]
    # (columns: NQ q heads | NKV k heads | NKV v heads); wo [NQ*D,H]; k_cache / v_cache [blocks,NKV,128,D] bf16, paged:
    # sequence b's token p (absolute position) lives in block block_tables[b, p // 128], row p % 128; prior [1,1] int32:
    # tokens already cached per sequence (a multiple of 128, read at run time); the new tokens follow at prior + s.
    # cos / sin [B,S,D] fp32 (half-split RoPE); sink [B,NQ] fp32 (a logit in the softmax denominator only).
    # RETURNS out; ALSO writes the new tokens' post-RoPE K and V into k_cache / v_cache IN PLACE (judged, with every other
    # block left unchanged).
    B, S, H = x.shape; D = k_cache.shape[-1]; NQ = wo.shape[0] // D; NKV = k_cache.shape[1]; P = int(prior)
    qkv = x.float() @ wqkv.float() + qkv_bias.float()[0]
    q, k, v = qkv.split([NQ * D, NKV * D, NKV * D], -1)
    rope = lambda t: t * cos[:, :, None] + torch.cat([-t[..., D // 2:], t[..., :D // 2]], -1) * sin[:, :, None]
    q = rope(q.unflatten(-1, (NQ, D))) * D ** -0.5; k = rope(k.unflatten(-1, (NKV, D))); v = v.unflatten(-1, (NKV, D))
    for b in range(B):
        for s in range(S):
            k_cache[block_tables[b, (P + s) // 128], :, (P + s) % 128] = k[b, s]
            v_cache[block_tables[b, (P + s) // 128], :, (P + s) % 128] = v[b, s]
    # query at P + s sees keys P + s - 127 .. P + s (cached prior ones included), GQA head h -> kv head h // (NQ // NKV)
    keys = cached keys and values of positions 0 .. P + S - 1 gathered through block_tables
    s = q @ keys^T masked to the window; probs = softmax([s, sink[b, h]])[:-1]; o = probs @ values
    return (o.flatten(-2) @ wo.float() + o_bias.float()[0]).to(x.dtype)                        # [B, S, H]
""",
})

FAMS.update({
    # fp8 MLP prefill: d2's contract (reference, fp8 recipe, inputs, starting kernel) at prefill token counts, where the
    # MLP is TensorE-bound and fp8 double_row is the lever
    "d4": dataclasses.replace(FAMS["d2"], name="d4", block="fp8 MLP prefill",
                              reduced=((256, 1, 1024, 1024), (128, 2, 1024, 640), (384, 1, 1536, 384))),
    "s2": Fam("s2", "gpt-oss sliding-window attention block, prefill (QKV + RoPE + attention with sinks + O-proj, paged "
                    "KV-cache write)",
              ("x", "wqkv", "wo", "k_cache", "v_cache", "block_tables", "cos", "sin", "sink", "prior", "qkv_bias",
               "o_bias"), ("B", "S", "H", "NQ", "NKV", "D", "NB"), "template_s2.py", "s2", ref_s2,
              lambda d: {"x": (d["B"], d["S"], d["H"]), "wqkv": (d["H"], (d["NQ"] + 2 * d["NKV"]) * d["D"]),
                         "wo": (d["NQ"] * d["D"], d["H"]),
                         "k_cache": (_s2_blocks(d)[1], d["NKV"], SWA_W, d["D"]),
                         "v_cache": (_s2_blocks(d)[1], d["NKV"], SWA_W, d["D"]),
                         "block_tables": (d["B"], _s2_blocks(d)[0]), "cos": (d["B"], d["S"], d["D"]),
                         "sin": (d["B"], d["S"], d["D"]), "sink": (d["B"], d["NQ"]), "prior": (1, 1),
                         "qkv_bias": (1, (d["NQ"] + 2 * d["NKV"]) * d["D"]), "o_bias": (1, d["H"])},
              lambda n, d: d["H"] ** -0.5 if n == "wqkv" else (d["NQ"] * d["D"]) ** -0.5 if n == "wo" else 1.0, ("x",),
              ((1, 128, 512, 4, 2, 64, 1), (2, 256, 576, 4, 1, 64, 2), (1, 256, 640, 8, 2, 64, 1)),
              ("randn", "outlier"), _work_s2, make=_make_s2, dimref=True, inplace=("k_cache", "v_cache"),
              dtypes={"block_tables": np.int32, "prior": np.int32, "cos": np.float32, "sin": np.float32,
                      "sink": np.float32}),
})

PRODUCTION.update({
    "d4": [(f"{m}_T{T}", (T, 1, H, I)) for (m, H, I) in
           (("llama3_70b_tp8", 8192, 3584), ("qwen3_32b_tp8", 5120, 3200), ("deepseekv3_dense_tp16", 7168, 1152))
           for T in (512, 1024)],
    # gpt-oss (20b and 120b: H 2880, 64 q / 8 kv heads, D 64) per rank: TP8 8 q / 1 kv, TP4 16 q / 2 kv; chunked prefill of
    # S new tokens with up to 1,024 cached ones
    "s2": [(f"gptoss_tp{tp}_S{S}", (1, S, 2880, nq, nkv, 64, 8)) for (tp, nq, nkv) in ((8, 8, 1), (4, 16, 2))
           for S in (256, 512, 1024)],
})

# ================================================================== L: Level-1 operations (9 Dec): one op per kernel at
# prefill sizes of the same models (tokens T x hidden H / intermediate I per rank), bf16 in and out, every value regime;
# reduced shapes keep the last dimension a multiple of 512, as every production row has it.
# No NKI Library core kernel takes these ops alone at these layouts (core/ fuses them into qkv / mlp / attention /
# rmsnorm_quant): the baseline is the family's template (grader baseline_ns fallback); v2_precompute.expert says so.
def ref_l1(x, y):
    return x + y


def ref_l2(x):
    return _silu(x)


def ref_l3(x):
    return _softmax_rows(x)


def ref_l4(x, g):
    return _rmsnorm(x, g)


def ref_l5(x, w):
    return x @ w


def ref_l6(lhsT, rhs):
    return lhsT.T @ rhs


def _work_l6(d, aff=None):
    return [(d["M"], d["K"], d["N"], 1)], 2 * (d["K"] * d["M"] + d["K"] * d["N"] + d["M"] * d["N"])


def _work_ew(n_in, n_out):
    return lambda d, aff=None: ([], 2 * (n_in + n_out) * d["T"] * d["N"])


def _work_l4(d, aff=None):
    return [], 2 * (2 * d["T"] * d["N"] + d["N"])


def _work_l5(d, aff=None):
    return [(d["T"], d["K"], d["N"], 1)], 2 * (d["T"] * d["K"] + d["K"] * d["N"] + d["T"] * d["N"])


TORCH.update({
    "l1": """def reference(x, y):  # residual add: x, y [T, N] bf16
    return (x.float() + y.float()).to(x.dtype)
""",
    "l2": """def reference(x):  # SiLU: x [T, N] bf16
    return F.silu(x.float()).to(x.dtype)
""",
    "l3": """def reference(x):  # row softmax: x [T, N] bf16 (attention scores: rows = query x head, N keys)
    return torch.softmax(x.float(), -1).to(x.dtype)
""",
    "l4": """def reference(x, gamma):  # RMSNorm: x [T, N] bf16, gamma [1, N]
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * gamma.float()).to(x.dtype)
""",
    "l5": """def reference(x, w):  # dense GEMM: x [T, K] bf16, w [K, N] bf16 -> [T, N]
    return (x.float() @ w.float()).to(x.dtype)
""",
    "l6": """def reference(lhsT, rhs):  # GEMM in TensorE layout: lhsT [K, M] (the left operand stored transposed), rhs [K, N]
    # every shape: K a multiple of 1024, M of 2048, N of 1024 (the nki-samples matrix multiplication tutorial contract)
    return (lhsT.float().T @ rhs.float()).to(lhsT.dtype)                              # [M, N]
""",
})

FAMS.update({
    "l1": Fam("l1", "residual add (Level 1)", ("x", "y"), ("T", "N"), "template_l1.py", "l1", ref_l1,
              lambda d: {"x": (d["T"], d["N"]), "y": (d["T"], d["N"])}, lambda n, d: 1.0, ("x", "y"),
              ((256, 1024), (128, 2048), (384, 1536)), ("randn", "large", "small", "outlier"), _work_ew(2, 1)),
    "l2": Fam("l2", "SiLU activation (Level 1)", ("x",), ("T", "N"), "template_l2.py", "l2", ref_l2,
              lambda d: {"x": (d["T"], d["N"])}, lambda n, d: 1.0, ("x",),
              ((256, 1024), (128, 2048), (384, 1536)), ("randn", "large", "small", "outlier"), _work_ew(1, 1)),
    "l3": Fam("l3", "row softmax (Level 1)", ("x",), ("T", "N"), "template_l3.py", "l3", ref_l3,
              lambda d: {"x": (d["T"], d["N"])}, lambda n, d: 1.0, ("x",),
              ((256, 1024), (128, 2048), (384, 1536)), ("randn", "large", "small", "outlier"), _work_ew(1, 1)),
    "l4": Fam("l4", "RMSNorm (Level 1)", ("x", "gamma"), ("T", "N"), "template_l4.py", "l4", ref_l4,
              lambda d: {"x": (d["T"], d["N"]), "gamma": (1, d["N"])},
              lambda n, d: "gamma" if n == "gamma" else 1.0, ("x",),
              ((256, 1024), (128, 2048), (384, 1536)), ("randn", "large", "small", "outlier"), _work_l4),
    "l5": Fam("l5", "dense GEMM (Level 1)", ("x", "w"), ("T", "K", "N"), "template_l5.py", "l5", ref_l5,
              lambda d: {"x": (d["T"], d["K"]), "w": (d["K"], d["N"])},
              lambda n, d: d["K"] ** -0.5 if n == "w" else 1.0, ("x",),
              ((256, 1024, 768), (128, 512, 1024), (384, 1536, 640)), ("randn", "large", "small", "outlier"), _work_l5),
    "l6": Fam("l6", "GEMM, transposed-left layout (Level 1)", ("lhsT", "rhs"), ("K", "M", "N"), "template_l6.py", "l6",
              ref_l6, lambda d: {"lhsT": (d["K"], d["M"]), "rhs": (d["K"], d["N"])},
              lambda n, d: d["K"] ** -0.5 if n == "rhs" else 1.0, ("lhsT",),
              ((1024, 2048, 1024), (2048, 2048, 2048)), ("randn", "large", "small", "outlier"), _work_l6),
})
PRODUCTION.update({
    # l1 / l4: the hidden of each token (llama3-70b 8192, qwen3-32b 5120, gpt-oss 3072) at prefill T 512 / 2048
    "l1": [(f"{m}_T{T}", (T, H)) for (m, H) in (("llama3_70b", 8192), ("qwen3_32b", 5120), ("gptoss", _GPT_H))
           for T in (512, 2048)],
    "l4": [(f"{m}_T{T}", (T, H)) for (m, H) in (("llama3_70b", 8192), ("qwen3_32b", 5120), ("gptoss", _GPT_H))
           for T in (512, 2048)],
    # l2: the MLP intermediate per rank (llama3-70b 28672 / TP8 = 3584, qwen3-32b 25600 / TP8 = 3200, gpt-oss 384 x 8)
    "l2": [(f"{m}_T{T}", (T, I)) for (m, I) in (("llama3_70b_tp8", 3584), ("qwen3_32b_tp8", 3200), ("gptoss_tp8", 3072))
           for T in (512, 2048)],
    # l3: prefill attention scores per rank: rows = q heads x queries in a 512-query tile, N = keys (S)
    "l3": [(f"{m}_S{S}", (nq * 512, S)) for (m, nq) in (("llama3_70b_tp16", 4), ("gptoss_tp8", 8))
           for S in (1024, 2048, 4096)],
    # l5: the per-rank projections as plain bf16 GEMMs: QKV (H -> I), O-proj (NQ D -> H), MLP down (I -> H)
    "l5": [(f"{m}_T{T}", (T, K, N)) for (m, K, N) in (("llama3_70b_tp16_qkv", 8192, 768), ("qwen3_32b_tp16_oproj", 512, 5120),
                                                       ("llama3_70b_tp8_down", 3584, 8192))
           for T in (512, 2048)],
    # l6: the same projections in TensorE layout, M = tokens (2048 / 4096), K = the contraction, N = the output width
    "l6": [(f"{m}_M{M}", (K, M, N)) for (m, K, N) in (("llama3_70b_tp16_qkv", 8192, 1024), ("qwen3_32b_tp8_up", 5120, 3072),
                                                       ("gptoss_tp8_down", 3072, 3072))
           for M in (2048, 4096)],
})


def task_key(family: str, dims: tuple) -> str:
    return json.dumps([family, list(dims)])


def split_of(family: str, dims: tuple) -> str:
    if family in EVAL_ONLY:
        return "eval"
    b = int(hashlib.sha256(task_key(family, dims).encode()).hexdigest()[:8], 16) % N_BUCKETS
    return next(s for s, r in SPLIT_BUCKETS.items() if b in r)


def _routed_pairs(d, aff):
    """(token, expert) pairs the experts compute: every pair without routing, the routed ones with it (as _work_f5)"""
    return d["T"] * d["E"] if aff is None else int((np.asarray(aff, np.float64) != 0).sum())


def _attn(heads, queries, keys, D):
    """softmax attention's own element work: one exp and one max per score, the output rows normalised"""
    n = heads * queries * keys
    return n, n + heads * queries * D


def _mlp_ops(T, H, I):
    """SwiGLU with RMSNorm: a sigmoid per gate element and an rsqrt per token; the SiLU and gate products, the norm's
    square and scale, and the down projection's PSUM evacuation"""
    return T * I + T, 2 * T * I + 3 * T * H


# family -> (dims, aff) -> (transcendentals, off-TensorE element operations) the task's math requires: exps, sigmoids
# and rsqrts; maxima, products, norms, quantisation and the PSUM evacuation of every matmul output that no
# transcendental consumes. Counted from the reference, never from a kernel.
OPS = {
    "f1": lambda d, aff=None: _attn(d["BH"], d["S"], (d["S"] + 1) / 2, d["D"]),
    "s1": lambda d, aff=None: _attn(d["BH"], d["S"], min(d["W"], d["S"]), d["D"]),
    "d4": lambda d, aff=None: (lambda t, e: (t, e + 2 * d["B"] * d["S"] * d["H"]))(*_mlp_ops(d["B"] * d["S"], d["H"], d["I"])),
    "s2": lambda d, aff=None: (lambda n, BS, I: (n[0], n[1] + BS * I + 2 * BS * (d["NQ"] + d["NKV"]) * d["D"] + BS * d["H"]))(
        _attn(d["B"] * d["NQ"], d["S"], SWA_W, d["D"]), d["B"] * d["S"], (d["NQ"] + 2 * d["NKV"]) * d["D"]),
    "f2": lambda d, aff=None: _attn(d["B"] * d["H"], d["T"], d["S"] + d["T"], d["D"]),
    "b1": lambda d, aff=None: _attn(d["B"] * d["H"], 1, d["S"], d["D"]),
    "b2": lambda d, aff=None: _attn(d["B"] * d["H"], 1, d["W"], d["D"]),
    "b3": lambda d, aff=None: _attn(d["B"] * d["H"], 1, d["S"], d["C"]),
    "a1": lambda d, aff=None: (lambda n, BS, I: (n[0], n[1] + BS * I + 3 * BS * d["H"] + 2 * BS * (d["NQ"] + d["NKV"]) * d["D"]))(
        _attn(d["B"] * d["NQ"], d["S"], (d["S"] + 1) / 2, d["D"]), d["B"] * d["S"], (d["NQ"] + 2 * d["NKV"]) * d["D"]),
    "f3": lambda d, aff=None: _mlp_ops(d["B"] * d["S"], d["H"], d["I"]),
    "f4": lambda d, aff=None: _mlp_ops(d["B"] * d["S"], d["H"], d["I"]),
    "d2": lambda d, aff=None: (lambda t, e: (t, e + 2 * d["B"] * d["S"] * d["H"]))(*_mlp_ops(d["B"] * d["S"], d["H"], d["I"])),
    "f5": lambda d, aff=None: (lambda R: (R * d["I"], 2 * R * d["I"] + R * d["H"] + d["T"] * d["H"]))(_routed_pairs(d, aff)),
    "c2": lambda d, aff=None: (lambda R: (R * d["I"], 2 * R * d["I"] + R * d["H"] + d["T"] * d["H"]))(_routed_pairs(d, aff)),
    "c3": lambda d, aff=None: (lambda R: (R * d["I"], 2 * R * d["I"] + R * d["H"] + d["T"] * d["H"]))(_routed_pairs(d, aff)),
    "f6": lambda d, aff=None: (d["B"] * d["S"], 2 * d["B"] * d["S"] * d["H"] + d["B"] * d["S"] * d["I"]),
    "f7": lambda d, aff=None: (0, d["B"] * d["S"] * d["H"]),
    "d1": lambda d, aff=None: (0, 2 * d["B"] * d["S"] * d["H"] + d["B"] * d["S"] * d["I"]),
    "d3": lambda d, aff=None: (0, 2 * d["B"] * d["S"] * d["N"] * d["D"] + d["B"] * d["S"] * d["H"]),
    "e1": lambda d, aff=None: (d["B"] * d["S"], 4 * d["B"] * d["S"] * d["H"]),
    "e2": lambda d, aff=None: (0, d["B"] * d["S"] * ((d["NQ"] + 2 * d["NKV"]) * d["D"] + 2 * (d["NQ"] + d["NKV"]) * d["D"])),
    "c1": lambda d, aff=None: (d["T"] * d["K"], 2 * d["T"] * d["E"]),
    "f8": lambda d, aff=None: (d["B"] * d["NQ"] * d["S"] + d["B"] * d["I"] + 2 * d["B"],
                               d["B"] * d["NQ"] * (d["S"] + d["D"]) + d["B"] * (d["NQ"] + 2) * d["D"] + 2 * d["B"] * d["I"]
                               + 4 * d["B"] * d["H"]),
    "l1": lambda d, aff=None: (0, d["T"] * d["N"]),
    "l2": lambda d, aff=None: (d["T"] * d["N"], d["T"] * d["N"]),
    "l3": lambda d, aff=None: (d["T"] * d["N"], 2 * d["T"] * d["N"]),
    "l4": lambda d, aff=None: (d["T"], 2 * d["T"] * d["N"]),
    "l5": lambda d, aff=None: (0, d["T"] * d["N"]),
    "l6": lambda d, aff=None: (0, d["M"] * d["N"]),
}


def floor_terms_s(f, d, aff=None) -> dict:
    """Every term of the task's floor, in seconds: TensorE (pe), transcendentals (act), off-TensorE element work
    (elementwise), HBM bytes (bytes) and the shortest dependent DMA chain (latency)."""
    mms, nbytes = f.work(d, aff)
    trans, elem = OPS[f.name](d, aff)
    fp8 = (f.policy or POLICY_BF16) is not POLICY_BF16 and "float8_e4m3" in (f.policy or {}).get("allowed", [])
    return {"pe": _te_s(mms, PE_FLOPS["fp8" if fp8 else "bf16"], False), "act": trans / TRANSCENDENTALS_PER_S,
            "elementwise": (trans + elem) / ELEMENTS_PER_S, "bytes": nbytes / HBM_BPS, "latency": LATENCY_FLOOR_NS * 1e-9}


def build_task(family: str, label: str, dims: tuple, mode: str = "optimize") -> dict:
    f = FAMS[family]
    d = _d(f, dims)
    cases = []
    seed = int(hashlib.sha256(task_key(family, dims).encode()).hexdigest()[8:16], 16)
    for i, rd in enumerate(f.reduced):
        for r in f.regimes:
            cases.append({"name": f"reduced{i}_{r}", "dims": _d(f, rd), "regime": r, "seed": seed + 17 * i + len(cases)})
    cases.insert(0, cases.pop(0))  # visible = reduced0_randn
    prod = {"name": "production", "dims": d, "regime": "randn", "seed": seed + 999}
    # the production shape under every other input regime, each its own seed: judged on the compiled program
    prod_regimes = [{"name": f"production_{rg}", "dims": d, "regime": rg, "seed": (prod["seed"] + 1 + i) % 2**32}
                    for i, rg in enumerate(sorted(set(f.regimes) - {prod["regime"]}))]
    aff = _draw(f, prod)[-1] if family == "f5" else f.workaff(d, np.random.default_rng(prod["seed"])) if f.workaff else None
    if f.recipe is not None:  # fp8 precision policy: each case is judged at 1.25 x the canonical recipe's error on it
        for c in [*cases, prod, *prod_regimes]:
            c["tol"], c["tol_rms"] = fp8_case_tol(family, c)
    return {
        "id": f"{family}-{label}",
        "suite": "v2",
        "family": family,
        "block": f.block,
        "label": label,
        "mode": mode,
        "dtype": "bfloat16",
        "inputs": list(f.inputs),
        "torch_src": TORCH[f.torch_key],
        "template": (TEMPLATES / f.template).read_text(encoding="utf8"),
        "tol": TUPLE_TOL[family][0] if family in TUPLE_TOL else TOL,
        "tol_rms": TUPLE_TOL[family][1] if family in TUPLE_TOL else TOL_RMS,
        "precision": {**(f.policy or POLICY_BF16), "regimes": list(f.regimes)},
        "target": "trn2",
        "cases": cases,  # cases[0] is the visible one (run tool); all reduced cases + production at submit
        "production": prod,
        "production_regimes": prod_regimes,
        "roofline_ns": roofline_s(f, d) * 1e9,
        "physical_floor_ns": physical_floor_s(f, d, aff) * 1e9,
        "compute_floor_ns": compute_floor_s(f, d, aff) * 1e9,
        "inplace": [f.inputs.index(n) for n in f.inplace],
        "floor_terms_ns": {k: v * 1e9 for k, v in floor_terms_s(f, d, aff).items()},
        "split": split_of(family, dims),
    }


SAME_WORK_RTOL = 0.01  # two shapes of a family whose every floor term agrees this closely do the same work


def same_work(a: dict, b: dict) -> bool:
    """same family and every floor term within SAME_WORK_RTOL (a dimension the work never reads, e.g. b2's S)"""
    ta, tb = a["floor_terms_ns"], b["floor_terms_ns"]
    return a["family"] == b["family"] and all(abs(ta[k] - tb[k]) <= SAME_WORK_RTOL * max(ta[k], tb[k], 1e-9)
                                              for k in ta)


def _work_groups(ts: list[dict]) -> list[list[dict]]:
    """one family's tasks grouped by same_work, closed transitively, in the order of their first member"""
    groups: list[list[dict]] = []
    for t in ts:
        hit = [g for g in groups if any(same_work(t, u) for u in g)]
        merged = [t] + [u for g in hit for u in g]
        groups = [g for g in groups if g not in hit] + [merged]
    return groups


def all_tasks() -> list[dict]:
    """every production shape as a task, split by hash; shapes doing the same work share one split, the most held-out
    of theirs (eval, then dev), so no train task repeats held-out work; every family holds out at least one shape
    (eval) and trains on at least one (EVAL_ONLY families: none), a family left without one giving its highest-bucket
    group to eval / its lowest-bucket group to train (deterministic)."""
    out = [build_task(fam, lab, dims) for fam, rows in PRODUCTION.items() for lab, dims in rows]
    order = {"eval": 0, "dev": 1, "train": 2}
    for fam in PRODUCTION:
        ts = sorted((t for t in out if t["family"] == fam), key=lambda t: _bucket(t["family"], t["production"]["dims"]))
        groups = _work_groups(ts)
        for g in groups:
            split = min((t["split"] for t in g), key=order.__getitem__)
            for t in g:
                t["split"] = split
        if len(groups) >= 2:
            first = lambda t: min(_bucket(u["family"], u["production"]["dims"]) for u in t)  # noqa: E731
            by_bucket = sorted(groups, key=first)
            if not any(t["split"] == "eval" for t in ts):
                for t in by_bucket[-1]:
                    t["split"] = "eval"
            if fam not in EVAL_ONLY and not any(t["split"] == "train" for t in ts):   # a held-out family trains on none
                for t in by_bucket[0]:
                    t["split"] = "train"
    return out


def _bucket(family: str, d: dict) -> int:
    return int(hashlib.sha256(task_key(family, tuple(d.values())).encode()).hexdigest()[:8], 16) % N_BUCKETS


def _draw_one(f: Fam, n: str, shape: tuple, d: dict, rng, regime: str) -> np.ndarray:
    """float64 draw of input ``n`` (before rounding to its dtype): the value regime multiplies activations."""
    sc = f.scale(n, d)
    if sc == "gamma":
        return 1.0 + 0.1 * rng.standard_normal(shape)
    if sc == "aff":
        return rng.random(shape) * (rng.random(shape) < 0.5)  # sparse routing weights
    a = rng.standard_normal(shape) * sc * (REGIME_SCALE[regime] if n in f.act_inputs else 1.0)
    if regime == "outlier" and n in f.act_inputs:
        ch = rng.choice(shape[-1], max(1, int(round(OUTLIER_FRAC * shape[-1]))), replace=False)
        a[..., ch] *= OUTLIER_MULT
    return a


def _draw(f: Fam, case: dict) -> list[np.ndarray]:
    """inputs of ``case`` in argument order (bf16 unless the family's ``make`` says otherwise), from its seed."""
    d = case["dims"]
    rng = np.random.default_rng(case["seed"])
    shapes = f.shapes(d)
    if f.make is not None:
        got = f.make(d, case["regime"], rng, lambda n, shape=None: _draw_one(f, n, shape or shapes[n], d, rng, case["regime"]))
        return [got[n] for n in f.inputs]
    return [_draw_one(f, n, shapes[n], d, rng, case["regime"]).astype(BF16) for n in f.inputs]


def _reference(f: Fam, d: dict, args64: list):
    return f.reference(d, *args64) if f.dimref else f.reference(*args64)


def build_case(task: dict, case: dict) -> tuple[list[np.ndarray], np.ndarray]:
    """inputs in argument order and the float64 reference computed from those exact (rounded) values: one array, or a
    tuple of arrays for a tuple-output family."""
    f = FAMS[task["family"]]
    args = _draw(f, case)
    return args, _reference(f, case["dims"], [a.astype(np.float64) for a in args])


def case_errors(task: dict, case: dict, out, ref, args) -> tuple[list[float], list[float]]:
    """(max-rel per output, rel-rms per output) of a kernel's output against the reference. Tuple outputs are judged
    element by element against the matching reference element, or by the family's own judge (``check``)."""
    f = FAMS[task["family"]]
    if f.check is not None:
        return f.check(case["dims"], out, ref, args)
    outs, refs = (list(out), list(ref)) if isinstance(ref, tuple) else ([out], [ref])
    if len(outs) != len(refs):
        raise ValueError(f"the kernel returned {len(outs)} outputs, the task expects {len(refs)}")
    rel, rms = [], []
    for o, r in zip(outs, refs):
        o = np.asarray(o).astype(np.float64)
        if o.shape != r.shape:
            raise ValueError(f"output shape {o.shape} != expected {r.shape}")
        e = _errs(o, r) if np.all(np.isfinite(o)) else (float("inf"), float("inf"))
        rel.append(e[0]), rms.append(e[1])
    return rel, rms


FP8_TOL_FILE = Path(__file__).with_name("v2_fp8_tol.json")  # written by save_fp8_tol(); deterministic per case seed
_FP8_TOL_CACHE: dict = json.loads(FP8_TOL_FILE.read_text()) if FP8_TOL_FILE.exists() else {}


def save_fp8_tol() -> int:
    """compute every fp8-designated case's tolerances (production included) and write them to FP8_TOL_FILE"""
    all_tasks()
    FP8_TOL_FILE.write_text(json.dumps(_FP8_TOL_CACHE, indent=0, sort_keys=True))
    return len(_FP8_TOL_CACHE)


def fp8_case_tol(family: str, case: dict):
    """(tol, tol_rms) of one case under the fp8 policy: 1.25 x the canonical recipe's max-rel / rel-rms error against the
    float64 reference of the dequantized inputs. A tuple-output recipe gives a list (None element = TOL / TOL_RMS)."""
    key = json.dumps([family, case["dims"], case["regime"], case["seed"]], sort_keys=True)
    if key not in _FP8_TOL_CACHE:
        f = FAMS[family]
        a64 = [a.astype(np.float64) for a in _draw(f, case)]
        ref = _reference(f, case["dims"], a64)
        rec = f.recipe(case["dims"], *a64) if f.dimref else f.recipe(*a64)
        if isinstance(ref, tuple):
            tol, tol_rms = [], []
            for r, o in zip(ref, rec):
                if o is None:
                    tol.append(TOL), tol_rms.append(TOL_RMS)
                else:
                    e = _errs(o, r)
                    tol.append(FP8_TOL_MARGIN * e[0]), tol_rms.append(FP8_TOL_MARGIN * e[1])
            _FP8_TOL_CACHE[key] = (tol, tol_rms)
        else:
            e = _errs(rec, ref)
            _FP8_TOL_CACHE[key] = (FP8_TOL_MARGIN * e[0], FP8_TOL_MARGIN * e[1])
    return _FP8_TOL_CACHE[key]


def _errs(o, r):
    o = np.asarray(o, np.float64)
    return (float(np.max(np.abs(o - r)) / max(np.max(np.abs(r)), 1e-6)),
            float(np.linalg.norm(o - r) / max(np.linalg.norm(r), 1e-30)))


def placeholder_inputs(task: dict) -> list[np.ndarray]:
    """Inputs of the production shape for compiling only: tracing reads shapes and dtypes, never values."""
    f = FAMS[task["family"]]
    shapes = f.shapes(task["production"]["dims"])
    return [np.ones(shapes[n], dt) for n, dt in zip(f.inputs, input_dtypes(task))]


def input_dtypes(task: dict) -> list:
    """numpy dtype of each input in argument order (bf16 unless the family stores it otherwise)"""
    f = FAMS[task["family"]]
    return [np.dtype((f.dtypes or {}).get(n, BF16)) for n in f.inputs]
