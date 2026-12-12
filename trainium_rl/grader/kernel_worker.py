"""The only process that runs model-written code: it loads the kernel, simulates it on the inputs it is given and compiles
it at the production shape, then exits. The judge (run_kernel.run) starts it as an unprivileged user with an empty
environment in a private directory, so it never holds a reference output, the production inputs, the request or its
nonce, and cannot write the grader, the chip bundle or the results. Run as ``python -I -c <this source> <plan.json>``:
it imports numpy, ml_dtypes and nki only, never the grader.

plan.json: {"mode": "simulate" | "compile", "kernel_src", "header", "lnc", "inplace": [i, ...],
            "case_inputs": [[[shape, dtype], ...] per case], "out_fd": fd (simulate),
            "inputs": [[shape, dtype], ...], "program_opts": [...] (compile)}
Simulating, it reads each case's inputs from stdin, in order, as raw bytes, and writes each output to ``out_fd`` as one
frame (send_array): arrays never touch a file, so no file-size limit of the sandbox bounds a task's inputs or outputs.
It writes status.json ({"cases": [{"ok", "sec", "error"?, "outputs": n, "tuple"}], "names", "compile_error",
"load_error"}) and, compiling, the program under art/.
"""

import os

# the chip is Trainium2 (LNC=2): set before nki loads
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"
os.environ["NEURON_LOGICAL_NC_CONFIG"] = "2"

import inspect
import json
import sys
import time

import ml_dtypes
import nki
import nki.compiler.ncc_driver as ncc_driver
import numpy as np
from nki.compiler.frontend import TracerFrontend
from nki.framework.compiled import CompileKernel

MAX_MSG = 1500


def _short(exc: BaseException) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    return msg if len(msg) <= MAX_MSG else msg[:MAX_MSG] + " ...[truncated]"


def _dtype(name: str) -> np.dtype:
    return np.dtype(getattr(ml_dtypes, name, None) or name)


# the element types a frame may carry: numpy's and ml_dtypes' numeric types, never an object, string or record type
FRAME_DTYPES = frozenset({"bool", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "float16",
                          "float32", "float64"} | {n for n in dir(ml_dtypes) if n.startswith(("float", "bfloat", "int", "uint"))
                                                    and isinstance(getattr(ml_dtypes, n), type)})
FRAME_HEADER_MAX = 4096
FRAME_MAX_DIMS = 8
MAX_OUTPUTS = 16


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(min(n - len(buf), 1 << 24))
        if not chunk:
            raise EOFError(f"stream ended after {len(buf)} of {n} bytes")
        buf += chunk
    return bytes(buf)


def read_input(stream, shape: list, dtype: str) -> np.ndarray:
    """one array of ``shape`` and ``dtype`` as raw bytes from ``stream``"""
    dt = _dtype(dtype)
    n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
    return np.frombuffer(_read_exact(stream, n), dtype=dt).reshape(shape).copy()


def write_input(stream, a: np.ndarray) -> None:
    stream.write(np.ascontiguousarray(a).view(np.uint8).reshape(-1).data)


def send_array(stream, case: int, k: int, a) -> None:
    """output ``k`` of ``case`` as one frame: a JSON header line, then its raw bytes"""
    a = np.ascontiguousarray(np.asarray(a))
    head = {"case": case, "k": k, "dtype": str(a.dtype), "shape": list(a.shape)}
    stream.write(json.dumps(head).encode() + b"\n")
    stream.write(a.view(np.uint8).reshape(-1).data)
    stream.flush()


def recv_arrays(stream, cap: int, cases: int, into: dict) -> None:
    """Every frame on ``stream`` until it ends, into ``into`` by (case, k) as each arrives: written by model-controlled
    code, so each header is checked (a JSON object naming a case below ``cases``, an output index, a numeric dtype and a
    shape), no (case, k) comes twice, at most ``cases`` x MAX_OUTPUTS frames come and their bytes total at most ``cap``;
    raises ValueError on anything else."""
    total = 0
    while True:
        line = stream.readline(FRAME_HEADER_MAX + 1)
        if not line:
            return
        if len(into) >= cases * MAX_OUTPUTS:
            raise ValueError(f"the kernel's process sent more than {cases * MAX_OUTPUTS} output frames")
        if len(line) > FRAME_HEADER_MAX or not line.endswith(b"\n"):
            raise ValueError("an output frame's header is malformed")
        try:
            head = json.loads(line)
        except ValueError as e:
            raise ValueError(f"an output frame's header is not JSON: {line[:200]!r}") from e
        if not isinstance(head, dict):
            raise ValueError(f"an output frame's header is not an object: {line[:200]!r}")
        case, k, dtype, shape = head.get("case"), head.get("k"), head.get("dtype"), head.get("shape")

        def index(v, top):
            return isinstance(v, int) and not isinstance(v, bool) and 0 <= v < top

        if not (index(case, cases) and index(k, MAX_OUTPUTS) and dtype in FRAME_DTYPES and isinstance(shape, list)
                and len(shape) <= FRAME_MAX_DIMS and all(index(d, 2**40) for d in shape)):
            raise ValueError(f"an output frame's header is malformed: {line[:200]!r}")
        if (case, k) in into:
            raise ValueError(f"the kernel's process sent output {k} of case {case} twice")
        dt = _dtype(dtype)
        n = int(np.prod(shape, dtype=object)) * dt.itemsize
        total += n
        if total > cap:
            raise ValueError(f"the kernel's outputs exceed {cap} bytes")
        into[(case, k)] = np.frombuffer(_read_exact(stream, n), dtype=dt).reshape(shape).copy()


def _load_kernel(header: str, src: str):
    ns: dict = {}
    exec(compile(header + src, "<kernel>", "exec"), ns)
    k = ns.get("kernel")
    if k is None:
        raise NameError("no function named `kernel` is defined")
    return k


def _simulate(plan: dict, simulate, status: dict) -> None:
    kernel = _load_kernel(plan["header"], plan["kernel_src"])
    with os.fdopen(plan["out_fd"], "wb") as outs_stream:
        for i, metas in enumerate(plan["case_inputs"]):
            t0 = time.time()
            entry: dict = {}
            try:
                args = [read_input(sys.stdin.buffer, shape, dtype) for shape, dtype in metas]
                out = simulate(kernel)[plan["lnc"]](*args)
                outs = list(out) if isinstance(out, tuple) else [out]
                outs += [args[j] for j in plan["inplace"]]  # an input updated in place is judged with its final contents
                for k, o in enumerate(outs):
                    send_array(outs_stream, i, k, o)
                entry.update(ok=True, outputs=len(outs), tuple=isinstance(out, tuple) or bool(plan["inplace"]))
            except BaseException as e:  # noqa: BLE001 - a model's code may raise anything
                entry.update(ok=False, error=_short(e))
            entry["sec"] = round(time.time() - t0, 3)
            status["cases"].append(entry)
            if not entry["ok"]:
                break


def _compile(plan: dict, status: dict) -> None:
    opts = ncc_driver._reconcile_backend_scheduling_opts
    ncc_driver._reconcile_backend_scheduling_opts = lambda *a, **k: [*opts(*a, **k), *plan["program_opts"]]
    kernel = _load_kernel(plan["header"], plan["kernel_src"])
    fn = getattr(kernel, "func", kernel)
    status["names"] = list(inspect.signature(fn).parameters)
    args = [np.ones(shape, _dtype(dt)) for shape, dt in plan["inputs"]]  # tracing reads shapes and dtypes only
    os.makedirs("art", exist_ok=True)
    try:
        CompileKernel(func=fn, artifacts_dir=os.path.abspath("art"), _frontend_cls=TracerFrontend)[plan["lnc"]](*args)
    except BaseException as e:  # noqa: BLE001 - with no device, running fails after the program is written
        status["compile_error"] = _short(e)


def main() -> None:
    simulate = nki.simulate  # bound before model code runs: its module-level code cannot swap it
    with open(sys.argv[1]) as f:
        plan = json.load(f)
    status: dict = {"cases": []}
    try:
        if plan["mode"] == "simulate":
            _simulate(plan, simulate, status)
        else:
            _compile(plan, status)
    except BaseException as e:  # noqa: BLE001 - loading the kernel itself failed
        status["load_error"] = _short(e)
    with open("status.json", "w") as f:
        json.dump(status, f)


if __name__ == "__main__":
    main()
