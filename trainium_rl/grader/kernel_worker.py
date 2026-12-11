"""The only process that runs model-written code: it loads the kernel, simulates it on the inputs it is given and compiles
it at the production shape, then exits. The judge (run_kernel.run) starts it as an unprivileged user with an empty
environment in a private directory, so it never holds a reference output, the production inputs, the request or its
nonce, and cannot write the grader, the chip bundle or the results. Run as ``python -I -c <this source> <plan.json>``:
it imports numpy, ml_dtypes and nki only, never the grader.

plan.json: {"mode": "simulate" | "compile", "kernel_src", "header", "lnc", "inplace": [i, ...],
            "cases": n, "n_inputs": m (simulate: inputs in in_<case>_<arg>.bin + .json),
            "inputs": [[shape, dtype], ...] (compile),
            "program_opts": [...] (compile)}
It writes status.json ({"cases": [{"ok", "sec", "error"?, "outputs": n, "tuple"}], "names", "compile_error",
"load_error"}), outputs
out_<case>_<k>.bin + .json and, compiling, the program under art/.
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


def read_array(stem: str) -> np.ndarray:
    with open(stem + ".json") as f:
        meta = json.load(f)
    with open(stem + ".bin", "rb") as f:
        return np.frombuffer(f.read(), dtype=_dtype(meta["dtype"])).reshape(meta["shape"]).copy()


def write_array(stem: str, a) -> None:
    a = np.ascontiguousarray(np.asarray(a))
    with open(stem + ".bin", "wb") as f:
        f.write(a.tobytes())
    with open(stem + ".json", "w") as f:
        json.dump({"dtype": str(a.dtype), "shape": list(a.shape)}, f)


def _load_kernel(header: str, src: str):
    ns: dict = {}
    exec(compile(header + src, "<kernel>", "exec"), ns)
    k = ns.get("kernel")
    if k is None:
        raise NameError("no function named `kernel` is defined")
    return k


def _simulate(plan: dict, simulate, status: dict) -> None:
    kernel = _load_kernel(plan["header"], plan["kernel_src"])
    for i in range(plan["cases"]):
        t0 = time.time()
        entry: dict = {}
        try:
            args = [read_array(f"in_{i}_{j}") for j in range(plan["n_inputs"])]
            out = simulate(kernel)[plan["lnc"]](*args)
            outs = list(out) if isinstance(out, tuple) else [out]
            outs += [args[j] for j in plan["inplace"]]  # an input updated in place is judged with its final contents
            for k, o in enumerate(outs):
                write_array(f"out_{i}_{k}", o)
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
