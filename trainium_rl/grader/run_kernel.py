"""Run one kernel against one task in this process: simulate every case, check against the reference, compile at the
canonical case and read the compiler's predicted latency. Meant to run inside a sandboxed subprocess; reads a JSON
request on stdin and writes one JSON result on stdout.

Request: {"kernel_src": str, "task": <task dict from tasks.generate>, "cases": [case, ...], "compile": bool}
"""

import json
import sys
import tempfile
import time
import traceback

import numpy as np

HEADER = "import numpy as np\nimport nki\nimport nki.isa as nisa\nimport nki.language as nl\n"
MAX_MSG = 1500


def _short(exc: BaseException) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    return msg if len(msg) <= MAX_MSG else msg[:MAX_MSG] + " ...[truncated]"


def _load_kernel(src: str):
    ns: dict = {}
    exec(compile(HEADER + src, "<kernel>", "exec"), ns)
    k = ns.get("kernel")
    if k is None:
        raise NameError("no function named `kernel` is defined")
    return k


def _relerr(out: np.ndarray, ref: np.ndarray) -> float:
    out = np.asarray(out, dtype=np.float64)
    if out.shape != ref.shape:
        raise ValueError(f"output shape {out.shape} != expected {ref.shape}")
    if not np.all(np.isfinite(out)):
        return float("inf")
    return float(np.max(np.abs(out - ref)) / max(np.max(np.abs(ref)), 1e-6))


def run(req: dict) -> dict:
    from trainium_rl.tasks.generate import build_case

    import nki
    from nki.compiler.driver import compile_to_bir
    from nki.compiler.frontend import TracerFrontend
    from nki.compiler.ncc_driver import CompileOptions

    simulate = nki.simulate  # bound before model code runs: module-level code cannot swap it
    task = req["task"]
    res: dict = {"stage": "load", "cases": []}
    try:
        kernel = _load_kernel(req["kernel_src"])
    except BaseException as e:  # noqa: BLE001 - a model's code may raise anything
        res["error"] = _short(e)
        return res

    res["stage"] = "simulate"
    for case in req["cases"]:
        args, ref = build_case(task, case)
        t0 = time.time()
        entry = {"name": case["name"], "shape": case["dims"]}
        try:
            out = simulate(kernel)(*[a.copy() for a in args])
            entry["relerr"] = _relerr(out, ref)
            entry["ok"] = entry["relerr"] <= task["tol"]
        except BaseException as e:  # noqa: BLE001
            entry["ok"] = False
            entry["error"] = _short(e)
        entry["sec"] = round(time.time() - t0, 3)
        res["cases"].append(entry)
        if not entry["ok"] and req.get("stop_on_fail", True):
            break
    res["correct"] = all(c["ok"] for c in res["cases"]) and len(res["cases"]) == len(req["cases"])

    if req.get("compile", True):
        res["stage"] = "compile"
        args, _ = build_case(task, req["cases"][0])
        names = task["inputs"]
        fn = getattr(kernel, "func", kernel)
        try:
            t0 = time.time()
            bir = compile_to_bir(fn, frontend=TracerFrontend(), inputs=dict(zip(names, args)),
                                 compile_opts=CompileOptions(target=task.get("target", "trn2"), lnc=1,
                                                             artifacts_dir=tempfile.mkdtemp(prefix="nkic_"),
                                                             emit_predicted_latency=True),
                                 enable_cache=False)
            res["pred_ns"] = bir.total_time_ns
            res["compiled"] = bool(bir.total_time_ns and bir.total_time_ns > 0)
            if not res["compiled"]:
                res["compile_error"] = f"compiler predicted {bir.total_time_ns} ns: the kernel does no work"
            res["util"] = {k: round(v, 1) for k, v in (bir.estimated_utilization or {}).items()}
            res["sbuf_bytes"] = bir.sb_scratch_sizes
            res["psum_bytes"] = bir.psum_scratch_sizes
            res["compile_sec"] = round(time.time() - t0, 3)
        except BaseException as e:  # noqa: BLE001
            res["compiled"] = False
            res["compile_error"] = _short(e)
    res["stage"] = "done"
    return res


def main() -> None:
    request = json.loads(sys.stdin.read())
    try:
        result = run(request)
    except BaseException:  # noqa: BLE001 - the harness itself failed: report, never hang
        result = {"stage": "harness", "error": traceback.format_exc()[-MAX_MSG:]}
    sys.stdout.write("\n@@RESULT@@" + json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
