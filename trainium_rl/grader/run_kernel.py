"""Run one kernel against one task in this process: simulate every case, check against the reference, compile at the
canonical case and read the compiler's predicted latency. Meant to run inside a sandboxed subprocess; reads a JSON
request on stdin and writes one JSON result on stdout.

Request: {"kernel_src": str, "task": <task dict from tasks.rows_v2>, "cases": [case, ...], "compile": bool}
"""

import os

# The chip is Trainium2: without this neuronx-cc targets NeuronCore-v4 (Trainium3) and every timed program is the wrong
# chip's. Set before nki is imported.
os.environ["NEURON_PLATFORM_TARGET_OVERRIDE"] = "trn2"

import glob
import json
import re
import shutil
import sys
import time
import traceback

import nki
from nki.compiler.frontend import TracerFrontend
import nki.compiler.ncc_driver as ncc_driver
from nki.framework.compiled import CompileKernel

from trainium_rl.grader import compile_cache
from trainium_rl.emulator.chip_reward import chip_outputs, chip_time
from trainium_rl.tasks import v2

# Trainium2 serves a rank on one logical core of two physical NeuronCores (LNC=2): the kernel runs as a launch grid of
# two programs (nl.program_id(0) in {0, 1}) in correctness and in timing.
LNC = 2
HEADER = "import numpy as np\nimport nki\nimport nki.isa as nisa\nimport nki.language as nl\n"
MAX_MSG = 1500


def _short(exc: BaseException) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    return msg if len(msg) <= MAX_MSG else msg[:MAX_MSG] + " ...[truncated]"


def _internal_error(art: str) -> str | None:
    """The neuronx-cc internal-error line (e.g. [NCC_IBIR311]) when the compiler crashed rather than rejected."""
    try:
        log = open(os.path.join(art, "log-neuron-cc.txt"), errors="replace").read()
    except OSError:
        return None
    hits = re.findall(r"\[INTERNAL_ERROR\][^\n]*", log)
    if hits:
        return hits[0][:MAX_MSG]
    return "Internal Compiler Error" if "An Internal Compiler Error has occurred" in log else None


def _raw(src) -> bool:
    """the kernel writes raw instruction bytes (the scope rule's only subject)."""
    return bool(src) and "inline_asm" in src


def _load_kernel(src: str):
    ns: dict = {}
    exec(compile(HEADER + src, "<kernel>", "exec"), ns)
    k = ns.get("kernel")
    if k is None:
        raise NameError("no function named `kernel` is defined")
    return k


def judge(task: dict, case: dict, out, ref, args) -> dict:
    """relerr / rms / ok of one case. Per-case tolerances (precision policy: fp8-designated tasks derive theirs per case)
    override the task's. A tuple-output task (v2) is judged per output element, each against its own tolerance; one
    output keeps the scalar form."""
    tol, tol_rms = case.get("tol", task["tol"]), case.get("tol_rms", task.get("tol_rms", 1.0))
    rel, rms = v2.case_errors(task, case, out, ref, args)
    tols = tol if isinstance(tol, list) else [tol] * len(rel)
    tols_rms = tol_rms if isinstance(tol_rms, list) else [tol_rms] * len(rms)
    ok = all(e <= t for e, t in zip(rel, tols)) and all(e <= t for e, t in zip(rms, tols_rms))
    if len(rel) == 1:
        return {"relerr": rel[0], "rms": rms[0], "ok": ok}
    return {"relerr": rel, "rms": rms, "ok": ok}


_backend_opts = ncc_driver._reconcile_backend_scheduling_opts


PROGRAM_OPTS = ("--enable-perf-sim", "--dump-postsched-trace", "--print-after=hbm_usage")


def _backend_opts_with_program(*a, **k):
    """The compiler's options plus the final-program dump the emulator reads and its own latency predictor (audit)."""
    return [*_backend_opts(*a, **k), *PROGRAM_OPTS]


def _compile_into(fn, args):
    """compile_into for compile_cache.compiled: the LNC=2 program into art; the exception text (with no device, running
    fails after the program is written) kept in art/_compile_error.txt so a cached failure still says why."""
    def go(art):
        try:
            CompileKernel(func=fn, artifacts_dir=art, _frontend_cls=TracerFrontend)[LNC](*args)
        except BaseException as e:  # noqa: BLE001
            with open(os.path.join(art, "_compile_error.txt"), "w") as f:
                f.write(_short(e))
    return go


def compile_and_emulate(fn, args: list, production=None, check=None, src=None, regimes=()) -> dict:
    """v2 speed: compile at the production shape (LNC=2) and time both physical cores on the digital Trainium2 (the bundle).
    production: (kernel, args) whose inputs the chip executes, so a data-dependent path follows the input itself.
    regimes: [(case, args, check)] run on the same compiled program by the chip's functional engine (no compile, no
    timing): the compiled program judged at the production shape under every input regime."""
    out: dict = {}
    art, hit, out["compile_sec"] = compile_cache.compiled(src, args, LNC, " ".join(PROGRAM_OPTS), _compile_into(fn, args))
    out["compile_cache_hit"] = hit
    if os.path.exists(os.path.join(art, "_compile_error.txt")):
        out["compile_error"] = open(os.path.join(art, "_compile_error.txt")).read()
    progs = glob.glob(os.path.join(art, "**", "*after-hbm_usage*.json"), recursive=True)
    if not progs:
        out["compiled"] = False
        out.setdefault("compile_error", "the compiler wrote no program")
        crash = _internal_error(art)
        if crash:  # the toolchain broke on the program, distinct from a kernel the compiler rejects
            out["compiler_crash"] = crash
        shutil.rmtree(art, ignore_errors=True)
        return out
    out.pop("compile_error", None)
    out["compiled"] = True
    try:
        log = open(os.path.join(art, "log-neuron-cc.txt")).read()
        ps = re.findall(r"perf_sim: Estimated latency \(ns\)[^:]*: (\d+)", log)
        out["perf_sim_ns"] = int(ps[-1]) if ps else None
    except OSError:
        out["perf_sim_ns"] = None
    prog_dir = os.path.join(art, "programs")  # each physical core's program sits in its own nc0X folder
    os.makedirs(prog_dir)
    for f in progs + glob.glob(os.path.join(art, "**", "perf_sim_at_end_trace*.json"), recursive=True):
        shutil.copy(f, prog_dir)
    t0 = time.time()
    # the digital Trainium2 executes the NEFF on the production inputs, times it, and reports undefined behaviour the
    # simulator does not see
    r = chip_time(art, fn, production[1] if production is not None else args, check=check, raw=_raw(src))
    out["chip"] = r.get("chip")
    out["emulate_sec"] = round(time.time() - t0, 3)
    if "ns" in r:
        out["pred_ns"] = r["ns"]
    elif "undefined" in r:
        out.update(r["undefined"])
    elif "mismatch" in r:
        out["chip_mismatch"] = r["mismatch"]
    elif "held_out" in r:
        out["held_out"] = r["held_out"]
    else:
        out["alarm"] = r["alarm"]
    if "pred_ns" in out and regimes:
        t0 = time.time()
        out.update(_check_regimes(art, fn, regimes, src))
        out["compiled_regimes_sec"] = round(time.time() - t0, 3)
    shutil.rmtree(art, ignore_errors=True)
    return out


def _check_regimes(art: str, fn, regimes, src) -> dict:
    """{} when the compiled program passes every regime, else the first failure as result keys."""
    for case, args, check in regimes:
        r = chip_outputs(art, fn, args, check, raw=_raw(src))
        if "mismatch" in r:
            return {"chip_mismatch": {**r["mismatch"], "case": case["name"]}}
        if "undefined" in r:
            return dict(r["undefined"])
        if "held_out" in r:
            return {"held_out": f"case {case['name']}: {r['held_out']}"}
        if "alarm" in r:
            return {"alarm": f"case {case['name']}: {r['alarm']}"}
    return {}


def production_regime_cases(task: dict, cases: list[dict]) -> list[dict]:
    """The production shape under every input regime the hidden cases use besides the production case's own, each with
    its own seed: the compiled program's correctness checks, one compile in all."""
    prod = task["production"]
    regimes = sorted({c["regime"] for c in cases if c["name"] != "production"} - {prod["regime"]})
    return [{**prod, "name": f"production_{rg}", "regime": rg, "seed": (prod["seed"] + 1 + i) % 2**32}
            for i, rg in enumerate(regimes)]


def check_compiled_cases(fn, task: dict, cases: list[dict], src=None) -> dict:
    """Every hidden case judged on its own compiled program: one compile per distinct shape, each case's inputs run on the
    chip's functional engine (the baseline precompute's check; a grade compiles once, at the production shape). Returns {} when all pass, else the first failure as result keys (chip_mismatch with the
    case name, an undefined-behaviour key, or alarm)."""
    groups: dict[str, list[dict]] = {}
    for c in cases:
        groups.setdefault(json.dumps(c["dims"], sort_keys=True), []).append(c)
    for group in groups.values():
        built = [v2.build_case(task, c) for c in group]
        art, _, _ = compile_cache.compiled(src, built[0][0], LNC, " ".join(PROGRAM_OPTS), _compile_into(fn, built[0][0]))
        try:
            for c, (args, ref) in zip(group, built, strict=True):
                r = chip_outputs(art, fn, args, lambda o, c=c, args=args, ref=ref: judge(task, c, o, ref, args), raw=_raw(src))
                if "mismatch" in r:
                    return {"chip_mismatch": {**r["mismatch"], "case": c["name"]}}
                if "undefined" in r:
                    return dict(r["undefined"])
                if "held_out" in r:
                    return {"held_out": f"case {c['name']}: {r['held_out']}"}
                if "alarm" in r:
                    return {"alarm": f"case {c['name']}: {r['alarm']}"}
        finally:
            shutil.rmtree(art, ignore_errors=True)
    return {}


def run(req: dict) -> dict:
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
        args, ref = v2.build_case(task, case)
        t0 = time.time()
        entry = {"name": case["name"], "shape": case["dims"]}
        try:
            out = simulate(kernel)[LNC](*[a.copy() for a in args])
            entry.update(judge(task, case, out, ref, args))
        except BaseException as e:  # noqa: BLE001
            entry["ok"] = False
            entry["error"] = _short(e)
        entry["sec"] = round(time.time() - t0, 3)
        res["cases"].append(entry)
        if not entry["ok"] and req.get("stop_on_fail", True):
            break
    res["correct"] = all(c["ok"] for c in res["cases"]) and len(res["cases"]) == len(req["cases"])

    if req.get("compile", True) and not res["correct"]:
        pass  # wrong on the simulator: R_FAIL whatever the chip says (scoring.score_v2), so no compile or chip time is spent
    elif req.get("compile", True):
        res["stage"] = "compile"
        args = v2.placeholder_inputs(task)
        ncc_driver._reconcile_backend_scheduling_opts = _backend_opts_with_program
        prod = task.get("production")
        pargs, pref = v2.build_case(task, prod) if prod else (None, None)
        # one compile per grade: the production program is timed and judged under every input regime; the reduced shapes
        # were judged by nki.simulate above (a lowering difference at a shape that is never timed cannot move the reward)
        regimes = []
        if prod and req.get("compiled_regimes", True):
            for c in production_regime_cases(task, req["cases"]):
                rargs, rref = v2.build_case(task, c)
                regimes.append((c, rargs, lambda o, c=c, a=rargs, r=rref: judge(task, c, o, r, a)))
        res.update(compile_and_emulate(getattr(kernel, "func", kernel), args, (kernel, pargs) if prod else None,
                                       (lambda o: judge(task, prod, o, pref, pargs)) if prod else None,
                                       src=req["kernel_src"], regimes=regimes))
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
