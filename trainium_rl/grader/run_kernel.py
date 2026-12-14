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
import importlib.util
import inspect
import json
import re
import pwd
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback

import numpy as np
from nki.compiler.frontend import TracerFrontend
import nki.compiler.ncc_driver as ncc_driver
from nki.framework.compiled import CompileKernel

from trainium_rl.grader import compile_cache
from trainium_rl.grader.kernel_worker import MAX_OUTPUTS, recv_arrays, write_input
from trainium_rl.emulator.chip_reward import SIMD_PIN_ENV, chip_outputs, chip_time, find_bundle_faults, verify_numpy_dispatch
from trainium_rl.tasks import v2

# Trainium2 serves a rank on one logical core of two physical NeuronCores (LNC=2): the kernel runs as a launch grid of
# two programs (nl.program_id(0) in {0, 1}) in correctness and in timing.
LNC = 2
NO_STATUS = "the kernel's process ended without a status"  # the worker died before writing its status (signal, native crash)
HEADER = "import numpy as np\nimport nki\nimport nki.isa as nisa\nimport nki.language as nl\n"
MAX_MSG = 1500
# Model code runs only in kernel_worker, as a uid of its own per grade when the grader is root (no jail confines it):
# drawn from a range no account uses, so it owns nothing on the host and no other grade's worker shares it
WORKER_UIDS = (200_000, 400_000)
# a user namespace that maps only uids 0..65535 (RunPod's containers): above system and login accounts, below nobody
WORKER_UIDS_LOW = (20_000, 60_000)
WORKER_SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_worker.py")
THREAD_STACK_BYTES = 2**20  # the transport threads only copy bytes
OUTPUT_SLACK_BYTES = 16 * 2**20  # beyond twice the inputs and references a case set holds: room for output dtypes
WORKER_TMP = "/tmp"  # world-traversable and sticky: each worker's directory below it is its own uid's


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


def with_inplace(out, run_args, inplace):
    """the kernel's outputs followed by the final contents of the inputs it updates in place (task["inplace"])"""
    if not inplace:
        return out
    return (*(out if isinstance(out, tuple) else (out,)), *(run_args[i] for i in inplace))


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


def compile_and_emulate(fn, args: list, production=None, check=None, src=None, regimes=(), inplace=()) -> dict:
    """v2 speed: compile at the production shape (LNC=2) and time both physical cores on the digital Trainium2 (the bundle).
    production: (kernel, args) whose inputs the chip executes, so a data-dependent path follows the input itself.
    regimes: [(case, args, check)] run on the same compiled program by the chip's functional engine (no compile, no
    timing): the compiled program judged at the production shape under every input regime.
    inplace: indices of inputs the kernel updates in place. The timed run then gives the time only; the production
    inputs are judged, with those inputs' final contents, on the functional engine (chip_outputs), as the regimes are."""
    out: dict = {}
    art, hit, out["compile_sec"] = compile_cache.compiled(src, args, LNC, " ".join(PROGRAM_OPTS), _compile_into(fn, args))
    out["compile_cache_hit"] = hit
    if os.path.exists(os.path.join(art, "_compile_error.txt")):
        out["compile_error"] = open(os.path.join(art, "_compile_error.txt")).read()
    prod_args = production[1] if production is not None else args
    return emulate_compiled(art, fn, prod_args, out, check, src, regimes, inplace)


def emulate_compiled(art: str, fn, prod_args: list, out: dict, check=None, src=None, regimes=(), inplace=()) -> dict:
    """The compiled program in ``art`` timed and judged on the digital Trainium2 (compile_and_emulate's second half);
    ``fn`` only names the inputs (its signature). Removes ``art``. A bundle that no longer matches its manifest is an
    alarm, checked on every grade."""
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
    faults = find_bundle_faults()
    if faults:
        shutil.rmtree(art, ignore_errors=True)
        return {**out, "alarm": f"chip bundle differs from its manifest: {'; '.join(faults[:3])}"}
    t0 = time.time()
    # the digital Trainium2 executes the NEFF on the production inputs, times it, and reports undefined behaviour the
    # simulator does not see
    r = chip_time(art, fn, prod_args, check=None if inplace else check, raw=_raw(src))
    if inplace and check is not None and "ns" in r:
        judged = chip_outputs(art, fn, prod_args, check, raw=_raw(src), inplace=inplace)
        if "ok" not in judged:
            r = judged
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
        out.update(_check_regimes(art, fn, regimes, src, inplace))
        out["compiled_regimes_sec"] = round(time.time() - t0, 3)
    shutil.rmtree(art, ignore_errors=True)
    return out


def _check_regimes(art: str, fn, regimes, src, inplace=()) -> dict:
    """{} when the compiled program passes every regime, else the first failure as result keys."""
    for case, args, check in regimes:
        r = chip_outputs(art, fn, args, check, raw=_raw(src), inplace=inplace)
        if "mismatch" in r:
            return {"chip_mismatch": {**r["mismatch"], "case": case["name"]}}
        if "undefined" in r:
            return dict(r["undefined"])
        if "held_out" in r:
            return {"held_out": f"case {case['name']}: {r['held_out']}"}
        if "alarm" in r:
            return {"alarm": f"case {case['name']}: {r['alarm']}"}
    return {}


def production_regime_checks(task: dict, judge_fn=None, extra=None) -> list[tuple]:
    """(case, inputs, check) for the production shape under every other input regime (task["production_regimes"], each
    case with its own tolerance): the compiled program's correctness checks, one compile in all. ``extra(inputs)`` gives
    inputs appended after the task's (an expert's host-prepared metadata, derived from that regime's own inputs)."""
    judge_fn = judge_fn or judge
    out = []
    for c in task["production_regimes"]:
        rargs, rref = v2.build_case(task, c)
        out.append((c, rargs + (extra(rargs) if extra else []), lambda o, c=c, a=rargs, r=rref: judge_fn(task, c, o, r, a)))
    return out


def _id_map(path: str) -> list[tuple[int, int, int]]:
    """this process's user namespace map (inside, outside, count) per row"""
    with open(path) as f:
        return [tuple(int(v) for v in line.split()) for line in f if line.strip()]


def resolve_worker_uids(uid_map: list[tuple[int, int, int]], gid_map: list[tuple[int, int, int]]) -> tuple[int, int]:
    """the worker uid range every uid and gid of which the namespace maps: WORKER_UIDS, else WORKER_UIDS_LOW; raises
    when neither is mapped (setuid to an unmapped id fails, so no worker could run)"""
    def mapped(lo: int, hi: int) -> bool:
        return all(any(inside <= lo and hi <= inside + count for inside, _, count in rows) for rows in (uid_map, gid_map))

    for lo, hi in (WORKER_UIDS, WORKER_UIDS_LOW):
        if mapped(lo, hi):
            return lo, hi
    raise RuntimeError(f"this user namespace maps neither {WORKER_UIDS} nor {WORKER_UIDS_LOW} as uids and gids "
                       f"(uid_map {uid_map}, gid_map {gid_map}): model code cannot get a uid of its own; run the grader "
                       "where one of them is mapped, or under bubblewrap")


def _worker_uid() -> int | None:
    """a fresh unprivileged uid for this grade's worker when the grader runs as root, no account's, else None (a
    bubblewrap jail or a developer's single-user machine)"""
    if os.geteuid() != 0:
        return None
    lo, hi = resolve_worker_uids(_id_map("/proc/self/uid_map"), _id_map("/proc/self/gid_map"))
    while True:
        uid = secrets.randbelow(hi - lo) + lo
        try:
            pwd.getpwuid(uid)
        except KeyError:
            return uid


def _running_as(uid: int) -> list[int]:
    """pids of ``uid``'s processes still running (a killed one whose parent died stays a zombie, holding nothing)"""
    pids = []
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                with open(f"/proc/{pid}/status") as f:
                    fields = dict(line.split(":", 1) for line in f if ":" in line)
                if int(fields["Uid"].split()[0]) == uid and not fields["State"].strip().startswith("Z"):
                    pids.append(int(pid))
            except (OSError, KeyError, ValueError):
                continue
    return pids


def _kill_uid(uid: int) -> None:
    """every process of ``uid`` killed, so nothing model code started outlives its pass (repeated: one may fork)"""
    for _ in range(10):
        alive = _running_as(uid)
        if not alive:
            return
        for pid in alive:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)


# one math thread in the kernel's process, as in the judge: a host-sized OpenBLAS pool busy-spins one thread per visible
# core, which burns the sandbox's per-process CPU limit (a correct starting kernel was SIGKILLed at 1,531 CPU-s in 91 s
# of wall on a 20-core host) and makes BLAS results depend on the host's core count
WORKER_THREAD_ENV = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def worker_env(wdir: str) -> dict[str, str]:
    """the kernel worker's whole environment: nothing of the judge's but the path, the SIMD pins and one math thread"""
    return {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": wdir, "TMPDIR": wdir, "LANG": "C.UTF-8",
            **SIMD_PIN_ENV, **WORKER_THREAD_ENV}


def _run_worker(plan: dict, wdir: str, uid: int | None, timeout: float, feed: list | None = None,
                outputs: dict | None = None, out_cap: int = 0) -> dict:
    """kernel_worker on ``plan`` in ``wdir``: as ``uid`` with an empty environment and ``timeout`` seconds; its status
    (written by model-controlled code: every field is checked where it is read). Simulating, ``feed`` (each case's
    inputs) goes to its stdin and its output frames, at most ``out_cap`` bytes, come back into ``outputs`` through a
    pipe: no array is a file, so the sandbox's file-size limit never binds a task's inputs or outputs."""
    pipe = os.pipe() if feed is not None else None
    if pipe:
        plan = {**plan, "out_fd": pipe[1]}
    with open(os.path.join(wdir, "plan.json"), "w") as f:
        json.dump(plan, f)
    with open(WORKER_SOURCE) as f:
        source = f.read()
    env = worker_env(wdir)
    who = {"user": uid, "group": uid, "extra_groups": []} if uid is not None else {}
    fault: list[str] = []
    with open(os.path.join(wdir, "worker.log"), "w") as log:
        # its own session: every process it starts is killed with it, also where no uid of its own separates it
        p = subprocess.Popen([sys.executable, "-I", "-c", source, "plan.json"], cwd=wdir, env=env,
                             stdin=subprocess.PIPE if pipe else subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, pass_fds=(pipe[1],) if pipe else (), start_new_session=True,
                             **who)
        threads = []
        if pipe:
            os.close(pipe[1])

            def feed_inputs():
                try:
                    for args in feed:
                        for a in args:
                            write_input(p.stdin, a)
                except OSError:
                    pass  # the kernel's process stopped reading (a failed case ends its pass)
                finally:
                    try:
                        p.stdin.close()
                    except OSError:
                        pass

            def collect_outputs():
                try:
                    with os.fdopen(pipe[0], "rb") as r:
                        recv_arrays(r, out_cap, len(feed), outputs)
                except BaseException as e:  # noqa: BLE001 - the stream is the kernel's: any failure on it is the kernel's
                    fault.append(_short(e))
                    p.kill()

            threads = [threading.Thread(target=feed_inputs, daemon=True), threading.Thread(target=collect_outputs, daemon=True)]
            previous = threading.stack_size(THREAD_STACK_BYTES)  # the judge's address space is capped per task
            try:
                for t in threads:
                    t.start()
            finally:
                threading.stack_size(previous)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            return {"error": f"the kernel's pass exceeded {timeout:.0f} s"}
        finally:
            if uid is not None:
                _kill_uid(uid)
            else:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            for t in threads:
                t.join(timeout=30)
            if any(t.is_alive() for t in threads):
                fault.append("a process the kernel started kept its input or output channel open after its pass")
    if fault:
        return {"error": "the kernel's process wrote malformed or oversized outputs: " + fault[0]}
    try:
        with open(os.path.join(wdir, "status.json")) as f:
            status = json.load(f)
    except (OSError, ValueError):
        status = None
    if not isinstance(status, dict):
        try:
            with open(os.path.join(wdir, "worker.log"), errors="replace") as f:
                log = f.read()[-MAX_MSG:]
        except OSError as e:  # the kernel's directory is its own: a log it replaced or removed is its doing
            log = f"(worker log unreadable: {type(e).__name__})"
        return {"error": f"{NO_STATUS} (exit {p.returncode}): " + log}
    return status


def _run_worker_retried(plan: dict, wdir: str, uid: int | None, deadline: float, feed: list | None = None,
                        outputs: dict | None = None, out_cap: int = 0) -> dict:
    """_run_worker, run again once with a fresh process when the first ended with no status at all (killed by a signal
    or crashed in native code before writing one): a death the kernel causes repeats and stays its failure, a one-off
    death of the process is not graded as the kernel's. The retry's status carries the first death as ``worker_retry``."""
    status = _run_worker(plan, wdir, uid, deadline - time.time(), feed, outputs, out_cap)
    if not str(status.get("error", "")).startswith(NO_STATUS) or deadline - time.time() <= 0:
        return status
    first = str(status["error"])[:MAX_MSG]
    if uid is not None:
        _kill_uid(uid)
    if outputs is not None:
        outputs.clear()
    for name in ("status.json", "worker.log"):
        try:
            os.remove(os.path.join(wdir, name))
        except FileNotFoundError:
            pass
        except OSError:  # a directory or anything else the kernel put there: its doing, so its failure, no retry
            return status
    status = _run_worker(plan, wdir, uid, deadline - time.time(), feed, outputs, out_cap)
    return {**status, "worker_retry": first} if isinstance(status, dict) else status


def _private_dir(uid: int | None) -> str:
    """the worker's own directory (0700, its uid's), under /tmp: the grader's temp dir (the sandbox's working directory)
    is root's alone, and a worker could not reach anything below it"""
    d = tempfile.mkdtemp(prefix="kw_", dir=WORKER_TMP)
    if uid is not None:
        os.chown(d, uid, uid)
    return d


def _text(x) -> str:
    return str(x)[:MAX_MSG]


def _worker_outputs(outputs: dict, entry: dict):
    """the outputs one simulated case sent, as the kernel returned them (one array or a tuple)"""
    n = entry.get("outputs")
    if not isinstance(n, int) or not 1 <= n <= MAX_OUTPUTS:
        raise ValueError(f"the kernel's process reported {n!r} outputs")
    missing = [k for k in range(n) if (entry["_i"], k) not in outputs]
    if missing:
        raise ValueError(f"the kernel's process sent no output {missing[0]} for this case")
    outs = [outputs[(entry["_i"], k)] for k in range(n)]
    return tuple(outs) if entry.get("tuple") is True else outs[0]


def _toolchain_dir() -> str:
    """the installed compiler package, root's: a compiled program links its activation tables there"""
    spec = importlib.util.find_spec("neuronxcc")
    return os.path.realpath(list(spec.submodule_search_locations)[0])


def _copy_program(src: str, dst: str, uid: int | None) -> None:
    """The worker's compiled program copied, links resolved, to a directory it cannot reach. Run once every process of
    the worker's uid is dead, so nothing changes between the check and the copy. Refused if any entry is not a
    directory or regular file the worker owns, or a link to a regular file inside the program or the compiler's own
    package: anything else would have this root process read a file of the kernel's choosing."""
    roots = (os.path.realpath(src) + os.sep, _toolchain_dir() + os.sep)
    for d, dirs, files in os.walk(src):
        for name in dirs + files:
            path = os.path.join(d, name)
            st = os.lstat(path)
            if stat.S_ISLNK(st.st_mode):
                target = os.path.realpath(path)
                ok = target.startswith(roots) and os.path.isfile(target)
            else:
                ok = (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)) and (uid is None or st.st_uid == uid)
            if not ok:
                raise ValueError(f"the compiled program holds a link or file it may not: {os.path.relpath(path, src)}")
    shutil.copytree(src, dst, symlinks=False, dirs_exist_ok=True)


def run(req: dict, timeout: float = 3600.0) -> dict:
    """The judge: builds every input and reference here and runs model code only in kernel_worker (simulate, then one
    compile at the production shape), which never sees a reference, the production inputs or this request; then judges
    its outputs and times its program on the chip."""
    task = req["task"]
    res: dict = {"stage": "load", "cases": []}
    uid = _worker_uid()
    res["isolation"] = "uid" if uid is not None else "process"
    deadline = time.time() + timeout
    wdir = _private_dir(uid)
    try:
        built = [v2.build_case(task, case) for case in req["cases"]]
        outputs: dict = {}
        held = sum(np.asarray(a).nbytes for args, ref in built for a in [*args, *(ref if isinstance(ref, (tuple, list)) else [ref])])
        status = _run_worker_retried({"mode": "simulate", "kernel_src": req["kernel_src"], "header": HEADER, "lnc": LNC,
                                      "inplace": list(task.get("inplace") or ()),
                                      "case_inputs": [[[list(np.shape(a)), str(np.asarray(a).dtype)] for a in args] for args, _ in built]},
                                     wdir, uid, deadline, feed=[args for args, _ in built], outputs=outputs,
                                     out_cap=2 * held + OUTPUT_SLACK_BYTES)
        if status.get("worker_retry"):
            res["worker_retry"] = _text(status["worker_retry"])
        if status.get("load_error"):
            res.update(stage="load", error=_text(status["load_error"]))
            return res
        res["stage"] = "simulate"
        reported = status.get("cases") if isinstance(status.get("cases"), list) else []
        for i, case in enumerate(req["cases"]):
            entry = {"name": case["name"], "shape": case["dims"]}
            got = reported[i] if i < len(reported) and isinstance(reported[i], dict) else None
            if got is None:
                entry.update(ok=False, error=_text(status.get("error") or "the kernel's process stopped before this case"))
            elif got.get("ok") is not True:
                entry.update(ok=False, error=_text(got.get("error")))
            else:
                try:
                    args, ref = built[i]
                    entry.update(judge(task, case, _worker_outputs(outputs, {**got, "_i": i}), ref, args))
                except Exception as e:  # noqa: BLE001 - outputs a model's process wrote
                    entry.update(ok=False, error=_short(e))
            if got is not None and isinstance(got.get("sec"), (int, float)):
                entry["sec"] = float(got["sec"])
            res["cases"].append(entry)
            if not entry["ok"] and req.get("stop_on_fail", True):
                break
        res["correct"] = all(c["ok"] for c in res["cases"]) and len(res["cases"]) == len(req["cases"])
        if req.get("compile", True) and res["correct"]:
            res["stage"] = "compile"
            res.update(_compile_isolated(req, task, wdir, uid, deadline))
    finally:
        if uid is not None:
            _kill_uid(uid)
        shutil.rmtree(wdir, ignore_errors=True)
    res["stage"] = "done"
    return res


def _compile_isolated(req: dict, task: dict, wdir: str, uid: int | None, deadline: float) -> dict:
    """one compile at the production shape in the worker, then the program timed and judged here on the chip under
    every input regime (the submit's checks; the run tool's request holds the visible case only)"""
    t0 = time.time()
    placeholders = v2.placeholder_inputs(task)
    status = _run_worker_retried({"mode": "compile", "kernel_src": req["kernel_src"], "header": HEADER, "lnc": LNC,
                                  "inputs": [[list(a.shape), str(a.dtype)] for a in placeholders],
                                  "program_opts": list(PROGRAM_OPTS)}, wdir, uid, deadline)
    out: dict = {"compile_sec": round(time.time() - t0, 3), "compile_cache_hit": False}
    if status.get("error") or status.get("load_error") or status.get("compile_error"):
        out["compile_error"] = _text(status.get("error") or status.get("load_error") or status.get("compile_error"))
    names = status.get("names")
    if not (isinstance(names, list) and len(names) == len(placeholders) and all(
            isinstance(n, str) and n.isidentifier() for n in names)):
        return {**out, "compiled": False, "compile_error": out.get("compile_error") or "the kernel's parameters do not match its inputs"}
    art = tempfile.mkdtemp(prefix="nkic_")
    try:
        if os.path.isdir(os.path.join(wdir, "art")):
            _copy_program(os.path.join(wdir, "art"), art, uid)
    except (ValueError, OSError) as e:  # the program directory is the kernel's: one it made unreadable is its failure
        shutil.rmtree(art, ignore_errors=True)
        return {**out, "compiled": False, "compile_error": _short(e)}

    def stub(*_a):
        """names the kernel's inputs for the chip (its parameters, as the worker read them)"""
    stub.__signature__ = inspect.Signature([inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names])
    prod = task.get("production")
    pargs, pref = v2.build_case(task, prod) if prod else (placeholders, None)
    submit = len(req["cases"]) > 1
    regimes = production_regime_checks(task) if prod and req.get("compiled_regimes", submit) else []
    check = (lambda o: judge(task, prod, o, pref, pargs)) if prod else None
    return emulate_compiled(art, stub, pargs, out, check, req["kernel_src"], regimes, tuple(task.get("inplace") or ()))


def main() -> None:
    request = json.loads(sys.stdin.read())
    try:
        verify_numpy_dispatch()  # here, not in the chip's own catch: a host off the pins is the harness's failure
        result = run(request)
    except BaseException:  # noqa: BLE001 - the harness itself failed: report, never hang
        result = {"stage": "harness", "error": traceback.format_exc()[-MAX_MSG:]}
    sys.stdout.write(f"\n@@RESULT@@{request.get('nonce', '')}" + json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
