"""Grading on a toolchain-only host (neuronx-cc + nki, no Halo image): run_kernel in a child process, exactly the
request the environment's sandbox sends, with the child's RSS capped; scored by grader.scoring.grade_v2. The child is
not isolated the way the bubblewrap sandbox is: the G0 lint is the only barrier, so model samples graded here run on a
host kept for grading alone. Inside the Halo image use grader.grade.grade, which runs the same request in the sandbox."""

import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

from trainium_rl.grader.scoring import grade_v2

REPO_ROOT = Path(__file__).resolve().parents[2]
POLL_S = 0.5


def _tree_rss(p: psutil.Process) -> int:
    """the tree's memory with each shared page counted once (PSS): the chip forks its corner workers copy-on-write, so
    summed RSS would count the parent's pages once per worker"""
    total = 0
    for q in [p, *p.children(recursive=True)]:
        try:
            total += q.memory_full_info().pss
        except psutil.Error:
            pass
    return total


def execute_local(kernel_src: str, task: dict, cases: list[dict], compile_: bool = True, timeout: int = 900) -> dict:
    """One run_kernel request in a child process: its result, or a timeout / crash / memory-cap result (the kernel's
    failure, scored R_FAIL, as the sandbox's are)."""
    nonce = secrets.token_hex(16)  # the result line's tag, unreadable by the kernel (grader.grade.execute)
    req = json.dumps({"kernel_src": kernel_src, "task": task, "cases": cases, "compile": compile_, "stop_on_fail": True,
                      "nonce": nonce})
    env = {**os.environ, "NEURON_LOGICAL_NC_CONFIG": "2", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
           "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")}
    with tempfile.TemporaryFile("w+") as fin, tempfile.TemporaryFile("w+") as fout, tempfile.TemporaryFile("w+") as ferr:
        fin.write(req)
        fin.seek(0)
        proc = subprocess.Popen([sys.executable, "-m", "trainium_rl.grader.run_kernel"], stdin=fin, stdout=fout,
                                stderr=ferr, cwd=REPO_ROOT, env=env, text=True)
        ps, t0, peak, killed = psutil.Process(proc.pid), time.time(), 0, None
        while proc.poll() is None:
            peak = max(peak, _tree_rss(ps))
            if peak > task["memory_limit_mb"] * 2**20:
                killed = f"kernel run exceeded {task['memory_limit_mb']} MB"
            elif time.time() - t0 > timeout:
                killed = f"kernel run exceeded {timeout} s"
            if killed:
                for q in [*ps.children(recursive=True), ps]:
                    try:
                        q.kill()
                    except psutil.Error:
                        pass
                break
            time.sleep(POLL_S)
        proc.wait()
        fout.seek(0)
        ferr.seek(0)
        out, err = fout.read(), ferr.read()
    if killed:
        return {"stage": "timeout", "error": killed, "peak_gb": round(peak / 2**30, 2)}
    tag = f"@@RESULT@@{nonce}"
    marker = out.rfind(tag)
    if marker < 0:
        return {"stage": "crash", "error": (err or out)[-1500:]}
    res = json.loads(out[marker + len(tag):].split("\n", 1)[0])
    res["peak_gb"] = round(peak / 2**30, 2)
    return res


def grade_local(task: dict, kernel_src: str, mode: str = "submit") -> dict:
    return grade_v2(task, kernel_src, mode, execute_local)
