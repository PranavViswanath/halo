"""Grade a model-written kernel: lint, then a sandboxed subprocess that simulates and checks every case and times the
compiled program on the digital Trainium2 bundle, then scoring.score_v2."""

import functools
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import llvmlite.binding as llvm
import numba

from halo.env import env_str
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.grader.scoring import (  # noqa: F401 - R_FAIL, score_v2: the environment's and tests' import path
    R_FAIL,
    grade_v2,
    lint,
    score_v2,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
# The grader modules the sandboxed program imports, shipped into its working directory.
SANDBOX_SOURCES = (
    "trainium_rl/__init__.py",
    "trainium_rl/grader/__init__.py",
    "trainium_rl/grader/run_kernel.py",
    "trainium_rl/grader/compile_cache.py",
    "trainium_rl/tasks/__init__.py",
    "trainium_rl/tasks/v2.py",
    "trainium_rl/emulator/__init__.py",
    "trainium_rl/emulator/chip_reward.py",
)
# the digital Trainium2 bundle (tools/bundle_chip.py in the emulator repo) is bound read-only into the jail at its own
# path, never copied as text: it holds a binary (the pwp numerics server) and its MANIFEST hash must match what runs
CHIP_BUNDLE = str(Path(__file__).resolve().parents[1] / "emulator" / "chipbundle")
# the chip's fast engine compiled once per grading host (warm_numba_cache): each grade copies it into a writable temp dir
# (numba refuses a read-only cache) before the chip loads, instead of re-JITting the engine (~100 s of every grade)
NUMBA_SEED = str(Path(__file__).resolve().parents[1] / "emulator" / "numba_cache")
STAMP = "engine_stamp.json"  # in NUMBA_SEED: engine_stamp() of the grader that built it
LAUNCHER = (
    "import os, shutil, tempfile\nos.environ['NEURON_LOGICAL_NC_CONFIG'] = '2'\nos.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] = 'trn2'\n"
    f"os.environ['HALO_CHIP_BUNDLE'] = {CHIP_BUNDLE!r}\n"
    f"if os.path.isdir({NUMBA_SEED!r}):\n"
    "    d = os.path.join(tempfile.mkdtemp(prefix='nbc_'), 'c')\n"
    f"    shutil.copytree({NUMBA_SEED!r}, d)\n"
    "    os.environ['NUMBA_CACHE_DIR'] = d\n"
    "from trainium_rl.grader.run_kernel import main\nmain()\n"
)


@functools.cache
def _sandbox(memory_limit_mb: int):
    """Backend from HALO_SANDBOX_BACKEND (bubblewrap without network for RL; local where namespaces are refused), with the
    task's per-process address-space limit (the chip's own need on the task, with headroom: rows_v2)."""
    ro = [CHIP_BUNDLE, NUMBA_SEED] if Path(NUMBA_SEED).is_dir() else [CHIP_BUNDLE]
    binds = {"extra_ro_binds": ro} if (env_str("HALO_SANDBOX_BACKEND") or "local").lower() == "bubblewrap" else {}
    sandbox = build_sandbox(memory_limit_mb=memory_limit_mb, **binds)
    warn_if_unisolated(sandbox, "trainium_rl grader")
    return sandbox


@functools.cache
def _sources() -> dict[str, str]:
    return {rel: (REPO_ROOT / rel).read_text(encoding="utf8") for rel in SANDBOX_SOURCES}


def execute(kernel_src: str, task: dict, cases: list[dict], compile_: bool = True, timeout: int = 240) -> dict:
    """Raises SandboxInfraError when the backend, not the kernel, failed, so the episode leaves the GRPO baseline."""
    req = json.dumps(
        {"kernel_src": kernel_src, "task": task, "cases": cases, "compile": compile_, "stop_on_fail": True}
    )
    r = _sandbox(task["memory_limit_mb"]).run(LAUNCHER, stdin=req, timeout=timeout, language="python", files=_sources())
    if r.error:
        raise SandboxInfraError(f"grader sandbox failed: {r.error}")
    if r.timed_out:
        return {"stage": "timeout", "error": f"kernel run exceeded {timeout} s"}
    marker = r.stdout.rfind("@@RESULT@@")
    if marker < 0:
        return {"stage": "crash", "error": (r.error or r.agent_fault or r.stderr or r.stdout)[-1500:]}
    return json.loads(r.stdout[marker + len("@@RESULT@@") :])


@functools.cache
def engine_stamp() -> dict:
    """What a compiled chip engine is valid for: the chip bundle's hash, numba, and this host's CPU (llvm's name and
    feature set, which numba compiles for)."""
    return {"chip": bundle_chip_hash(), "numba": numba.__version__, "cpu": llvm.get_host_cpu_name(),
            "cpu_features": llvm.get_host_cpu_features().flatten()}


def _seed_stamp() -> dict | None:
    try:
        with open(Path(NUMBA_SEED) / STAMP, encoding="utf8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def check_engine_cache() -> None:
    """Refuse a compiled chip engine built for another chip, numba or CPU: a grade never runs a stale engine."""
    if not Path(NUMBA_SEED).is_dir():
        return  # no cache: every grade compiles the engine itself (slow, never stale)
    got = _seed_stamp()
    if got != engine_stamp():
        raise RuntimeError(f"the chip engine cache {NUMBA_SEED} was built for {got}, this grader is {engine_stamp()}: "
                           "rebuild it (warm_numba_cache) before grading")


def warm_numba_cache(task: dict) -> None:
    """Compile the chip's fast engine into NUMBA_SEED by grading the task's starting kernel once outside the jail, unless
    a cache stamped for this chip, numba and CPU is already there (a cache stamped otherwise is rebuilt)."""
    if Path(NUMBA_SEED).is_dir():
        if _seed_stamp() == engine_stamp():
            return
        logger.warning(f"rebuilding the chip engine cache: built for {_seed_stamp()}, this grader is {engine_stamp()}")
        shutil.rmtree(NUMBA_SEED)
    tmp = NUMBA_SEED + ".building"
    shutil.rmtree(tmp, ignore_errors=True)
    req = json.dumps({"kernel_src": task["template"], "task": task, "cases": [task["production"]], "compile": True})
    env = {**os.environ, "NUMBA_CACHE_DIR": tmp, "NEURON_LOGICAL_NC_CONFIG": "2", "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2",
           "HALO_CHIP_BUNDLE": CHIP_BUNDLE, "PYTHONPATH": str(REPO_ROOT)}
    r = subprocess.run([sys.executable, "-m", "trainium_rl.grader.run_kernel"], input=req, text=True, capture_output=True,
                       env=env, cwd=str(REPO_ROOT), timeout=1800)
    if "@@RESULT@@" not in r.stdout or not Path(tmp).is_dir():
        raise RuntimeError(f"warming the chip's numba cache failed: {(r.stderr or r.stdout)[-800:]}")
    with open(Path(tmp) / STAMP, "w", encoding="utf8") as f:
        json.dump(engine_stamp(), f)
    os.replace(tmp, NUMBA_SEED)


def grade(task: dict, kernel_src: str, mode: str = "submit") -> dict:
    """mode 'run' checks the visible case only (the model's tool); 'submit' checks every case (the reward)."""
    if env_str("HALO_BRACKETS"):
        raise RuntimeError("HALO_BRACKETS pins registry brackets for sensitivity runs; the reward averages them: unset it")
    check_engine_cache()
    return grade_v2(task, kernel_src, mode, execute)
