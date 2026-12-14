"""Grade a model-written kernel: lint, then a sandboxed subprocess that simulates and checks every case and times the
compiled program on the digital Trainium2 bundle, then scoring.score_v2."""

import fcntl
import functools
import hashlib
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import llvmlite.binding as llvm
import numba

from halo.env import env_int, env_str
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from halo.hardware import available_cpu_count
from trainium_rl.emulator.chip_reward import SIMD_PIN_ENV, bundle_chip_hash
from trainium_rl.grader.grade_memory import grade_mem_gb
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
    "trainium_rl/grader/kernel_worker.py",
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
# grades running at once on this host, across every rollout process: each grade's chip runs its phase and corner pools
# on CORES_PER_GRADE processes (pinned in LAUNCHER; unpinned, the chip sizes them from the host's CPU count, up to 32),
# so the host's CPUs / CORES_PER_GRADE grades keep each one on dedicated cores; TRL_GRADE_SLOTS overrides
CORES_PER_GRADE = 8
# per-process reservations that grow with the host's core count (BLAS threads, glibc malloc arenas) pinned, so a grade's
# address space (its memory_limit_mb cap) is the same on a 22-core laptop and a 192-core host
GRADE_ENV = {"HALO_SIM_WORKERS": str(CORES_PER_GRADE - 1), "HALO_CORNER_WORKERS": str(CORES_PER_GRADE),
             "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "MALLOC_ARENA_MAX": "2"}
SLOT_DIR = Path(tempfile.gettempdir()) / "trl_grade_slots"
SLOT_POLL_S = 0.5
LAUNCHER = (
    "import ctypes, os, shutil, tempfile\nos.environ['NEURON_LOGICAL_NC_CONFIG'] = '2'\nos.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] = 'trn2'\n"
    # glibc reads MALLOC_ARENA_MAX at process start only: this process sets its own arena cap (M_ARENA_MAX = -8)
    "ctypes.CDLL('libc.so.6').mallopt(-8, 2)\n"
    # the sandbox passes only a minimal environment: the chip's SIMD pins are set here, before numpy loads
    f"os.environ.update({SIMD_PIN_ENV!r})\n"
    f"os.environ['HALO_CHIP_BUNDLE'] = {CHIP_BUNDLE!r}\n"
    f"os.environ.update({GRADE_ENV!r})\n"
    f"if os.path.isdir({NUMBA_SEED!r}):\n"
    "    d = os.path.join(tempfile.mkdtemp(prefix='nbc_'), 'c')\n"
    f"    shutil.copytree({NUMBA_SEED!r}, d)\n"
    "    os.environ['NUMBA_CACHE_DIR'] = d\n"
    "from trainium_rl.grader.run_kernel import main\nmain()\n"
)




GRADE_MEM_FRACTION = 0.9  # of the host's RAM, when TRL_GRADE_MEM_GB does not set the budget


def _live_rss_gb() -> float:
    """resident memory of every process on the host (the container): what the reservations cannot see, such as a grade
    above its estimate"""
    kb = 0
    for pid in os.listdir("/proc"):
        if pid.isdigit():
            try:
                with open(f"/proc/{pid}/status") as f:
                    kb += next((int(line.split()[1]) for line in f if line.startswith("VmRSS:")), 0)
            except OSError:
                pass
    return kb / 2**20


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _held_grades(ledger: Path) -> dict:
    """the ledger's reservations whose holder still runs (a killed holder's is dropped)"""
    entries = json.loads(ledger.read_text()) if ledger.exists() else {}
    return {k: v for k, v in entries.items() if _alive(v["pid"])}


@contextmanager
def _grade_admission(need_gb: float) -> Iterator[None]:
    """Hold a grade's place on this host for the block, shared by every process on it through a ledger under a file
    lock: admitted, all at once, when fewer than the host's grade slots run and both the reservations and the live
    memory leave ``need_gb`` free under the budget (one grade alone always runs). Waits otherwise, so the grader's
    timeout starts only once the grade has its cores and memory."""
    slots = env_int("TRL_GRADE_SLOTS", None) or max(1, available_cpu_count() // CORES_PER_GRADE)
    budget = float(env_str("TRL_GRADE_MEM_GB") or GRADE_MEM_FRACTION * os.sysconf("SC_PAGE_SIZE")
                   * os.sysconf("SC_PHYS_PAGES") / 2**30)
    SLOT_DIR.mkdir(exist_ok=True)
    ledger, token = SLOT_DIR / "ledger.json", f"{os.getpid()}-{secrets.token_hex(8)}"
    while True:
        with open(SLOT_DIR / "ledger.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = _held_grades(ledger)
            reserved = sum(v["gb"] for v in entries.values())
            if not entries or (len(entries) < slots and reserved + need_gb <= budget
                               and _live_rss_gb() + need_gb <= budget):
                entries[token] = {"pid": os.getpid(), "gb": need_gb}
                ledger.write_text(json.dumps(entries))
                break
        time.sleep(SLOT_POLL_S)
    try:
        yield
    finally:
        with open(SLOT_DIR / "ledger.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            entries = _held_grades(ledger)
            entries.pop(token, None)
            ledger.write_text(json.dumps(entries))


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
    # the result line carries a fresh nonce the kernel cannot read: a kernel that prints a forged result line and then
    # kills its interpreter before the grader reports cannot pass it off as the verdict
    nonce = secrets.token_hex(16)
    req = json.dumps(
        {"kernel_src": kernel_src, "task": task, "cases": cases, "compile": compile_, "stop_on_fail": True, "nonce": nonce}
    )
    with _grade_admission(grade_mem_gb(task)):
        r = _sandbox(task["memory_limit_mb"]).run(LAUNCHER, stdin=req, timeout=timeout, language="python", files=_sources())
    if r.error:
        raise SandboxInfraError(f"grader sandbox failed: {r.error}")
    if r.timed_out:
        return {"stage": "timeout", "error": f"kernel run exceeded {timeout} s"}
    tag = f"@@RESULT@@{nonce}"
    marker = r.stdout.rfind(tag)
    if marker < 0:
        return {"stage": "crash", "error": (r.error or r.agent_fault or r.stderr or r.stdout)[-1500:]}
    result = json.loads(r.stdout[marker + len(tag) :].split("\n", 1)[0])
    # unjailed and root, model code must have run as a uid of its own (run_kernel's worker), or it could reach the grader
    unjailed_root = (env_str("HALO_SANDBOX_BACKEND") or "local").lower() == "local" and os.geteuid() == 0
    if unjailed_root and result.get("stage") == "done" and result.get("isolation") != "uid":
        raise SandboxInfraError(f"model code ran without its own uid ({result.get('isolation')!r}) on an unjailed root host")
    return result


@functools.cache
def engine_stamp() -> dict:
    """What a compiled chip engine is valid for: the chip bundle's hash, numba, this host's CPU (llvm's name and feature
    set, which numba compiles for) and the chip sources' modification times and sizes, which numba's cache index checks:
    a fresh checkout or copy of the same bundle invalidates every entry, and each grade would recompile the engine."""
    h = hashlib.sha256()
    for p in sorted(Path(CHIP_BUNDLE).rglob("*.py")):
        st = p.stat()
        h.update(f"{p.relative_to(CHIP_BUNDLE)}|{st.st_mtime_ns}|{st.st_size}\n".encode())
    return {"chip": bundle_chip_hash(), "numba": numba.__version__, "cpu": llvm.get_host_cpu_name(),
            "cpu_features": llvm.get_host_cpu_features().flatten(), "sources": h.hexdigest()}


def _seed_stamp() -> dict | None:
    try:
        with open(Path(NUMBA_SEED) / STAMP, encoding="utf8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def verify_engine_cache() -> None:
    """Refuse to grade without a compiled chip engine stamped for this chip, numba, CPU and chip sources: a stale or
    missing one makes every grade recompile the engine (minutes) or run one built for another chip."""
    got = _seed_stamp() if Path(NUMBA_SEED).is_dir() else None
    if got != engine_stamp():
        raise RuntimeError(f"the chip engine cache {NUMBA_SEED} was built for {got}, this grader is {engine_stamp()}: "
                           "rebuild it (python -m trainium_rl.grader.warm) before grading")


def warm_numba_cache(tasks: list[dict]) -> None:
    """Compile the chip's fast engine into NUMBA_SEED by grading each task's starting kernel once outside the jail (each
    family exercises its own engine paths), unless a cache stamped for this grader is there. Processes warming at once
    take turns on a file lock: the first builds, the rest find it stamped."""
    with open(NUMBA_SEED + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if Path(NUMBA_SEED).is_dir():
            if _seed_stamp() == engine_stamp():
                return
            logger.warning(f"rebuilding the chip engine cache: built for {_seed_stamp()}, this grader is {engine_stamp()}")
            shutil.rmtree(NUMBA_SEED)
        tmp = tempfile.mkdtemp(prefix="numba_cache.", dir=str(Path(NUMBA_SEED).parent))
        env = {**os.environ, **GRADE_ENV, "NUMBA_CACHE_DIR": tmp, "NEURON_LOGICAL_NC_CONFIG": "2",
               "NEURON_PLATFORM_TARGET_OVERRIDE": "trn2", "HALO_CHIP_BUNDLE": CHIP_BUNDLE, "PYTHONPATH": str(REPO_ROOT)}
        for task in tasks:
            req = json.dumps({"kernel_src": task["template"], "task": task, "cases": [task["production"]], "compile": True})
            r = subprocess.run([sys.executable, "-m", "trainium_rl.grader.run_kernel"], input=req, text=True,
                               capture_output=True, env=env, cwd=str(REPO_ROOT), timeout=1800)
            if "@@RESULT@@" not in r.stdout:
                shutil.rmtree(tmp, ignore_errors=True)
                raise RuntimeError(f"warming the chip's numba cache on {task['id']} failed: {(r.stderr or r.stdout)[-800:]}")
            logger.info(f"chip engine warmed on {task['id']}")
        with open(Path(tmp) / STAMP, "w", encoding="utf8") as f:
            json.dump(engine_stamp(), f)
        os.replace(tmp, NUMBA_SEED)


def grade(task: dict, kernel_src: str, mode: str = "submit") -> dict:
    """mode 'run' checks the visible case only (the model's tool); 'submit' checks every case (the reward)."""
    if env_str("HALO_BRACKETS"):
        raise RuntimeError("HALO_BRACKETS pins registry brackets for sensitivity runs; the reward averages them: unset it")
    verify_engine_cache()
    return grade_v2(task, kernel_src, mode, execute)
