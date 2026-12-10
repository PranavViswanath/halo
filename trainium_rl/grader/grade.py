"""Grade a model-written kernel: lint, then a sandboxed subprocess that simulates and checks every case and times the
compiled program on the digital Trainium2 bundle, then scoring.score_v2."""

import functools
import json
from pathlib import Path

from halo.env import env_str
from halo.environments.sandbox.factory import build_sandbox, warn_if_unisolated
from halo.environments.sandbox.results import SandboxInfraError
from trainium_rl.grader.scoring import R_FAIL, grade_v2, lint, score_v2  # noqa: F401 - R_FAIL, score_v2: the environment's and tests' import path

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
LAUNCHER = (
    "import os\nos.environ['NEURON_LOGICAL_NC_CONFIG'] = '2'\nos.environ['NEURON_PLATFORM_TARGET_OVERRIDE'] = 'trn2'\n"
    f"os.environ['HALO_CHIP_BUNDLE'] = {CHIP_BUNDLE!r}\n"
    "from trainium_rl.grader.run_kernel import main\nmain()\n"
)


@functools.cache
def _sandbox(memory_limit_mb: int):
    """Backend from HALO_SANDBOX_BACKEND (bubblewrap without network for RL; local where namespaces are refused), with the
    task's per-process address-space limit (the chip's own need on the task, with headroom: rows_v2)."""
    binds = {"extra_ro_binds": [CHIP_BUNDLE]} if (env_str("HALO_SANDBOX_BACKEND") or "local").lower() == "bubblewrap" else {}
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


def grade(task: dict, kernel_src: str, mode: str = "submit") -> dict:
    """mode 'run' checks the visible case only (the model's tool); 'submit' checks every case (the reward)."""
    if env_str("HALO_BRACKETS"):
        raise RuntimeError("HALO_BRACKETS pins registry brackets for sensitivity runs; the reward averages them: unset it")
    return grade_v2(task, kernel_src, mode, execute)
