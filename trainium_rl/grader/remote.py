"""grade() for the training environment, run in place or in the reward's Modal CPU containers (TRL_REMOTE_GRADE=1).

The remote path runs the same grade() on the image the drop-in validates (modal/cpu.py rl_grade), one kernel per
container, so a training host's few cores do not bound how many episodes grade at once."""

import functools
import hashlib
import json
import logging
import os
import sys
from pathlib import Path

from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.grader.grade import grade
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, load_tasks_v2

try:
    import modal
except ImportError:  # the judged eval image carries no Modal client and always grades in place
    modal = None

logger = logging.getLogger(__name__)

REMOTE_APP = "trainium-rl-cpu"
REMOTE_FUNCTION = "rl_grade"
FINGERPRINT_KEY = "grader_fingerprint"
PACKAGE = Path(__file__).resolve().parents[1]
# what decides a grade besides the kernel: the grader, the chip glue and its audit thresholds, the task builders
FINGERPRINT_GLOBS = ("grader/*.py", "emulator/*.py", "emulator/*.json", "tasks/*.py", "environment/*.py")


@functools.cache
def grader_fingerprint() -> str:
    """sha256 of the grading sources and the chip bundle's hash: two hosts with the same one grade a kernel alike"""
    h = hashlib.sha256(bundle_chip_hash().encode())
    for p in sorted(f for g in FINGERPRINT_GLOBS for f in PACKAGE.glob(g)):
        h.update(f"{p.relative_to(PACKAGE).as_posix()}\n".encode() + p.read_bytes())
    return h.hexdigest()


def is_remote_grading() -> bool:
    return os.environ.get("TRL_REMOTE_GRADE") == "1"


def grade_for_episode(task: dict, kernel: str, mode: str) -> dict:
    """the grade() result for ``kernel`` on ``task``; raises when the remote grader fails (an infrastructure fault the
    caller holds out of the update, never a kernel failure)"""
    if not is_remote_grading():
        return grade(task, kernel, mode=mode)
    if modal is None:
        raise RuntimeError("TRL_REMOTE_GRADE=1 but the modal client is not installed: unset it to grade in place")
    fn = modal.Function.from_name(REMOTE_APP, REMOTE_FUNCTION)
    try:
        out = fn.remote(json.dumps(task), kernel, mode)
    except Exception:  # noqa: BLE001 - Modal's transport (a preempted container, a dropped call): one fresh attempt
        logger.warning("remote grade of %s (%s) failed in transport: retrying once", task["id"], mode, exc_info=True)
        out = fn.remote(json.dumps(task), kernel, mode)
    if "error" in out and "correct" not in out:
        raise RuntimeError(f"remote grader child failed (rc {out.get('returncode')}): {str(out['error'])[-400:]}")
    theirs = out.pop(FINGERPRINT_KEY, None)
    if theirs != grader_fingerprint():
        raise RuntimeError(f"the deployed remote grader ({theirs}) is not this trainer's ({grader_fingerprint()}): "
                           f"redeploy modal/cpu.py from this checkout")
    return out


def verify_remote_grader(task: dict) -> None:
    """raises unless the remote grader scores ``task``'s starting kernel correct, scored, and at exactly the time its
    row recorded: the deployed grading image holds the trainer's chip and grades it with the same numerics"""
    g = grade_for_episode(task, task["template"], mode="submit")
    if not g.get("correct") or g.get("unscored") or g.get("pred_ns") != task["template_ns"]:
        raise RuntimeError(f"remote grader disagrees on {task['id']}'s starting kernel: correct={g.get('correct')} "
                           f"unscored={g.get('unscored')!r} pred_ns={g.get('pred_ns')} row template_ns={task['template_ns']}")


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    if not is_remote_grading():
        sys.exit("set TRL_REMOTE_GRADE=1: this checks the remote grader")
    task = min(load_tasks_v2("train", [str(PRECOMPUTE)]), key=lambda t: t["template_score_sec"])
    verify_remote_grader(task)
    logger.info(f"remote grader agrees on {task['id']}: {task['template_ns']} ns")


if __name__ == "__main__":
    main()
