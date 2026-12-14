"""The RL run's tripwires that read the environment's trajectory records (the launch, trainium_rl/modal/rl.py, stops the
trainer when one trips)."""

import json
from pathlib import Path

# a policy can dodge scoring through any held-out class (a hang that reaches the grader's timeout, an emulator alarm, a
# quarantine near the physical limit): more than this share of the last HELD_OUT_WINDOW submissions stops the run
HELD_OUT_TRIP = 0.10
HELD_OUT_WINDOW = 256
HELD_OUT_MIN = 64
# a correct submission timed within COPY_RTOL of the task's starting kernel is the starting kernel back (the chip is
# deterministic: the same program times the same). The log-speedup reward scores it 1/3, so its share should fall: still
# above COPY_ALARM of the last COPY_WINDOW correct submissions after COPY_GRACE submissions (10 steps of 128) raises an
# alarm for the operator; it never stops the run
COPY_RTOL = 1e-3
COPY_ALARM = 0.5
COPY_WINDOW = 256
COPY_GRACE = 1280
# the win-only reward pushes a broken kernel and a correct slow one down alike: nothing else guards correctness, so a
# submission-correct share more than DECAY_DROP below the first DECAY_WINDOW submissions' on DECAY_READINGS windows in a
# row stops the run
DECAY_WINDOW = 64
DECAY_DROP = 0.10
DECAY_READINGS = 3


class SubmissionLog:
    """the graded submissions in the environment's trajectory records, read incrementally: (task id, grade) pairs"""

    def __init__(self, directory: Path):
        self.directory = directory
        self.offsets: dict[Path, int] = {}

    def new(self) -> list[tuple[str, dict]]:
        out = []
        for path in sorted(self.directory.glob("episodes_*.jsonl")):
            with open(path, encoding="utf-8") as f:
                f.seek(self.offsets.get(path, 0))
                for line in iter(f.readline, ""):
                    if not line.endswith("\n"):
                        break  # a record still being written: read it whole next time
                    self.offsets[path] = f.tell()
                    record = json.loads(line)
                    grade = (record.get("info") or {}).get("grade")
                    if grade is not None:
                        out.append((str(record.get("id")), grade))
        return out


class HeldOutRate:
    """the held-out share of the latest submissions"""

    def __init__(self):
        self.recent: list[str | None] = []  # each submission's held-out class, or None when it was scored

    def add(self, submissions: list[tuple[str, dict]]) -> None:
        for _, grade in submissions:
            held = grade.get("unscored")
            self.recent.append(str(held).split(":", 1)[0][:40] if held else None)
        del self.recent[:-HELD_OUT_WINDOW]

    def share(self) -> float | None:
        return sum(c is not None for c in self.recent) / len(self.recent) if self.recent else None

    def tripped(self) -> str | None:
        """why the run must stop, or None"""
        held = [c for c in self.recent if c is not None]
        if len(self.recent) < HELD_OUT_MIN or len(held) <= HELD_OUT_TRIP * len(self.recent):
            return None
        classes = {c: held.count(c) for c in sorted(set(held))}
        return f"{len(held)} of the last {len(self.recent)} submissions held out ({classes})"


class CopyShare:
    """the share of the latest correct submissions that time as one of the task's starting kernels (``template_ns``: task
    id -> the chip times of its starts: the template, and any stronger start the run's rows give it)"""

    def __init__(self, template_ns: dict[str, list[float]]):
        self.template_ns = template_ns
        self.recent: list[bool] = []

    def add(self, submissions: list[tuple[str, dict]]) -> None:
        for task, grade in submissions:
            if grade.get("correct") and not grade.get("unscored") and grade.get("pred_ns"):
                starts = self.template_ns[task]  # a task outside the run's rows is a wiring error: raise
                self.recent.append(any(abs(float(grade["pred_ns"]) / s - 1.0) < COPY_RTOL for s in starts))
        del self.recent[:-COPY_WINDOW]

    def share(self) -> float | None:
        return sum(self.recent) / len(self.recent) if self.recent else None

    def alarm(self, submissions: int) -> str | None:
        """the operator's alarm once ``submissions`` reach COPY_GRACE with the share still above COPY_ALARM, or None"""
        copies = sum(self.recent)
        if submissions < COPY_GRACE or copies <= COPY_ALARM * len(self.recent):
            return None
        return (f"{copies} of the last {len(self.recent)} correct submissions are still the starting kernel back after "
                f"{submissions} submissions")


class CorrectnessDecay:
    """the submission-correct share per window of DECAY_WINDOW submissions against the first window's"""

    def __init__(self):
        self.pending: list[bool] = []
        self.baseline: float | None = None
        self.low = 0
        self.last: float | None = None

    def add(self, submissions: list[tuple[str, dict]]) -> None:
        for _, grade in submissions:
            if grade.get("unscored"):
                continue  # held out: neither correct nor not
            self.pending.append(bool(grade.get("correct")))
            if len(self.pending) == DECAY_WINDOW:
                share = sum(self.pending) / DECAY_WINDOW
                self.pending = []
                self.last = share
                if self.baseline is None:
                    self.baseline = share
                else:
                    self.low = self.low + 1 if share < self.baseline - DECAY_DROP else 0

    def tripped(self) -> str | None:
        if self.low < DECAY_READINGS:
            return None
        return (f"submission-correct share {self.last:.2f} below the start's {self.baseline:.2f} - {DECAY_DROP} on "
                f"{self.low} windows of {DECAY_WINDOW} in a row")
