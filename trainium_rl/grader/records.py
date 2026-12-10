"""Each task's best time ever found. A kernel faster than the verified record is a candidate: appended to
candidates.jsonl for the floor alarm (already passed when it gets here) and a silicon spot check. Only the oracle,
after that check, appends to verified.jsonl ({"id", "t_ns", "run_id", "chip_hash"}); only verified lines of the bundled chip
move a record."""

import json
import os
import threading
import time
from pathlib import Path

from trainium_rl.emulator.chip_reward import bundle_chip_hash

RECORDS_DIR = Path(os.environ.get("TRAINIUM_RECORDS_DIR", Path(__file__).resolve().parents[1] / "data" / "records"))
_lock = threading.Lock()
_cache: dict = {"mtime": None, "best": {}}


def best_verified_ns(task_id: str) -> float | None:
    path = RECORDS_DIR / "verified.jsonl"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    with _lock:
        if _cache["mtime"] != mtime:
            best: dict[str, float] = {}
            chip = bundle_chip_hash()
            for line in path.read_text(encoding="utf8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("chip_hash") != chip:  # a record is a time on one chip; another chip's is not comparable
                        continue
                    best[r["id"]] = min(best.get(r["id"], float("inf")), float(r["t_ns"]))
            _cache.update(mtime=mtime, best=best)
        return _cache["best"].get(task_id)


def add_candidate(task_id: str, t_ns: float, record_ns: float, kernel_src: str, audit: dict | None = None) -> None:
    """``audit``: what the audit checks before the oracle verifies (per-engine busy profile, DMA idle, GpSimd share, why)."""
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    row = {"id": task_id, "t_ns": t_ns, "record_ns": record_ns, "time": time.time(), "kernel_src": kernel_src, "audit": audit or {}}
    with _lock, open(RECORDS_DIR / "candidates.jsonl", "a", encoding="utf8") as f:
        f.write(json.dumps(row) + "\n")
