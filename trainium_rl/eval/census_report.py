"""The census report: per family, from a run's per-task results (modal/cpu.py census, runs/<name>/<task>__c<k>.json, with
their chunks merged): correct rate, improvement rate (correct and faster than the starting kernel), pass@1 and best-of-k
reward (the fraction of the physical limit), tokens per episode, and the unscored and lost episodes kept apart.

python -m trainium_rl.eval.census_report --results <dir of part .json> [--data trainium_rl/data] [--out report.json]
"""

import argparse
import json
import logging
import statistics
from collections import defaultdict
from pathlib import Path

logger = logging.getLogger(__name__)


def _tasks(data: Path) -> dict[str, dict]:
    return {json.loads(json.loads(line)["answer"])["id"]: json.loads(json.loads(line)["answer"])
            for split in ("train", "dev", "eval") for line in open(data / split / f"{split}.jsonl")}


def _start_fraction(task: dict) -> float:
    """the starting kernel's reward: max(physical floor, compute floor) / its time"""
    return max(task["physical_floor_ns"], task.get("compute_floor_ns") or 0.0) / task["template_ns"]


def build_report(results: Path, data: Path) -> dict:
    tasks = _tasks(data)
    samples: dict[str, list[dict]] = defaultdict(list)
    for part in sorted(results.glob("*__c*.json")):
        for row in json.loads(part.read_text()):
            samples[row["id"]].extend(row["samples"])
    per_task = {}
    for tid, ss in samples.items():
        task = tasks[tid]
        scored = [s for s in ss if s.get("reward") is not None and "error" not in s]
        rewards = [s["reward"] for s in scored]
        start = _start_fraction(task)
        per_task[tid] = {
            "family": task["family"], "episodes": len(ss), "scored": len(scored),
            "unscored": sum(1 for s in ss if "error" in s), "lost": sum(1 for s in ss if s.get("reward") is None),
            "correct": sum(1 for s in scored if s.get("success")), "improved": sum(1 for r in rewards if r > start),
            "pass1": statistics.mean(rewards) if rewards else None, "best": max(rewards) if rewards else None,
            "start": start, "tokens": statistics.mean(s["stats"].get("completion_tokens", 0) for s in ss if s.get("stats")) if any(
                s.get("stats") for s in ss) else None}
    families: dict[str, dict] = {}
    for fam in sorted({t["family"] for t in per_task.values()}):
        ts = [t for t in per_task.values() if t["family"] == fam]
        scored = sum(t["scored"] for t in ts)
        families[fam] = {
            "tasks": len(ts), "episodes": sum(t["episodes"] for t in ts), "scored": scored,
            "unscored": sum(t["unscored"] for t in ts), "lost": sum(t["lost"] for t in ts),
            "correct_rate": sum(t["correct"] for t in ts) / scored if scored else None,
            "improvement_rate": sum(t["improved"] for t in ts) / scored if scored else None,
            "tasks_improved": sum(1 for t in ts if t["improved"]),
            "pass1": statistics.mean(t["pass1"] for t in ts if t["pass1"] is not None) if any(t["pass1"] is not None for t in ts) else None,
            "best_of_k": statistics.mean(t["best"] for t in ts if t["best"] is not None) if any(t["best"] is not None for t in ts) else None,
            "start": statistics.mean(t["start"] for t in ts),
            "tokens": statistics.mean(t["tokens"] for t in ts if t["tokens"] is not None) if any(t["tokens"] is not None for t in ts) else None}
    return {"families": families, "tasks": per_task}


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", default="trainium_rl/data")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    report = build_report(Path(a.results), Path(a.data))
    cols = ("tasks", "episodes", "unscored", "lost", "correct_rate", "improvement_rate", "tasks_improved", "start", "pass1",
            "best_of_k", "tokens")
    print("family " + " ".join(f"{c:>16}" for c in cols))
    for fam, r in report["families"].items():
        print(f"{fam:6} " + " ".join(f"{r[c]:>16.3f}" if isinstance(r[c], float) else f"{r[c]!s:>16}" for c in cols))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=1))
        logger.info(f"wrote {a.out}")


if __name__ == "__main__":
    main()
