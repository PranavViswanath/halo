"""Serial refinement against parallel sampling on a probe's trajectory records. Per episode: each graded draft's verdict
and time, read back from the run feedback the model saw (PASS/FAIL per case, the chip's latency), and the scored
submission. Reports, per draft budget k, the best kernel among the first k drafts and the submission, against the best
of n single-draft episodes of the same task (n matched to the grades spent).

python -m trainium_rl.eval.draft_curve --serial DIR --parallel DIR [--name NAME]"""

import argparse
import glob
import json
import math
import random
import re
from pathlib import Path

from trainium_rl.eval.novelty import techniques

DATA = Path(__file__).resolve().parents[1] / "data"
WIN = 1.01
COPY_RTOL = 1e-3
LATENCY = re.compile(r"Trainium2 latency ([0-9.]+) us")
BROKEN = ("FAIL shape=", "UNDEFINED BEHAVIOUR", "WRONG on the compiled program", "REJECTED", "compile FAILED",
          "latency: not available")


def dev_tasks() -> dict[str, dict]:
    with open(DATA / "dev" / "dev.jsonl", encoding="utf-8") as f:
        return {t["id"]: t for t in (json.loads(json.loads(line)["answer"]) for line in f)}


def draft_times(rec: dict) -> list[float | None]:
    """each run_kernel draft's chip time in ns (None: incorrect or untimed), in order, from its tool result"""
    msgs = rec.get("messages") or []
    run_ids = {c["id"] for m in msgs if m.get("role") == "assistant" for c in (m.get("tool_calls") or [])
               if c["function"]["name"] == "run_kernel"}
    out = []
    for m in msgs:
        if m.get("role") == "tool" and m.get("tool_call_id") in run_ids:
            text = str(m.get("content") or "")
            lat = LATENCY.search(text)
            out.append(float(lat.group(1)) * 1e3 if lat and not any(b in text for b in BROKEN) else None)
    return out


def submitted(rec: dict) -> str:
    return next((json.loads(c["function"]["arguments"] or "{}").get("kernel") or ""
                 for m in reversed(rec.get("messages") or []) for c in (m.get("tool_calls") or [])
                 if c["function"]["name"] == "submit_kernel"), "")


def episodes(directory: str, tasks: dict[str, dict]) -> dict[str, list[dict]]:
    by_task: dict[str, list[dict]] = {}
    for path in glob.glob(f"{directory}/*.jsonl"):
        if Path(path).name == "regrade.jsonl":
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                task = tasks.get(str(rec.get("id")))
                if rec.get("type") == "meta" or task is None:
                    continue
                g = (rec.get("info") or {}).get("grade") or {}
                ok = bool(g.get("correct")) and not g.get("unscored") and bool(g.get("pred_ns"))
                by_task.setdefault(task["id"], []).append({
                    "sub_ns": float(g["pred_ns"]) if ok else None, "phys": float(g.get("objective") or 0) if ok else 0.0,
                    "drafts": draft_times(rec), "tokens": int((rec.get("stats") or {}).get("completion_tokens") or 0),
                    "truncated": bool((rec.get("info") or {}).get("truncated")),
                    "techniques": techniques(submitted(rec)) - techniques(task["template"]) if ok else set()})
    return by_task


def _speedup(start: float, ns: float | None) -> float:
    return start / ns if ns else 0.0


def serial(by_task: dict[str, list[dict]], tasks: dict[str, dict]) -> None:
    eps = [(tasks[t], e) for t, v in by_task.items() for e in v]
    n = len(eps)
    print(f"  serial: {n} episodes; drafts per episode {sum(len(e['drafts']) for _, e in eps) / n:.2f}; tokens per "
          f"episode median {sorted(e['tokens'] for _, e in eps)[n // 2]}, max {max(e['tokens'] for _, e in eps)}; "
          f"truncated {sum(e['truncated'] for _, e in eps)}")
    for k in (1, 2, 4):
        best = [max([_speedup(t["template_ns"], d) for d in e["drafts"][:k]] or [0.0]) for t, e in eps]
        print(f"    best of the first {k} draft(s): faster than start {sum(b >= WIN for b in best) / n:.3f}, correct "
              f"{sum(b > 0 for b in best) / n:.3f}")
    sub = [_speedup(t["template_ns"], e["sub_ns"]) for t, e in eps]
    ok = [s for s in sub if s > 0]
    seen = [max([_speedup(t["template_ns"], d) for d in e["drafts"]] + [s]) for (t, e), s in zip(eps, sub)]
    print(f"    submission: correct {len(ok) / n:.3f}, faster than start {sum(s >= WIN for s in sub) / n:.3f}, physical "
          f"{sum(e['phys'] for _, e in eps) / n:.3f}, copy share of correct "
          f"{sum(abs(s - 1) < COPY_RTOL for s in ok) / max(len(ok), 1):.3f}, distinct technique sets "
          f"{len({frozenset(e['techniques']) for _, e in eps if e['techniques']})}; submission = best seen "
          f"{sum(s >= b * (1 - COPY_RTOL) for s, b in zip(sub, seen)) / n:.3f}")
    _task_level("serial (one 4-draft episode per task draw)", {t: [_speedup(tasks[t]["template_ns"], e["sub_ns"])
                                                                  for e in v] for t, v in by_task.items()}, 1)


def _task_level(label: str, speedups: dict[str, list[float]], n: int, draws: int = 400) -> None:
    """over tasks, the best of ``n`` random episodes: share of tasks with a faster kernel, geo-mean speedup (copy and
    failure count 1x)"""
    rng = random.Random(0)
    win, logs = [], []
    for v in speedups.values():
        for _ in range(draws):
            best = max(rng.sample(v, min(n, len(v))))
            win.append(best >= WIN)
            logs.append(math.log(max(best, 1.0)))
    print(f"    {label}: tasks with a faster kernel {sum(win) / len(win):.3f}, geo-mean speedup "
          f"{math.exp(sum(logs) / len(logs)):.3f}x")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--serial", required=True, help="the k-draft probe's records")
    ap.add_argument("--parallel", required=True, help="the single-draft probe's records")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    tasks = dev_tasks()
    print(a.name)
    serial(episodes(a.serial, tasks), tasks)
    par = episodes(a.parallel, tasks)
    sp = {t: [_speedup(tasks[t]["template_ns"], e["sub_ns"]) for e in v] for t, v in par.items()}
    for n in (1, 2, 4, 8):
        _task_level(f"parallel best of {n} single-draft episodes ({2 * n} grades)", sp, n)


if __name__ == "__main__":
    main()
