"""The pre-registered proofs before an RL spend, from graded episode runs (judges' measure: objective = limit / time for
a correct kernel, 0 otherwise; faster = >= WIN the task's starting kernel).
  headroom <run>: per task the mean objective (pass@1) and the best objective over its samples; tasks with a faster
    kernel in the best-of-k; the techniques the winning kernels add over their template.
  paired <new run> <old run>: per task, the faster rate and mean objective of the new run against the old one (tasks
    up vs down), correct rates, and distinct chip times per task.

python -m trainium_rl.eval.proof headroom <run dir>
python -m trainium_rl.eval.proof paired <new run dir> <old run dir>
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from trainium_rl.eval.novelty import techniques

DATA = Path(__file__).resolve().parents[1] / "data"
WIN = 1.01


def _tasks() -> dict[str, dict]:
    out = {}
    for split in ("train", "dev", "eval"):
        with open(DATA / split / f"{split}.jsonl", encoding="utf8") as f:
            for line in f:
                t = json.loads(json.loads(line)["answer"])
                out[t["id"]] = t
    return out


def _submission(rec: dict) -> str:
    return next((json.loads(c["function"]["arguments"] or "{}").get("kernel") or ""
                 for m in reversed(rec.get("messages") or []) for c in (m.get("tool_calls") or [])
                 if c["function"]["name"] == "submit_kernel"), "")


def episodes(run: str, tasks: dict[str, dict]) -> dict[str, list[dict]]:
    """task id -> its scored episodes: correct, objective, speedup over the template, chip time, added techniques"""
    out: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(p for p in Path(run).glob("*.jsonl") if p.name != "regrade.jsonl"):  # a regrade's summary
        for line in open(path, encoding="utf8"):
            rec = json.loads(line)
            if rec.get("type") == "meta":
                continue
            g = (rec.get("info") or {}).get("grade") or {}
            if g.get("unscored"):
                continue
            t = tasks[rec["id"]]
            ok = bool(g.get("correct")) and bool(g.get("pred_ns"))
            sp = float(t["template_ns"]) / float(g["pred_ns"]) if ok else 0.0
            out[rec["id"]].append({"correct": ok, "objective": float(g.get("objective") or 0.0) if ok else 0.0,
                                   "speedup": sp, "ns": round(float(g["pred_ns"])) if ok else None,
                                   "adds": sorted(techniques(_submission(rec)) - techniques(t["template"])) if sp >= WIN else []})
    return out


def headroom(run: str) -> None:
    tasks = _tasks()
    by = episodes(run, tasks)
    pass1 = statistics.mean(statistics.mean(e["objective"] for e in eps) for eps in by.values())
    best = statistics.mean(max(e["objective"] for e in eps) for eps in by.values())
    faster_best = sum(any(e["speedup"] >= WIN for e in eps) for eps in by.values()) / len(by)
    wins = [e for eps in by.values() for e in eps if e["speedup"] >= WIN]
    n = sum(map(len, by.values()))
    fams = defaultdict(list)
    for tid, eps in by.items():
        fams["b3 (held-out family)" if tasks[tid]["family"] == "b3" else "seen families"].append(
            statistics.mean(e["objective"] for e in eps))
    print(f"{run}: {n} episodes over {len(by)} tasks (k = {n // len(by)})")
    print(f"  pass@1 physical fraction {pass1:.4f}; best-of-k {best:.4f}; headroom {best - pass1:.4f}")
    print(f"  correct {sum(e['correct'] for eps in by.values() for e in eps) / n:.3f}; faster/episode {len(wins) / n:.3f}; "
          f"best-of-k tasks faster {faster_best:.3f}")
    print("  pass@1 by group: " + "; ".join(f"{k} {statistics.mean(v):.4f} ({len(v)} tasks)" for k, v in fams.items()))
    print(f"  techniques added by wins: {dict(Counter(t for e in wins for t in e['adds']).most_common())}; "
          f"wins beyond the core split {sum(bool(set(e['adds']) - {'spmd_grid'}) for e in wins)}/{len(wins)}")


def paired(new: str, old: str) -> None:
    tasks = _tasks()
    a, b = episodes(new, tasks), episodes(old, tasks)
    common = sorted(set(a) & set(b))
    up = down = obj_up = obj_down = 0
    for tid in common:
        fa = sum(e["speedup"] >= WIN for e in a[tid]) / len(a[tid])
        fb = sum(e["speedup"] >= WIN for e in b[tid]) / len(b[tid])
        up += fa > fb
        down += fa < fb
        oa, ob = statistics.mean(e["objective"] for e in a[tid]), statistics.mean(e["objective"] for e in b[tid])
        obj_up += oa > ob
        obj_down += oa < ob
    def summary(by):
        eps = [e for t in common for e in by[t]]
        return (statistics.mean(statistics.mean(e["objective"] for e in by[t]) for t in common),
                sum(e["correct"] for e in eps) / len(eps), sum(e["speedup"] >= WIN for e in eps) / len(eps),
                statistics.mean(len({e["ns"] for e in by[t] if e["ns"]}) for t in common))
    sa, sb = summary(a), summary(b)
    print(f"paired over {len(common)} tasks: faster rate up on {up}, down on {down}; mean objective up on {obj_up}, "
          f"down on {obj_down}")
    for name, s in (("new", sa), ("old", sb)):
        print(f"  {name}: physical fraction {s[0]:.4f}, correct {s[1]:.3f}, faster/episode {s[2]:.3f}, "
              f"distinct chip times per task {s[3]:.2f}")


def expert(run: str) -> None:
    """per task with a timed AWS expert (the NKI Library kernel on this chip): the model's kernels against it"""
    tasks = _tasks()
    by = episodes(run, tasks)
    rows = []
    for tid, eps in by.items():
        t = tasks[tid]
        if not t.get("expert_ns") or t.get("expert_alarm"):
            continue
        times = [e["ns"] for e in eps if e["ns"]]
        limit = max(t["physical_floor_ns"], t.get("compute_floor_ns") or 0.0)
        beat = sum(ns < t["expert_ns"] for ns in times)
        rows.append((limit / t["expert_ns"], tid, t["expert_ns"] / min(times) if times else 0.0, beat, len(eps)))
    won = [r for r in rows if r[3]]
    print(f"{run}: {len(rows)} tasks with a timed expert; the model beats the expert on {len(won)} "
          f"(samples beating it: {sum(r[3] for r in rows)} of {sum(r[4] for r in rows)})")
    for frac, tid, ratio, beat, n in sorted(rows)[:12]:
        print(f"  {tid}: expert at {frac:.3f} of the limit; best model kernel {ratio:.2f}x the expert's speed; "
              f"{beat}/{n} samples faster than the expert")
    for _, tid, ratio, beat, n in sorted(won, key=lambda r: -r[2]):
        print(f"  BEATS EXPERT {tid}: {ratio:.2f}x the expert's speed in its best sample, {beat}/{n} samples")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("headroom", "paired", "expert"))
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    if a.mode == "headroom":
        headroom(a.runs[0])
    elif a.mode == "expert":
        expert(a.runs[0])
    else:
        paired(a.runs[0], a.runs[1])


if __name__ == "__main__":
    main()
