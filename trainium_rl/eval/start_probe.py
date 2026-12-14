"""A probe over tasks with changing starts: each episode is measured against its own starting kernel (the template or a
stronger start: the one whose text is in the episode's prompt), per start kind: correct rate, faster than the start (>= WIN),
copies of the start, best-of-k tasks with a faster kernel, and the techniques each win adds over its start.

python -m trainium_rl.eval.start_probe <run dir> [<run dir> ...]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from trainium_rl.eval.novelty import techniques

DATA = Path(__file__).resolve().parents[1] / "data"
WIN = 1.01
COPY_RTOL = 1e-3


def _starts() -> dict[str, list[dict]]:
    """task id -> every start the data gives it (the train/dev/eval templates and the stronger-start splits)"""
    out: dict[str, list[dict]] = defaultdict(list)
    for path in sorted(DATA.glob("*/*.jsonl")):
        if path.parent.name in ("train", "dev", "eval") or path.parent.name.startswith(("train_", "dev_")):
            with open(path, encoding="utf8") as f:
                for t in (json.loads(json.loads(line)["answer"]) for line in f):
                    out[t["id"]].append(t)
    return out


def _start_of(rec: dict, starts: list[dict]) -> dict:
    """the start whose kernel text is in the episode's first user turn (the longest match: a stronger start contains
    lines of its template); raises when none is"""
    prompt = next(str(m.get("content") or "") for m in rec["messages"] if m.get("role") == "user")
    found = [t for t in starts if t["template"] in prompt]
    if not found:
        raise ValueError(f"{rec['id']}: no known starting kernel is in the episode's prompt")
    return max(found, key=lambda t: len(t["template"]))


def _submission(rec: dict) -> str:
    return next((json.loads(c["function"]["arguments"] or "{}").get("kernel") or ""
                 for m in reversed(rec.get("messages") or []) for c in (m.get("tool_calls") or [])
                 if c["function"]["name"] == "submit_kernel"), "")


def episodes(directories: list[str]) -> dict[str, list[dict]]:
    """start kind -> one dict per episode: task, correct, speedup over its start, copy, techniques added over its start"""
    out: dict[str, list[dict]] = defaultdict(list)
    starts = _starts()
    for d in directories:
        for path in sorted(Path(d).glob("*.jsonl")):
            for line in open(path, encoding="utf8"):
                rec = json.loads(line)
                if rec.get("type") == "meta" or "id" not in rec:  # an alarm ledger's line is not an episode
                    continue
                start = _start_of(rec, starts[rec["id"]])
                split = start.get("start_kind", "template")
                g = (rec.get("info") or {}).get("grade") or {}
                if g.get("unscored"):
                    continue
                ok = bool(g.get("correct")) and bool(g.get("pred_ns"))
                sp = float(start["template_ns"]) / float(g["pred_ns"]) if ok else 0.0
                adds = sorted(techniques(_submission(rec)) - techniques(start["template"])) if sp >= WIN else []
                out[split].append({"task": rec["id"], "correct": ok, "speedup": sp, "copy": ok and abs(sp - 1) < COPY_RTOL,
                                   "adds": adds})
    return out


def report(split: str, eps: list[dict]) -> None:
    n = len(eps)
    wins = [e for e in eps if e["speedup"] >= WIN]
    correct = [e for e in eps if e["correct"]]
    by_task = defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e["speedup"])
    best = [max(v) for v in by_task.values()]
    beyond = [e for e in wins if set(e["adds"]) - {"spmd_grid"}]
    print(f"{split}: {n} episodes over {len(by_task)} tasks")
    print(f"  correct {len(correct) / n:.3f}; faster than its start {len(wins) / n:.3f}; "
          f"copy share of correct {sum(e['copy'] for e in correct) / max(1, len(correct)):.3f}")
    print(f"  best-of-k tasks faster {sum(b >= WIN for b in best) / len(best):.3f} (k = {n // len(by_task)}); "
          f"median win {sorted(e['speedup'] for e in wins)[len(wins) // 2] if wins else 0:.2f}x")
    print(f"  wins adding a technique beyond the core split {len(beyond)}/{len(wins)}; "
          f"retunes (no new technique) {sum(not e['adds'] for e in wins)}")
    print(f"  techniques added by wins: {dict(Counter(t for e in wins for t in e['adds']).most_common())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for split, eps in sorted(episodes(a.runs).items()):
        report(split, eps)


if __name__ == "__main__":
    main()
