"""Grade recorded submissions again on this host (the reward's own grade(), submit mode) and compare each to the
reward it was given where it first ran: an independent re-grade for an audit, or a check that two grading hosts agree.
Input: JSON list of {task_id, code, objective, pred_ns, ...}; output: one JSON line per submission, then a summary.

python -m trainium_rl.eval.regrade subs.json out.jsonl
"""

import json
import sys
from pathlib import Path

from trainium_rl.grader.grade import grade

DATA = Path(__file__).resolve().parents[1] / "data"


def _tasks() -> dict:
    tasks = {}
    for path in DATA.glob("*/*.jsonl"):
        if path.parent.name == "records":
            continue
        for line in open(path):
            t = json.loads(json.loads(line)["answer"])
            tasks[t["id"]] = t
    return tasks


def main() -> None:
    subs, out = json.load(open(sys.argv[1])), open(sys.argv[2], "w")
    tasks = _tasks()
    same = 0
    for s in subs:
        r = grade(tasks[s["task_id"]], s["code"], mode="submit")
        row = {"task_id": s["task_id"], "run": s.get("run"), "objective_then": s.get("objective"),
               "objective_now": r.get("objective"), "pred_ns_then": s.get("pred_ns"), "pred_ns_now": r.get("pred_ns"),
               "correct_now": r.get("correct"), "unscored_now": r.get("unscored"),
               "engine_now": (r.get("chip") or {}).get("engine") if isinstance(r.get("chip"), dict) else None}
        row["same"] = row["objective_then"] == row["objective_now"] and row["pred_ns_then"] == row["pred_ns_now"]
        same += row["same"]
        out.write(json.dumps(row) + "\n")
        out.flush()
    out.write(json.dumps({"summary": f"{same}/{len(subs)} identical objective and pred_ns"}) + "\n")


if __name__ == "__main__":
    main()
