"""Stronger starting kernels for RL and SFT tasks (changing starts): per task, from submissions graded correct on every
hidden case at the locked chip, (1) "split": its fastest kernel whose only technique over the template is the two-core
split, faster than the template; (2) "mid": its fastest kernel adding any other technique, faster than the split start
(or the template) and still under MID_MAX of the physical limit, so the next lever has room. A task row with a new
start is the same task (same id: records and hidden cases are the task's) with the starting kernel, its chip time and the
prompt's kernel text swapped; the reward then measures every win against that start.

python -m trainium_rl.data.start_states --records <regraded dirs...> --out trainium_rl/data/starts.jsonl
"""

import argparse
import json
import logging
from pathlib import Path

from halo.log import configure_cli_logging
from trainium_rl.eval.novelty import techniques

logger = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parent
WIN = 1.01  # a start must beat the one below it by this factor (the chip's copy band is far tighter)
MID_MAX = 0.5  # a "mid" start above this fraction of the physical limit leaves too little headroom to learn from
CORE_SPLIT = {"spmd_grid"}


def split_tasks(splits: tuple[str, ...]) -> dict[str, dict]:
    out = {}
    for split in splits:
        with open(DATA / split / f"{split}.jsonl", encoding="utf8") as f:
            for line in f:
                t = json.loads(json.loads(line)["answer"])
                out[t["id"]] = t
    return out


def _submission(rec: dict) -> str:
    return next((json.loads(c["function"]["arguments"] or "{}").get("kernel") or ""
                 for m in reversed(rec.get("messages") or []) for c in (m.get("tool_calls") or [])
                 if c["function"]["name"] == "submit_kernel"), "")


def candidates(paths: list[Path], tasks: dict[str, dict]) -> dict[str, list[dict]]:
    """per task id, every submission graded correct (and scored) on every hidden case, faster than the template"""
    out: dict[str, list[dict]] = {}
    for path in paths:
        with open(path, encoding="utf8") as f:
            for line in f:
                rec = json.loads(line)
                t = tasks.get(str(rec.get("id")))
                g = (rec.get("info") or {}).get("grade") or {}
                if rec.get("type") == "meta" or t is None or not g.get("correct") or g.get("unscored"):
                    continue
                ns = float(g.get("pred_ns") or 0.0)
                if not ns or float(t["template_ns"]) / ns < WIN:
                    continue
                kernel = _submission(rec).strip()
                out.setdefault(t["id"], []).append({"kernel": kernel, "ns": ns, "objective": float(g.get("objective") or 0),
                                                    "perf_sim_ns": g.get("perf_sim_ns"), "source": str(path),
                                                    "adds": sorted(techniques(kernel) - techniques(t["template"]))})
    return out


def starts(cands: dict[str, list[dict]], tasks: dict[str, dict]) -> list[dict]:
    rows = []
    for tid, cs in cands.items():
        t = tasks[tid]
        split = min((c for c in cs if set(c["adds"]) == CORE_SPLIT), key=lambda c: c["ns"], default=None)
        floor = split["ns"] if split else float(t["template_ns"])
        mid = min((c for c in cs if set(c["adds"]) - CORE_SPLIT and floor / c["ns"] >= WIN and c["objective"] < MID_MAX),
                  key=lambda c: c["ns"], default=None)
        for kind, c in (("split", split), ("mid", mid)):
            if c:
                rows.append({"id": tid, "split": t["split"], "kind": kind, **c,
                             "speedup_over_template": float(t["template_ns"]) / c["ns"]})
    return rows


def task_row(row: dict, start: dict) -> dict:
    """a split's task row (prompt, answer, ...) with the starting kernel swapped for ``start``: the prompt's kernel text,
    the answer's template and template_ns (the reward's reference), and the perf-sim reading used by the grader's audit"""
    task = json.loads(row["answer"])
    if task["template"] not in row["prompt"]:
        raise ValueError(f"{task['id']}: the starting kernel's text is not in the prompt; cannot swap it")
    swapped = {**task, "template": start["kernel"], "template_ns": start["ns"], "start_kind": start["kind"],
               "template_perf_sim_ns": start.get("perf_sim_ns")}
    return {**row, "prompt": row["prompt"].replace(task["template"], start["kernel"]), "answer": json.dumps(swapped)}


def write_rows(starts_path: Path, data: Path) -> dict[str, int]:
    """each start kind's task rows: data/starts_<kind>/<split>/<split>.jsonl (the drop-in's layout; eval stays empty, it
    gets no new starts) and data/<split>_<kind>/<split>_<kind>.jsonl (a census split); returns the row counts"""
    with open(starts_path, encoding="utf8") as f:
        starts_by = {(r["id"], r["kind"]): r for r in map(json.loads, f)}
    counts = {}
    for kind in ("split", "mid"):
        for split in ("train", "dev", "eval"):
            with open(DATA / split / f"{split}.jsonl", encoding="utf8") as f:
                rows = [task_row(r, starts_by[(r["task_id"], kind)]) for r in map(json.loads, f)
                        if (r["task_id"], kind) in starts_by]
            for path in (data / f"starts_{kind}" / split / f"{split}.jsonl", data / f"{split}_{kind}" / f"{split}_{kind}.jsonl"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
            counts[f"{split}_{kind}"] = len(rows)
    return counts


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True, help="directories of trajectory files regraded at this chip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=str(DATA), help="where the swapped task rows go")
    a = ap.parse_args()
    tasks = split_tasks(("train", "dev"))
    paths = [p for d in a.records for p in sorted(Path(d).glob("*.jsonl")) if p.name != "regrade.jsonl"]
    rows = starts(candidates(paths, tasks), tasks)
    with open(a.out, "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info("task rows: %s", write_rows(Path(a.out), Path(a.data)))
    for split in ("train", "dev"):
        for kind in ("split", "mid"):
            sel = [r for r in rows if r["split"] == split and r["kind"] == kind]
            logger.info("%s %s starts: %d tasks, median speedup over the template %.2fx", split, kind, len(sel),
                        sorted(r["speedup_over_template"] for r in sel)[len(sel) // 2] if sel else 0.0)


if __name__ == "__main__":
    main()
