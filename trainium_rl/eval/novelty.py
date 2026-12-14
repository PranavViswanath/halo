"""What the faster kernels do: per correct kernel faster than its task's starting kernel, the techniques its source uses
and how far its structure departs from the template (the sequence of NKI calls, as a difflib ratio). Over a run's
trajectory records, in time order, the distribution's shift shows whether RL finds new structures or tunes old ones.

python -m trainium_rl.eval.novelty --records DIR [DIR ...] [--buckets 4]"""

import argparse
import difflib
import glob
import json
import re
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
SPEEDUP_WIN = 1.01
# technique -> the source pattern that marks it (NKI 0.8 names, as the submitted kernels spell them)
TECHNIQUES = {
    "fp8": r"float8_e4m3|float8_e5m2",
    "fp8_double_row": r"matmul_perf_mode|double_row",
    "dma_transpose": r"\bdma_transpose\b",
    "pe_transpose": r"\bnc_transpose\b",
    "engine_placement": r"\bengine\s*=",
    "gpsimd": r"gpsimd",
    "cross_core": r"sendrecv|core_barrier",
    "spmd_grid": r"\bprogram_id\b|\bnum_programs\b",
    "dge_mode": r"\bdge_mode\b",
    "fused_reduce": r"\bactivation_reduce\b|\breduce_cmd\b",
    "sequential_loop": r"\bsequential_range\b|\bfori_loop\b",
}
CALL = re.compile(r"\b(?:nisa|nl|nki\.isa|nki\.language)\.([a-z_0-9]+)\s*\(")
NEW_STRUCTURE = 0.5  # a call-sequence ratio to the template below this is a new structure, not a tuned template


def techniques(src: str) -> set[str]:
    return {name for name, pattern in TECHNIQUES.items() if re.search(pattern, src)}


def structure_ratio(src: str, template: str) -> float:
    """difflib ratio of the two kernels' NKI call sequences: 1 the template's structure, 0 nothing shared"""
    return difflib.SequenceMatcher(None, CALL.findall(src), CALL.findall(template), autojunk=False).ratio()


def tasks() -> dict[str, dict]:
    out = {}
    for split in ("train", "dev", "eval"):
        with open(DATA / split / f"{split}.jsonl", encoding="utf-8") as f:
            out |= {t["id"]: t for t in (json.loads(json.loads(line)["answer"]) for line in f)}
    return out


def faster_kernels(directories: list[str], by_id: dict[str, dict]) -> list[dict]:
    """every correct submission at least SPEEDUP_WIN faster than its starting kernel, with its time, techniques and
    structure ratio, in record-time order"""
    rows = []
    for directory in directories:
        for path in glob.glob(f"{directory}/*.jsonl"):
            if Path(path).name == "regrade.jsonl":
                continue
            with open(path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    task = by_id.get(str(rec.get("id")))
                    g = (rec.get("info") or {}).get("grade") or {}
                    if rec.get("type") == "meta" or task is None or not g.get("correct") or g.get("unscored") \
                            or not g.get("pred_ns") or task["template_ns"] / g["pred_ns"] < SPEEDUP_WIN:
                        continue
                    src = next((json.loads(c["function"]["arguments"] or "{}").get("kernel") or ""
                                for m in reversed(rec.get("messages") or []) for c in (m.get("tool_calls") or [])
                                if c["function"]["name"] == "submit_kernel"), "")
                    rows.append({"time": rec.get("time") or 0.0, "task": task["id"],
                                 "speedup": task["template_ns"] / g["pred_ns"], "techniques": techniques(src),
                                 "template_techniques": techniques(task["template"]),
                                 "structure": structure_ratio(src, task["template"])})
    return sorted(rows, key=lambda r: r["time"])


def report(rows: list[dict], buckets: int) -> None:
    print(f"{len(rows)} faster kernels")
    size = max(1, -(-len(rows) // buckets))
    for b in range(0, len(rows), size):
        part = rows[b:b + size]
        added = Counter(t for r in part for t in r["techniques"] - r["template_techniques"])
        new = sum(r["structure"] < NEW_STRUCTURE for r in part)
        print(f"  [{b}, {b + len(part)}): new structure {new}/{len(part)}, median speedup "
              f"{sorted(r['speedup'] for r in part)[len(part) // 2]:.2f}x, techniques added over the template: "
              + ", ".join(f"{k} {v}" for k, v in added.most_common()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True, help="directories of trajectory records (*.jsonl)")
    ap.add_argument("--buckets", type=int, default=4, help="time-ordered slices to compare")
    a = ap.parse_args()
    report(faster_kernels(a.records, tasks()), a.buckets)


if __name__ == "__main__":
    main()
