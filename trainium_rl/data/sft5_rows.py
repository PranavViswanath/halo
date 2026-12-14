"""SFT_5's rows: SFT_1's rows unchanged (the one-variable control) plus the rationalized lever rows (data/rationalize.py)
under data/lever_rows.cap: at most ``per_kernel`` rows per kernel text, each lever at most ``per_lever`` of the added
rows, core-split-only at most ``core_only`` of them. Also writes the added rows alone, for the forward-only loss check.

python -m trainium_rl.data.sft5_rows --base <sft_r0 train.jsonl> --rationalized a.jsonl b.jsonl --out <dir>
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from trainium_rl.data.lever_rows import cap

logger = logging.getLogger(__name__)
KEEP = ("prompt", "tools", "task_id", "source")  # one schema for every row of the file


def _kernel(row: dict) -> str:
    return json.loads(row["prompt"][-1]["tool_calls"][0]["function"]["arguments"])["kernel"].strip()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--rationalized", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--core-only", type=float, default=0.15)
    ap.add_argument("--per-lever", type=float, default=0.25)
    ap.add_argument("--per-kernel", type=int, default=3)
    a = ap.parse_args()
    base = [json.loads(line) for line in open(a.base, encoding="utf8")]
    seen, added = set(), []
    for path in a.rationalized:
        for r in map(json.loads, open(path, encoding="utf8")):
            key = (r["task_id"], r["kind"], _kernel(r))
            if key in seen:
                continue
            seen.add(key)
            added.append({**r, "origin": "transplant", "kind": r["kind"].replace("rationalized_", "transplant_"),
                          "kernel_key": _kernel(r)})
    kept = cap(added, a.core_only, a.per_lever, a.per_kernel)
    out = Path(a.out)
    for name, rows in (("sft_r5", base + kept), ("sft_r5_added", kept)):
        (out / name).mkdir(parents=True, exist_ok=True)
        with open(out / name / "train.jsonl", "w", encoding="utf8") as f:
            for r in rows:
                f.write(json.dumps({k: r.get(k) for k in KEEP}) + "\n")
    levers = Counter(lever for r in kept for lever in set(r["adds"]) - {"spmd_grid"})
    logger.info("SFT_5: %d base rows + %d rationalized lever rows (of %d) over %d tasks; core-split-only %d; levers %s",
                len(base), len(kept), len(added), len({r["task_id"] for r in kept}),
                sum(not (set(r["adds"]) - {"spmd_grid"}) for r in kept), dict(levers.most_common()))


if __name__ == "__main__":
    main()
