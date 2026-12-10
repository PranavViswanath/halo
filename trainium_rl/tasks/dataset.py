"""Build the Halo dataset for the nki_kernel environment: one row per v2 task with the model-facing `prompt` and the task
JSON in `answer` (hidden cases and the chip-stamped baselines included, which only the environment reads).

python -m trainium_rl.tasks.dataset --split train --out <dir>   (writes <dir>/<split>.jsonl)
"""

import argparse
import json
import logging
from pathlib import Path

from halo.log import configure_cli_logging
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, build_rows_v2

logger = logging.getLogger(__name__)


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=("train", "dev", "eval"))
    ap.add_argument("--precompute", nargs="*", default=[str(PRECOMPUTE)], help="precompute jsonl files (baselines)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = build_rows_v2(a.split, a.precompute)
    with open(out / f"{a.split}.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info(f"wrote {len(rows)} rows to {out / f'{a.split}.jsonl'}")


if __name__ == "__main__":
    main()
