"""Build the Halo dataset for the nki_kernel environment: one row per task with the model-facing `prompt` and the task
JSON in `answer` (hidden cases included, which only the environment reads).

python -m trainium_rl.tasks.dataset --split train --n 2048 --mode write --out <dir>   (writes <dir>/<split>.jsonl)
"""

import argparse
import json
import logging
from pathlib import Path

from halo.log import configure_cli_logging
from trainium_rl.tasks.families import FAMILIES
from trainium_rl.tasks.generate import SEED_RANGES, generate

logger = logging.getLogger(__name__)

MODES = ("write", "optimize")


def build_prompt(task: dict, mode: str) -> str:
    fam = FAMILIES[task["family"]]
    shapes = fam.shapes(task["cases"][0]["dims"])
    sig = ", ".join(f"{n}: {list(shapes[n])} {task['dtype']}" for n in task["inputs"])
    text = (
        f"Implement this PyTorch function as an NKI kernel.\n\n```python\n{task['torch_src']}```\n\n"
        f"Example inputs: {sig}.\n"
    )
    if mode == "optimize":
        text += (
            "\nThis NKI kernel is correct but slow. Make it faster while keeping it correct on all shapes:\n\n"
            f"```python\n{task['template'].strip()}\n```\n"
        )
    return text


def build_rows(split: str, n: int, mode: str) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    return [
        {
            "prompt": build_prompt(t, mode),
            "answer": json.dumps(t),
            "family": t["family"],
            "level": t["level"],
            "dtype": t["dtype"],
            "mode": mode,
            "task_id": t["id"],
        }
        for t in generate(SEED_RANGES[split][0], n)
    ]


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(SEED_RANGES))
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mode", default="write", choices=MODES)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = build_rows(a.split, a.n, a.mode)
    with open(out / f"{a.split}.jsonl", "w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    logger.info(f"wrote {len(rows)} rows to {out / f'{a.split}.jsonl'}")


if __name__ == "__main__":
    main()
