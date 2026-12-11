"""The RL run's dataset: a DatasetDict (save_to_disk) whose `train` split is the train tasks minus the held-out families
and whose `test` split, the in-training probe, is the dev tasks plus every task of the held-out families. Without an
explicit `test` split Halo would probe on train rows. The judged eval split (data/eval) is never in either.

python -m trainium_rl.data.build_rl_dataset --out trainium_rl/data/rl [--hold_out b3]
"""

import argparse
import json
import logging
from pathlib import Path

from datasets import Dataset, DatasetDict

from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parent


def _rows(split: str) -> list[dict]:
    with open(DATA / split / f"{split}.jsonl", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def build(hold_out: set[str]) -> DatasetDict:
    train, probe = [], list(_rows("dev"))
    for r in _rows("train"):
        (probe if r["family"] in hold_out else train).append(r)
    if not hold_out <= {r["family"] for r in probe}:
        raise ValueError(f"held-out families {sorted(hold_out)} have no train task to move into the probe")
    return DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(probe)})


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold_out", nargs="*", default=["b3"], help="families kept out of training (probed only)")
    a = ap.parse_args()
    ds = build(set(a.hold_out))
    ds.save_to_disk(a.out)
    logger.info(f"train {len(ds['train'])} rows, test (probe) {len(ds['test'])} rows, held out {sorted(a.hold_out)} -> {a.out}")


if __name__ == "__main__":
    main()
