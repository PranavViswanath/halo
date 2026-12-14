"""The RL run's dataset: a DatasetDict (save_to_disk) whose `train` split is the train tasks and whose `test` split, the
in-training probe that picks the checkpoint, is the dev tasks. Without an explicit `test` split Halo would probe on train
rows. The judged eval split (data/eval), the held-out families with it, is never in either.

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


def _with_starts(train: list[dict], start_splits: list[str], template_cap: int) -> list[dict]:
    """the train rows of every stronger-start split (data/start_states.py) plus at most ``template_cap`` template rows,
    those of tasks with no stronger start first (the run covers the most tasks), then by id"""
    started = [r for s in start_splits for r in _rows(s)]
    has_start = {r["task_id"] for r in started}
    templates = sorted(train, key=lambda r: (r["task_id"] in has_start, r["task_id"]))[:template_cap]
    return templates + started


def build(hold_out: set[str], train_ids: set[str] | None = None, start_splits: list[str] | None = None,
          template_cap: int | None = None) -> DatasetDict:
    """``train_ids`` keeps only those train tasks (a smoke run's few); every one must be a train task. ``start_splits``
    adds those splits' stronger-start rows beside at most ``template_cap`` template rows."""
    train, probe = _rows("train"), _rows("dev")
    if train_ids:
        unknown = sorted(train_ids - {r["task_id"] for r in train})
        if unknown:
            raise ValueError(f"train_ids {unknown[:5]} are not train tasks")
        train = [r for r in train if r["task_id"] in train_ids]
    if start_splits:
        train = _with_starts(train, start_splits, template_cap if template_cap is not None else len(train))
    leaked = sorted({r["task_id"] for r in train + probe if r["family"] in hold_out})
    if leaked:
        raise ValueError(f"held-out tasks {leaked[:5]} are in the train or dev rows: they are eval-only "
                         f"(trainium_rl.tasks.v2 EVAL_ONLY); rebuild the rows")
    return DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(probe)})


def main() -> None:
    configure_cli_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold_out", nargs="*", default=["b3"], help="families that must be in neither split (eval only)")
    ap.add_argument("--train_ids", nargs="*", default=None, help="keep only these train tasks (a smoke run)")
    ap.add_argument("--start_splits", nargs="*", default=None, help="stronger-start splits to add (train_split train_mid)")
    ap.add_argument("--template_cap", type=int, default=None, help="template rows kept beside the stronger starts")
    a = ap.parse_args()
    ds = build(set(a.hold_out), set(a.train_ids) if a.train_ids else None, a.start_splits, a.template_cap)
    ds.save_to_disk(a.out)
    logger.info(f"train {len(ds['train'])} rows, test (probe) {len(ds['test'])} rows, held out {sorted(a.hold_out)} -> {a.out}")


if __name__ == "__main__":
    main()
