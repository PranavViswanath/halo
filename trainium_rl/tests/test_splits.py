"""Train never shows the model a task or prompt that dev or eval shows, and every row's baselines come from the bundled
chip."""

import json
from pathlib import Path

import pytest
from datasets import load_from_disk

from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.tasks import v2
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, build_rows_v2

pytestmark = pytest.mark.cpu
DATA = Path(__file__).resolve().parents[1] / "data"
HELD_OUT = {"b3"}  # trainium_rl.tasks.v2 EVAL_ONLY: evaluated only, never trained, probed or searched


def _committed(split):
    with open(DATA / split / f"{split}.jsonl", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def test_splits_are_disjoint_and_stamped_with_the_bundled_chip():
    rows = {s: build_rows_v2(s, [str(PRECOMPUTE)]) for s in ("train", "dev", "eval")}
    assert all(rows.values())
    ids = {s: {r["task_id"] for r in rs} for s, rs in rows.items()}
    prompts = {s: {r["prompt"] for r in rs} for s, rs in rows.items()}
    assert not ids["train"] & (ids["dev"] | ids["eval"]) and not ids["dev"] & ids["eval"]
    assert not prompts["train"] & (prompts["dev"] | prompts["eval"])
    chip = bundle_chip_hash()
    assert {json.loads(r["answer"])["chip_hash"] for rs in rows.values() for r in rs} == {chip}


def test_the_committed_splits_are_what_the_code_builds_today():
    for split in ("train", "dev", "eval"):
        built = {r["task_id"]: r for r in build_rows_v2(split, [str(PRECOMPUTE)])}
        committed = {r["task_id"]: r for r in _committed(split)}
        assert committed.keys() == built.keys(), (split, committed.keys() ^ built.keys())
        stale = [i for i in built if committed[i] != built[i]]
        assert not stale, f"{split}: rows differ from the code (rebuild with trainium_rl.tasks.dataset): {stale[:5]}"


def test_the_rl_dataset_trains_on_train_only_and_probes_dev_only():
    ds = load_from_disk(str(DATA / "rl"))
    assert set(ds["train"]["task_id"]) == {r["task_id"] for r in _committed("train")}
    assert set(ds["test"]["task_id"]) == {r["task_id"] for r in _committed("dev")}


def test_the_held_out_family_is_in_the_eval_split_only():
    """no train or dev row (so no SFT data, RL task, probe or teacher search) carries a held-out family's task"""
    assert HELD_OUT <= v2.EVAL_ONLY
    for split in ("train", "dev"):
        assert not {r["family"] for r in _committed(split)} & HELD_OUT, split
    held = {t["id"] for t in v2.all_tasks() if t["family"] in HELD_OUT}
    assert held and held <= {r["task_id"] for r in _committed("eval")}


def test_no_train_task_does_the_same_work_as_a_dev_or_eval_task():
    """a near-duplicate: same family and every floor term within 1% (a dimension the work never reads, e.g. b2's S)"""
    tasks = {s: [json.loads(r["answer"]) for r in _committed(s)] for s in ("train", "dev", "eval")}

    def same(a, b):
        ta, tb = a["floor_terms_ns"], b["floor_terms_ns"]
        return a["family"] == b["family"] and all(abs(ta[k] - tb[k]) <= 0.01 * max(ta[k], tb[k], 1e-9) for k in ta)

    dups = [(a["id"], b["id"]) for a in tasks["train"] for b in tasks["dev"] + tasks["eval"] if same(a, b)]
    assert not dups, dups


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
