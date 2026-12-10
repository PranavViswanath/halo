"""Train never shows the model a task or prompt that dev or eval shows, and every row's baselines come from the bundled
chip."""

import json

import pytest

from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, build_rows_v2

pytestmark = pytest.mark.cpu


def test_splits_are_disjoint_and_stamped_with_the_bundled_chip():
    rows = {s: build_rows_v2(s, [str(PRECOMPUTE)]) for s in ("train", "dev", "eval")}
    assert all(rows.values())
    ids = {s: {r["task_id"] for r in rs} for s, rs in rows.items()}
    prompts = {s: {r["prompt"] for r in rs} for s, rs in rows.items()}
    assert not ids["train"] & (ids["dev"] | ids["eval"]) and not ids["dev"] & ids["eval"]
    assert not prompts["train"] & (prompts["dev"] | prompts["eval"])
    chip = bundle_chip_hash()
    assert {json.loads(r["answer"])["chip_hash"] for rs in rows.values() for r in rs} == {chip}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
