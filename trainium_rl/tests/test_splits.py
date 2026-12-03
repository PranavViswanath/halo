"""Train never shows the model a prompt that dev or eval shows, and no split repeats a prompt."""

import pytest

from trainium_rl.tasks.dataset import build_rows

pytestmark = pytest.mark.cpu


def test_no_eval_prompt_appears_in_train():
    train = {r["prompt"] for r in build_rows("train", 1000, "write")}
    held_out = [r["prompt"] for split in ("dev", "eval") for r in build_rows(split, 120, "write")]
    assert len(train) == 1000
    assert len(set(held_out)) == len(held_out)
    assert not train.intersection(held_out)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
