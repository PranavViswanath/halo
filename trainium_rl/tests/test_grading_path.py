"""The grade's compiled-program checks and its chip-engine cache."""

import json

import pytest

from trainium_rl.grader import grade as G
from trainium_rl.grader.run_kernel import production_regime_cases
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, load_tasks_v2

pytestmark = pytest.mark.cpu


def _tasks():
    return [t for s in ("train", "dev", "eval") for t in load_tasks_v2(s, [str(PRECOMPUTE)])]


def test_every_hidden_input_regime_is_judged_on_the_compiled_production_program():
    for task in _tasks():
        cases = [*task["cases"], task["production"]]
        hidden = {c["regime"] for c in task["cases"]}
        extra = production_regime_cases(task, cases)
        assert {c["regime"] for c in extra} | {task["production"]["regime"]} == hidden | {task["production"]["regime"]}
        assert all(c["dims"] == task["production"]["dims"] for c in extra), task["id"]
        assert len({c["seed"] for c in extra} | {task["production"]["seed"]}) == len(extra) + 1, task["id"]


def _seed(tmp_path, monkeypatch, stamp):
    monkeypatch.setattr(G, "NUMBA_SEED", str(tmp_path))
    if stamp is not None:
        (tmp_path / G.STAMP).write_text(json.dumps(stamp))


def test_a_grade_accepts_an_engine_cache_stamped_for_this_chip_and_cpu(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, G.engine_stamp())
    G.check_engine_cache()


@pytest.mark.parametrize("field", ["chip", "cpu", "cpu_features", "numba"])
def test_a_grade_refuses_an_engine_cache_built_for_another_chip_or_cpu(tmp_path, monkeypatch, field):
    _seed(tmp_path, monkeypatch, {**G.engine_stamp(), field: "other"})
    with pytest.raises(RuntimeError, match="rebuild it"):
        G.check_engine_cache()


def test_a_grade_refuses_an_unstamped_engine_cache(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    with pytest.raises(RuntimeError, match="rebuild it"):
        G.check_engine_cache()
