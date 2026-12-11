"""The grade's compiled-program checks and its chip-engine cache."""

import json

import nki.compiler.ncc_driver as ncc_driver
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest

from trainium_rl.grader import grade as G
from trainium_rl.grader import run_kernel as RK
from trainium_rl.grader.run_kernel import production_regime_cases
from trainium_rl.tasks import v2
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, load_tasks_v2
from trainium_rl.tasks.v2 import LATENCY_FLOOR_NS

pytestmark = pytest.mark.cpu


def _one_dma(x):
    """the shortest dependent kernel: one DMA from the input to the output"""
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=x)
    return out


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


def test_the_latency_floor_is_the_chips_own_shortest_dependent_kernel(monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setattr(ncc_driver, "_reconcile_backend_scheduling_opts", RK._backend_opts_with_program)
    x = np.ones((1, 1), np.float32)
    r = RK.compile_and_emulate(_one_dma, [x], (_one_dma, [x]), lambda o: {"ok": bool(np.array_equal(np.asarray(o), x))})
    assert r["pred_ns"] == pytest.approx(LATENCY_FLOOR_NS, rel=1e-12)


def test_every_family_has_its_math_counted_in_the_roofline():
    assert set(v2.OPS) == set(v2.FAMS)
