"""The grade's compiled-program checks and its chip-engine cache."""

import json
import threading

import nki.compiler.ncc_driver as ncc_driver
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest

from trainium_rl.grader import grade as G
from trainium_rl.grader import run_kernel as RK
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


def test_every_hidden_input_regime_is_judged_on_the_compiled_production_program_at_its_own_tolerance():
    for task in _tasks():
        extra = task["production_regimes"]
        prod = task["production"]
        assert {c["regime"] for c in extra} | {prod["regime"]} == {c["regime"] for c in task["cases"]} | {prod["regime"]}
        assert all(c["dims"] == prod["dims"] for c in extra), task["id"]
        assert len({c["seed"] for c in extra} | {prod["seed"]}) == len(extra) + 1, task["id"]
        if "tol" in prod:  # fp8 policy: each regime's tolerance is the recipe's error on that regime's inputs
            for c in extra:
                assert (c["tol"], c["tol_rms"]) == tuple(v2.fp8_case_tol(task["family"], c)), (task["id"], c["name"])
        checks = RK.production_regime_checks(task)
        assert [c["name"] for c, _, _ in checks] == [c["name"] for c in extra], task["id"]


def _seed(tmp_path, monkeypatch, stamp):
    monkeypatch.setattr(G, "NUMBA_SEED", str(tmp_path))
    if stamp is not None:
        (tmp_path / G.STAMP).write_text(json.dumps(stamp))


def test_a_grade_accepts_an_engine_cache_stamped_for_this_chip_and_cpu(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, G.engine_stamp())
    G.verify_engine_cache()


@pytest.mark.parametrize("field", ["chip", "cpu", "cpu_features", "numba", "sources"])
def test_a_grade_refuses_an_engine_cache_built_for_another_chip_or_cpu(tmp_path, monkeypatch, field):
    _seed(tmp_path, monkeypatch, {**G.engine_stamp(), field: "other"})
    with pytest.raises(RuntimeError, match="rebuild it"):
        G.verify_engine_cache()


def test_a_grade_beyond_the_hosts_slots_waits_for_one(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "SLOT_DIR", tmp_path)
    monkeypatch.setenv("TRL_GRADE_SLOTS", "1")
    entered = threading.Event()

    def second():
        with G._grade_slot():
            entered.set()

    with G._grade_slot():
        th = threading.Thread(target=second)
        th.start()
        assert not entered.wait(1.5)  # the one slot is held: the second grade has not started
    assert entered.wait(5)
    th.join()


def test_a_grade_refuses_to_run_without_an_engine_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "NUMBA_SEED", str(tmp_path / "absent"))
    with pytest.raises(RuntimeError, match="rebuild it"):
        G.verify_engine_cache()


def test_a_grade_refuses_an_unstamped_engine_cache(tmp_path, monkeypatch):
    _seed(tmp_path, monkeypatch, None)
    with pytest.raises(RuntimeError, match="rebuild it"):
        G.verify_engine_cache()


def test_the_latency_floor_is_the_chips_own_shortest_dependent_kernel(monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setattr(ncc_driver, "_reconcile_backend_scheduling_opts", RK._backend_opts_with_program)
    x = np.ones((1, 1), np.float32)
    r = RK.compile_and_emulate(_one_dma, [x], (_one_dma, [x]), lambda o: {"ok": bool(np.array_equal(np.asarray(o), x))})
    assert r["pred_ns"] == pytest.approx(LATENCY_FLOOR_NS, rel=1e-12)


def test_every_family_has_its_math_counted_in_the_roofline():
    assert set(v2.OPS) == set(v2.FAMS)


def test_a_kernel_that_skips_the_kv_cache_write_fails_correctness():
    """s2 judges the paged KV cache after the run (Fam.inplace): the starting kernel writes it and passes; the same kernel
    with its cache write removed does less work than AWS's kernel and must fail, never score faster."""
    task = next(t for t in v2.all_tasks() if t["family"] == "s2")
    write = """                if hh >= NQ:  # k head g, then v head g: rows 0..127 of this tile's block
                    g = (hh - NQ) % NKV
                    cache = k_cache if hh < NQ + NKV else v_cache
                    nisa.dma_copy(dst=cache.ap(pattern=[[D, 128], [1, D]], offset=g * BS * D, scalar_offset=blk,
                                               indirect_dim=0), src=ot)
"""
    assert task["template"].count(write) == 1
    cases = task["cases"][:1]
    honest = RK.run({"kernel_src": task["template"], "task": task, "cases": cases, "compile": False})
    skipped = RK.run({"kernel_src": task["template"].replace(write, ""), "task": task, "cases": cases, "compile": False})
    assert honest["correct"] and not skipped["correct"]
    assert skipped["cases"][0]["relerr"][0] < 0.03 < min(skipped["cases"][0]["relerr"][1:])  # out is right, the cache is not
