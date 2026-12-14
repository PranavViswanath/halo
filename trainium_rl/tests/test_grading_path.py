"""The grade's compiled-program checks and its chip-engine cache."""

import io
import json
import subprocess
import sys
import threading

import nki.compiler.ncc_driver as ncc_driver
import nki.isa as nisa
import nki.language as nl
import numpy as np
import pytest

from trainium_rl.emulator import chip_reward as CR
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


def _waits(need_gb: float, held: float | None = None) -> bool:
    """whether a grade reserving ``need_gb`` waits while one reserving ``held`` runs"""
    entered = threading.Event()

    def second():
        with G._grade_admission(need_gb):
            entered.set()

    th = threading.Thread(target=second)
    if held is None:
        th.start()
        waited = not entered.wait(1.5)
    else:
        with G._grade_admission(held):
            th.start()
            waited = not entered.wait(1.5)
    assert entered.wait(5)  # admitted once the other grade is done
    th.join()
    return waited


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "SLOT_DIR", tmp_path)
    monkeypatch.setattr(G, "_live_rss_gb", lambda: 0.0)
    monkeypatch.setenv("TRL_GRADE_MEM_GB", "100")
    monkeypatch.setenv("TRL_GRADE_SLOTS", "8")
    return monkeypatch


def test_a_grade_beyond_the_hosts_slots_waits_for_one(host):
    host.setenv("TRL_GRADE_SLOTS", "1")
    assert _waits(1.0, held=1.0)


def test_a_grade_waits_until_the_memory_it_needs_is_free_and_one_that_fits_does_not(host):
    assert _waits(40.0, held=70.0)
    assert not _waits(20.0, held=70.0)


def test_a_grade_alone_always_runs_even_above_the_budget(host):
    assert not _waits(150.0)


def test_live_memory_above_the_reservations_holds_a_grade_back(host):
    host.setattr(G, "_live_rss_gb", lambda: 90.0)  # a running grade above its estimate
    assert _waits(20.0, held=10.0)


def test_a_dead_holders_reservation_is_dropped(host, tmp_path):
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    (tmp_path / "ledger.json").write_text(json.dumps({"x": {"pid": dead.pid, "gb": 99.0}}))
    assert not _waits(50.0, held=1.0)


# (starting kernel's chip time in ns, its grade's peak memory over all processes in GB) on Modal: every family's
# cheapest shape's extremes and the heaviest shapes
MEASURED_GRADE_PEAKS = [(37802, 9.1), (58948, 15.0), (172239, 22.3), (310804, 33.4), (747436, 30.8), (880282, 34.1),
                        (1225848, 40.3), (1033500, 45.1), (1770382, 60.9), (4653959, 87.0), (3756621, 84.9),
                        (2627350, 68.6), (5553597, 133.4)]


@pytest.mark.parametrize("template_ns,peak_gb", MEASURED_GRADE_PEAKS)
def test_the_memory_a_grade_reserves_covers_its_measured_peak(template_ns, peak_gb):
    assert G.grade_mem_gb({"template_ns": template_ns}) >= peak_gb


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


def test_the_chip_refuses_a_host_whose_blas_is_not_pinned(monkeypatch):
    """OpenBLAS's AVX-512 dot / matmul round differently from its AVX2 ones: unpinned, a kernel's time depends on the host"""
    monkeypatch.setenv("OPENBLAS_CORETYPE", "SkylakeX")
    with pytest.raises(RuntimeError, match="OPENBLAS_CORETYPE"):
        CR.verify_numpy_dispatch()


def test_the_chip_refuses_a_numpy_its_pins_were_not_verified_on(monkeypatch):
    """the pins name numpy 2.4's dispatch targets: on another numpy they could pass with AVX-512 still live"""
    monkeypatch.setattr(CR.np, "__version__", "2.2.6")
    with pytest.raises(RuntimeError, match="numpy 2.2.6"):
        CR.verify_numpy_dispatch()


def test_a_host_off_the_pins_is_the_harness_failure_not_a_held_out_alarm(monkeypatch, capsys):
    """the judge checks the pins before anything runs: a failure there reports stage 'harness', which stops an RL run"""
    def off_pins():
        raise RuntimeError("numpy dispatch targets ['X86_V4'] live")
    monkeypatch.setattr(RK, "verify_numpy_dispatch", off_pins)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"nonce": "n0"})))
    RK.main()
    out = capsys.readouterr().out
    result = json.loads(out[out.rfind("@@RESULT@@n0") + len("@@RESULT@@n0"):].split("\n", 1)[0])
    assert result["stage"] == "harness" and "X86_V4" in result["error"]


def test_the_kernel_worker_runs_one_math_thread_on_the_simd_pins(tmp_path):
    """a host-sized BLAS pool in the worker busy-spins past the sandbox's CPU limit (SIGKILL on a correct kernel) and makes
    the outputs judged depend on the host's core count"""
    env = RK.worker_env(str(tmp_path))
    assert {k: env[k] for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")} == dict.fromkeys(
        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"), "1")
    assert all(env[k] == v for k, v in CR.SIMD_PIN_ENV.items())
    assert env["HOME"] == env["TMPDIR"] == str(tmp_path)
