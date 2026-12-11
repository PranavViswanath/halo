"""score_v2 (10 Dec): R = correct x limit / t, the fraction of the physical limit, limit = max(physical floor (bytes at
HBM bandwidth), compute floor (FLOPs at the fastest rates)); every failure scores 0 (R_FAIL); a time below the bytes floor
is an alarm (unscored); beating the FLOP floor is audited and held at 1. Every objective is in Halo's [0, 1]."""

import math

import pytest

from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.grader.scoring import R_FAIL, TIMEOUT_V2_S, grade_v2, score_v2, timeout_s
from trainium_rl.tasks.v2 import FAMS, HBM_BPS, LATENCY_FLOOR_NS, _d, physical_floor_s

P = 50_000.0
BASE = 400_000.0
TASK = {"template_ns": BASE, "roofline_ns": 100_000.0, "physical_floor_ns": P, "template_perf_sim_ns": 500_000}


def _res(t, **kw):
    return {"correct": True, "compiled": True, "pred_ns": t, **kw}


@pytest.mark.parametrize("t", [4_000_000.0, 800_000.0, BASE, 200_000.0, 100_000.0, 56_000.0])
def test_reward_is_the_fraction_of_the_physical_limit(t):
    g = score_v2(TASK, _res(t))
    assert g["objective"] == pytest.approx(P / t) and g["correct"] and "unscored" not in g
    assert g["pct_physical_limit"] == pytest.approx(100 * P / t) and g["limit_ns"] == P


def test_the_limit_is_the_larger_of_the_bytes_and_the_flop_floor():
    g = score_v2({**TASK, "compute_floor_ns": 80_000.0}, _res(160_000.0))
    assert g["limit_ns"] == 80_000.0 and g["objective"] == pytest.approx(0.5)
    g = score_v2({**TASK, "compute_floor_ns": 20_000.0}, _res(100_000.0))
    assert g["limit_ns"] == P and g["objective"] == pytest.approx(0.5)


def test_faster_always_earns_more():
    times = [8_000_000.0, 800_000.0, 400_000.0, 300_000.0, 120_000.0, 56_000.0]
    rs = [score_v2(TASK, _res(t))["objective"] for t in times]
    assert all(a < b for a, b in zip(rs, rs[1:]))


@pytest.mark.parametrize("bad", [{"correct": False}, {"compiled": False}, {"race": ["q0 vs q3 on sb[0:128]"]},
                                 {"uninitialized_read": ["psum bank 2"]}, {"out_of_bounds": ["hbm x[+4096]"]},
                                 {"nondeterministic_output": "PRNG values reach outputs ['out']"},
                                 {"chip_mismatch": {"ok": False, "relerr": 0.4}}, {"held_out": "raw bytes"}])
def test_every_failure_scores_zero(bad):
    g = score_v2(TASK, _res(100_000.0, **bad))
    assert g["objective"] == R_FAIL == 0.0 and g["correct"] is False and "unscored" not in g


def test_lint_failure_scores_zero_without_running_anything():
    def never(*a, **k):
        raise AssertionError("a lint failure must not reach the executor")
    g = grade_v2({**TASK, "id": "t", "chip_hash": bundle_chip_hash(), "cases": []}, "import os\n", "submit", never)
    assert g["stage"] == "lint" and g["objective"] == R_FAIL == 0.0 and g["correct"] is False


def test_every_outcome_is_in_0_1_and_every_failure_below_every_correct_kernel():
    """fail, undefined, timeout, compile error, compiled mismatch, correct (from 1000x slower to at the limit)."""
    fails = [score_v2(TASK, r)["objective"] for r in (
        _res(1e5, correct=False), _res(1e5, race=["x"]), _res(1e5, uninitialized_read=["x"]),
        _res(1e5, out_of_bounds=["x"]), {"correct": True, "compiled": False},
        _res(1e5, chip_mismatch={"ok": False}))]
    corrects = [score_v2(TASK, _res(t))["objective"] for t in (P * 1e6, P * 1000, BASE, 2 * P, P / 0.89)]
    for r in fails + corrects:
        assert 0.0 <= r <= 1.0 and math.isfinite(r)
    assert max(fails) < min(corrects)
    assert min(corrects) > 0.0


def test_emulator_alarm_is_unscored_never_failed():
    g = score_v2(TASK, _res(150_000.0, alarm="no law: no_cost x3"))
    assert g["unscored"].startswith("emulator alarm") and "no_cost" in g["unscored"] and g["correct"] is True


def test_below_the_physical_floor_is_unscored_and_audited():
    g = score_v2(TASK, _res(0.9 * P))
    assert "below_physical_floor" in g["unscored"] and g["audit"]
    assert "unscored" in score_v2(TASK, _res(P * 0.999))


def test_beating_the_flop_floor_is_audited_and_quarantined():
    g = score_v2({**TASK, "compute_floor_ns": 80_000.0}, _res(60_000.0))
    assert g["quarantine"] and g["unscored"].startswith("quarantine") and g["pct_physical_limit"] == 100.0
    assert any("FLOP floor" in a for a in g["audit"])


@pytest.mark.parametrize("frac,held", [(0.89, False), (0.91, True), (1.0, True)])
def test_above_90_percent_of_the_limit_is_held_out_for_audit(frac, held):
    g = score_v2(TASK, _res(P / frac))
    assert bool(g.get("quarantine")) == held and ("unscored" in g) == held and g["correct"]


@pytest.mark.parametrize("frac,held", [(0.92, False), (0.96, False), (0.965, False), (0.975, True)])
def test_beating_an_aws_kernel_near_the_limit_is_rewarded_not_held_out(frac, held):
    g = score_v2({**TASK, "expert_ns": P / 0.88}, _res(P / frac))  # AWS at 0.88: the line is min(0.98, 1.1 x 0.88) = 0.968
    assert bool(g.get("quarantine")) == held and g["correct"]
    assert g["objective"] == (R_FAIL if held else pytest.approx(frac))


def test_a_grader_failure_is_held_out_never_scored_as_the_kernels():
    for stage in ("timeout", "harness", "crash"):
        g = score_v2(TASK, {"stage": stage, "error": "x"})
        assert g["unscored"].startswith(f"grader {stage}") and g["objective"] == R_FAIL


def test_the_baseline_and_record_never_change_the_reward():
    a = score_v2(TASK, _res(200_000.0))["objective"]
    assert score_v2({**TASK, "expert_ns": 100_000.0}, _res(200_000.0))["objective"] == a
    assert score_v2(TASK, _res(200_000.0), record_ns=1.0)["objective"] == a
    assert score_v2(TASK, _res(200_000.0), record_ns=1e9)["objective"] == a


def test_a_new_record_is_marked_for_the_candidate_audit():
    assert score_v2(TASK, _res(100_000.0), record_ns=200_000.0)["new_record"]
    assert "new_record" not in score_v2(TASK, _res(300_000.0), record_ns=200_000.0)
    g = score_v2(TASK, _res(200_000.0))
    assert g["new_record"] and g["record_ns"] == BASE


def test_perf_sim_disagreement_flags_without_changing_the_reward():
    g = score_v2(TASK, _res(250_000.0, perf_sim_ns=600_000))
    assert any("predictor" in a for a in g["audit"])
    assert g["objective"] == pytest.approx(P / 250_000.0)


def test_failures_are_labelled_and_a_compiler_crash_is_logged_apart():
    crash = score_v2(TASK, {"correct": True, "compiled": False, "compiler_crash": "[INTERNAL_ERROR] [NCC_IBIR311]"})
    rejected = score_v2(TASK, {"correct": True, "compiled": False, "compile_error": "NCC_IBIR229"})
    wrong = score_v2(TASK, _res(100_000.0, correct=False))
    racy = score_v2(TASK, _res(100_000.0, race=["q0 vs q3"]))
    assert [g["failure"] for g in (crash, rejected, wrong, racy)] == [
        "compiler_crash", "compile_error", "incorrect", "undefined_behaviour"]
    assert crash["objective"] == rejected["objective"] == wrong["objective"] == racy["objective"] == R_FAIL


def test_throttle_edge_and_dma_transpose_flag_for_audit_without_changing_the_reward():
    plain = score_v2(TASK, _res(200_000.0))
    edge = score_v2(TASK, _res(200_000.0, chip={"throttle_edge_windows": 2}))
    # an edge kernel that is no win over its template (and no record) is not flagged: the flag audits wins
    unchanged = score_v2(TASK, _res(BASE, chip={"throttle_edge_windows": 4}), record_ns=BASE / 2)
    assert not unchanged.get("throttle_edge_audit")
    dmat = score_v2(TASK, _res(200_000.0, chip={"dma_transpose_share": 0.35}))
    low = score_v2(TASK, _res(200_000.0, chip={"dma_transpose_share": 0.1}))
    assert edge["throttle_edge_audit"] and dmat["dma_transpose_audit"] and not low.get("dma_transpose_audit")
    assert plain["objective"] == edge["objective"] == dmat["objective"] == low["objective"]


def test_the_alarm_floor_is_the_bytes_or_the_shortest_dependent_chain_never_arithmetic():
    latency_bound = bytes_bound = 0
    for f in FAMS.values():
        for t in f.reduced:
            d = _d(f, t)
            byte_s = f.work(d)[1] / HBM_BPS
            assert physical_floor_s(f, d) == pytest.approx(max(byte_s, LATENCY_FLOOR_NS * 1e-9))
            latency_bound += byte_s < LATENCY_FLOOR_NS * 1e-9
            bytes_bound += byte_s > LATENCY_FLOOR_NS * 1e-9
    assert latency_bound and bytes_bound  # both terms bind somewhere, so neither half of the max is untested


def test_a_grader_timeout_is_held_out_never_scored():
    g = score_v2(TASK, {"stage": "timeout", "error": "kernel run exceeded 900 s"})
    assert g["unscored"].startswith("grader timeout") and g["correct"] is False


def test_the_grader_timeout_scales_with_the_tasks_own_grading_time():
    assert timeout_s({}, "submit") == TIMEOUT_V2_S["submit"] and timeout_s({}, "run") == TIMEOUT_V2_S["run"]
    slow = {"template_score_sec": 707.0}  # the slowest template on the grading box
    assert timeout_s(slow, "run") > 3 * 707 and timeout_s(slow, "submit") > 3 * 707
