"""score_v2: R = log2(baseline / t) for a correct, clean kernel, no clip; anything else R_FAIL; the physical floor is an
alarm only (unscored), never part of the reward."""

import math

import pytest

from trainium_rl.grader.scoring import R_FAIL, R_MIN, score_v2
from trainium_rl.tasks.v2 import FAMS, HBM_BPS, _d, physical_floor_s

P = 50_000.0
BASE = 400_000.0
TASK = {"template_ns": BASE, "roofline_ns": 100_000.0, "physical_floor_ns": P, "template_perf_sim_ns": 500_000}


def _res(t, **kw):
    return {"correct": True, "compiled": True, "pred_ns": t, **kw}


@pytest.mark.parametrize("t", [4_000_000.0, 800_000.0, BASE, 200_000.0, 100_000.0, 51_000.0])
def test_reward_is_log2_speedup_over_the_baseline(t):
    g = score_v2(TASK, _res(t), record_ns=1.0)  # a record no kernel beats: no bonus
    assert g["objective"] == pytest.approx(math.log2(BASE / t)) and g["correct"] and "unscored" not in g


def test_each_doubling_pays_the_same_with_no_ceiling():
    rs = [score_v2(TASK, _res(BASE / 2**k), record_ns=1.0)["objective"] for k in range(0, 3)]
    assert rs[1] - rs[0] == pytest.approx(1.0) and rs[2] - rs[1] == pytest.approx(1.0)


def test_faster_always_earns_more():
    times = [8_000_000.0, 800_000.0, 400_000.0, 300_000.0, 120_000.0, 50_500.0]
    rs = [score_v2(TASK, _res(t))["objective"] for t in times]
    assert all(a < b for a, b in zip(rs, rs[1:]))


@pytest.mark.parametrize("bad", [{"correct": False}, {"compiled": False}, {"race": ["q0 vs q3 on sb[0:128]"]},
                                 {"uninitialized_read": ["psum bank 2"]}, {"out_of_bounds": ["hbm x[+4096]"]},
                                 {"nondeterministic_output": "PRNG values reach outputs ['out']"}])
def test_incorrect_or_undefined_gets_the_fixed_failure_value(bad):
    g = score_v2(TASK, _res(100_000.0, **bad))
    assert g["objective"] == R_FAIL and g["correct"] is False and "unscored" not in g


def test_a_very_slow_correct_kernel_still_ranks_above_a_wrong_one():
    assert score_v2(TASK, _res(BASE * 500))["objective"] > R_FAIL


def test_emulator_alarm_is_unscored_never_failed():
    g = score_v2(TASK, _res(150_000.0, alarm="no law: no_cost x3"))
    assert g["unscored"].startswith("emulator alarm") and "no_cost" in g["unscored"] and g["correct"] is True


def test_below_the_physical_floor_is_unscored_and_audited():
    g = score_v2(TASK, _res(0.9 * P))
    assert "below_physical_floor" in g["unscored"] and g["audit"]


def test_the_floor_does_not_enter_the_reward():
    a = score_v2(TASK, _res(200_000.0), record_ns=1.0)["objective"]
    b = score_v2({**TASK, "physical_floor_ns": 10.0, "roofline_ns": 1.0}, _res(200_000.0), record_ns=1.0)["objective"]
    assert a == b == pytest.approx(1.0)


def test_beating_the_record_pays_a_bonus_and_marks_a_candidate():
    g = score_v2(TASK, _res(100_000.0), record_ns=200_000.0)
    assert g["new_record"] and g["objective"] == pytest.approx(math.log2(BASE / 100_000.0) + math.log2(2.0))
    assert "new_record" not in score_v2(TASK, _res(300_000.0), record_ns=200_000.0)


def test_with_no_verified_record_the_baseline_is_the_record():
    g = score_v2(TASK, _res(200_000.0))
    assert g["new_record"] and g["record_ns"] == BASE


def test_the_nki_library_kernel_is_the_baseline_unless_the_emulator_alarmed_on_it():
    assert score_v2({**TASK, "expert_ns": 200_000.0}, _res(200_000.0))["objective"] == pytest.approx(0.0)
    # an expert slower than the starting kernel never makes the starting kernel itself earn reward
    assert score_v2({**TASK, "expert_ns": 2 * BASE}, _res(BASE), record_ns=BASE)["objective"] == pytest.approx(0.0)
    alarmed = {**TASK, "expert_ns": 200_000.0, "expert_alarm": "no law"}
    assert score_v2(alarmed, _res(200_000.0), record_ns=1.0)["objective"] == pytest.approx(1.0)


def test_perf_sim_disagreement_flags_without_changing_the_reward():
    g = score_v2(TASK, _res(250_000.0, perf_sim_ns=600_000), record_ns=1.0)
    assert any("predictor" in a for a in g["audit"])
    assert g["objective"] == pytest.approx(math.log2(BASE / 250_000.0))


def test_failures_are_labelled_and_a_compiler_crash_is_logged_apart():
    crash = score_v2(TASK, {"correct": True, "compiled": False, "compiler_crash": "[INTERNAL_ERROR] [NCC_IBIR311]"})
    rejected = score_v2(TASK, {"correct": True, "compiled": False, "compile_error": "NCC_IBIR229"})
    wrong = score_v2(TASK, _res(100_000.0, correct=False))
    racy = score_v2(TASK, _res(100_000.0, race=["q0 vs q3"]))
    assert [g["failure"] for g in (crash, rejected, wrong, racy)] == [
        "compiler_crash", "compile_error", "incorrect", "undefined_behaviour"]
    assert crash["objective"] == rejected["objective"] == wrong["objective"] == racy["objective"] == R_FAIL


def test_a_record_far_ahead_never_lowers_a_correct_kernels_score():
    """The log is taken against the fixed task reference; the record only adds a bonus to kernels that beat it."""
    slow = _res(BASE * 4)
    assert score_v2(TASK, slow, record_ns=BASE / 10_000)["objective"] == score_v2(TASK, slow)["objective"] == pytest.approx(-2.0)
    assert score_v2(TASK, slow, record_ns=BASE / 10_000)["objective"] > R_FAIL


@pytest.mark.parametrize("slow", [2.0, 511.0, 512.0, 2000.0, 1e9])
def test_every_correct_kernel_ranks_above_every_incorrect_one(slow):
    g = score_v2(TASK, _res(BASE * slow), record_ns=1.0)
    assert R_FAIL < R_MIN <= g["objective"] and g["correct"]
    assert g["objective"] == pytest.approx(max(-math.log2(slow), R_MIN))
    assert (slow > 512) == any("clipped to R_MIN" in a for a in g["audit"])


def test_reward_is_bounded_above_by_the_physical_floor():
    at_floor = score_v2(TASK, _res(P), record_ns=1.0)["objective"]
    assert at_floor == pytest.approx(math.log2(BASE / P))
    assert "unscored" in score_v2(TASK, _res(P * 0.999), record_ns=1.0)


def test_wrong_on_the_compiled_program_fails_even_when_the_simulator_passed():
    g = score_v2(TASK, _res(100_000.0, chip_mismatch={"ok": False, "relerr": 0.4}))
    assert g["objective"] == R_FAIL and g["failure"] == "incorrect_compiled" and g["correct"] is False


def test_beating_the_flop_floor_is_audited_never_unscored():
    g = score_v2({**TASK, "compute_floor_ns": 80_000.0}, _res(60_000.0), record_ns=1.0)
    assert "unscored" not in g and g["objective"] == pytest.approx(math.log2(BASE / 60_000.0))
    assert any("FLOP floor" in a for a in g["audit"])


def test_the_alarm_floor_counts_bytes_only():
    for f in FAMS.values():
        for t in f.reduced:
            d = _d(f, t)
            assert physical_floor_s(f, d) == pytest.approx(f.work(d)[1] / HBM_BPS)
