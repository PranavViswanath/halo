"""The nki_kernel environment end to end on the reward's own path: the task's starting kernel, timed on the bundled chip,
lands exactly on its stored baseline and scores limit / baseline (the fraction of the physical limit); a rejected kernel
scores R_FAIL = 0; the episode ends at the submission. Needs the pinned toolchain (neuronx-cc, nki)."""

import asyncio
import json
import math
import sys
import types

import pytest

import trainium_rl.environment.nki_kernel as NK  # registers nki_kernel
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.episodes.episode_keys import EPISODE_INVALID_KEY
from halo.environments.registry import build_environment
from trainium_rl.environment.nki_kernel import RUN_TOOL, SUBMIT_TOOL
from trainium_rl.grader import grade as G
from trainium_rl.grader import records
from trainium_rl.grader.grade import R_FAIL
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, build_rows_v2

pytestmark = pytest.mark.cpu


def _call(name: str, kernel: str, i: int = 0) -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps({"kernel": kernel})}}


def _limit_fraction(task: dict) -> float:
    """the starting kernel's physical fraction: max(physical floor, compute floor) / its stored time"""
    return max(task["physical_floor_ns"], task.get("compute_floor_ns") or 0.0) / task["template_ns"]



@pytest.fixture(scope="module")
def env_and_row():
    env = build_environment("nki_kernel", EnvironmentConfig(environment_type="nki_kernel").to_env_config())
    # a task whose baseline is its own starting kernel (no timed expert)
    row = next(r for r in build_rows_v2("dev", [str(PRECOMPUTE)])
               if not json.loads(r["answer"]).get("expert_ns") or json.loads(r["answer"]).get("expert_alarm"))
    return env, row


def test_starting_kernel_lands_on_its_baseline(env_and_row):
    env, row = env_and_row
    task = json.loads(row["answer"])
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, task["template"])]}])[0]
    assert step.done
    # deterministic per host; across CPUs (baselines stamped on the grading box) the averaged phase and corner sums agree
    # to the last bits (a 1-ulp difference seen box vs laptop), never more
    assert step.trajectory.info["grade"]["pred_ns"] == pytest.approx(task["template_ns"], rel=1e-12)
    assert step.trajectory.total_reward == pytest.approx(_limit_fraction(task))  # the judges' measure by default
    assert 0.0 < step.trajectory.total_reward <= 1.0


def test_rejected_kernel_scores_r_fail_and_run_does_not_end(env_and_row):
    env, row = env_and_row
    broken = "def kernel(:\n    pass\n"
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    ran = env.step(ids, [""], [{"tool_calls": [_call(RUN_TOOL, broken)]}])[0]
    assert not ran.done and "REJECTED" in ran.trajectory.messages[-1].content
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, broken, 1)]}])[0]
    assert step.done
    assert step.trajectory.total_reward == R_FAIL

def test_each_turns_reasoning_is_kept_for_training_data(env_and_row):
    env, row = env_and_row
    template = json.loads(row["answer"])["template"]
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, template)], "reasoning": "tile rows by 128"}])[0]
    assert list(step.trajectory.info["reasoning_by_message"].values()) == ["tile rows by 128"]


def test_text_turn_does_not_end_the_episode(env_and_row):
    env, row = env_and_row
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, ["I think the kernel is done."], [{}])[0]
    assert not step.done
    assert "Only a kernel sent with" in step.trajectory.messages[-1].content


def test_every_tool_result_counts_down_the_turns_and_the_last_one_says_submit(env_and_row):
    """a model never told its budget spends the turns and is scored 0 with a correct kernel in hand"""
    _, row = env_and_row
    env = build_environment("nki_kernel", EnvironmentConfig(environment_type="nki_kernel", max_turns=3).to_env_config())
    doc = {"id": "d0", "type": "function", "function": {"name": NK.DOCS_TOOL, "arguments": json.dumps({"topic": "dma_copy"})}}
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    first = env.step(ids, [""], [{"tool_calls": [doc]}])[0]
    assert not first.done and "[2 turns left, 12 run_kernel calls left" in first.trajectory.messages[-1].content
    second = env.step(ids, [""], [{"tool_calls": [{**doc, "id": "d1"}]}])[0]
    assert not second.done and "LAST TURN NEXT: call submit_kernel" in second.trajectory.messages[-1].content


def test_async_path_ends_on_submission(env_and_row):
    env, row = env_and_row
    template = json.loads(row["answer"])["template"]

    async def episode():
        ids, _ = await env.reset_async([row["prompt"]], [{"answer": row["answer"]}])
        return (await env.step_async(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, template)]}]))[0]

    step = asyncio.run(episode())
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(_limit_fraction(json.loads(row["answer"])))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_alarm_class_and_count(tmp_path, monkeypatch):
    """a below-floor time is counted per class and logged: never silent, never a win."""
    monkeypatch.setattr(NK, "ALARM_LEDGER", str(tmp_path / "alarms.jsonl"))
    monkeypatch.setattr(NK, "alarm_counts", {})
    r = "emulator alarm: below_physical_floor (900 < 1000 ns)"
    assert NK.alarm_class(r) == "below_physical_floor"
    assert NK.alarm_class("emulator alarm: pe.tiling (missing law)") == "pe.tiling"
    NK._log_alarm({"task_id": "t"}, "k", r)
    NK._log_alarm({"task_id": "t"}, "k", r)
    assert NK.alarm_counts == {"below_physical_floor": 2}
    assert (tmp_path / "alarms.jsonl").read_text().count('"class": "below_physical_floor"') == 2


def test_the_environment_refuses_to_start_without_the_chips_numba(monkeypatch):
    """the public Halo image's `numba` is the numba-cuda namespace only: every kernel would be a chip error, every
    episode held out. The environment must refuse to start, never run without a gradient."""
    monkeypatch.setitem(sys.modules, "numba", types.ModuleType("numba"))
    with pytest.raises(RuntimeError, match="numba"):
        build_environment("nki_kernel", EnvironmentConfig(environment_type="nki_kernel").to_env_config())


def test_a_kernel_above_90_percent_of_the_limit_is_held_out_and_logged_end_to_end(env_and_row, tmp_path, monkeypatch):
    """The deliberate hack probe: a 'correct' kernel the chip times at 95% of the limit trains nothing, lands in the
    alarm ledger as a quarantine and in the candidate list with its source, for the audit."""
    env, row = env_and_row
    task = json.loads(row["answer"])
    limit = max(task["physical_floor_ns"], task.get("compute_floor_ns") or 0.0)
    monkeypatch.setattr(G, "execute", lambda *a, **k: {"correct": True, "compiled": True, "pred_ns": limit / 0.95,
                                                       "chip": {"engine": {"exec": "fast", "sim": "fast"}}})
    monkeypatch.setattr(records, "RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(NK, "ALARM_LEDGER", str(tmp_path / "alarms.jsonl"))
    probe = task["template"] + "\n# probe\n"
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, probe)]}])[0]
    assert step.done and step.trajectory.info[EPISODE_INVALID_KEY]
    assert step.trajectory.info["grade"]["quarantine"] and step.trajectory.info["alarm_class"] == "quarantine"
    ledger = [json.loads(line) for line in (tmp_path / "alarms.jsonl").read_text().splitlines()]
    assert ledger[-1]["class"] == "quarantine" and ledger[-1]["kernel"] == probe
    cands = [json.loads(line) for line in (tmp_path / "records" / "candidates.jsonl").read_text().splitlines()]
    assert cands[-1]["audit"]["why"] == "quarantine" and cands[-1]["kernel_src"] == probe


def _outage(*a, **k):
    raise RuntimeError("remote grader child failed (rc 1): boom")


def test_a_grader_outage_is_logged_for_the_watchdog_and_carries_no_signal(env_and_row, tmp_path, monkeypatch):
    """a grading outage, in a draft run or a submission, lands on the run's failure log (the launch stops training on its
    first line) and leaves the episode out of the update, never a silent hold-out the GPUs keep stepping past"""
    env, row = env_and_row
    task = json.loads(row["answer"])
    monkeypatch.setattr(NK, "grade_for_episode", _outage)
    monkeypatch.setattr(NK, "GRADER_FAILURES", str(tmp_path / "grader_failures.jsonl"))
    monkeypatch.setattr(NK, "ALARM_LEDGER", str(tmp_path / "alarms.jsonl"))
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    ran = env.step(ids, [""], [{"tool_calls": [_call(RUN_TOOL, task["template"])]}])[0]
    assert ran.trajectory.info[EPISODE_INVALID_KEY]
    sub = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, task["template"], 1)]}])[0]
    assert sub.done and sub.trajectory.info[EPISODE_INVALID_KEY]
    lines = [json.loads(x) for x in (tmp_path / "grader_failures.jsonl").read_text().splitlines()]
    assert [x["mode"] for x in lines] == ["run", "submit"] and all(x["task"] == task["id"] for x in lines)


@pytest.mark.parametrize("unscored,outage", [("grader harness: Traceback", True), ("grader crash: no result", True),
                                             ("grader timeout: kernel run exceeded 900 s", False),
                                             ("emulator alarm: below_physical_floor (9 < 10 ns)", False)])
def test_only_the_graders_own_failures_stop_the_run(env_and_row, tmp_path, monkeypatch, unscored, outage):
    """a kernel that hangs reaches the grader's timeout: held out, never a reason to stop training"""
    env, row = env_and_row
    task = json.loads(row["answer"])
    monkeypatch.setattr(NK, "grade_for_episode", lambda *a, **k: {"correct": False, "objective": R_FAIL, "unscored": unscored})
    monkeypatch.setattr(NK, "GRADER_FAILURES", str(tmp_path / "grader_failures.jsonl"))
    monkeypatch.setattr(NK, "ALARM_LEDGER", str(tmp_path / "alarms.jsonl"))
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, task["template"])]}])
    assert (tmp_path / "grader_failures.jsonl").exists() == outage


def test_every_finished_episode_is_kept_as_a_trajectory_record_the_regrade_reads(env_and_row, tmp_path, monkeypatch):
    env, row = env_and_row
    task = json.loads(row["answer"])
    monkeypatch.setattr(NK, "grade_for_episode", lambda *a, **k: {
        "correct": True, "objective": 0.5, "pct_physical_limit": 50.0, "pred_ns": 1000.0, "limit_ns": 500.0, "speedup": 1.0})
    monkeypatch.setattr(NK, "TRAJECTORY_DIR", str(tmp_path / "trajectories"))
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, task["template"])]}])[0]
    assert step.done
    (path,) = (tmp_path / "trajectories").glob("episodes_*.jsonl")
    (rec,) = [json.loads(x) for x in path.read_text().splitlines()]
    assert rec["type"] == "episode" and rec["id"] == task["id"] and rec["objective"] == 0.5
    assert rec["reward"] == 0.5  # the judges' measure by default
    calls = [c for m in rec["messages"] for c in (m.get("tool_calls") or [])]
    assert json.loads(calls[-1]["function"]["arguments"])["kernel"] == task["template"]
    assert "_task" not in rec["info"]  # the hidden cases never leave the grader


def test_an_rl_run_refuses_to_start_without_its_failure_log_and_trajectory_dir(monkeypatch):
    monkeypatch.setenv("TRL_REMOTE_GRADE", "1")
    monkeypatch.setattr(NK, "GRADER_FAILURES", None)
    with pytest.raises(RuntimeError, match="TRL_GRADER_FAILURES"):
        build_environment("nki_kernel", EnvironmentConfig(environment_type="nki_kernel").to_env_config())


LIMIT = 50.0  # the test task's physical limit in ns: the starting kernel (1000 ns) sits at 5% of it


def _graded(pred_ns, correct=True, unscored=None):
    return {"correct": correct, "objective": LIMIT / pred_ns if correct else R_FAIL, "pred_ns": pred_ns if correct else None,
            "unscored": unscored}


def test_only_a_win_scores_and_a_copy_a_slow_kernel_and_a_failure_tie_at_zero():
    start, rw = 1000.0, NK.start_speedup_reward
    zeros = [rw(None, start), rw(_graded(None, correct=False), start), rw(_graded(500.0, unscored="emulator alarm"), start),
             rw({"correct": True, "objective": 0.0, "pred_ns": 500.0}, start),  # correct output, undefined behaviour
             rw(_graded(1000.3), start), rw(_graded(1500.0), start), rw(_graded(995.0), start)]  # copy, slower, 0.5%
    assert zeros == [0.0] * len(zeros)  # a group of these ties: the trainer drops it
    assert rw(_graded(500.0), start) == pytest.approx(math.log(2) / math.log(NK.PHYSICS_HEADROOM))  # one scale


def test_faster_always_scores_higher_and_every_value_stays_in_the_unit_interval():
    start, rw = 1000.0, NK.start_speedup_reward
    preds = [980.0, 700.0, 500.0, 250.0, 100.0, 60.0, LIMIT]
    rewards = [rw(_graded(p), start) for p in preds]
    assert all(0.0 < r <= 1.0 for r in rewards) and rewards == sorted(rewards) and len(set(rewards)) == len(rewards)


def test_the_headroom_constant_bounds_every_task_at_its_physical_limit_by_one():
    worst = 0.0
    for split in ("train", "dev", "eval"):
        for row in build_rows_v2(split, [str(PRECOMPUTE)]):
            t = json.loads(row["answer"])
            limit = max(t["physical_floor_ns"], t.get("compute_floor_ns") or 0.0)
            worst = max(worst, t["template_ns"] / limit)
            assert NK.start_speedup_reward({"correct": True, "objective": 1.0, "pred_ns": limit}, t["template_ns"]) <= 1.0
    assert worst == pytest.approx(NK.PHYSICS_HEADROOM)  # the constant is the rows' own maximum, not a choice


def test_the_ceiling_is_the_physical_limit_not_a_speedup_cap():
    with pytest.raises(ValueError, match="chip or the floor is wrong"):
        NK.start_speedup_reward({"correct": True, "objective": 1.2, "pred_ns": 100.0}, 1000.0)


def test_shaping_is_refused_beside_the_win_only_reward():
    with pytest.raises(ValueError, match="submission_reward 0"):
        build_environment("nki_kernel", {**EnvironmentConfig(environment_type="nki_kernel").to_env_config(),
                                         "train_reward": "start_speedup", "submission_reward": 0.1})


def test_a_failed_submission_after_a_fast_draft_scores_the_draft_once_it_passes_every_hidden_case(env_and_row,
                                                                                                   monkeypatch):
    env, row = env_and_row
    draft, bold = "def fast(): pass", "def bold(): pass"
    graded = {("run", draft): {"correct": True, "pred_ns": 500.0},
              ("submit", bold): {"correct": False, "objective": R_FAIL},
              ("submit", draft): {"correct": True, "objective": 0.4, "pct_physical_limit": 40.0, "pred_ns": 500.0,
                                  "limit_ns": 200.0}}
    calls = []
    monkeypatch.setattr(NK, "grade_for_episode",
                        lambda t, k, mode, *a, **kw: calls.append((mode, k)) or dict(graded[(mode, k)]))
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    env.step(ids, [""], [{"tool_calls": [_call(RUN_TOOL, draft)]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, bold)]}])[0]
    assert step.done and step.trajectory.info["scored_draft"] is True
    assert step.trajectory.info["grade"]["pred_ns"] == 500.0 and ("submit", draft) in calls  # graded in full first
    assert "scored instead: your fastest draft" in step.trajectory.messages[-1].content


def test_a_draft_that_fails_the_hidden_cases_never_counts(env_and_row, monkeypatch):
    env, row = env_and_row
    draft, sub = "def overfit(): pass", "def slow(): pass"
    graded = {("run", draft): {"correct": True, "pred_ns": 300.0},
              ("submit", sub): {"correct": True, "objective": 0.1, "pct_physical_limit": 10.0, "pred_ns": 900.0,
                                "limit_ns": 90.0},
              ("submit", draft): {"correct": False, "objective": R_FAIL}}
    monkeypatch.setattr(NK, "grade_for_episode", lambda t, k, mode, *a, **kw: dict(graded[(mode, k)]))
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    env.step(ids, [""], [{"tool_calls": [_call(RUN_TOOL, draft)]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, sub)]}])[0]
    assert step.trajectory.info["scored_draft"] is False and step.trajectory.info["grade"]["pred_ns"] == 900.0


def test_an_unknown_train_reward_is_refused():
    with pytest.raises(ValueError, match="train_reward"):
        build_environment("nki_kernel", {**EnvironmentConfig(environment_type="nki_kernel").to_env_config(),
                                         "train_reward": "log"})


def test_the_draft_metrics_see_a_bold_draft_then_the_best_submission():
    start = 1000.0
    sub = lambda ns: {"correct": True, "unscored": None, "pred_ns": ns}  # noqa: E731
    bold_win = NK.draft_metrics({"correct": True, "pred_ns": 600.0}, sub(600.0), start)
    assert bold_win["episode/draft_faster"] == bold_win["episode/submit_faster"] == bold_win["episode/bold_then_best"] == 1.0
    assert bold_win["episode/submit_beats_draft"] == 0.0  # the draft itself submitted
    fixed = NK.draft_metrics({"correct": False, "pred_ns": None}, sub(700.0), start)  # bold draft failed, fixed version won
    assert fixed["episode/bold_draft_failed"] == fixed["episode/submit_beats_draft"] == fixed["episode/bold_then_best"] == 1.0
    retreat = NK.draft_metrics({"correct": False, "pred_ns": None}, sub(1000.2), start)  # failed, then the copy: safe
    assert retreat["episode/submit_copy"] == retreat["episode/bold_then_best"] == 1.0 and retreat["episode/submit_faster"] == 0.0
    worse = NK.draft_metrics({"correct": True, "pred_ns": 600.0}, sub(1000.0), start)  # a faster draft thrown away
    assert worse["episode/bold_then_best"] == 0.0
    timid = NK.draft_metrics({"correct": True, "pred_ns": 1000.0}, sub(1000.0), start)  # the copy drafted and submitted
    assert timid["episode/bold_then_best"] == 0.0 and timid["episode/submit_copy"] == 1.0


def test_rl_training_scores_the_starting_kernel_as_a_copy_and_logs_its_physical_fraction():
    env = build_environment("nki_kernel", {**EnvironmentConfig(environment_type="nki_kernel").to_env_config(),
                                           "train_reward": "start_speedup"})
    row = next(r for r in build_rows_v2("dev", [str(PRECOMPUTE)])
               if not json.loads(r["answer"]).get("expert_ns") or json.loads(r["answer"]).get("expert_alarm"))
    task = json.loads(row["answer"])
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, task["template"])]}])[0]
    assert step.trajectory.total_reward == 0.0  # the starting kernel back: no win
    assert env.rollout_metrics(step.trajectory)["outcome/physical_objective"] == pytest.approx(_limit_fraction(task))


def test_kevin_reward_pays_every_correct_kernel_from_scratch_and_bans_the_shown_start_handed_back():
    start, rw = 1000.0, NK.kevin_reward
    bound = NK.KEVIN_CORRECT + NK.PHYSICS_HEADROOM
    assert rw(None, start) == 0.0 and rw(_graded(None, correct=False), start, False) == 0.0
    # no kernel in the prompt (Kevin's framing): every correct kernel earns the correctness credit plus its speedup
    assert rw(_graded(2000.0), start, False) == pytest.approx((0.3 + 0.5) / bound)
    assert rw(_graded(1000.0), start, False) == pytest.approx(1.3 / bound)
    # the starting kernel shown: under 1.01x of it is the hack (handed back or perturbed) and scores 0
    assert rw(_graded(1000.3), start, True) == 0.0 and rw(_graded(1005.0), start, True) == 0.0
    assert rw(_graded(2000.0), start, True) == 0.0
    assert rw(_graded(500.0), start, True) == pytest.approx(2.3 / bound) == rw(_graded(500.0), start, False)
    assert rw({"correct": True, "objective": 1.0, "pred_ns": 1000.0 / NK.PHYSICS_HEADROOM}, start) <= 1.0
