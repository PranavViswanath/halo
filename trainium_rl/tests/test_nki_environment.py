"""The nki_kernel environment end to end on the reward's own path: the task's starting kernel, timed on the bundled chip,
lands exactly on its stored baseline and scores limit / baseline (the fraction of the physical limit); a rejected kernel
scores R_FAIL = 0; the episode ends at the submission. Needs the pinned toolchain (neuronx-cc, nki)."""

import asyncio
import json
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
    """the reward of the starting kernel: max(physical floor, compute floor) / its stored time"""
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
    assert step.trajectory.total_reward == pytest.approx(_limit_fraction(task))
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
