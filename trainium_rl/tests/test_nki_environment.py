"""The nki_kernel environment end to end on the reward's own path: the task's starting kernel, timed on the bundled chip,
lands exactly on its stored baseline and scores log2(baseline / time) = 0; a rejected kernel scores R_FAIL; the episode
ends at the submission. Needs the pinned toolchain (neuronx-cc, nki)."""

import asyncio
import json

import pytest

import trainium_rl.environment.nki_kernel  # noqa: F401  registers nki_kernel
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from trainium_rl.environment.nki_kernel import RUN_TOOL, SUBMIT_TOOL
from trainium_rl.grader.grade import R_FAIL
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, build_rows_v2

pytestmark = pytest.mark.cpu


def _call(name: str, kernel: str, i: int = 0) -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps({"kernel": kernel})}}


@pytest.fixture(scope="module")
def env_and_row():
    env = build_environment("nki_kernel", EnvironmentConfig(environment_type="nki_kernel").to_env_config())
    # a task whose baseline is its own starting kernel (no timed expert), so submitting the template scores exactly 0
    row = next(r for r in build_rows_v2("dev", [str(PRECOMPUTE)])
               if not json.loads(r["answer"]).get("expert_ns") or json.loads(r["answer"]).get("expert_alarm"))
    return env, row


def test_starting_kernel_lands_on_its_baseline(env_and_row):
    env, row = env_and_row
    task = json.loads(row["answer"])
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, task["template"])]}])[0]
    assert step.done
    assert step.trajectory.info["grade"]["pred_ns"] == task["template_ns"]  # the chip is deterministic, bit for bit
    assert step.trajectory.total_reward == 0.0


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


def test_async_path_ends_on_submission(env_and_row):
    env, row = env_and_row
    template = json.loads(row["answer"])["template"]

    async def episode():
        ids, _ = await env.reset_async([row["prompt"]], [{"answer": row["answer"]}])
        return (await env.step_async(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, template)]}]))[0]

    step = asyncio.run(episode())
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(0.6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
