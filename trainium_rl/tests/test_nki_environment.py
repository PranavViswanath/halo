"""The nki_kernel environment end to end on CPU: a correct naive kernel scores the 0.6 floor, a wrong one 0, a
never-submitted episode 0, and the episode ends at the submission. Needs nki (run in the halo-nki image)."""

import asyncio
import json

import pytest

import trainium_rl.environment.nki_kernel  # noqa: F401  registers nki_kernel
from halo.configs.grpo_environmental import EnvironmentConfig
from halo.environments.registry import build_environment
from trainium_rl.environment.nki_kernel import RUN_TOOL, SUBMIT_TOOL
from trainium_rl.tasks.dataset import build_rows

pytestmark = pytest.mark.cpu


def _call(name: str, kernel: str, i: int = 0) -> dict:
    return {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": json.dumps({"kernel": kernel})}}


@pytest.fixture(scope="module")
def env_and_row():
    env = build_environment("nki_kernel", EnvironmentConfig(environment_type="nki_kernel").to_env_config())
    # More than one 128-row tile, so a kernel that handles only the first tile is wrong on the visible case.
    row = next(
        r
        for r in build_rows("dev", 60, "optimize")
        if r["family"] == "ew_binary" and json.loads(r["answer"])["cases"][0]["dims"]["M"] > 128
    )
    return env, row


def test_naive_kernel_scores_the_correctness_floor(env_and_row):
    env, row = env_and_row
    template = json.loads(row["answer"])["template"]
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, template)]}])[0]
    assert step.done
    assert step.trajectory.total_reward == pytest.approx(0.6)
    assert env.rollout_metrics(step.trajectory)["outcome/solve_rate"] == 1.0  # read after settlement drops _ keys


def test_wrong_kernel_scores_zero_and_run_does_not_end(env_and_row):
    env, row = env_and_row
    wrong = json.loads(row["answer"])["template"].replace("nl.affine_range(M // 128)", "nl.affine_range(1)")
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"]}])
    ran = env.step(ids, [""], [{"tool_calls": [_call(RUN_TOOL, wrong)]}])[0]
    assert not ran.done and "FAIL" in ran.trajectory.messages[-1].content
    step = env.step(ids, [""], [{"tool_calls": [_call(SUBMIT_TOOL, wrong, 1)]}])[0]
    assert step.done
    assert step.trajectory.total_reward == 0.0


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
