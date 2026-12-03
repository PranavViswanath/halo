"""NKI kernel-writing environment: the model reads API docs, runs drafts on the task's example (simulator correctness
plus the compiler's predicted Trainium2 latency) and submits once; the submission is graded on hidden shapes and value
regimes, and scores 0, or 0.6 to 1.0 by predicted latency from the naive kernel toward the roofline
(:func:`trainium_rl.grader.grade.score`)."""

import json
from typing import Any

from halo.config_validation import require_finite, require_int
from halo.environments.episodes.episode_keys import ANSWER_KEY, COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from trainium_rl.environment.api_card import CONTRACT, HARDWARE, SECTIONS, docs
from trainium_rl.grader.grade import grade

DOCS_TOOL, RUN_TOOL, SUBMIT_TOOL = "docs", "run_kernel", "submit_kernel"
MAX_FEEDBACK_CHARS = 2000


def build_system_prompt() -> str:
    return (
        f"{CONTRACT}\n\n{HARDWARE}\n\nTools: {DOCS_TOOL}(topic) reads an API section; {RUN_TOOL}(kernel) simulates "
        f"and compiles a draft on the example inputs; {SUBMIT_TOOL}(kernel) submits once and ends the task. "
        f"Run drafts before submitting."
    )


def format_feedback(r: dict) -> str:
    """What a run shows the model: per-case verdicts, the error text, and the compiler's latency and utilization."""
    if r.get("stage") == "lint":
        return f"REJECTED: {r['error']}"
    lines = []
    for c in r.get("cases", []):
        lines.append(
            f"{'PASS' if c.get('ok') else 'FAIL'} shape={c['shape']}"
            + (f" max_rel_err={c['relerr']:.2e}" if "relerr" in c else "")
            + (f" error: {c['error']}" if c.get("error") else "")
        )
    if r.get("error"):
        lines.append(f"error: {r['error']}")
    if r.get("compiled"):
        lines.append(
            f"compiled: predicted latency {r['pred_ns']:.0f} ns"
            + (f" (naive kernel: {r['naive_ns']:.0f} ns)" if r.get("naive_ns") else "")
            + f"; engine utilization % {r.get('util')}"
        )
    elif r.get("compile_error"):
        lines.append(f"compile FAILED: {r['compile_error']}")
    return "\n".join(lines)[:MAX_FEEDBACK_CHARS]


class NkiKernelEnvironment(AsyncNativeToolUseEnvironment):
    """The dataset's ``answer`` column holds the task JSON from :func:`trainium_rl.tasks.generate.generate`. Async: a
    grade takes seconds of sandboxed CPU, so its handlers run in threads and episodes grade concurrently, bounded by
    the sandbox's execution gate."""

    DEFAULT_MAX_TURNS = 8
    SHAPING_COMPONENTS = ("submission",)
    requires_answer = True
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    LENGTH_CUTOFF_NUDGE = (
        f"Your previous turn was cut off before you made a tool call, so nothing was recorded, and only a kernel sent "
        f"with {SUBMIT_TOOL} is graded. Make your tool call now with the best kernel you have."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE = (
        f"Your previous turn reached its length limit while writing a tool call, so the call was not run. Make the "
        f"call again, keeping your reasoning out of the kernel's comments; only a kernel sent with {SUBMIT_TOOL} is "
        f"graded."
    )
    LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = LENGTH_CUTOFF_IN_CALL_NUDGE
    EMPTY_TURN_NUDGE = (
        f"Your previous turn ended without a tool call (one written inside your reasoning is not run), so nothing was "
        f"recorded, and only a kernel sent with {SUBMIT_TOOL} is graded. Make your tool call now."
    )
    EMPTY_TURN_NUDGE_NO_REASONING = (
        f"Your previous turn ended without a tool call, so nothing was recorded, and only a kernel sent with "
        f"{SUBMIT_TOOL} is graded. Make your tool call now."
    )

    # A turn of text alone is not a submission: the episode goes on, nudged to act, within max_turns.
    TEXT_TURN_NUDGE = (
        f"Your turn made no tool call, so nothing ran and nothing was submitted. Only a kernel sent with {SUBMIT_TOOL} "
        f"is graded: make your next tool call."
    )

    def __init__(self, max_runs: int = 5, submission_reward: float = 0.0, system_prompt: str | None = None, **kwargs):
        if kwargs.get("tool_budgets"):
            raise ValueError(
                f"{type(self).__name__} sets its tool budgets from max_runs (and one submission); "
                "set max_runs instead of tool_budgets."
            )
        require_int(type(self).__name__, ge=1, max_runs=max_runs)
        require_finite(type(self).__name__, ge=0, why=MAGNITUDE_WHY, submission_reward=submission_reward)
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name=DOCS_TOOL,
                description=f"Read an NKI API section. Topics: {', '.join(SECTIONS)}.",
                parameters=[
                    ToolParameter(
                        name="topic", type="string", description="one of the listed topics", enum=list(SECTIONS)
                    )
                ],
                handler=docs,
            )
        )
        registry.register(
            NativeTool(
                name=RUN_TOOL,
                description="Simulate a kernel on the example inputs and compile it for Trainium2: returns correctness, "
                "errors, and the compiler's predicted latency in ns. Does not end the task.",
                parameters=[ToolParameter(name="kernel", type="string", description="the full kernel source")],
                handler=self._run,
            )
        )
        registry.register(
            NativeTool(
                name=SUBMIT_TOOL,
                description="Submit the final kernel; it is graded on hidden shapes and value ranges. Ends the task.",
                parameters=[ToolParameter(name="kernel", type="string", description="the full kernel source")],
                handler=self._submit,
            )
        )
        self.submission_reward = submission_reward
        super().__init__(
            tool_registry=registry,
            system_prompt=system_prompt or build_system_prompt(),
            tool_budgets={RUN_TOOL: max_runs, SUBMIT_TOOL: 1},
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        answer = (context or {}).get(ANSWER_KEY)
        task = json.loads(answer) if isinstance(answer, str) else answer
        if not isinstance(task, dict) or "cases" not in task:
            raise ValueError(f"{ANSWER_KEY!r} must hold a task from trainium_rl.tasks.generate, got {type(task)}")
        traj.info["_task"] = task
        traj.info["family"] = task["family"]
        return traj

    def _task(self) -> dict:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ValueError("kernel tools called outside an active episode")
        return trajectory.info["_task"]

    def _run(self, kernel: str) -> str:
        return format_feedback(grade(self._task(), kernel, mode="run"))

    def _submit(self, kernel: str) -> str:
        trajectory = self.active_trajectory()
        result = grade(self._task(), kernel, mode="submit")
        trajectory.info["grade"] = {
            k: result.get(k)
            for k in ("correct", "objective", "s", "pct_roofline", "pred_ns", "naive_ns", "roofline_ns", "stage")
        }
        trajectory.info["_submitted_code"] = kernel
        if result["correct"]:
            return (
                f"submitted: correct on every hidden case; predicted {result['pred_ns']:.0f} ns, "
                f"{100 * result['pct_roofline']:.1f}% of roofline"
            )
        return "submitted: incorrect.\n" + format_feedback(result)

    @staticmethod
    def _end_on_submission(outcome: StepOutcome) -> StepOutcome:
        if not outcome.done and "grade" in outcome.trajectory.info:
            outcome.trajectory.info[COMPLETED_KEY] = True
            return outcome._replace(done=True)
        return outcome

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        return self._end_on_submission(super()._step_single(trajectory, action, context))

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        return self._end_on_submission(await super()._step_single_async(trajectory, action, context))

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        ended = last_turn or trajectory.num_turns >= self.max_turns
        if not ended:
            trajectory.add_message(Message.user(self.TEXT_TURN_NUDGE))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=ended, truncated=ended, info={})

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        # Saved trajectories leave assistant CoT out; the SFT and expert-iteration data need each turn's reasoning.
        trajectory.info["reasoning_by_message"] = {
            str(i): m.thinking for i, m in enumerate(trajectory.messages) if m.role == "assistant" and m.thinking
        }
        g = trajectory.info.get("grade")
        objective = float(g["objective"]) if g else 0.0
        return EpisodeGrade(objective, {"submission": self.submission_reward if g else 0.0})

    def _final_answer(self, trajectory: Trajectory) -> str | None:
        code = trajectory.info.get("_submitted_code")
        return None if code is None else f"```python\n{code}\n```"

    def _scoring_reference(self, trajectory: Trajectory) -> None:
        """The hidden cases are the grader's payload, never a reference a judge reads."""
        return None

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        g = trajectory.info.get("grade") or {}
        metrics[SOLVE_RATE_KEY] = 1.0 if g.get("correct") else 0.0  # the eval's success verdict: correct
        metrics["outcome/speed_score"] = float(g.get("s") or 0.0)
        metrics["outcome/pct_roofline"] = float(g.get("pct_roofline") or 0.0)
        metrics["episode/submitted"] = 1.0 if g else 0.0
        metrics["episode/runs"] = float(self._tool_calls_made(trajectory, RUN_TOOL))
        return metrics


register_environment("nki_kernel", lambda env_config: NkiKernelEnvironment(**env_config))
