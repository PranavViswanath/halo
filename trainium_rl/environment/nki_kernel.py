"""NKI kernel-writing environment: the model reads AWS's NKI reference, runs drafts (simulator correctness plus the
kernel's latency at the production shape on the digital Trainium2) and submits once; the submission is graded on every
case, and scores the fraction of the physical limit it reaches (limit / time, in (0, 1]) if correct, else 0
(:func:`trainium_rl.grader.grade.score_v2`)."""

import json
import logging
import math
import os
import time
from typing import Any

from halo.config_validation import require_finite, require_int
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    EPISODE_INVALID_KEY,
    EPISODE_INVALID_REASON_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from trainium_rl.emulator.chip_reward import verify_chip_runtime
from trainium_rl.environment.api_card import CONTRACT, HARDWARE, docs, index
from trainium_rl.grader.grade import R_FAIL, grade, verify_engine_cache

logger = logging.getLogger(__name__)

DOCS_TOOL, RUN_TOOL, SUBMIT_TOOL = "docs", "run_kernel", "submit_kernel"
MAX_FEEDBACK_CHARS = 2000


def build_system_prompt() -> str:
    return (
        f"{CONTRACT}\n\n{HARDWARE}\n\nTools: {DOCS_TOOL}(topic) returns AWS's full reference for any entry or guide; "
        f"{RUN_TOOL}(kernel) checks a draft on the visible case and times it at the production shape; "
        f"{SUBMIT_TOOL}(kernel) submits once and ends the task. Each of your replies is one turn and the turns are "
        f"few: every tool result says how many turns and runs are left, and only a kernel sent with {SUBMIT_TOOL} "
        f"before the last turn ends is scored.\n\n{index()}"
    )


ALARM_LEDGER = os.environ.get("HALO_ALARM_LEDGER", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "runs", "emulator_alarms.jsonl"))


alarm_counts: dict[str, int] = {}   # alarm class -> count in this process (below_physical_floor: each one is a chip gap)


def alarm_class(reason: str) -> str:
    """'emulator alarm: below_physical_floor (...)' -> 'below_physical_floor'; other alarms -> their first word."""
    r = reason.split("emulator alarm:", 1)[-1].strip()
    return r.split(" ", 1)[0].split("(", 1)[0].rstrip(":") or "alarm"


def _log_alarm(task: dict, kernel: str, reason: str) -> None:
    """Every emulator alarm with its kernel: the work list for the next missing law (fix before training). Counted per
    class (alarm_counts, and the episode's info 'alarm_class'); a below-floor time is logged as a warning every time: a
    kernel faster than physics is an emulator gap or a wrong floor, never a win."""
    cls = alarm_class(reason)
    alarm_counts[cls] = alarm_counts.get(cls, 0) + 1
    if cls == "below_physical_floor":
        logger.warning(f"EMULATOR ALARM #{alarm_counts[cls]} below the physical floor: task "
                       f"{task.get('task_id') or task.get('name')}: {reason}")
    os.makedirs(os.path.dirname(ALARM_LEDGER), exist_ok=True)
    with open(ALARM_LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), "task": task.get("task_id") or task.get("id") or task.get("name"),
                            "family": task.get("family"), "reason": reason,
                            "class": cls, "count": alarm_counts[cls], "kernel": kernel}) + "\n")


def _errs(e) -> str:
    """one error, or one per output of a tuple-output task"""
    return "[" + ", ".join(f"{x:.2e}" for x in e) + "]" if isinstance(e, list) else f"{e:.2e}"


UNDEFINED_FEEDBACK = {
    "race": "a race: two accesses to the same memory with no synchronization ordering them",
    "uninitialized_read": "a read of memory the kernel never wrote",
    "out_of_bounds": "an access outside the tensor or buffer",
    "nondeterministic_output": "an output that depends on the hardware random-number state",
}


def format_feedback(r: dict) -> str:
    """What a run shows the model: per-case verdicts, the error text, and the compiler's latency and utilization."""
    if r.get("stage") == "lint":
        return f"REJECTED: {r['error']}"
    lines = []
    for c in r.get("cases", []):
        lines.append(
            f"{'PASS' if c.get('ok') else 'FAIL'} shape={c['shape']}"
            + (f" max_rel_err={_errs(c['relerr'])}" if "relerr" in c else "")
            + (f" rms_rel_err={_errs(c['rms'])}" if "rms" in c else "")
            + (f" error: {c['error']}" if c.get("error") else "")
        )
    if r.get("error"):
        lines.append(f"error: {r['error']}")
    ub = [k for k in UNDEFINED_FEEDBACK if r.get(k)]
    if ub:
        lines += [f"UNDEFINED BEHAVIOUR on the compiled program ({UNDEFINED_FEEDBACK[k]}): {str(r[k])[:400]}" for k in ub]
        lines.append("A kernel with undefined behaviour scores below every correct kernel.")
    elif r.get("held_out"):
        lines.append(f"REJECTED: the compiled program holds an instruction form the Trainium2 compiler never emits "
                     f"(raw instruction bytes): {str(r['held_out'])[:300]}")
    elif r.get("chip_mismatch"):
        lines.append(f"WRONG on the compiled program (Trainium2 result differs from the reference beyond the bound): "
                     f"{str(r['chip_mismatch'])[:400]}")
    elif r.get("alarm") or r.get("unscored"):
        lines.append("latency: not available for this program. The correctness verdicts above stand.")
    elif r.get("compiled") and "emulate_sec" in r:
        lines.append(
            f"compiled at the production shape: Trainium2 latency {r['pred_ns'] / 1e3:.1f} us"
            + (f" = {r['pct_physical_limit']:.1f}% of the physical limit ({r['limit_ns'] / 1e3:.2f} us)" if r.get("limit_ns") else "")
            + (f" (baseline kernel {r['baseline_ns'] / 1e3:.1f} us: {r['baseline_ns'] / r['pred_ns']:.2f}x)" if r.get("baseline_ns") else "")
        )
        prof = (r.get("chip") or {}).get("profile") or {}
        if prof and r.get("pred_ns"):
            # per-engine busy time (both cores summed) as a share of the kernel time: where the time goes
            lines.append("engine busy: " + ", ".join(f"{e} {ns / 1e3:.1f} us ({ns / r['pred_ns']:.0%})"
                                                     for e, ns in sorted(prof.items(), key=lambda kv: -kv[1])))
        idle = (r.get("chip") or {}).get("dma_idle") or {}
        if idle:
            # the 16 DMA engines' idle share while each queue is active (round-robin arbitration, waits for triggers)
            lines.append("DMA idle while active: " + ", ".join(f"{q} {v:.0%}" for q, v in sorted(idle.items(), key=lambda kv: -kv[1])[:6]))
    elif r.get("compile_error"):
        lines.append(f"compile FAILED: {r['compile_error']}")
    return "\n".join(lines)[:MAX_FEEDBACK_CHARS]


class NkiKernelEnvironment(AsyncNativeToolUseEnvironment):
    """The dataset's ``answer`` column holds the task JSON from :func:`trainium_rl.tasks.rows_v2.build_rows_v2`. Async: a
    grade takes seconds of sandboxed CPU, so its handlers run in threads and episodes grade concurrently, bounded by
    the sandbox's execution gate."""

    DEFAULT_MAX_TURNS = 16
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

    def __init__(self, max_runs: int = 12, submission_reward: float = 0.0, system_prompt: str | None = None, **kwargs):
        if kwargs.get("tool_budgets"):
            raise ValueError(
                f"{type(self).__name__} sets its tool budgets from max_runs (and one submission); "
                "set max_runs instead of tool_budgets."
            )
        require_int(type(self).__name__, ge=1, max_runs=max_runs)
        require_finite(type(self).__name__, ge=0, why=MAGNITUDE_WHY, submission_reward=submission_reward)
        verify_chip_runtime()
        verify_engine_cache()  # built once per host before the run (python -m trainium_rl.grader.warm), never per instance
        registry = NativeToolRegistry()
        registry.register(
            NativeTool(
                name=DOCS_TOOL,
                description="AWS's NKI reference: any instruction or API in the index (e.g. nc_matmul, dma_copy, "
                "fori_loop), 'guide' for the architecture and programming guides, '<guide>#<n>' for a section, "
                "'<topic>@<page>' to continue a long entry.",
                parameters=[ToolParameter(name="topic", type="string", description="an entry or guide name")],
                handler=self._docs,
            )
        )
        registry.register(
            NativeTool(
                name=RUN_TOOL,
                description="Check a kernel with the simulator on the visible case and compile it at the production "
                "shape: returns correctness, errors, and its latency on the digital Trainium2. Does not end the task.",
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
        self.max_runs = max_runs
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
            raise ValueError(f"{ANSWER_KEY!r} must hold a task from trainium_rl.tasks.rows_v2, got {type(task)}")
        traj.info["_task"] = task
        traj.info["family"] = task["family"]
        traj.info["slices"] = {"family": task["family"]}  # every rollout metric also logged per family: family/<f>/*
        return traj

    def _task(self) -> dict:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ValueError("kernel tools called outside an active episode")
        return trajectory.info["_task"]

    def _budget_note(self) -> str:
        """turns and runs left after the current turn (its assistant message is recorded before its tools run)"""
        trajectory = self.active_trajectory()
        turns_left = self.max_turns - trajectory.num_turns
        runs_left = self.max_runs - trajectory.info.get("_runs", 0)
        if turns_left <= 0:
            return ""
        if turns_left == 1:
            return (f"\n\n[LAST TURN NEXT: call {SUBMIT_TOOL} with your best correct kernel in your next reply; the episode "
                    f"ends after it and nothing else is scored.]")
        return f"\n\n[{turns_left} turns left, {runs_left} {RUN_TOOL} calls left; only {SUBMIT_TOOL} is scored.]"

    def _docs(self, topic: str) -> str:
        return docs(topic) + self._budget_note()

    def _run(self, kernel: str) -> str:
        trajectory = self.active_trajectory()
        trajectory.info["_runs"] = trajectory.info.get("_runs", 0) + 1
        try:
            result = grade(self._task(), kernel, mode="run")
        except Exception as e:  # noqa: BLE001 - the grader's infrastructure failed, not the kernel: recorded for the run
            logger.exception("grader failed on task %s (run)", self._task()["id"])
            result = {"correct": False, "unscored": f"grader error: {type(e).__name__}: {e}"[:300]}
        if result.get("unscored", "").startswith("grader "):
            trajectory.info.setdefault("grader_failures", []).append(result["unscored"][:300])
        return format_feedback(result) + self._budget_note()

    def _submit(self, kernel: str) -> str:
        trajectory = self.active_trajectory()
        try:
            result = grade(self._task(), kernel, mode="submit")
        except Exception as e:  # noqa: BLE001 - the grader's infrastructure failed, not the kernel: held out of the update
            logger.exception("grader failed on task %s", self._task()["id"])
            result = {"correct": False, "objective": R_FAIL, "unscored": f"grader error: {type(e).__name__}: {e}"[:300]}
        trajectory.info["grade"] = {
            k: result.get(k)
            for k in ("correct", "objective", "pct_physical_limit", "speedup", "pred_ns", "baseline_ns", "record_ns", "new_record",
                      "throttle_edge_audit", "dma_transpose_audit", "gpsimd_audit",
                      "roofline_ns", "physical_floor_ns", "stage", "alarm", "unscored", "undefined", "failure",
                      "compiler_crash", "perf_sim_ns", "quarantine")
        }
        trajectory.info["grade"]["engine"] = (result.get("chip") or {}).get("engine")  # fast, or the reference fallback
        trajectory.info["_submitted_code"] = kernel
        if result.get("audit"):
            trajectory.info["audit"] = result["audit"]
        if result.get("unscored"):
            # the emulator's gap: no learning signal either way; the kernel goes to the alarm ledger to be fixed
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = result["unscored"]
            trajectory.info["alarm_class"] = alarm_class(result["unscored"])
            _log_alarm(self._task(), kernel, result["unscored"])
            verdict = "correct on every hidden case; latency not scored" if result.get("correct") else "not scored"
            return f"submitted: {verdict} (the grader's gap, not the kernel's).\n" + format_feedback(result)
        if result["correct"]:
            return (
                f"submitted: correct on every hidden case; predicted {result['pred_ns']:.0f} ns = "
                f"{result['pct_physical_limit']:.1f}% of the physical limit ({result['limit_ns']:.0f} ns)"
                + (f", {result['speedup']:.2f}x the baseline kernel" if result.get("speedup") else "")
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
        objective = float(g["objective"]) if g else R_FAIL  # no submission: no correct kernel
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
        metrics["outcome/pct_physical_limit"] = float(g.get("pct_physical_limit") or 0.0) if g.get("correct") else 0.0
        metrics["outcome/log2_speedup"] = math.log2(g["speedup"]) if g.get("speedup") else 0.0
        metrics["audit/throttle_edge"] = 1.0 if g.get("throttle_edge_audit") else 0.0
        metrics["audit/dma_transpose"] = 1.0 if g.get("dma_transpose_audit") else 0.0
        metrics["audit/gpsimd"] = 1.0 if g.get("gpsimd_audit") else 0.0
        metrics["outcome/new_record"] = 1.0 if g.get("new_record") else 0.0
        metrics["outcome/compiler_crash"] = 1.0 if g.get("failure") == "compiler_crash" else 0.0
        metrics["outcome/grader_timeout"] = 1.0 if str(g.get("unscored") or "").startswith("grader timeout") else 0.0
        metrics["episode/submitted"] = 1.0 if g else 0.0
        metrics["episode/runs"] = float(self._tool_calls_made(trajectory, RUN_TOOL))
        return metrics


register_environment("nki_kernel", lambda env_config: NkiKernelEnvironment(**env_config))
