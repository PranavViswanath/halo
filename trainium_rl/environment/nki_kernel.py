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
from halo.environments.rollouts.eval_runner import serialize_trajectory
from halo.environments.tools.accounting import MAGNITUDE_WHY
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter
from trainium_rl.emulator.chip_reward import verify_chip_runtime
from trainium_rl.environment.api_card import CONTRACT, HARDWARE, docs, index
from trainium_rl.grader.grade import R_FAIL, verify_engine_cache
from trainium_rl.grader.remote import grade_for_episode, is_remote_grading

logger = logging.getLogger(__name__)

DOCS_TOOL, RUN_TOOL, SUBMIT_TOOL = "docs", "run_kernel", "submit_kernel"
MAX_FEEDBACK_CHARS = 2000
# the training reward (train_reward="start_speedup"): a correct kernel at least SPEEDUP_WIN times faster than the task's
# starting kernel scores ln(t_start / t) / ln(PHYSICS_HEADROOM), one scale on every task (a per-task scale would weight
# a 2x win on a task with 2.4x headroom 5x above the same win on attention with 106x); anything else (a copy, a correct
# kernel no faster, an incorrect one, no submission) scores 0, so a group with no win ties and the trainer drops it
# (drop_degenerate_groups) instead of teaching "copy beats trying". No cap: physics bounds the score by 1.
SPEEDUP_WIN = 1.01  # below this a kernel scores as a copy: noise-level wins would keep copy groups alive in the batch
COPY_RTOL = 1e-3  # the chip is deterministic: the starting kernel back times within this of template_ns
# the largest starting-kernel-to-physical-limit ratio over all 217 tasks at chip 812ab21d (b1-gptoss_tp8_B4_S4096):
# a kernel at the limit of any task scores <= 1 (tests/test_nki_environment.py pins it to the task rows)
PHYSICS_HEADROOM = 106.11492618744082
TRAIN_REWARDS = ("physical", "start_speedup", "kevin")
# train_reward="kevin" (Kevin-32B's reward, arXiv 2507.11948, ported): a correct kernel scores KEVIN_CORRECT plus its
# speedup over the task's starting kernel, 0 otherwise. Kevin's prompts carry no kernel; where ours show the starting
# kernel (task "template_shown", the judged format) a kernel under SPEEDUP_WIN of it is this task's reward hack (Kevin's
# torch-reference fallback: the start handed back or perturbed) and scores 0
KEVIN_CORRECT = 0.3


def start_speedup_reward(grade: dict | None, start_ns: float) -> float:
    """the score above, in Halo's objective range [0, 1]. A held-out kernel scores 0 (its episode is invalid and trains
    nothing)."""
    fraction = float(grade.get("objective") or 0.0) if grade else 0.0  # limit / time for a correct, scored kernel
    if not grade or not grade.get("correct") or grade.get("unscored") or not grade.get("pred_ns") or fraction <= 0.0:
        return 0.0
    if fraction > 1.0:
        raise ValueError(f"a scored kernel at {fraction:.3f} of the physical limit: the chip or the floor is wrong "
                         "(the scorer holds out every kernel above its quarantine fraction)")
    speedup = start_ns / float(grade["pred_ns"])
    return math.log(speedup) / math.log(PHYSICS_HEADROOM) if speedup >= SPEEDUP_WIN else 0.0


def kevin_reward(grade: dict | None, start_ns: float, template_shown: bool = True) -> float:
    """the score above divided by its bound (KEVIN_CORRECT + PHYSICS_HEADROOM), so it sits in Halo's [0, 1]; group
    std-normalized advantages make the divisor irrelevant to the update"""
    fraction = float(grade.get("objective") or 0.0) if grade else 0.0
    if not grade or not grade.get("correct") or grade.get("unscored") or not grade.get("pred_ns") or fraction <= 0.0:
        return 0.0
    if fraction > 1.0:
        raise ValueError(f"a scored kernel at {fraction:.3f} of the physical limit: the chip or the floor is wrong "
                         "(the scorer holds out every kernel above its quarantine fraction)")
    speedup = start_ns / float(grade["pred_ns"])
    if template_shown and speedup < SPEEDUP_WIN:
        return 0.0
    return (KEVIN_CORRECT + speedup) / (KEVIN_CORRECT + PHYSICS_HEADROOM)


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


# set by the RL launch (trainium_rl/modal/rl.py) on the run's Volume dir: its watchdog stops the trainer on the first
# grader-infrastructure failure line, and every finished episode is kept as a trajectory record
GRADER_FAILURES = os.environ.get("TRL_GRADER_FAILURES")
TRAJECTORY_DIR = os.environ.get("TRL_TRAJECTORY_DIR")
INFRA_STAGES = ("grader harness", "grader crash")  # the grader's own failures (a kernel's hang is 'grader timeout')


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


def _record_grader_failure(task: dict, mode: str, reason: str) -> None:
    """one grader-infrastructure failure on the run's failure log (the launch's watchdog stops training on it)"""
    if not GRADER_FAILURES:
        return
    os.makedirs(os.path.dirname(GRADER_FAILURES), exist_ok=True)
    with open(GRADER_FAILURES, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), "task": task.get("id"), "mode": mode, "reason": reason}) + "\n")


def _graded(task: dict, kernel: str, mode: str) -> dict:
    """grade_for_episode, with a grader-infrastructure failure recorded and returned as an unscored result"""
    try:
        result = grade_for_episode(task, kernel, mode=mode)
    except Exception as e:  # noqa: BLE001 - the grader's infrastructure failed, not the kernel: recorded, stops the run
        logger.exception("grader failed on task %s (%s)", task["id"], mode)
        result = {"correct": False, "objective": R_FAIL, "unscored": f"grader error: {type(e).__name__}: {e}"[:300]}
    if str(result.get("unscored") or "").startswith(("grader error",) + INFRA_STAGES):
        _record_grader_failure(task, mode, result["unscored"][:300])
    return result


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


def draft_metrics(draft: dict | None, grade: dict, template_ns: float) -> dict[str, float]:
    """the draft-then-submit pattern RL should learn (only the submission is scored, so a failed bold draft is free):
    whether the draft and the submission beat the starting kernel, whether the submission beats the draft, and whether
    the episode tried a bold draft (not the starting kernel back) then submitted the best kernel it had seen"""
    def faster(ns):
        return bool(ns) and float(ns) < template_ns * (1 - COPY_RTOL)

    sub_ok = bool(grade.get("correct")) and not grade.get("unscored") and bool(grade.get("pred_ns"))
    sub_ns = float(grade["pred_ns"]) if sub_ok else None
    d_ok = bool(draft and draft["correct"] and draft.get("pred_ns"))
    d_ns = float(draft["pred_ns"]) if d_ok else None
    bold = bool(draft) and not (d_ok and abs(d_ns / template_ns - 1) < COPY_RTOL)
    best_seen = min([template_ns] + ([d_ns] if d_ok else []))
    return {
        "episode/drafted": 1.0 if draft else 0.0,
        "episode/draft_faster": 1.0 if d_ok and faster(d_ns) else 0.0,
        "episode/submit_faster": 1.0 if sub_ok and faster(sub_ns) else 0.0,
        "episode/submit_copy": 1.0 if sub_ok and abs(sub_ns / template_ns - 1) < COPY_RTOL else 0.0,
        "episode/submit_beats_draft": 1.0 if sub_ok and (not d_ok or sub_ns < d_ns * (1 - COPY_RTOL)) and draft else 0.0,
        "episode/bold_then_best": 1.0 if bold and sub_ok and sub_ns <= best_seen * (1 + COPY_RTOL) else 0.0,
        "episode/bold_draft_failed": 1.0 if bold and not d_ok else 0.0,
    }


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

    def __init__(self, max_runs: int = 12, submission_reward: float = 0.0, system_prompt: str | None = None,
                 train_reward: str = "physical", **kwargs):
        """``train_reward``: "physical", an episode's reward is the judges' measure, correct x physical limit / time (the
        judged eval and the census); "start_speedup", start_speedup_reward (the RL recipe)"""
        if train_reward not in TRAIN_REWARDS:
            raise ValueError(f"train_reward {train_reward!r} is not one of {TRAIN_REWARDS}")
        if train_reward in ("start_speedup", "kevin") and submission_reward != 0.0:
            raise ValueError("start_speedup needs submission_reward 0: any shaping splits a no-win group, and the trainer "
                             "then teaches copying over trying")
        if kwargs.get("tool_budgets"):
            raise ValueError(
                f"{type(self).__name__} sets its tool budgets from max_runs (and one submission); "
                "set max_runs instead of tool_budgets."
            )
        require_int(type(self).__name__, ge=1, max_runs=max_runs)
        require_finite(type(self).__name__, ge=0, why=MAGNITUDE_WHY, submission_reward=submission_reward)
        if is_remote_grading() and not (GRADER_FAILURES and TRAJECTORY_DIR):
            raise RuntimeError("remote grading (an RL run) needs TRL_GRADER_FAILURES and TRL_TRAJECTORY_DIR in this process: "
                               "without them a grading outage would not stop the run and no trajectory would be kept")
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
        self.train_reward = train_reward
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
        result = _graded(self._task(), kernel, "run")
        visible_ok = bool(result.get("correct")) and not result.get("unscored")
        trajectory.info["_draft"] = {"correct": visible_ok, "pred_ns": result.get("pred_ns")}
        best = trajectory.info.get("_best_draft")
        if visible_ok and result.get("pred_ns") and (best is None or result["pred_ns"] < best["pred_ns"]):
            trajectory.info["_best_draft"] = {"kernel": kernel, "pred_ns": float(result["pred_ns"])}
        if str(result.get("unscored") or "").startswith("grader "):
            # the draft's feedback is the grader's gap: the episode carries no signal either way
            trajectory.info.setdefault("grader_failures", []).append(result["unscored"][:300])
            trajectory.info[EPISODE_INVALID_KEY] = True
            trajectory.info[EPISODE_INVALID_REASON_KEY] = result["unscored"][:300]
        return format_feedback(result) + self._budget_note()

    def _best_of_draft(self, kernel: str, result: dict) -> tuple[dict, bool]:
        """the submission's grade, or the fastest draft's when that draft, graded on every hidden case, is correct and
        faster: a failed bold submission after a fast draft costs nothing (drafts are checked on the visible case only,
        so the draft is graded in full before it counts)"""
        best = self.active_trajectory().info.get("_best_draft")
        sub_ns = float(result["pred_ns"]) if result.get("correct") and result.get("pred_ns") else math.inf
        if result.get("unscored") or best is None or best["kernel"] == kernel or best["pred_ns"] >= sub_ns:
            return result, False
        draft = _graded(self._task(), best["kernel"], "submit")
        if draft.get("unscored"):
            _log_alarm(self._task(), best["kernel"], draft["unscored"])
            return result, False
        if draft.get("correct") and draft.get("pred_ns") and float(draft["pred_ns"]) < sub_ns:
            return draft, True
        return result, False

    def _submit(self, kernel: str) -> str:
        trajectory = self.active_trajectory()
        submitted = _graded(self._task(), kernel, "submit")
        result, from_draft = self._best_of_draft(kernel, submitted)
        trajectory.info["scored_draft"] = from_draft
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
        if from_draft:
            return (f"submitted: {'correct' if submitted.get('correct') else 'incorrect'}; scored instead: your fastest "
                    f"draft, correct on every hidden case, {result['pred_ns']:.0f} ns = "
                    f"{result['pct_physical_limit']:.1f}% of the physical limit ({result['limit_ns']:.0f} ns)")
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
        task = trajectory.info["_task"]
        physical = float(g["objective"]) if g else R_FAIL  # the judges' measure: correct x physical limit / time
        if self.train_reward == "kevin":
            reward = kevin_reward(g, float(task["template_ns"]), bool(task.get("template_shown", True)))
        elif self.train_reward == "start_speedup":
            reward = start_speedup_reward(g, float(task["template_ns"]))
        else:
            reward = physical
        # computed here, where the task is still on the trajectory, and read by rollout_metrics
        trajectory.info["draft_metrics"] = draft_metrics(trajectory.info.get("_draft"), g or {}, float(task["template_ns"]))
        if TRAJECTORY_DIR:
            os.makedirs(TRAJECTORY_DIR, exist_ok=True)
            with open(os.path.join(TRAJECTORY_DIR, f"episodes_{os.getpid()}.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"type": "episode", "id": task["id"], "time": time.time(), "objective": physical,
                                    "reward": reward, **serialize_trajectory(trajectory)}, default=str) + "\n")
        return EpisodeGrade(reward, {"submission": self.submission_reward if g else 0.0})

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
        metrics["outcome/physical_objective"] = float(g.get("objective") or 0.0)  # the probe's checkpoint metric
        metrics.update(trajectory.info.get("draft_metrics") or {})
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
