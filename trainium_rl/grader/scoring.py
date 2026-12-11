"""The halo-free half of the grader: the G0 lint, the v2 reward from a run_kernel result (score_v2: correct x floor / time) and the v2 grading
flow over any executor (grade_v2), importable without torch so a host that has only the NKI toolchain (expert
iteration, family validation) grades exactly as the environment does."""

import ast
import json
import os

from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.grader import records

FORBIDDEN_NAMES = {
    "exec",
    "eval",
    "open",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "isinstance",
    "type",
    "hasattr",
    "__builtins__",
}
ALLOWED_IMPORTS = {"nki", "numpy", "math"}
TIMEOUT_V2_S = {"run": 300, "submit": 900}  # floors; each task scales them by its template's own grading time
TIMEOUT_SCALE = 3.0  # a variant may take this many times its template's grading seconds (p99 template 299 s, max 707 s)
TIMEOUT_COMPILE_S = 120  # a new kernel compiles at the production shape; the stored template time hit the compile cache
# Reward (10 Dec): R = correct x limit / t, the fraction of the physical limit the kernel reaches on the digital Trainium2.
# limit = max(physical floor: the bytes at HBM bandwidth or the shortest dependent DMA chain, whichever is longer,
# compute floor: the engine roofline from the task's math, i.e. its matmul FLOPs at TensorE's rate for its dtype, its
# transcendentals and its off-TensorE element work, tasks.v2.floor_terms_s); a kernel beating the roofline is held out
# for audit (quarantine) at 1; a correct kernel scores in
# (0, 1], so every failure (incorrect on the simulator or on the compiled program, uncompiled, lint, timeout, a race, an
# uninitialized read, an out-of-bounds access, no submission) scores R_FAIL = 0, below every correct kernel. A time below
# the floor is an emulator alarm: held out (unscored), counted, never a reward. Nothing human in it: no baseline, cap,
# record bonus or shaping; the baseline and the task's record are kept for reporting and the candidate audit only.
# Halo's EpisodeGrade takes objectives in [0, 1]; group advantages: TRLOO.
R_FAIL = 0.0
LARGE_SPEEDUP = 2.0  # speedup over the baseline kernel at which a submission is audited even when it is not a record
# The two places the chip is least certain (10 Dec sign-off): a rewarded kernel is flagged for audit (the reward is unchanged)
# when its PE runs throttled windows at utilization 0.45-0.6 (throttle.release: the release edge sits there and silicon's
# rule is a bracket in the next chip version), or when DMA-transpose pricing (dma.transpose_rate, a bracket) carries more
# than DMA_TRANSPOSE_AUDIT of its time.
THROTTLE_EDGE = (0.45, 0.60)
EDGE_WIN = 0.10  # the edge flag needs a win to audit: a record, or more than this fraction faster than the template
# A correct kernel above this fraction of the physical limit is held out (unscored) and queued for audit: gpt-oss is a
# documented NKI checker exploiter (AccelOpt), and the chip's least certain mechanisms (throttle edge, DMA transposes) can
# make a kernel look faster than silicon. Where AWS's own kernel already comes near it (up to 0.88 of the limit), the line
# sits QUARANTINE_EXPERT_MARGIN above AWS's fraction, at most QUARANTINE_CAP, so beating AWS is rewarded, not held out.
# An audited kernel moves the task's verified record; the quarantine never zeroes it.
QUARANTINE_FRACTION = 0.9
QUARANTINE_EXPERT_MARGIN = 1.1
QUARANTINE_CAP = 0.98
DMA_TRANSPOSE_AUDIT = 0.2
UNDEFINED_KEYS = ("race", "uninitialized_read", "out_of_bounds", "nondeterministic_output")
# GpSimd compute is priced by brackets transferred from NeuronCore-v2 (no trn2 source states its rate): a kernel that puts more
# of its engine time on GpSimd than any baseline or expert kernel did is flagged for audit (threshold from the lock baselines)
GPSIMD_AUDIT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "emulator", "gpsimd_audit.json")


def _is_local_store(node: ast.AST) -> bool:
    """Subscript stores into a tensor view (out[i] = ...) are kernel code; attribute stores never are."""
    return isinstance(node, ast.Subscript)


def lint(src: str) -> str | None:
    """G0: None if the source passes, else the reason. Static only; the compile gate catches what tracing rejects."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    kernels = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel"]
    if not kernels:
        return "define a top-level function named `kernel` decorated with @nki.jit"
    if not any(ast.unparse(d).endswith("jit") for d in kernels[0].decorator_list):
        return "`kernel` must be decorated with @nki.jit"
    for stmt in tree.body:
        if (
            not isinstance(stmt, (ast.Import, ast.ImportFrom, ast.FunctionDef))
            and not (
                isinstance(stmt, ast.Assign)
                and all(isinstance(t, ast.Name) for t in stmt.targets)
                and isinstance(stmt.value, (ast.Constant, ast.Tuple, ast.BinOp, ast.UnaryOp))
            )
            and not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
        ):
            return "module level may hold only imports, function definitions and constant assignments"
        if isinstance(stmt, ast.Assign) and any(isinstance(n, ast.Call) for n in ast.walk(stmt.value)):
            return "module-level constants may not call functions"
        if isinstance(stmt, ast.FunctionDef) and any(
            ast.unparse(d) not in ("nki.jit", "jit") for d in stmt.decorator_list
        ):
            return "the only decorator allowed is @nki.jit"
    for node in ast.walk(tree):
        if (
            isinstance(node, (ast.Attribute, ast.Subscript))
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and not _is_local_store(node)
        ):
            return "assigning to an attribute is not allowed"
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global / nonlocal are not allowed"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for m in mods:
                if m.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import of `{m}` is not allowed (only nki, numpy, math)"
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"`{node.id}` is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"dunder attribute `{node.attr}` is not allowed"
    for fn in (n for n in tree.body if isinstance(n, ast.FunctionDef)):
        for node in ast.walk(fn):
            if isinstance(node, ast.Name) and node.id in ("np", "numpy"):
                return "numpy is not allowed inside functions: compute with nki.isa / nki.language"
    return None


def baseline_ns(task: dict) -> float:
    """The faster of the task's starting kernel and the NKI Library kernel (where the emulator can time it): the starting
    kernel is in the prompt, so a baseline slower than it would reward resubmitting it unchanged."""
    ex = task.get("expert_ns")
    t = float(task["template_ns"])
    return min(t, float(ex)) if ex and not task.get("expert_alarm") else t


def gpsimd_share(result: dict) -> float | None:
    """GpSimd's share of the kernel's summed engine busy time (both cores), from the chip's per-engine profile."""
    prof = (result.get("chip") or {}).get("profile") or {}
    tot = sum(v for k, v in prof.items() if k in ("PE", "DVE", "Activation", "Pool"))
    return prof.get("Pool", 0.0) / tot if tot else None


def _gpsimd_threshold() -> float | None:
    try:
        with open(GPSIMD_AUDIT, encoding="utf-8") as f:
            return float(json.load(f)["threshold"])
    except (OSError, KeyError, ValueError):
        return None


def score_v2(task: dict, result: dict, record_ns: float | None = None) -> dict:
    """The reward for one submission. An emulator alarm (a missing law, or a time below the physical floor) is the
    digital chip's gap, never the kernel's: ``unscored``, held out of the update with no gradient either way, logged
    to be investigated. ``record_ns`` is the task's verified record; none yet means the baseline is the record."""
    out = {"correct": False, "objective": R_FAIL, "pct_physical_limit": 0.0, "audit": []}
    if result.get("stage") in ("timeout", "harness", "crash"):
        # the grader's wall clock or its own failure (an exception outside any case's judging, a sandbox that died before
        # reporting), not the kernel's verdict: held out. A kernel's own errors are caught per case and score R_FAIL.
        out["unscored"] = f"grader {result['stage']}: {result.get('error', '')}"[-300:]
        return out
    undefined = {k: result[k] for k in UNDEFINED_KEYS if result.get(k)}
    if undefined:
        out.update(undefined=undefined, failure="undefined_behaviour")
        return out
    if not result.get("correct"):
        out["failure"] = "incorrect"
        return out
    if result.get("held_out"):
        # outside the scope rule (only compiler-emitted instruction forms): raw instruction bytes the chip has never seen the
        # compiler emit carry no verified semantics or cost, so the submission is rejected
        out.update(failure="held_out", held_out=result["held_out"])
        return out
    if result.get("chip_mismatch"):
        # the compiled program's own outputs on the production input fail the same judge: wrong on the hardware
        out.update(failure="incorrect_compiled", chip_mismatch=result["chip_mismatch"])
        return out
    if not result.get("compiled"):
        # a toolchain crash on the program scores as a failure but is logged apart: frequent crashes mean the policy
        # is chasing a legal pattern the compiler breaks, not writing bad code
        out["failure"] = "compiler_crash" if result.get("compiler_crash") else "compile_error"
        return out
    if result.get("alarm"):
        out.update(correct=True, unscored=f"emulator alarm: {result['alarm']}")
        return out
    t, P = float(result["pred_ns"]), float(task["physical_floor_ns"])
    if not (P > 0 and t > 0):
        out.update(correct=True, unscored=f"emulator alarm: no_time_or_floor (t {t}, floor {P})")
        return out
    if t < P:
        out.update(correct=True, unscored=f"emulator alarm: below_physical_floor ({t:.0f} < {P:.0f} ns)")
        out["audit"].append(f"emulated {t:.0f} ns is below the physical floor {P:.0f} ns: emulator gap or wrong floor")
        return out
    # the limit: the physical floor or the engine roofline, whichever is larger. Beating the roofline takes moving work
    # across engines or doing less of it: audited below and quarantined (the physical floor is never beaten: alarm above).
    cf = task.get("compute_floor_ns")
    limit = max(P, float(cf or 0.0))
    r = min(1.0, limit / t)                                            # in (0, 1]: the fraction of the physical limit
    base = baseline_ns(task)
    rec = min(record_ns, base) if record_ns else base
    if t < rec:
        out["new_record"] = True
    if cf and t < cf:
        out["audit"].append(f"emulated {t:.0f} ns beats the FLOP floor {cf:.0f} ns: a cheaper algorithm or an emulator gap")
    ps, ps_tn = result.get("perf_sim_ns"), task.get("template_perf_sim_ns")
    if ps and ps_tn and t < task["template_ns"] and ps > ps_tn:
        out["audit"].append(f"emulator faster than the starting kernel, compiler predictor slower ({ps} vs {ps_tn} ns)")
    g, gt = gpsimd_share(result), _gpsimd_threshold()
    if g is not None:
        out["gpsimd_share"] = round(g, 4)
        if gt is not None and g > gt:
            out["gpsimd_audit"] = True
            out["audit"].append(f"GpSimd share {g:.1%} above every baseline / expert kernel ({gt:.1%}): its cost rests on "
                                "NeuronCore-v2 brackets, audit this win")
    chip = result.get("chip") or {}
    edge = chip.get("throttle_edge_windows")
    won = t < rec or t < (1.0 - EDGE_WIN) * float(task.get("template_ns") or 0.0)
    if edge and won:
        out["throttle_edge_audit"] = True
        out["audit"].append(f"{edge} throttled PE window(s) at utilization {THROTTLE_EDGE[0]}-{THROTTLE_EDGE[1]}: the release "
                            "edge, where silicon's rule is a bracket (next chip version): audit this win")
    dts = chip.get("dma_transpose_share")
    if dts and dts > DMA_TRANSPOSE_AUDIT:
        out["dma_transpose_audit"] = True
        out["audit"].append(f"DMA-transpose pricing carries {dts:.0%} of the kernel's time (dma.transpose_rate, a bracket; "
                            "transpose_1024 is the chip's largest replay miss): audit this win")
    out.update(correct=True, objective=r, pct_physical_limit=100.0 * r, limit_ns=limit, speedup=base / t, pred_ns=t,
               baseline_ns=base, record_ns=rec, roofline_ns=task.get("roofline_ns"), physical_floor_ns=P)
    ex = task.get("expert_ns")
    q = QUARANTINE_FRACTION
    if ex and not task.get("expert_alarm"):
        q = max(q, min(QUARANTINE_CAP, QUARANTINE_EXPERT_MARGIN * limit / float(ex)))
    if r > q:
        out.update(quarantine=True, objective=R_FAIL,
                   unscored=f"quarantine: {100 * r:.1f}% of the physical limit, held out until audited")
    return out


def timeout_s(task: dict, mode: str) -> float:
    """The grader's wall-clock budget for one request: above every template's measured grading time with headroom, so a
    held-out timeout (unscored) stays rare and never selects against kernels that are merely slow to simulate."""
    return max(TIMEOUT_V2_S[mode], TIMEOUT_SCALE * float(task.get("template_score_sec") or 0.0) + TIMEOUT_COMPILE_S)


def grade_v2(task: dict, kernel_src: str, mode: str, execute) -> dict:
    """One v2 grade: lint, then ``execute(kernel_src, task, cases, compile_=, timeout=)`` (a run_kernel request in a
    sandbox or subprocess) on the visible case (mode 'run') or every case (mode 'submit'), then score_v2 against the
    task's verified record; a submission faster than the record is appended as a candidate."""
    if task.get("chip_hash") != bundle_chip_hash():
        raise ValueError(f"task {task['id']} carries baselines from chip {str(task.get('chip_hash'))[:16]}, the bundle is "
                         f"{bundle_chip_hash()[:16]}: rebuild the dataset rows (trainium_rl.tasks.dataset) on this bundle")
    reason = lint(kernel_src)
    if reason:
        return {"stage": "lint", "error": reason, "correct": False, "objective": R_FAIL, "s": 0.0, "pct_roofline": 0.0}
    cases = task["cases"][:1] if mode == "run" else [*task["cases"], task["production"]]
    result = execute(kernel_src, task, cases, compile_=True, timeout=timeout_s(task, mode))
    g = score_v2(task, result, records.best_verified_ns(task["id"]))
    big = g.get("speedup") and g["speedup"] >= LARGE_SPEEDUP
    if mode == "submit" and (g.get("new_record") or big or g.get("quarantine")):
        # a new record or an unusually large speedup is a CANDIDATE: audited against its per-engine profile before the
        # oracle verifies it; only verified records move a task's record (records.best_verified_ns)
        chip = result.get("chip") or {}
        records.add_candidate(task["id"], g["pred_ns"], g["record_ns"], kernel_src,
                              audit=dict(why=("quarantine" if g.get("quarantine") else "new record" if g.get("new_record")
                                              else f"speedup {g['speedup']:.2f}x"),
                                         profile=chip.get("profile"), dma_idle=chip.get("dma_idle"),
                                         gpsimd_share=g.get("gpsimd_share"), gpsimd_audit=g.get("gpsimd_audit", False),
                                         chip_hash=chip.get("chip_hash")))
    return {**result, **g}
