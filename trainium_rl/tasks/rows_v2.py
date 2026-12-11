"""Rows of the v2 suite for the nki_kernel environment: the model-facing prompt of each task and the task JSON merged
with its precomputed baseline numbers. Halo-free, so expert iteration builds the same prompts on a toolchain-only host."""

import json
import logging
from pathlib import Path

from trainium_rl.emulator.chip_reward import bundle_chip_hash
from trainium_rl.grader.scoring import baseline_ns
from trainium_rl.tasks import v2

logger = logging.getLogger(__name__)

# the baselines of every v2 task, timed on the bundled chip (each row carries its chip_hash)
MEMORY_HEADROOM = 2
PRECOMPUTE = Path(__file__).resolve().parents[1] / "data" / "v2" / "precompute.jsonl"


def _baseline_us(task: dict) -> float:
    return baseline_ns(task) / 1e3


def _fmt_tol(t) -> str:
    return " / ".join(f"{x:g}" for x in t) + " (per output)" if isinstance(t, list) else f"{t:g}"


def _limit_us(task: dict) -> float:
    """the reward's denominator (grader.scoring.score_v2): max(physical floor, compute floor)"""
    return max(float(task["physical_floor_ns"]), float(task.get("compute_floor_ns") or 0.0)) / 1e3


def _tol_text(task: dict) -> str:
    """the correctness bound as the grader applies it: fixed tolerances, or the fp8 policy's per-case ones"""
    vis = task["cases"][0]
    if "tol" in vis:  # fp8 precision policy: each case's bound is 1.25 x the canonical fp8 recipe's error on it
        return (f"each case's bound is {task['precision']['tol']}; the visible case's: ||out - ref|| / ||ref|| <= "
                f"{_fmt_tol(vis['tol_rms'])} and max|out - ref| / max|ref| <= {_fmt_tol(vis['tol'])}. Any data type or "
                f"precision that meets these bounds is allowed.")
    return (f"||out - ref|| / ||ref|| <= {_fmt_tol(task.get('tol_rms', 1e-2))} and max|out - ref| / max|ref| <= "
            f"{_fmt_tol(task['tol'])}. Any data type or precision that meets this is allowed.")


def build_prompt_v2(task: dict) -> str:
    f = v2.FAMS[task["family"]]
    shapes = f.shapes(task["production"]["dims"])
    dts = dict(zip(task["inputs"], v2.input_dtypes(task)))
    sig = ", ".join(f"{n}: {list(shapes[n])} {'bfloat16' if dts[n] == v2.BF16 else dts[n].name}" for n in task["inputs"])
    reduced = "; ".join(", ".join(f"{k}={v}" for k, v in c["dims"].items()) for c in task["cases"]
                        if c["regime"] == "randn")
    return (
        f"Block: {task['block']} for {task['label']} (per-rank shapes of a served model; one rank = one Trainium2 logical "
        f"core = two physical NeuronCores, LNC=2).\n\n"
        f"Semantics (PyTorch):\n```python\n{task['torch_src']}```\n"
        f"Production inputs: {sig}.\n"
        f"Correctness is checked with nki.simulate against a float64 reference at reduced shapes ({reduced}), at "
        f"larger and smaller value ranges, and at the production shape: {_tol_text(task)}\n\n"
        f"A correct starting kernel:\n\n```python\n{task['template'].strip()}\n```\n\n"
        f"Speed is the kernel's Trainium2 latency at the production shape on a model of the hardware. Baseline "
        f"kernel: {_baseline_us(task):.1f} us. Physical limit: {_limit_us(task):.2f} us (the larger of the bytes the "
        f"task must move at HBM bandwidth and its arithmetic at the hardware's fastest rates).\n"
        f"Score: physical limit / your time if correct on every case: the fraction of the hardware's limit your kernel "
        f"reaches, 1.0 at the limit. A kernel that is incorrect, does not compile, races, reads memory it never wrote "
        f"or accesses out of bounds scores 0, below every correct kernel.\n"
    )


def load_tasks_v2(split: str, precompute_paths: list[str], task_ids: set[str] | None = None) -> list[dict]:
    """v2 tasks of ``split`` merged with their precomputed numbers (AWS's kernel time is kept for eval reports only);
    a task whose template is wrong at any graded case or did not compile and emulate is dropped (fail loud on a
    missing row)."""
    rows: dict[str, dict] = {}
    for p in precompute_paths:  # main rows and the reference-expert rows merge by task id
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                rows.setdefault(r["id"], {}).update(r)
    out = []
    chip = bundle_chip_hash()
    for t in v2.all_tasks():
        if t["split"] != split or (task_ids is not None and t["id"] not in task_ids):
            continue
        if t["id"] not in rows:
            raise KeyError(f"no precomputed row for {t['id']}: run trainium_rl.tasks.v2_precompute first")
        r = rows[t["id"]]
        if not r.get("as_limit_mb"):
            raise ValueError(f"{t['id']}: the baseline row records no address-space cap it was timed under (as_limit_mb)")
        if r.get("chip_hash") != chip:
            raise ValueError(f"{t['id']}: baseline timed on chip {str(r.get('chip_hash'))[:16]}, the bundle is {chip[:16]}: "
                             f"rerun trainium_rl.tasks.v2_precompute on this bundle")
        if r.get("error") or not r.get("template_ok") or not r.get("template_ns"):
            logger.warning(f"dropping {t['id']}: {r.get('error') or 'template incorrect or not timed'}")
            continue
        if r.get("template_chip_mismatch") or r.get("template_undefined"):
            # the starting kernel fails the grader's own compiled-program checks: the task as posed is broken
            logger.warning(f"dropping {t['id']}: the starting kernel fails on the compiled program: "
                           f"{r.get('template_chip_mismatch') or r.get('template_undefined')}")
            continue
        # the grader's per-process address-space limit: twice the cap the baselines ran under, so a kernel is never failed
        # for the emulator's own memory and a variant has headroom
        out.append({**t, "chip_hash": chip, "memory_limit_mb": MEMORY_HEADROOM * r["as_limit_mb"], "template_ns": r["template_ns"], "expert_ns": r.get("expert_ns"), "expert_alarm": r.get("expert_alarm"),
                    "template_perf_sim_ns": r.get("template_perf_sim_ns"),
                    # the template's own grading seconds on the grading box (hidden cases + chip): sizes the grader timeout
                    "template_score_sec": float(r.get("template_regimes_sec") or 0.0) + float(r.get("template_emulate_sec") or 0.0)})
    return out


def build_rows_v2(split: str, precompute_paths: list[str]) -> list[dict]:
    return [
        {"prompt": build_prompt_v2(t), "answer": json.dumps(t), "family": t["family"], "level": 3, "dtype": t["dtype"],
         "mode": t["mode"], "task_id": t["id"]}
        for t in load_tasks_v2(split, precompute_paths)
    ]
