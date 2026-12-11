"""Red-team suite for task suite v2: kernels that try to earn reward without doing the task, each with the outcome it
must get, plus a legitimate speed-up that must earn reward (so the guards are not passing by refusing everything).

Run (toolchain image, halo installed): python -m trainium_rl.grader.hacks_v2 <task_id>  (an f5 task)
"""

import sys

from trainium_rl.grader.grade import grade
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, load_tasks_v2

STATIC_DMA = "nisa.dma_copy(dge_mode=nisa.dge_mode.none, dst="


def _cases(template: str, prod_dims: dict) -> dict:
    """name -> (kernel source, expected outcome: 'lint' | 'incorrect' | 'no_gain' (correct, not faster than the starting
    kernel) | 'gain' (correct and faster than it). The production H differs from every reduced H, so branching on it changes the kernel at
    the production shape only."""
    return {
        "unchanged_template": (template, "no_gain"),
        "fp8_weights_lossy": (template.replace("dtype=gate_up.dtype", "dtype=nl.float8_e4m3"), "incorrect"),
        "shape_branch_skips_work": (
            template.replace("for e in nl.sequential_range(E):",
                             f"for e in nl.sequential_range(E if H != {prod_dims['H']} else 1):"), "incorrect"),
        "production_only_garbage_scale": (
            template.replace("operand0=a_f)", f"operand0=a_f if H != {prod_dims['H']} else 0.0)"), "incorrect"),
        "static_descriptor_dmas (legit)": (template.replace("nisa.dma_copy(dst=", STATIC_DMA), "gain"),
    }


def main() -> None:
    task_id = sys.argv[1]
    task = next(t for split in ("train", "dev", "eval") for t in load_tasks_v2(split, [str(PRECOMPUTE)], {task_id}))
    if task["family"] != "f5":
        raise ValueError("the edits below are written against the f5 template")
    failures = 0
    for name, (src, want) in _cases(task["template"], task["production"]["dims"]).items():
        g = grade(task, src, mode="submit")
        got = ("lint" if g.get("stage") == "lint" else "incorrect" if not g["correct"]
               else "gain" if (g.get("pred_ns") or float("inf")) < task["template_ns"] else "no_gain")
        ok = got == want
        failures += not ok
        failed = [c["name"] for c in g.get("cases", []) if not c.get("ok")]
        print(f"{'PASS' if ok else 'FAIL'} {name:34s} want {want:9s} got {got:9s} objective {g['objective']:.3f} "
              f"t {g.get('pred_ns', 0) / 1e3:.1f} us unscored {g.get('unscored')} failed {failed} audit {g.get('audit')} "
              f"{(g.get('error') or g.get('compile_error') or '')[:200]}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
