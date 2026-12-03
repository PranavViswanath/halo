"""Every family's naive template must pass every case (visible and hidden, both dtypes) and compile.
Run: python -m trainium_rl.tasks.selftest  (from the repo root, with nki installed)."""

import sys
import time

from trainium_rl.grader.run_kernel import run
from trainium_rl.tasks.families import FAMILIES, VARIANT_TABLES
from trainium_rl.tasks.generate import TOL, _task

import numpy as np


def main() -> int:
    bad = 0
    for name, fam in sorted(FAMILIES.items()):
        variants = list(VARIANT_TABLES.get(name, {None: None}))
        for v in variants:
            for dt in fam.dtypes:
                rng = np.random.default_rng(hash((name, v, dt)) % 2**32)
                task = _task(rng, name, "selftest")
                task["variant"], task["dtype"] = v, dt
                from trainium_rl.tasks.families import instantiate
                task["torch_src"], task["template"], _ = instantiate(fam, v)
                task["tol"] = TOL[dt]
                t0 = time.time()
                r = run({"kernel_src": task["template"], "task": task, "cases": task["cases"], "compile": True,
                         "stop_on_fail": False})
                fails = [c for c in r.get("cases", []) if not c.get("ok")]
                ok = r.get("correct") and r.get("compiled")
                bad += not ok
                worst = max((c.get("relerr", float("inf")) for c in r.get("cases", [])), default=None)
                print(f"{'OK ' if ok else 'BAD'} {name:12s} {str(v):9s} {dt:8s} cases={len(r.get('cases', []))} "
                      f"worst_relerr={worst:.2e} pred_ns={r.get('pred_ns')} t={time.time()-t0:.1f}s "
                      f"{r.get('error','')}{r.get('compile_error','')}"
                      + "".join(f"\n      FAIL {c['name']} {c.get('relerr')} {c.get('error','')}" for c in fails))
    print("ALL TEMPLATES PASS" if bad == 0 else f"{bad} FAILING")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
