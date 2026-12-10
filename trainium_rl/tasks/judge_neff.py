"""Judge a saved task NEFF's outputs on the chip (functional engine, eager) against the task's production reference,
events ignored: does the program compute the right answer? python -m trainium_rl.tasks.judge_neff <task_id> <dir>/<name>"""
import sys
import numpy as np
from trainium_rl.emulator import chip_reward as CR
from trainium_rl.grader import run_kernel as RK
from trainium_rl.tasks import v2, v2_precompute as PC


def main(tid, stem):
    task = next(t for t in v2.all_tasks() if t["id"] == tid)
    F, T, TB = CR._chip()
    from chip import func as FN  # noqa: PLC0415  (the bundle's chip, on sys.path after _chip)
    pargs, pref = v2.build_case(task, task["production"])
    fn, extra = PC.expert(task) if stem.endswith("__expert") else (PC._template_fn(task), [])
    n = F.load(stem + ".neff")
    ins = CR._inputs(n, fn, pargs + PC.extra_inputs(task, extra))
    import os  # noqa: PLC0415
    if os.environ.get("POISON"):   # never-written HBM scratch reads as 0xFF bytes (NaN) instead of 0: is the read dead?
        init = FN.Machine.__init__
        def poisoned(self, *a, **k):
            init(self, *a, **k)
            for v in self.hbm.values():
                if v.type in ("static-tmp", "virtual"): v.b[~v.w] = 0xFF
        FN.Machine.__init__ = poisoned
    r = FN.run(n, ins, orders=tuple(os.environ.get("ORDERS", "eager").split(",")))
    outs = [np.asarray(v) for k, v in sorted(r["outputs"].items())]
    print("status", r["status"], "events", sorted({e["kind"] for e in r["events"]}), "outputs", [o.shape for o in outs])
    out = outs[0] if len(outs) == 1 else tuple(outs)
    print("judge", RK.judge(task, task["production"], out, pref, pargs))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
