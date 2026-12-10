"""Compile a v2 task's template or AWS expert at the production shape and keep the NEFF + its production inputs (for
chip diagnosis). python -m trainium_rl.tasks.save_neff <task_id> <template|expert> <out_dir>"""
import glob, os, shutil, sys, tempfile
import numpy as np
from nki.compiler.frontend import TracerFrontend
from nki.framework.compiled import CompileKernel
from trainium_rl.grader import run_kernel as RK
from trainium_rl.tasks import v2, v2_precompute as PC


def main(tid, which, out):
    task = next(t for t in v2.all_tasks() if t["id"] == tid)
    args = v2.placeholder_inputs(task); pargs, _ = v2.build_case(task, task["production"])
    if which == "expert":
        fn, extra = PC.expert(task); args = args + PC.extra_inputs(task, extra); pargs = pargs + PC.extra_inputs(task, extra)
    else:
        fn = PC._template_fn(task)
    RK.ncc_driver._reconcile_backend_scheduling_opts = RK._backend_opts_with_program
    art = tempfile.mkdtemp(prefix="nkic_")
    try:
        CompileKernel(func=fn, artifacts_dir=art, _frontend_cls=TracerFrontend)[RK.LNC](*args)
    except BaseException as e:  # noqa: BLE001 - no device: running fails after the program is written
        print("compile:", type(e).__name__, str(e)[:200])
    neff = next(iter(glob.glob(os.path.join(art, "**", "*.neff"), recursive=True)), None)
    os.makedirs(out, exist_ok=True)
    name = f"{tid}__{which}"
    shutil.copy(neff, os.path.join(out, name + ".neff"))
    np.savez(os.path.join(out, name + ".npz"), *[np.ascontiguousarray(a) for a in pargs])
    print("saved", os.path.join(out, name + ".neff"))
    if os.environ.get("DIAG"):
        from trainium_rl.emulator import chip_reward as CR
        F, T, TB = CR._chip()
        from chip import func as FN  # noqa: PLC0415  (the bundle's chip, on sys.path after _chip)
        n = F.load(neff); ins = CR._inputs(n, fn, pargs)
        np.savez(os.path.join(out, name + ".inputs.npz"), **{k: np.ascontiguousarray(v) for k, v in ins.items()})
        r = FN.run(neff, ins)
        print("status", r["status"], "unknowns", len(r.get("unknowns") or []))
        for e in r["events"][:12]:
            print("EVENT", {k: e.get(k) for k in ("kind", "core", "engine", "index", "opcode", "reason")})


if __name__ == "__main__":
    main(*sys.argv[1:4])
