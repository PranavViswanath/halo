"""Package check before any RL or eval run: the pinned compiler and NKI versions; the chip bundle holds exactly its
manifest's files, each at its sha256; the packaged baselines and GpSimd audit were made on that chip; and one task's
starting kernel graded on the reward's own path (lint, sandbox, simulate, compile, chip) reproduces its stored baseline
bit for bit. Exits non-zero on any difference.

python -m trainium_rl.eval.selftest [task id]
"""

import json
import sys
import time

import neuronxcc
import nki

from trainium_rl.emulator.chip_reward import bundle_chip_hash, find_bundle_faults, verify_chip_runtime
from trainium_rl.grader.grade import grade, warm_numba_cache
from trainium_rl.grader.scoring import GPSIMD_AUDIT
from trainium_rl.tasks.rows_v2 import PRECOMPUTE, load_tasks_v2

PINS = {"neuronx-cc": "2.29.16866.0+afdc7c06", "nki": "0.8.0"}


def main() -> int:
    got = {"neuronx-cc": getattr(neuronxcc, "__version__", "?"), "nki": getattr(nki, "__version__", "?")}
    bad = [f"{k} {got[k]} != pinned {v}" for k, v in PINS.items() if not str(got[k]).startswith(v.split("+")[0])]
    if bad:
        print("TOOLCHAIN MISMATCH:", "; ".join(bad))
        return 1
    verify_chip_runtime()
    faults = find_bundle_faults()
    with open(GPSIMD_AUDIT, encoding="utf-8") as f:
        audit = json.load(f)
    if bundle_chip_hash()[:16] not in audit.get("source", ""):
        faults.append(f"GpSimd audit threshold was not measured on chip {bundle_chip_hash()[:16]}: {audit.get('source')}")
    if faults:
        print("PACKAGE MISMATCH:", "; ".join(faults[:10]))
        return 1
    want = sys.argv[1] if len(sys.argv) > 1 else "f7-gptoss_tp8_S2048"
    task = next(t for split in ("train", "dev", "eval") for t in load_tasks_v2(split, [str(PRECOMPUTE)], {want}))
    warm_numba_cache([task])  # a clean image holds no engine cache: built once here, as the launch does per host
    t0 = time.time()
    res = grade(task, task["template"], "submit")  # the reward's own path: lint, sandbox, simulate, compile, chip
    g = res
    out = {"toolchain": got, "chip_bundle": bundle_chip_hash(), "task": task["id"], "baseline_ns": task["template_ns"], "wall_s": round(time.time() - t0, 1),
           "correct": res.get("correct"), "compiled": res.get("compiled"), "pred_ns": res.get("pred_ns"),
           "chip_mismatch": res.get("chip_mismatch"), "alarm": res.get("alarm"), "engine": (res.get("chip") or {}).get("engine"),
           "compiled_check": (res.get("chip") or {}).get("compiled_check"), "objective": g.get("objective"),
           "failure": g.get("failure"), "unscored": g.get("unscored"), "stage": res.get("stage"),
           "error": str(res.get("error") or res.get("compile_error") or res.get("compiler_crash"))[:1500],
           "cases": res.get("cases")}
    print(json.dumps(out, default=str))
    out_ok = res.get("correct") and not res.get("chip_mismatch") and res.get("pred_ns") == task["template_ns"]
    if res.get("pred_ns") != task["template_ns"]:
        print(f"BASELINE NOT REPRODUCED: {res.get('pred_ns')} ns now, {task['template_ns']} ns stored")
    return 0 if out_ok else 1


if __name__ == "__main__":
    sys.exit(main())
