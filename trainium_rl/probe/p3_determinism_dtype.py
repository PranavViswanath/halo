import sys, time, tempfile
import numpy as np
import nki
import ml_dtypes
import os
# avoid re-running t2's main: copy functions instead
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p2_matmul_naive_vs_hoist.py")).read().split("dt = np.float32")[0]
ns = {}
exec(compile(src, "t2defs", "exec"), ns)
compile_pred = ns["compile_pred"]
K, M, N = ns["K"], ns["M"], ns["N"]
for dt_name, dt in [("fp32", np.float32), ("bf16", ml_dtypes.bfloat16)]:
    lhsT = (np.random.rand(K, M) - 0.5).astype(dt)
    rhs = (np.random.rand(K, N) - 0.5).astype(dt)
    for name in ["mm_naive", "mm_hoist"]:
        vals = []
        for rep in range(3):
            bir, ct = compile_pred(ns[name], {"lhsT": lhsT, "rhs": rhs}, "trn2")
            vals.append(bir.total_time_ns)
        flops = 2 * K * M * N
        print(dt_name, name, "pred_ns", vals, "deterministic", len(set(vals)) == 1,
              f"achieved TFLOPS={flops / vals[0] / 1e3:.1f}")
