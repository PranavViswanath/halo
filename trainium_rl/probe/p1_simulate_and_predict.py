import os, time, json, tempfile, traceback
import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def add_kernel(a, b):
    a_s = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    b_s = nl.ndarray(b.shape, dtype=b.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_s, src=a)
    nisa.dma_copy(dst=b_s, src=b)
    c_s = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=c_s, data1=a_s, data2=b_s, op=nl.add)
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=c_s)
    return out


a = np.random.rand(128, 512).astype(np.float32)
b = np.random.rand(128, 512).astype(np.float32)
t = time.time()
r = nki.simulate(add_kernel)(a, b)
print("simulate ok", np.allclose(r, a + b), f"{time.time()-t:.3f}s")

# try compile to BIR with predicted latency, no device
from nki.compiler.ncc_driver import CompileOptions
from nki.compiler.driver import compile_to_bir
from nki.compiler.frontend import TracerFrontend
import dataclasses
fields = {f.name for f in dataclasses.fields(CompileOptions)}
print("has emit_predicted_latency", "emit_predicted_latency" in fields, "target" in fields)
for target in ["trn2", "trn1"]:
    try:
        d = tempfile.mkdtemp()
        opts = CompileOptions(target=target, lnc=1, artifacts_dir=d, emit_predicted_latency=True)
        t = time.time()
        fn = getattr(add_kernel, "func", None) or getattr(add_kernel, "fn", None) or add_kernel
        bir = compile_to_bir(fn, frontend=TracerFrontend(), inputs={"a": a, "b": b}, compile_opts=opts, enable_cache=False)
        print(target, "compile ok", f"{time.time()-t:.2f}s", "est_util", bir.estimated_utilization, "total_time_ns", bir.total_time_ns,
              "sb", bir.sb_scratch_sizes, "psum", bir.psum_scratch_sizes)
        print(sorted(os.listdir(d))[:20])
    except Exception as e:
        print(target, "compile FAIL", type(e).__name__, str(e)[:1500])
        traceback.print_exc(limit=4)
