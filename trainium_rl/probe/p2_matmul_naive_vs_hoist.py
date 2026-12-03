import time, tempfile, traceback
import numpy as np
import nki
import nki.isa as nisa
import nki.language as nl
from nki.compiler.ncc_driver import CompileOptions
from nki.compiler.driver import compile_to_bir
from nki.compiler.frontend import TracerFrontend

K, M, N = 1024, 1024, 1024
TK, TM, TN = 128, 128, 512


@nki.jit
def mm_naive(lhsT, rhs):
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    for m in nl.affine_range(M // TM):
        for n in nl.affine_range(N // TN):
            acc = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(K // TK):
                a = nl.ndarray((TK, TM), dtype=lhsT.dtype, buffer=nl.sbuf)
                b = nl.ndarray((TK, TN), dtype=rhs.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=a, src=lhsT[k * TK:(k + 1) * TK, m * TM:(m + 1) * TM])
                nisa.dma_copy(dst=b, src=rhs[k * TK:(k + 1) * TK, n * TN:(n + 1) * TN])
                nisa.nc_matmul(dst=acc, stationary=a, moving=b)
            res = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res, src=acc)
            nisa.dma_copy(dst=out[m * TM:(m + 1) * TM, n * TN:(n + 1) * TN], src=res)
    return out


@nki.jit
def mm_hoist(lhsT, rhs):
    out = nl.ndarray((M, N), dtype=nl.float32, buffer=nl.shared_hbm)
    # load all of rhs once: K/TK tiles of [TK, N]
    bs = nl.ndarray((K // TK, nl.par_dim(TK), N), dtype=rhs.dtype, buffer=nl.sbuf) if hasattr(nl, "par_dim") else None
    b_tiles = []
    for k in nl.static_range(K // TK):
        b = nl.ndarray((TK, N), dtype=rhs.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=b, src=rhs[k * TK:(k + 1) * TK, 0:N])
        b_tiles.append(b)
    for m in nl.static_range(M // TM):
        a_tiles = []
        for k in nl.static_range(K // TK):
            a = nl.ndarray((TK, TM), dtype=lhsT.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=a, src=lhsT[k * TK:(k + 1) * TK, m * TM:(m + 1) * TM])
            a_tiles.append(a)
        for n in nl.static_range(N // TN):
            acc = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.psum)
            for k in nl.static_range(K // TK):
                nisa.nc_matmul(dst=acc, stationary=a_tiles[k], moving=b_tiles[k][0:TK, n * TN:(n + 1) * TN])
            res = nl.ndarray((TM, TN), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=res, src=acc)
            nisa.dma_copy(dst=out[m * TM:(m + 1) * TM, n * TN:(n + 1) * TN], src=res)
    return out


@nki.jit
def sbuf_overflow(x):
    big = nl.ndarray((128, 120000), dtype=nl.float32, buffer=nl.sbuf)  # 480 KB/partition
    nisa.dma_copy(dst=big[0:128, 0:512], src=x)
    out = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=big[0:128, 0:512])
    return out


def compile_pred(fn, inputs, target):
    d = tempfile.mkdtemp()
    opts = CompileOptions(target=target, lnc=1, artifacts_dir=d, emit_predicted_latency=True)
    t = time.time()
    bir = compile_to_bir(fn.func if hasattr(fn, "func") else fn, frontend=TracerFrontend(), inputs=inputs, compile_opts=opts, enable_cache=False)
    return bir, time.time() - t


dt = np.float32
lhsT = (np.random.rand(K, M) - 0.5).astype(dt)
rhs = (np.random.rand(K, N) - 0.5).astype(dt)
ref = lhsT.T.astype(np.float64) @ rhs.astype(np.float64)
for name, fn in [("naive", mm_naive), ("hoist", mm_hoist)]:
    try:
        t = time.time()
        r = nki.simulate(fn)(lhsT, rhs)
        err = np.abs(r - ref).max() / np.abs(ref).max()
        print(name, "sim", f"{time.time()-t:.2f}s", "relerr", f"{err:.2e}")
    except Exception as e:
        print(name, "sim FAIL", type(e).__name__, str(e)[:600])
    for target in ["trn2", "trn1"]:
        try:
            bir, ct = compile_pred(fn, {"lhsT": lhsT, "rhs": rhs}, target)
            T = max((K * M + K * N) * 4 + M * N * 4, 0)
            print(f"  {target} compile {ct:.2f}s pred_ns={bir.total_time_ns} util={ {k: round(v,1) for k,v in (bir.estimated_utilization or {}).items()} } sb={bir.sb_scratch_sizes} psum={bir.psum_scratch_sizes}")
        except Exception as e:
            print(f"  {target} compile FAIL", type(e).__name__, str(e)[:800])

x = np.random.rand(128, 512).astype(np.float32)
try:
    r = nki.simulate(sbuf_overflow)(x)
    print("overflow sim passes:", np.allclose(r, x))
except Exception as e:
    print("overflow sim FAIL", type(e).__name__, str(e)[:300])
for target in ["trn2"]:
    try:
        bir, ct = compile_pred(sbuf_overflow, {"x": x}, target)
        print("overflow compile OK?!", bir.total_time_ns, bir.sb_scratch_sizes)
    except Exception as e:
        print("overflow compile FAIL (good)", type(e).__name__, str(e)[:500])
