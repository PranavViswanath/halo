@nki.jit
def kernel(x, w):
    # out = x @ w: each 128-row tile of x transposed on TensorE, then K-accumulated 512-column blocks in PSUM
    T, K = x.shape
    N = w.shape[1]
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for m in nl.affine_range(T // 128):
        xt = nl.ndarray((128, K), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[m * 128:(m + 1) * 128, 0:K])
        xT = nl.ndarray((128, K // 128, 128), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(K // 128):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xt[0:128, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=xT[0:128, k, 0:128], src=tp)
        for c in nl.static_range((N + 511) // 512):
            c0 = c * 512
            cw = min(512, N - c0)
            acc = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(K // 128):
                wt = nl.ndarray((128, cw), dtype=w.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=w[k * 128:(k + 1) * 128, c0:c0 + cw])
                nisa.nc_matmul(dst=acc, stationary=xT[0:128, k, 0:128], moving=wt)
            ot = nl.ndarray((128, cw), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ot, src=acc)
            nisa.dma_copy(dst=out[m * 128:(m + 1) * 128, c0:c0 + cw], src=ot)
    return out
