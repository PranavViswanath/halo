@nki.jit
def kernel(x):
    # out = silu(x), one 128-row tile at a time
    T, N = x.shape
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(T // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.activation(dst=ot, op=nl.silu, data=xt)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
