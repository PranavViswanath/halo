@nki.jit
def kernel(x, y):
    # out = x + y, one 128-row tile at a time
    T, N = x.shape
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(T // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        yt = nl.ndarray((128, N), dtype=y.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        nisa.dma_copy(dst=yt, src=y[i * 128:(i + 1) * 128, 0:N])
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ot, data1=xt, data2=yt, op=nl.add)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
