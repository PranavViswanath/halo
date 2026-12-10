@nki.jit
def kernel(x, gamma):
    # y = x / sqrt(mean(x^2) + 1e-6) * gamma, in fp32, one 128-row tile at a time
    T, N = x.shape
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    gb = nl.ndarray((128, N), dtype=gamma.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb, src=gamma.ap(pattern=[[0, 128], [1, N]], offset=0))  # gamma on every partition
    for i in nl.affine_range(T // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        sq = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        ssq = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ssq)
        rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=ssq, scale=1.0 / N, bias=1e-6)
        y = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=y, data=xt, op0=nl.multiply, operand0=rs)
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ot, data1=y, data2=gb, op=nl.multiply)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
