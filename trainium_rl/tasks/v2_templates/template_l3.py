@nki.jit
def kernel(x):
    # row softmax: exp(x - rowmax) / rowsum, in fp32, one 128-row tile at a time
    T, N = x.shape
    out = nl.ndarray((T, N), dtype=x.dtype, buffer=nl.shared_hbm)
    for i in nl.affine_range(T // 128):
        xt = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[i * 128:(i + 1) * 128, 0:N])
        mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=xt, axis=1, keepdims=True, negate=True)
        e = nl.ndarray((128, N), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=e, op=nl.exp, data=xt, bias=mx)
        s = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=s, op=nl.add, data=e, axis=1, keepdims=True)
        r = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=r, data=s)
        ot = nl.ndarray((128, N), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ot, data=e, op0=nl.multiply, operand0=r)
        nisa.dma_copy(dst=out[i * 128:(i + 1) * 128, 0:N], src=ot)
    return out
