@nki.jit
def kernel(x, gamma):
    # y = RMSNorm(x) * gamma in fp32; per row scale = max|y| / 240; values = y / scale rounded to float8_e4m3
    B, S, H = x.shape
    T = B * S
    P = 128 if T >= 128 else T
    vals = nl.ndarray((B, S, H), dtype=nl.float8_e4m3, buffer=nl.shared_hbm)
    scales = nl.ndarray((B, S, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    xf = x.reshape((T, H))
    vf = vals.reshape((T, H))
    sf = scales.reshape((T, 1))
    gb = nl.ndarray((P, H), dtype=gamma.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=gb, src=gamma.ap(pattern=[[0, P], [1, H]], offset=0))  # gamma on every partition
    for m in nl.affine_range(T // P):
        xt = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=xf[m * P:(m + 1) * P, 0:H])
        sq = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        ssq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ssq)
        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=ssq, scale=1.0 / H, bias=1e-6)
        y = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=y, data=xt, op0=nl.multiply, operand0=rs)
        nisa.tensor_tensor(dst=y, data1=y, data2=gb, op=nl.multiply)
        ya = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=ya, op=nl.abs, data=y)
        mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=ya, axis=1, keepdims=True)
        sc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=sc, data=mx, op0=nl.multiply, operand0=1.0 / 240.0)
        inv = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=inv, data=sc)
        q = nl.ndarray((P, H), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=q, data=y, op0=nl.multiply, operand0=inv)
        nisa.dma_copy(dst=vf[m * P:(m + 1) * P, 0:H], src=q)
        nisa.dma_copy(dst=sf[m * P:(m + 1) * P, 0:1], src=sc)
    return vals, scales
