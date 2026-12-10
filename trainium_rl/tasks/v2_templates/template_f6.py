@nki.jit
def kernel(x, gamma, w):
    B, S, H = x.shape
    I = w.shape[1]
    T = B * S
    P = 128 if T >= 128 else T
    out = nl.ndarray((B, S, I), dtype=x.dtype, buffer=nl.shared_hbm)
    xf = x.reshape((T, H))
    of = out.reshape((T, I))
    for m in nl.affine_range(T // P):
        xt = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=xf[m * P:(m + 1) * P, 0:H])
        sq = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        ssq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ssq)
        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=ssq, scale=1.0 / H, bias=1e-6)
        xn = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xn, data=xt, op0=nl.multiply, operand0=rs)
        xT = nl.ndarray((128, H // 128, P), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(H // 128):
            tp = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xn[0:P, k * 128:(k + 1) * 128])
            gk = nl.ndarray((128, 1), dtype=gamma.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=gk, src=gamma.reshape((H, 1))[k * 128:(k + 1) * 128, 0:1])
            gf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gf, src=gk)
            nisa.tensor_scalar(dst=xT[0:128, k, 0:P], data=tp, op0=nl.multiply, operand0=gf)
        for c in nl.static_range((I + 511) // 512):
            c0 = c * 512
            cw = min(512, I - c0)
            acc = nl.ndarray((P, cw), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                wt = nl.ndarray((128, cw), dtype=w.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=w[k * 128:(k + 1) * 128, c0:c0 + cw])
                nisa.nc_matmul(dst=acc, stationary=xT[0:128, k, 0:P], moving=wt)
            ot = nl.ndarray((P, cw), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ot, src=acc)
            nisa.dma_copy(dst=of[m * P:(m + 1) * P, c0:c0 + cw], src=ot)
    return out
