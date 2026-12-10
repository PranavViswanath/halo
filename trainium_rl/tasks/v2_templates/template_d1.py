@nki.jit
def kernel(x, w, w_scale):
    # fp8 weights are widened to bf16 by the load DMA; bf16 matmul, fp32 accumulation, per-column scale after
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
        xT = nl.ndarray((128, H // 128, P), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(H // 128):
            tp = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xt[0:P, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=xT[0:128, k, 0:P], src=tp)
        for c in nl.static_range((I + 511) // 512):
            c0 = c * 512
            cw = min(512, I - c0)
            sc = nl.ndarray((P, cw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc, src=w_scale[0:P, c0:c0 + cw])  # the scale rows are identical
            acc = nl.ndarray((P, cw), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                wt = nl.ndarray((128, cw), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=w[k * 128:(k + 1) * 128, c0:c0 + cw])
                nisa.nc_matmul(dst=acc, stationary=xT[0:128, k, 0:P], moving=wt)
            ot = nl.ndarray((P, cw), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ot, data1=acc, data2=sc, op=nl.multiply)
            nisa.dma_copy(dst=of[m * P:(m + 1) * P, c0:c0 + cw], src=ot)
    return out
