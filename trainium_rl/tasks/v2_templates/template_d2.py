@nki.jit
def kernel(x, gamma, wg, wu, wd, sg, su, sd):
    # RMSNorm + SwiGLU MLP with fp8 weights: weights widened to bf16 by the load DMA, per-column scales after each matmul
    B, S, H = x.shape
    I = wg.shape[1]
    T = B * S
    P = 128 if T >= 128 else T
    out = nl.ndarray((B, S, H), dtype=x.dtype, buffer=nl.shared_hbm)
    xf = x.reshape((T, H))
    of = out.reshape((T, H))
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
        h = nl.ndarray((P, I), dtype=x.dtype, buffer=nl.sbuf)
        for i in nl.static_range((I + 511) // 512):
            i0 = i * 512
            iw = min(512, I - i0)
            ag = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.psum)
            au = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                gt = nl.ndarray((128, iw), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt, src=wg[k * 128:(k + 1) * 128, i0:i0 + iw])
                ut = nl.ndarray((128, iw), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=ut, src=wu[k * 128:(k + 1) * 128, i0:i0 + iw])
                nisa.nc_matmul(dst=ag, stationary=xT[0:128, k, 0:P], moving=gt)
                nisa.nc_matmul(dst=au, stationary=xT[0:128, k, 0:P], moving=ut)
            sgt = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sgt, src=sg[0:P, i0:i0 + iw])
            sut = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sut, src=su[0:P, i0:i0 + iw])
            g = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=g, data1=ag, data2=sgt, op=nl.multiply)
            u = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=u, data1=au, data2=sut, op=nl.multiply)
            sgl = nl.ndarray((P, iw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sgl, op=nl.silu, data=g)
            nisa.tensor_tensor(dst=h[0:P, i0:i0 + iw], data1=sgl, data2=u, op=nl.multiply)
        hT = nl.ndarray((128, I // 128, P), dtype=x.dtype, buffer=nl.sbuf)
        for j in nl.affine_range(I // 128):
            tp2 = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp2, data=h[0:P, j * 128:(j + 1) * 128])
            nisa.tensor_copy(dst=hT[0:128, j, 0:P], src=tp2)
        for n in nl.static_range((H + 511) // 512):
            n0 = n * 512
            nw = min(512, H - n0)
            acc = nl.ndarray((P, nw), dtype=nl.float32, buffer=nl.psum)
            for j in nl.affine_range(I // 128):
                dt = nl.ndarray((128, nw), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=dt, src=wd[j * 128:(j + 1) * 128, n0:n0 + nw])
                nisa.nc_matmul(dst=acc, stationary=hT[0:128, j, 0:P], moving=dt)
            sdt = nl.ndarray((P, nw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sdt, src=sd[0:P, n0:n0 + nw])
            ot = nl.ndarray((P, nw), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ot, data1=acc, data2=sdt, op=nl.multiply)
            nisa.dma_copy(dst=of[m * P:(m + 1) * P, n0:n0 + nw], src=ot)
    return out
