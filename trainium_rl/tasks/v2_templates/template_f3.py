@nki.jit
def kernel(x, gamma, wg, wu, wd):
    B, S, H = x.shape
    I = wg.shape[1]
    T = B * S
    P = 128 if T >= 128 else T          # token tile (decode: all T tokens in one tile)
    out = nl.ndarray((B, S, H), dtype=x.dtype, buffer=nl.shared_hbm)
    xf = x.reshape((T, H))
    of = out.reshape((T, H))
    for m in nl.affine_range(T // P):
        xt = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=xf[m * P:(m + 1) * P, 0:H])
        # RMSNorm: rs = 1 / sqrt(mean(x^2) + eps)
        sq = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)
        ssq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ssq)
        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rs, op=nl.rsqrt, data=ssq, scale=1.0 / H, bias=1e-6)
        xn = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xn, data=xt, op0=nl.multiply, operand0=rs)
        # transposed normalized input, gamma applied per hidden row: xT[k] = (xn[:, k-tile] * gamma[k-tile]).T
        xT = nl.ndarray((128, H // 128, P), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(H // 128):
            tp = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xn[0:P, k * 128:(k + 1) * 128])
            gk = nl.ndarray((128, 1), dtype=gamma.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=gk, src=gamma.reshape((H, 1))[k * 128:(k + 1) * 128, 0:1])
            gf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gf, src=gk)
            nisa.tensor_scalar(dst=xT[0:128, k, 0:P], data=tp, op0=nl.multiply, operand0=gf)
        # gate / up projections and SiLU(gate) * up, 512 intermediate columns at a time
        h = nl.ndarray((P, I), dtype=x.dtype, buffer=nl.sbuf)
        for i in nl.affine_range(I // 512):
            ag = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            au = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                gt = nl.ndarray((128, 512), dtype=wg.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt, src=wg[k * 128:(k + 1) * 128, i * 512:(i + 1) * 512])
                ut = nl.ndarray((128, 512), dtype=wu.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=ut, src=wu[k * 128:(k + 1) * 128, i * 512:(i + 1) * 512])
                nisa.nc_matmul(dst=ag, stationary=xT[0:128, k, 0:P], moving=gt)
                nisa.nc_matmul(dst=au, stationary=xT[0:128, k, 0:P], moving=ut)
            sg = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sg, op=nl.silu, data=ag)
            nisa.tensor_tensor(dst=h[0:P, i * 512:(i + 1) * 512], data1=sg, data2=au, op=nl.multiply)
        # down projection: out = h @ wd
        hT = nl.ndarray((128, I // 128, P), dtype=x.dtype, buffer=nl.sbuf)
        for j in nl.affine_range(I // 128):
            tp2 = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp2, data=h[0:P, j * 128:(j + 1) * 128])
            nisa.tensor_copy(dst=hT[0:128, j, 0:P], src=tp2)
        for n in nl.affine_range(H // 512):
            acc = nl.ndarray((P, 512), dtype=nl.float32, buffer=nl.psum)
            for j in nl.affine_range(I // 128):
                dt = nl.ndarray((128, 512), dtype=wd.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=dt, src=wd[j * 128:(j + 1) * 128, n * 512:(n + 1) * 512])
                nisa.nc_matmul(dst=acc, stationary=hT[0:128, j, 0:P], moving=dt)
            ot = nl.ndarray((P, 512), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=ot, src=acc)
            nisa.dma_copy(dst=of[m * P:(m + 1) * P, n * 512:(n + 1) * 512], src=ot)
    return out
