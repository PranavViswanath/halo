@nki.jit
def kernel(x, gate_up, down, aff, idx):
    # per token, per routed expert e = idx[t, k]: expert e's weights read at a runtime offset, one-token MLP,
    # scaled by aff[t, e] and summed
    T, H = x.shape
    E, _, _, I = gate_up.shape
    K = idx.shape[1]
    out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    xt = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xt, src=x[0:T, 0:H])
    xT = nl.ndarray((128, H // 128, T), dtype=x.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(H // 128):
        tp = nl.ndarray((128, T), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xt[0:T, k * 128:(k + 1) * 128])
        nisa.tensor_copy(dst=xT[0:128, k, 0:T], src=tp)
    ix = nl.ndarray((T, K), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ix, src=idx[0:T, 0:K])
    for t in nl.static_range(T):
        acc = nl.ndarray((1, H), dtype=nl.float32, buffer=nl.sbuf)  # token t's sum, on partition 0
        nisa.memset(dst=acc, value=0.0)
        for kk in nl.static_range(K):
            e = nisa.scalar_load(ix[t:t + 1, kk:kk + 1])
            a = nl.ndarray((1, 1), dtype=aff.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=a, src=aff.ap(pattern=[[E, 1], [1, 1]], offset=t * E, scalar_offset=e, indirect_dim=1))
            af = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=af, src=a)
            h = nl.ndarray((1, I), dtype=x.dtype, buffer=nl.sbuf)
            for i in nl.static_range((I + 511) // 512):
                i0 = i * 512
                iw = min(512, I - i0)
                ag = nl.ndarray((1, iw), dtype=nl.float32, buffer=nl.psum)
                au = nl.ndarray((1, iw), dtype=nl.float32, buffer=nl.psum)
                for k in nl.affine_range(H // 128):
                    gt = nl.ndarray((128, iw), dtype=gate_up.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=gt, src=gate_up.ap(pattern=[[2 * I, 128], [1, iw]], offset=k * 128 * 2 * I + i0,
                                                         scalar_offset=e, indirect_dim=0))
                    ut = nl.ndarray((128, iw), dtype=gate_up.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ut, src=gate_up.ap(pattern=[[2 * I, 128], [1, iw]], offset=k * 128 * 2 * I + I + i0,
                                                         scalar_offset=e, indirect_dim=0))
                    nisa.nc_matmul(dst=ag, stationary=xT[0:128, k, t:t + 1], moving=gt)
                    nisa.nc_matmul(dst=au, stationary=xT[0:128, k, t:t + 1], moving=ut)
                sg = nl.ndarray((1, iw), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=sg, op=nl.silu, data=ag)
                nisa.tensor_tensor(dst=h[0:1, i0:i0 + iw], data1=sg, data2=au, op=nl.multiply)
            hT = nl.ndarray((128, I // 128, 1), dtype=x.dtype, buffer=nl.sbuf)
            for j in nl.affine_range(I // 128):
                tp2 = nl.ndarray((128, 1), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp2, data=h[0:1, j * 128:(j + 1) * 128])
                nisa.tensor_copy(dst=hT[0:128, j, 0:1], src=tp2)
            for n in nl.affine_range(H // 512):
                po = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.psum)
                for j in nl.affine_range(I // 128):
                    dt = nl.ndarray((128, 512), dtype=down.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=dt, src=down.ap(pattern=[[H, 128], [1, 512]], offset=j * 128 * H + n * 512,
                                                      scalar_offset=e, indirect_dim=0))
                    nisa.nc_matmul(dst=po, stationary=hT[0:128, j, 0:1], moving=dt)
                sc = nl.ndarray((1, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sc, data=po, op0=nl.multiply, operand0=af)
                nisa.tensor_tensor(dst=acc[0:1, n * 512:(n + 1) * 512], data1=acc[0:1, n * 512:(n + 1) * 512],
                                   data2=sc, op=nl.add)
        ot = nl.ndarray((1, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ot, src=acc)
        nisa.dma_copy(dst=out[t:t + 1, 0:H], src=ot)
    return out
