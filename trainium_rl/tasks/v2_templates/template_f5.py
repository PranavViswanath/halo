@nki.jit
def kernel(x, gate_up, down, aff):
    T, H = x.shape
    E, _, _, I = gate_up.shape
    C = I if I <= 512 else 512           # intermediate columns per matmul
    out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    xt = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xt, src=x[0:T, 0:H])
    xT = nl.ndarray((128, H // 128, T), dtype=x.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(H // 128):
        tp = nl.ndarray((128, T), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xt[0:T, k * 128:(k + 1) * 128])
        nisa.tensor_copy(dst=xT[0:128, k, 0:T], src=tp)
    acc = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for e in nl.sequential_range(E):
        a_e = nl.ndarray((T, 1), dtype=aff.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a_e, src=aff[0:T, e:e + 1])
        a_f = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=a_f, src=a_e)
        h = nl.ndarray((T, I), dtype=x.dtype, buffer=nl.sbuf)
        for i in nl.affine_range(I // C):
            ag = nl.ndarray((T, C), dtype=nl.float32, buffer=nl.psum)
            au = nl.ndarray((T, C), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                gt = nl.ndarray((128, C), dtype=gate_up.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=gt, src=gate_up[e, k * 128:(k + 1) * 128, 0, i * C:(i + 1) * C])
                ut = nl.ndarray((128, C), dtype=gate_up.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=ut, src=gate_up[e, k * 128:(k + 1) * 128, 1, i * C:(i + 1) * C])
                nisa.nc_matmul(dst=ag, stationary=xT[0:128, k, 0:T], moving=gt)
                nisa.nc_matmul(dst=au, stationary=xT[0:128, k, 0:T], moving=ut)
            sg = nl.ndarray((T, C), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=sg, op=nl.silu, data=ag)
            nisa.tensor_tensor(dst=h[0:T, i * C:(i + 1) * C], data1=sg, data2=au, op=nl.multiply)
        hT = nl.ndarray((128, I // 128, T), dtype=x.dtype, buffer=nl.sbuf)
        for j in nl.affine_range(I // 128):
            tp2 = nl.ndarray((128, T), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp2, data=h[0:T, j * 128:(j + 1) * 128])
            nisa.tensor_copy(dst=hT[0:128, j, 0:T], src=tp2)
        for n in nl.affine_range(H // 512):
            po = nl.ndarray((T, 512), dtype=nl.float32, buffer=nl.psum)
            for j in nl.affine_range(I // 128):
                dt = nl.ndarray((128, 512), dtype=down.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=dt, src=down[e, j * 128:(j + 1) * 128, n * 512:(n + 1) * 512])
                nisa.nc_matmul(dst=po, stationary=hT[0:128, j, 0:T], moving=dt)
            sc = nl.ndarray((T, 512), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=sc, data=po, op0=nl.multiply, operand0=a_f)
            nisa.tensor_tensor(dst=acc[0:T, n * 512:(n + 1) * 512], data1=acc[0:T, n * 512:(n + 1) * 512], data2=sc, op=nl.add)
    ot = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_copy(dst=ot, src=acc)
    nisa.dma_copy(dst=out[0:T, 0:H], src=ot)
    return out
