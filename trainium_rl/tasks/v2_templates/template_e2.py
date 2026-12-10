@nki.jit
def kernel(x, w, cos, sin):
    # one KV head (NKV = 1): w columns = NQ q heads | k | v, each D wide; RoPE on the q heads and k
    B, S, H = x.shape
    I = w.shape[1]
    D = cos.shape[2]
    NH = I // D
    half = D // 2
    T = B * S
    P = 128 if T >= 128 else T
    out = nl.ndarray((B, S, I), dtype=x.dtype, buffer=nl.shared_hbm)
    xf = x.reshape((T, H))
    of = out.reshape((T, I))
    cf = cos.reshape((T, D))
    sf = sin.reshape((T, D))
    for m in nl.affine_range(T // P):
        xt = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=xf[m * P:(m + 1) * P, 0:H])
        xT = nl.ndarray((128, H // 128, P), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(H // 128):
            tp = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xt[0:P, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=xT[0:128, k, 0:P], src=tp)
        ct = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ct, src=cf[m * P:(m + 1) * P, 0:D])
        st = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=sf[m * P:(m + 1) * P, 0:D])
        for hh in nl.static_range(NH):
            acc = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                wt = nl.ndarray((128, D), dtype=w.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=w[k * 128:(k + 1) * 128, hh * D:(hh + 1) * D])
                nisa.nc_matmul(dst=acc, stationary=xT[0:128, k, 0:P], moving=wt)
            ot = nl.ndarray((P, D), dtype=x.dtype, buffer=nl.sbuf)
            if hh < NH - 1:  # q heads and k: [x1, x2] * cos + [-x2, x1] * sin
                xa = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=xa, src=acc)
                t1 = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t1, data1=xa, data2=ct, op=nl.multiply)
                r = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=r[0:P, 0:half], data1=xa[0:P, half:D], data2=st[0:P, 0:half], op=nl.multiply)
                nisa.tensor_scalar(dst=r[0:P, 0:half], data=r[0:P, 0:half], op0=nl.multiply, operand0=-1.0)
                nisa.tensor_tensor(dst=r[0:P, half:D], data1=xa[0:P, 0:half], data2=st[0:P, half:D], op=nl.multiply)
                nisa.tensor_tensor(dst=ot, data1=t1, data2=r, op=nl.add)
            else:
                nisa.tensor_copy(dst=ot, src=acc)
            nisa.dma_copy(dst=of[m * P:(m + 1) * P, hh * D:(hh + 1) * D], src=ot)
    return out
