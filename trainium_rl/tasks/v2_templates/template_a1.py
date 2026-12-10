@nki.jit
def kernel(x, wqkv, sqkv, wo, so, cos, sin):
    # one KV head (NKV = 1): wqkv columns = NQ q heads | k | v, each D wide; D = (I - NQ*D) / 2; RoPE (cos / sin
    # [B, S, D], half-split) on the q heads and k after the projection
    B, S, H = x.shape
    I = wqkv.shape[1]
    NQD = wo.shape[0]
    D = (I - NQD) // 2
    NQ = NQD // D
    T = B * S
    scale = float(D) ** -0.5
    half = D // 2
    cf = cos.reshape((T, D))
    sf = sin.reshape((T, D))
    out = nl.ndarray((B, S, H), dtype=x.dtype, buffer=nl.shared_hbm)
    qkv = nl.ndarray((T, I), dtype=x.dtype, buffer=nl.private_hbm)  # QKV projection, token-major
    att = nl.ndarray((T, NQD), dtype=x.dtype, buffer=nl.private_hbm)  # attention output, token-major
    xf = x.reshape((T, H))
    of = out.reshape((T, H))
    # 1. QKV projection + RoPE: fp8 weights widened to bf16 by the load DMA, per-column scale after the matmul
    for m in nl.affine_range(T // 128):
        xt = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=xf[m * 128:(m + 1) * 128, 0:H])
        xT = nl.ndarray((128, H // 128, 128), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(H // 128):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xt[0:128, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=xT[0:128, k, 0:128], src=tp)
        ct = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ct, src=cf[m * 128:(m + 1) * 128, 0:D])
        st = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=sf[m * 128:(m + 1) * 128, 0:D])
        for hh in nl.static_range(NQ + 2):  # one head's D columns at a time: RoPE on the q heads and k
            acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(H // 128):
                wt = nl.ndarray((128, D), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=wqkv[k * 128:(k + 1) * 128, hh * D:(hh + 1) * D])
                nisa.nc_matmul(dst=acc, stationary=xT[0:128, k, 0:128], moving=wt)
            sc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc, src=sqkv[0:128, hh * D:(hh + 1) * D])
            xa = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=xa, data1=acc, data2=sc, op=nl.multiply)
            ot = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
            if hh < NQ + 1:  # [x1, x2] * cos + [-x2, x1] * sin
                t1 = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=t1, data1=xa, data2=ct, op=nl.multiply)
                r = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=r[0:128, 0:half], data1=xa[0:128, half:D], data2=st[0:128, 0:half], op=nl.multiply)
                nisa.tensor_scalar(dst=r[0:128, 0:half], data=r[0:128, 0:half], op0=nl.multiply, operand0=-1.0)
                nisa.tensor_tensor(dst=r[0:128, half:D], data1=xa[0:128, 0:half], data2=st[0:128, half:D], op=nl.multiply)
                nisa.tensor_tensor(dst=ot, data1=t1, data2=r, op=nl.add)
            else:
                nisa.tensor_copy(dst=ot, src=xa)
            nisa.dma_copy(dst=qkv[m * 128:(m + 1) * 128, hh * D:(hh + 1) * D], src=ot)
    # 2. causal attention per (batch, query head), the whole score row in SBUF
    for b in nl.affine_range(B):
        kT = nl.ndarray((D, S), dtype=x.dtype, buffer=nl.sbuf)
        for j in nl.affine_range(S // 128):
            kt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=kt, src=qkv[b * S + j * 128:b * S + (j + 1) * 128, NQD:NQD + D])
            ktp = nl.ndarray((D, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=ktp, data=kt)
            nisa.tensor_copy(dst=kT[0:D, j * 128:(j + 1) * 128], src=ktp)
        for h in nl.affine_range(NQ):
            for i in nl.static_range(S // 128):
                qt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=qt, src=qkv[b * S + i * 128:b * S + (i + 1) * 128, h * D:(h + 1) * D])
                qtp = nl.ndarray((D, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=qtp, data=qt)
                qT = nl.ndarray((D, 128), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qT, src=qtp)
                s = nl.ndarray((128, S), dtype=nl.float32, buffer=nl.sbuf)
                for c in nl.static_range((S + 511) // 512):
                    c0 = c * 512
                    cw = min(512, S - c0)
                    ps = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(dst=ps, stationary=qT, moving=kT[0:D, c0:c0 + cw])
                    sc = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_scalar(dst=sc, data=ps, op0=nl.multiply, operand0=scale)
                    off = i * 128 - c0  # keep key c0 + x <= query i*128 + p
                    if off >= cw - 1:
                        nisa.tensor_copy(dst=s[0:128, c0:c0 + cw], src=sc)
                    elif off < -127:
                        nisa.memset(dst=s[0:128, c0:c0 + cw], value=-1.0e30)
                    else:
                        nisa.affine_select(dst=s[0:128, c0:c0 + cw], pattern=[[-1, cw]], channel_multiplier=1,
                                           on_true_tile=sc, on_false_value=-1.0e30, cmp_op=nl.greater_equal, offset=off)
                nmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
                p = nl.ndarray((128, S), dtype=x.dtype, buffer=nl.sbuf)
                ssum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
                rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=ssum)
                acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                for j in nl.affine_range(i + 1):
                    pT_ps = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=pT_ps, data=p[0:128, j * 128:(j + 1) * 128])
                    pT = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=pT, src=pT_ps)
                    vt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=vt, src=qkv[b * S + j * 128:b * S + (j + 1) * 128, NQD + D:NQD + 2 * D])
                    nisa.nc_matmul(dst=acc, stationary=pT, moving=vt)
                o = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
                nisa.dma_copy(dst=att[b * S + i * 128:b * S + (i + 1) * 128, h * D:(h + 1) * D], src=o)
    # 3. output projection: fp8 weights widened by the load DMA, per-column scale after
    for m in nl.affine_range(T // 128):
        at = nl.ndarray((128, NQD), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=at, src=att[m * 128:(m + 1) * 128, 0:NQD])
        aT = nl.ndarray((128, NQD // 128, 128), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.affine_range(NQD // 128):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=at[0:128, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=aT[0:128, k, 0:128], src=tp)
        for c in nl.static_range((H + 511) // 512):
            c0 = c * 512
            cw = min(512, H - c0)
            acc = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.psum)
            for k in nl.affine_range(NQD // 128):
                wt = nl.ndarray((128, cw), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=wo[k * 128:(k + 1) * 128, c0:c0 + cw])
                nisa.nc_matmul(dst=acc, stationary=aT[0:128, k, 0:128], moving=wt)
            sc = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc, src=so[0:128, c0:c0 + cw])
            ot = nl.ndarray((128, cw), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ot, data1=acc, data2=sc, op=nl.multiply)
            nisa.dma_copy(dst=of[m * 128:(m + 1) * 128, c0:c0 + cw], src=ot)
    return out
