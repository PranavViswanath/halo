@nki.jit
def kernel(x, g1, wqkv, cos, sin, k_cache, v_cache, wo, g2, wg, wu, wd):
    # one decoder layer for B decode tokens (token b = sequence b's next token), one KV head:
    # RMSNorm -> QKV -> RoPE (q heads, k) -> attention over the cache + the new key -> O-proj + residual
    # -> RMSNorm -> SwiGLU MLP + residual
    B, H = x.shape
    D = cos.shape[1]
    QI = wqkv.shape[1]
    NQ = QI // D - 2
    NQD = NQ * D
    S = k_cache.shape[3]
    I = wg.shape[1]
    half = D // 2
    scale = float(D) ** -0.5
    out = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
    qkv_s = nl.ndarray((B, QI), dtype=x.dtype, buffer=nl.private_hbm)  # post-RoPE q heads | k | v
    att_s = nl.ndarray((B, NQ, D), dtype=x.dtype, buffer=nl.private_hbm)

    xt = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=xt, src=x[0:B, 0:H])
    # ---- RMSNorm 1, transposed with gamma per hidden row
    sq = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf)
    ssq = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq, op=nl.square, data=xt, reduce_op=nl.add, reduce_res=ssq)
    rs = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rs, op=nl.rsqrt, data=ssq, scale=1.0 / H, bias=1e-6)
    xn = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xn, data=xt, op0=nl.multiply, operand0=rs)
    xT = nl.ndarray((128, H // 128, B), dtype=x.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(H // 128):
        tp = nl.ndarray((128, B), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=xn[0:B, k * 128:(k + 1) * 128])
        gk = nl.ndarray((128, 1), dtype=g1.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gk, src=g1.reshape((H, 1))[k * 128:(k + 1) * 128, 0:1])
        gf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gf, src=gk)
        nisa.tensor_scalar(dst=xT[0:128, k, 0:B], data=tp, op0=nl.multiply, operand0=gf)
    # ---- QKV per head, RoPE on the q heads and k
    ct = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ct, src=cos[0:B, 0:D])
    st = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=st, src=sin[0:B, 0:D])
    for hh in nl.static_range(NQ + 2):
        acc = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.psum)
        for k in nl.affine_range(H // 128):
            wt = nl.ndarray((128, D), dtype=wqkv.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=wqkv[k * 128:(k + 1) * 128, hh * D:(hh + 1) * D])
            nisa.nc_matmul(dst=acc, stationary=xT[0:128, k, 0:B], moving=wt)
        ot = nl.ndarray((B, D), dtype=x.dtype, buffer=nl.sbuf)
        if hh < NQ + 1:
            xa = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xa, src=acc)
            t1 = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=t1, data1=xa, data2=ct, op=nl.multiply)
            r = nl.ndarray((B, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=r[0:B, 0:half], data1=xa[0:B, half:D], data2=st[0:B, 0:half], op=nl.multiply)
            nisa.tensor_scalar(dst=r[0:B, 0:half], data=r[0:B, 0:half], op0=nl.multiply, operand0=-1.0)
            nisa.tensor_tensor(dst=r[0:B, half:D], data1=xa[0:B, 0:half], data2=st[0:B, half:D], op=nl.multiply)
            nisa.tensor_tensor(dst=ot, data1=t1, data2=r, op=nl.add)
        else:
            nisa.tensor_copy(dst=ot, src=acc)
        nisa.dma_copy(dst=qkv_s[0:B, hh * D:(hh + 1) * D], src=ot)
    # ---- attention per sequence: its NQ heads against the S cached keys and its new key
    for b in nl.affine_range(B):
        qT = nl.ndarray((D, NQ), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=qT, src=qkv_s.ap(pattern=[[1, D], [D, NQ]], offset=b * QI))
        kn = nl.ndarray((D, 1), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=kn, src=qkv_s.ap(pattern=[[1, D], [1, 1]], offset=b * QI + NQD))
        vn = nl.ndarray((1, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=vn, src=qkv_s[b:b + 1, NQD + D:NQD + 2 * D])
        s = nl.ndarray((NQ, S + 1), dtype=nl.float32, buffer=nl.sbuf)
        for c in nl.static_range((S + 511) // 512):
            c0 = c * 512
            cw = min(512, S - c0)
            kt = nl.ndarray((D, cw), dtype=k_cache.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=kt, src=k_cache[b, 0, 0:D, c0:c0 + cw])
            ps = nl.ndarray((NQ, cw), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=qT, moving=kt)
            nisa.tensor_scalar(dst=s[0:NQ, c0:c0 + cw], data=ps, op0=nl.multiply, operand0=scale)
        psn = nl.ndarray((NQ, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=psn, stationary=qT, moving=kn)
        nisa.tensor_scalar(dst=s[0:NQ, S:S + 1], data=psn, op0=nl.multiply, operand0=scale)
        nmx = nl.ndarray((NQ, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
        p = nl.ndarray((NQ, S + 1), dtype=x.dtype, buffer=nl.sbuf)
        ssum = nl.ndarray((NQ, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
        rsum = nl.ndarray((NQ, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rsum, data=ssum)
        oacc = nl.ndarray((NQ, D), dtype=nl.float32, buffer=nl.psum)
        for j in nl.affine_range(S // 128):
            pT_ps = nl.ndarray((128, NQ), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pT_ps, data=p[0:NQ, j * 128:(j + 1) * 128])
            pT = nl.ndarray((128, NQ), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pT, src=pT_ps)
            vt = nl.ndarray((128, D), dtype=v_cache.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=vt, src=v_cache[b, 0, j * 128:(j + 1) * 128, 0:D])
            nisa.nc_matmul(dst=oacc, stationary=pT, moving=vt)
        pnT_ps = nl.ndarray((1, NQ), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=pnT_ps, data=p[0:NQ, S:S + 1])
        pnT = nl.ndarray((1, NQ), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pnT, src=pnT_ps)
        nisa.nc_matmul(dst=oacc, stationary=pnT, moving=vn)
        o = nl.ndarray((NQ, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=o, data=oacc, op0=nl.multiply, operand0=rsum)
        nisa.dma_copy(dst=att_s[b, 0:NQ, 0:D], src=o)
    # ---- O-proj + residual: x1 = x + att @ wo (fp32)
    at = nl.ndarray((B, NQD), dtype=x.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=at, src=att_s.reshape((B, NQD))[0:B, 0:NQD])
    aT = nl.ndarray((128, NQD // 128, B), dtype=x.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(NQD // 128):
        tpa = nl.ndarray((128, B), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tpa, data=at[0:B, k * 128:(k + 1) * 128])
        nisa.tensor_copy(dst=aT[0:128, k, 0:B], src=tpa)
    x1 = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf)
    for n in nl.affine_range(H // 512):
        po = nl.ndarray((B, 512), dtype=nl.float32, buffer=nl.psum)
        for k in nl.affine_range(NQD // 128):
            wt = nl.ndarray((128, 512), dtype=wo.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=wo[k * 128:(k + 1) * 128, n * 512:(n + 1) * 512])
            nisa.nc_matmul(dst=po, stationary=aT[0:128, k, 0:B], moving=wt)
        nisa.tensor_tensor(dst=x1[0:B, n * 512:(n + 1) * 512], data1=po, data2=xt[0:B, n * 512:(n + 1) * 512], op=nl.add)
    # ---- RMSNorm 2 + SwiGLU MLP + residual
    sq2 = nl.ndarray((B, H), dtype=nl.float32, buffer=nl.sbuf)
    ssq2 = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation_reduce(dst=sq2, op=nl.square, data=x1, reduce_op=nl.add, reduce_res=ssq2)
    rs2 = nl.ndarray((B, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rs2, op=nl.rsqrt, data=ssq2, scale=1.0 / H, bias=1e-6)
    xn2 = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xn2, data=x1, op0=nl.multiply, operand0=rs2)
    xT2 = nl.ndarray((128, H // 128, B), dtype=x.dtype, buffer=nl.sbuf)
    for k in nl.affine_range(H // 128):
        tp2 = nl.ndarray((128, B), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp2, data=xn2[0:B, k * 128:(k + 1) * 128])
        gk2 = nl.ndarray((128, 1), dtype=g2.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=gk2, src=g2.reshape((H, 1))[k * 128:(k + 1) * 128, 0:1])
        gf2 = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=gf2, src=gk2)
        nisa.tensor_scalar(dst=xT2[0:128, k, 0:B], data=tp2, op0=nl.multiply, operand0=gf2)
    h = nl.ndarray((B, I), dtype=x.dtype, buffer=nl.sbuf)
    for i in nl.static_range((I + 511) // 512):
        i0 = i * 512
        iw = min(512, I - i0)
        ag = nl.ndarray((B, iw), dtype=nl.float32, buffer=nl.psum)
        au = nl.ndarray((B, iw), dtype=nl.float32, buffer=nl.psum)
        for k in nl.affine_range(H // 128):
            gt = nl.ndarray((128, iw), dtype=wg.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=gt, src=wg[k * 128:(k + 1) * 128, i0:i0 + iw])
            ut = nl.ndarray((128, iw), dtype=wu.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=ut, src=wu[k * 128:(k + 1) * 128, i0:i0 + iw])
            nisa.nc_matmul(dst=ag, stationary=xT2[0:128, k, 0:B], moving=gt)
            nisa.nc_matmul(dst=au, stationary=xT2[0:128, k, 0:B], moving=ut)
        sg = nl.ndarray((B, iw), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sg, op=nl.silu, data=ag)
        nisa.tensor_tensor(dst=h[0:B, i0:i0 + iw], data1=sg, data2=au, op=nl.multiply)
    hT = nl.ndarray((128, I // 128, B), dtype=x.dtype, buffer=nl.sbuf)
    for j in nl.affine_range(I // 128):
        tp3 = nl.ndarray((128, B), dtype=x.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tp3, data=h[0:B, j * 128:(j + 1) * 128])
        nisa.tensor_copy(dst=hT[0:128, j, 0:B], src=tp3)
    for n in nl.affine_range(H // 512):
        pd = nl.ndarray((B, 512), dtype=nl.float32, buffer=nl.psum)
        for j in nl.affine_range(I // 128):
            dt = nl.ndarray((128, 512), dtype=wd.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=dt, src=wd[j * 128:(j + 1) * 128, n * 512:(n + 1) * 512])
            nisa.nc_matmul(dst=pd, stationary=hT[0:128, j, 0:B], moving=dt)
        ot2 = nl.ndarray((B, 512), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ot2, data1=pd, data2=x1[0:B, n * 512:(n + 1) * 512], op=nl.add)
        nisa.dma_copy(dst=out[0:B, n * 512:(n + 1) * 512], src=ot2)
    return out
