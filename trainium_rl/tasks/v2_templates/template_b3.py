@nki.jit
def kernel(q_lat, q_rope, ckv, krope):
    # scores = q_lat . ckv + q_rope . krope over the whole cache; out = softmax @ ckv (the latent is also the value)
    B, H, C = q_lat.shape
    R = q_rope.shape[2]
    S = ckv.shape[1]
    NC = C // 128
    out = nl.ndarray((B, H, C), dtype=q_lat.dtype, buffer=nl.shared_hbm)
    for b in nl.affine_range(B):
        ql = nl.ndarray((H, C), dtype=q_lat.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ql, src=q_lat[b, 0:H, 0:C])
        qT = nl.ndarray((128, NC, H), dtype=q_lat.dtype, buffer=nl.sbuf)
        for c in nl.affine_range(NC):
            tq = nl.ndarray((128, H), dtype=q_lat.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tq, data=ql[0:H, c * 128:(c + 1) * 128])
            nisa.tensor_copy(dst=qT[0:128, c, 0:H], src=tq)
        qr = nl.ndarray((H, R), dtype=q_rope.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=qr, src=q_rope[b, 0:H, 0:R])
        tqr = nl.ndarray((R, H), dtype=q_rope.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=tqr, data=qr)
        qrT = nl.ndarray((R, H), dtype=q_rope.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=qrT, src=tqr)
        ckall = nl.ndarray((128, S // 128, C), dtype=ckv.dtype, buffer=nl.sbuf)
        s = nl.ndarray((H, S), dtype=nl.float32, buffer=nl.sbuf)
        for j in nl.affine_range(S // 128):
            nisa.dma_copy(dst=ckall[0:128, j, 0:C], src=ckv[b, j * 128:(j + 1) * 128, 0:C])
            kr = nl.ndarray((128, R), dtype=krope.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=kr, src=krope[b, j * 128:(j + 1) * 128, 0:R])
            ps = nl.ndarray((H, 128), dtype=nl.float32, buffer=nl.psum)
            for c in nl.affine_range(NC):
                tk = nl.ndarray((128, 128), dtype=ckv.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tk, data=ckall[0:128, j, c * 128:(c + 1) * 128])
                kT = nl.ndarray((128, 128), dtype=ckv.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=kT, src=tk)
                nisa.nc_matmul(dst=ps, stationary=qT[0:128, c, 0:H], moving=kT)
            tkr = nl.ndarray((R, 128), dtype=krope.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tkr, data=kr)
            krT = nl.ndarray((R, 128), dtype=krope.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=krT, src=tkr)
            nisa.nc_matmul(dst=ps, stationary=qrT, moving=krT)
            nisa.tensor_copy(dst=s[0:H, j * 128:(j + 1) * 128], src=ps)
        nmx = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
        p = nl.ndarray((H, S), dtype=q_lat.dtype, buffer=nl.sbuf)
        ssum = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
        rs = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        acc = nl.ndarray((H, C), dtype=nl.float32, buffer=nl.psum)
        for j in nl.affine_range(S // 128):
            pT_ps = nl.ndarray((128, H), dtype=q_lat.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pT_ps, data=p[0:H, j * 128:(j + 1) * 128])
            pT = nl.ndarray((128, H), dtype=q_lat.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pT, src=pT_ps)
            nisa.nc_matmul(dst=acc, stationary=pT, moving=ckall[0:128, j, 0:C])
        o = nl.ndarray((H, C), dtype=q_lat.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
        nisa.dma_copy(dst=out[b, 0:H, 0:C], src=o)
    return out
