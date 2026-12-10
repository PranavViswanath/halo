@nki.jit
def kernel(q, k_active, v_active, k_prior, v_prior, pos):
    # window W = 128 keys: the last W - 1 of sequence b's pos[b] prior tokens, then the active token
    B, D, H, _ = q.shape
    S = k_prior.shape[2]
    W = 128
    out = nl.ndarray((B, H, D, 1), dtype=q.dtype, buffer=nl.shared_hbm)
    for b in nl.static_range(B):
        pt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pt, src=pos[b:b + 1, 0:1])
        start = nisa.scalar_load(pt) - (W - 1)
        qt = nl.ndarray((D, H), dtype=q.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=qt, src=q[b, 0:D, 0:H, 0])
        kw = nl.ndarray((D, W - 1), dtype=k_prior.dtype, buffer=nl.sbuf)
        # K rows [start, start + W - 1) of the [S, D] cache, transposed by the access pattern to [D, W - 1]
        nisa.dma_copy(dst=kw, src=k_prior.ap(pattern=[[1, D], [D, W - 1]], offset=b * S * D, scalar_offset=start,
                                             indirect_dim=2))
        vw = nl.ndarray((W - 1, D), dtype=v_prior.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=vw, src=v_prior.ap(pattern=[[D, W - 1], [1, D]], offset=b * S * D, scalar_offset=start,
                                             indirect_dim=2))
        s = nl.ndarray((H, W), dtype=nl.float32, buffer=nl.sbuf)
        ps = nl.ndarray((H, W - 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps, stationary=qt, moving=kw)
        nisa.tensor_copy(dst=s[0:H, 0:W - 1], src=ps)
        ka = nl.ndarray((D, 1), dtype=k_active.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ka, src=k_active[b, 0:D, 0:1])
        psa = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=psa, stationary=qt, moving=ka)
        nisa.tensor_copy(dst=s[0:H, W - 1:W], src=psa)
        nmx = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
        p = nl.ndarray((H, W), dtype=q.dtype, buffer=nl.sbuf)
        ssum = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
        rs = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        acc = nl.ndarray((H, D), dtype=nl.float32, buffer=nl.psum)
        pT_ps = nl.ndarray((W - 1, H), dtype=q.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=pT_ps, data=p[0:H, 0:W - 1])
        pT = nl.ndarray((W - 1, H), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pT, src=pT_ps)
        nisa.nc_matmul(dst=acc, stationary=pT, moving=vw)
        paT_ps = nl.ndarray((1, H), dtype=q.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=paT_ps, data=p[0:H, W - 1:W])
        paT = nl.ndarray((1, H), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=paT, src=paT_ps)
        va = nl.ndarray((1, D), dtype=v_active.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=va, src=v_active[b, 0, 0:1, 0:D])
        nisa.nc_matmul(dst=acc, stationary=paT, moving=va)
        o = nl.ndarray((H, D), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
        nisa.dma_copy(dst=out[b, 0:H, 0:D, 0], src=o)
    return out
