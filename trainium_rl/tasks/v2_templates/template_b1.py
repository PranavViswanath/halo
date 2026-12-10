@nki.jit
def kernel(q, k_active, v_active, k_cache, v_cache, block_table):
    # sequence b's prior keys are its blocks block_table[b, 0..MB-1] of k_cache / v_cache, in order, then the active token
    B, D, H, _ = q.shape
    NB, BL, _ = k_cache.shape
    MB = block_table.shape[1]
    S = MB * BL
    G = 128 // BL  # blocks per 128-token tile
    out = nl.ndarray((B, H, D, 1), dtype=q.dtype, buffer=nl.shared_hbm)
    for b in nl.affine_range(B):
        qt = nl.ndarray((D, H), dtype=q.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=qt, src=q[b, 0:D, 0:H, 0])
        tb = nl.ndarray((1, MB), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=tb, src=block_table[b:b + 1, 0:MB])
        s = nl.ndarray((H, S + 1), dtype=nl.float32, buffer=nl.sbuf)
        vall = nl.ndarray((128, S // 128, D), dtype=v_cache.dtype, buffer=nl.sbuf)
        for jt in nl.static_range(S // 128):
            kT = nl.ndarray((D, 128), dtype=k_cache.dtype, buffer=nl.sbuf)
            for g in nl.static_range(G):
                blk = nisa.scalar_load(tb[0:1, jt * G + g:jt * G + g + 1])
                # one block of K, transposed by the access pattern: [D partitions, BL tokens]
                nisa.dma_copy(dst=kT[0:D, g * BL:(g + 1) * BL],
                              src=k_cache.ap(pattern=[[1, D], [D, BL]], offset=0, scalar_offset=blk, indirect_dim=0))
                nisa.dma_copy(dst=vall[g * BL:(g + 1) * BL, jt, 0:D],
                              src=v_cache.ap(pattern=[[D, BL], [1, D]], offset=0, scalar_offset=blk, indirect_dim=0))
            ps = nl.ndarray((H, 128), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=qt, moving=kT)
            nisa.tensor_copy(dst=s[0:H, jt * 128:(jt + 1) * 128], src=ps)
        ka = nl.ndarray((D, 1), dtype=k_active.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ka, src=k_active[b, 0:D, 0:1])
        psa = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=psa, stationary=qt, moving=ka)
        nisa.tensor_copy(dst=s[0:H, S:S + 1], src=psa)
        nmx = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
        p = nl.ndarray((H, S + 1), dtype=q.dtype, buffer=nl.sbuf)
        ssum = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
        rs = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        acc = nl.ndarray((H, D), dtype=nl.float32, buffer=nl.psum)
        for jt in nl.affine_range(S // 128):
            pT_ps = nl.ndarray((128, H), dtype=q.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=pT_ps, data=p[0:H, jt * 128:(jt + 1) * 128])
            pT = nl.ndarray((128, H), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=pT, src=pT_ps)
            nisa.nc_matmul(dst=acc, stationary=pT, moving=vall[0:128, jt, 0:D])
        paT_ps = nl.ndarray((1, H), dtype=q.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=paT_ps, data=p[0:H, S:S + 1])
        paT = nl.ndarray((1, H), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=paT, src=paT_ps)
        va = nl.ndarray((1, D), dtype=v_active.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=va, src=v_active[b, 0, 0:1, 0:D])
        nisa.nc_matmul(dst=acc, stationary=paT, moving=va)
        o = nl.ndarray((H, D), dtype=q.dtype, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
        nisa.dma_copy(dst=out[b, 0:H, 0:D, 0], src=o)
    return out
