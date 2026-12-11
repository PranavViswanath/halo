@nki.jit
def kernel(x, wqkv, wo, k_cache, v_cache, block_tables, cos, sin, sink, prior, qkv_bias, o_bias):
    # one gpt-oss sliding-window layer, prefill of S new tokens per sequence after `prior` cached ones (a multiple of 128,
    # read at run time): QKV projection + bias -> RoPE (cos / sin [B, S, D], half-split) on q and k -> q * D^-0.5 ->
    # attention to the keys at positions p-127..p (the cache's last prior block, then the new tokens) with a per-head
    # sink logit in the softmax denominator only -> output projection + bias. The new tokens' post-RoPE K and V are
    # written into the paged cache: token s of sequence b goes to physical block block_tables[b, prior/128 + s/128], row
    # s % 128. Cache [blocks, NKV, 128, D]; wqkv columns = NQ q heads | NKV k heads | NKV v heads, D each.
    B, S, H = x.shape
    I = wqkv.shape[1]
    NQD = wo.shape[0]
    _, NKV, BS, D = k_cache.shape
    NQ = NQD // D
    GRP = NQ // NKV
    MB = block_tables.shape[1]
    T = B * S
    HK = (H + 127) // 128
    half = D // 2
    scale = float(D) ** -0.5
    cf = cos.reshape((T, D))
    sf = sin.reshape((T, D))
    xf = x.reshape((T, H))
    out = nl.ndarray((B, S, H), dtype=x.dtype, buffer=nl.shared_hbm)
    of = out.reshape((T, H))
    qkv = nl.ndarray((T, I), dtype=x.dtype, buffer=nl.private_hbm)  # post-RoPE q (scaled), k and v, token-major
    att = nl.ndarray((T, NQD), dtype=x.dtype, buffer=nl.private_hbm)  # attention output, token-major
    # prior blocks npb = prior / 128; the window block is logical max(npb - 1, 0), masked off when prior == 0
    pr = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pr, src=prior[0:1, 0:1])
    npb_t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=npb_t, data=pr, op0=nl.right_shift, operand0=7)
    win_t = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=win_t, data=npb_t, op0=nl.add, operand0=-1, op1=nl.maximum, operand1=0)
    npb = nisa.scalar_load(npb_t[0:1, 0:1])
    win = nisa.scalar_load(win_t[0:1, 0:1])
    # -1e30 on the window block's scores when prior == 0, else 0: (min(prior, 1) - 1) * 1e30 on every partition
    pz = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pz, src=prior.ap(pattern=[[0, 128], [1, 1]], offset=0))
    pzf = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=pzf, data=pz, op0=nl.minimum, operand0=1)
    wbias = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=wbias, data=pzf, op0=nl.add, operand0=-1.0, op1=nl.multiply, operand1=1.0e30)
    # 1. QKV projection + bias, RoPE on the q and k heads, q scaled; the new K / V also go to their cache blocks
    for b in nl.static_range(B):
        for st in nl.static_range(S // 128):
            m = b * (S // 128) + st
            xt = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=xt, src=xf[m * 128:(m + 1) * 128, 0:H])
            xT = nl.ndarray((128, HK, 128), dtype=x.dtype, buffer=nl.sbuf)
            for k in nl.static_range(HK):
                kw = min(128, H - k * 128)
                tp = nl.ndarray((kw, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=xt[0:128, k * 128:k * 128 + kw])
                nisa.tensor_copy(dst=xT[0:kw, k, 0:128], src=tp)
            ct = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=ct, src=cf[m * 128:(m + 1) * 128, 0:D])
            sn = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sn, src=sf[m * 128:(m + 1) * 128, 0:D])
            # this tile's physical cache block: block_tables[b, npb + st]
            pb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.dma_copy(dst=pb, src=block_tables.ap(pattern=[[1, 1], [1, 1]], offset=b * MB + st,
                                                      scalar_offset=npb, indirect_dim=1))
            blk = nisa.scalar_load(pb[0:1, 0:1])
            for hh in nl.static_range(NQ + 2 * NKV):
                acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                for k in nl.static_range(HK):
                    kw = min(128, H - k * 128)
                    wt = nl.ndarray((kw, D), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=wt, src=wqkv[k * 128:k * 128 + kw, hh * D:(hh + 1) * D])
                    nisa.nc_matmul(dst=acc, stationary=xT[0:kw, k, 0:128], moving=wt)
                bt = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=bt, src=qkv_bias.ap(pattern=[[0, 128], [1, D]], offset=hh * D))
                xa = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=xa, data1=acc, data2=bt, op=nl.add)
                ot = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                if hh < NQ + NKV:  # [x1, x2] * cos + [-x2, x1] * sin
                    t1 = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=t1, data1=xa, data2=ct, op=nl.multiply)
                    r = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=r[0:128, 0:half], data1=xa[0:128, half:D], data2=sn[0:128, 0:half],
                                       op=nl.multiply)
                    nisa.tensor_scalar(dst=r[0:128, 0:half], data=r[0:128, 0:half], op0=nl.multiply, operand0=-1.0)
                    nisa.tensor_tensor(dst=r[0:128, half:D], data1=xa[0:128, 0:half], data2=sn[0:128, half:D],
                                       op=nl.multiply)
                    rr = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.sbuf)
                    nisa.tensor_tensor(dst=rr, data1=t1, data2=r, op=nl.add)
                    if hh < NQ:
                        nisa.tensor_scalar(dst=ot, data=rr, op0=nl.multiply, operand0=scale)
                    else:
                        nisa.tensor_copy(dst=ot, src=rr)
                else:
                    nisa.tensor_copy(dst=ot, src=xa)
                nisa.dma_copy(dst=qkv[m * 128:(m + 1) * 128, hh * D:(hh + 1) * D], src=ot)
                if hh >= NQ:  # k head g, then v head g: rows 0..127 of this tile's block
                    g = (hh - NQ) % NKV
                    cache = k_cache if hh < NQ + NKV else v_cache
                    nisa.dma_copy(dst=cache.ap(pattern=[[D, 128], [1, D]], offset=g * BS * D, scalar_offset=blk,
                                               indirect_dim=0), src=ot)
    # 2. attention: query tile i sees the 256 keys of tile i - 1 (the cache's window block for i = 0) and tile i;
    # query row p (of the tile) keeps key column x when p + 1 <= x <= p + 128
    for b in nl.static_range(B):
        wb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wb, src=block_tables.ap(pattern=[[1, 1], [1, 1]], offset=b * MB, scalar_offset=win,
                                                  indirect_dim=1))
        wblk = nisa.scalar_load(wb[0:1, 0:1])
        for h in nl.static_range(NQ):
            g = h // GRP
            sk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sk, src=sink.ap(pattern=[[0, 128], [1, 1]], offset=b * NQ + h))
            for i in nl.static_range(S // 128):
                q0 = b * S + i * 128
                qt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=qt, src=qkv[q0:q0 + 128, h * D:(h + 1) * D])
                qtp = nl.ndarray((D, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=qtp, data=qt)
                qT = nl.ndarray((D, 128), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=qT, src=qtp)
                kT = nl.ndarray((D, 256), dtype=x.dtype, buffer=nl.sbuf)
                vv = nl.ndarray((128, 2, D), dtype=x.dtype, buffer=nl.sbuf)
                if i == 0:  # the window block from the cache: K transposed by the access pattern, V token-major
                    nisa.dma_copy(dst=kT[0:D, 0:128], src=k_cache.ap(pattern=[[1, D], [D, 128]], offset=g * BS * D,
                                                                      scalar_offset=wblk, indirect_dim=0))
                    nisa.dma_copy(dst=vv[0:128, 0, 0:D], src=v_cache.ap(pattern=[[D, 128], [1, D]], offset=g * BS * D,
                                                                          scalar_offset=wblk, indirect_dim=0))
                for j in nl.static_range(2):
                    if i + j >= 1:
                        k0 = q0 + (j - 1) * 128
                        kt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                        nisa.dma_copy(dst=kt, src=qkv[k0:k0 + 128, NQD + g * D:NQD + (g + 1) * D])
                        ktp = nl.ndarray((D, 128), dtype=x.dtype, buffer=nl.psum)
                        nisa.nc_transpose(dst=ktp, data=kt)
                        nisa.tensor_copy(dst=kT[0:D, j * 128:(j + 1) * 128], src=ktp)
                        nisa.dma_copy(dst=vv[0:128, j, 0:D],
                                      src=qkv[k0:k0 + 128, NQD + (NKV + g) * D:NQD + (NKV + g + 1) * D])
                ps = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=qT, moving=kT)
                sc = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=sc, src=ps)
                if i == 0:
                    nisa.tensor_scalar(dst=sc[0:128, 0:128], data=sc[0:128, 0:128], op0=nl.add, operand0=wbias)
                s1 = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.sbuf)  # causal: x <= p + 128
                nisa.affine_select(dst=s1, pattern=[[-1, 256]], channel_multiplier=1, on_true_tile=sc,
                                   on_false_value=-1.0e30, cmp_op=nl.greater_equal, offset=128)
                s = nl.ndarray((128, 256), dtype=nl.float32, buffer=nl.sbuf)  # window: x >= p + 1
                nisa.affine_select(dst=s, pattern=[[1, 256]], channel_multiplier=-1, on_true_tile=s1,
                                   on_false_value=-1.0e30, cmp_op=nl.greater_equal, offset=-1)
                mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_reduce(dst=mx, op=nl.maximum, data=s, axis=1, keepdims=True)
                nisa.tensor_tensor(dst=mx, data1=mx, data2=sk, op=nl.maximum)
                nmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=nmx, data=mx, op0=nl.multiply, operand0=-1.0)
                p = nl.ndarray((128, 256), dtype=x.dtype, buffer=nl.sbuf)
                ssum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
                es = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=es, op=nl.exp, data=sk, bias=nmx)
                nisa.tensor_tensor(dst=ssum, data1=ssum, data2=es, op=nl.add)
                rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
                nisa.reciprocal(dst=rs, data=ssum)
                acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
                for j in nl.static_range(2):
                    pT_ps = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                    nisa.nc_transpose(dst=pT_ps, data=p[0:128, j * 128:(j + 1) * 128])
                    pT = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.sbuf)
                    nisa.tensor_copy(dst=pT, src=pT_ps)
                    nisa.nc_matmul(dst=acc, stationary=pT, moving=vv[0:128, j, 0:D])
                o = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
                nisa.dma_copy(dst=att[q0:q0 + 128, h * D:(h + 1) * D], src=o)
    # 3. output projection + bias
    for m in nl.static_range(T // 128):
        at = nl.ndarray((128, NQD), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=at, src=att[m * 128:(m + 1) * 128, 0:NQD])
        aT = nl.ndarray((128, NQD // 128, 128), dtype=x.dtype, buffer=nl.sbuf)
        for k in nl.static_range(NQD // 128):
            tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=at[0:128, k * 128:(k + 1) * 128])
            nisa.tensor_copy(dst=aT[0:128, k, 0:128], src=tp)
        for c in nl.static_range((H + 511) // 512):
            c0 = c * 512
            cw = min(512, H - c0)
            acc = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.psum)
            for k in nl.static_range(NQD // 128):
                wt = nl.ndarray((128, cw), dtype=x.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=wt, src=wo[k * 128:(k + 1) * 128, c0:c0 + cw])
                nisa.nc_matmul(dst=acc, stationary=aT[0:128, k, 0:128], moving=wt)
            bt = nl.ndarray((128, cw), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=bt, src=o_bias.ap(pattern=[[0, 128], [1, cw]], offset=c0))
            ot = nl.ndarray((128, cw), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=ot, data1=acc, data2=bt, op=nl.add)
            nisa.dma_copy(dst=of[m * 128:(m + 1) * 128, c0:c0 + cw], src=ot)
    return out
