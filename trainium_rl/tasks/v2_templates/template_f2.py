@nki.jit
def kernel(q, k_active, v_active, k_prior, v_prior):
    B, D, H, T = q.shape
    S = k_prior.shape[3]
    out = nl.ndarray((B, H, D, T), dtype=q.dtype, buffer=nl.shared_hbm)
    for b in nl.affine_range(B):
        for t in nl.static_range(T):
            # queries of token t, all H heads: [D, H]
            qt = nl.ndarray((D, H), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qt, src=q[b, 0:D, 0:H, t])
            # scores [H, S + t + 1]: the whole prior cache, then active keys 0..t
            s = nl.ndarray((H, S + t + 1), dtype=nl.float32, buffer=nl.sbuf)
            for j in nl.affine_range(S // 512):
                kt = nl.ndarray((D, 512), dtype=k_prior.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=kt, src=k_prior[b, 0, 0:D, j * 512:(j + 1) * 512])
                ps = nl.ndarray((H, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=qt, moving=kt)
                nisa.tensor_copy(dst=s[0:H, j * 512:(j + 1) * 512], src=ps)
            ka = nl.ndarray((D, t + 1), dtype=k_active.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=ka, src=k_active[b, 0:D, 0:t + 1])
            psa = nl.ndarray((H, t + 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=psa, stationary=qt, moving=ka)
            nisa.tensor_copy(dst=s[0:H, S:S + t + 1], src=psa)
            nmx = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
            p = nl.ndarray((H, S + t + 1), dtype=q.dtype, buffer=nl.sbuf)
            ssum = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
            rs = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rs, data=ssum)
            # out[h, :] = sum_k p[h, k] v[k, :]
            acc = nl.ndarray((H, D), dtype=nl.float32, buffer=nl.psum)
            for j in nl.affine_range(S // 128):
                pT_ps = nl.ndarray((128, H), dtype=q.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=pT_ps, data=p[0:H, j * 128:(j + 1) * 128])
                pT = nl.ndarray((128, H), dtype=q.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=pT, src=pT_ps)
                vt = nl.ndarray((128, D), dtype=v_prior.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v_prior[b, 0, j * 128:(j + 1) * 128, 0:D])
                nisa.nc_matmul(dst=acc, stationary=pT, moving=vt)
            paT_ps = nl.ndarray((t + 1, H), dtype=q.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=paT_ps, data=p[0:H, S:S + t + 1])
            paT = nl.ndarray((t + 1, H), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=paT, src=paT_ps)
            va = nl.ndarray((t + 1, D), dtype=v_active.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=va, src=v_active[b, 0, 0:t + 1, 0:D])
            nisa.nc_matmul(dst=acc, stationary=paT, moving=va)
            o = nl.ndarray((H, D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
            nisa.dma_copy(dst=out[b, 0:H, 0:D, t], src=o)
    return out
