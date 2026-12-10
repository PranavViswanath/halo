@nki.jit
def kernel(q, k, v):
    BH, S, D = q.shape
    G = BH // k.shape[0]
    scale = float(D) ** -0.5
    out = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
    for b in nl.affine_range(BH):
        for i in nl.static_range(S // 128):
            qt = nl.ndarray((128, D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qt, src=q[b, i * 128:(i + 1) * 128, 0:D])
            qT_ps = nl.ndarray((D, 128), dtype=q.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=qT_ps, data=qt)
            qT = nl.ndarray((D, 128), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qT, src=qT_ps)
            s = nl.ndarray((128, S), dtype=nl.float32, buffer=nl.sbuf)
            for j in nl.static_range(S // 512):
                kt = nl.ndarray((D, 512), dtype=k.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=kt, src=k[b // G, 0:D, j * 512:(j + 1) * 512])
                ps = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ps, stationary=qT, moving=kt)
                sc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_scalar(dst=sc, data=ps, op0=nl.multiply, operand0=scale)
                # causal: keep key j*512 + x <= query i*128 + p
                off = i * 128 - j * 512
                if off >= 511:  # every key visible
                    nisa.tensor_copy(dst=s[0:128, j * 512:(j + 1) * 512], src=sc)
                elif off < -127:  # every key in the future
                    nisa.memset(dst=s[0:128, j * 512:(j + 1) * 512], value=-1.0e30)
                else:
                    nisa.affine_select(dst=s[0:128, j * 512:(j + 1) * 512], pattern=[[-1, 512]], channel_multiplier=1,
                                       on_true_tile=sc, on_false_value=-1.0e30, cmp_op=nl.greater_equal, offset=off)
            nmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=nmx, op=nl.maximum, data=s, axis=1, keepdims=True, negate=True)
            p = nl.ndarray((128, S), dtype=q.dtype, buffer=nl.sbuf)
            ssum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
            rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rs, data=ssum)
            acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
            for j in nl.affine_range(S // 128):
                pT_ps = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=pT_ps, data=p[0:128, j * 128:(j + 1) * 128])
                pT = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=pT, src=pT_ps)
                vt = nl.ndarray((128, D), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v[b // G, j * 128:(j + 1) * 128, 0:D])
                nisa.nc_matmul(dst=acc, stationary=pT, moving=vt)
            o = nl.ndarray((128, D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
            nisa.dma_copy(dst=out[b, i * 128:(i + 1) * 128, 0:D], src=o)
    return out
