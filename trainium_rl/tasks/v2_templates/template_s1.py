@nki.jit
def kernel(q, k, v, sink):
    # query i sees keys i-W+1..i (W = 128) and a per-head sink logit that joins the softmax denominator only
    BH, S, D = q.shape
    G = BH // k.shape[0]
    W = 128
    out = nl.ndarray((BH, S, D), dtype=q.dtype, buffer=nl.shared_hbm)
    for b in nl.static_range(BH):
        sk = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sk, src=sink.ap(pattern=[[0, 128], [1, 1]], offset=b))  # the head's sink on every partition
        for i in nl.static_range(S // 128):
            q0 = i * 128
            lo = max(0, (q0 - (W - 1)) // 128)
            k0 = lo * 128
            KW = q0 + 128 - k0
            qt = nl.ndarray((128, D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=qt, src=q[b, q0:q0 + 128, 0:D])
            qT_ps = nl.ndarray((D, 128), dtype=q.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=qT_ps, data=qt)
            qT = nl.ndarray((D, 128), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=qT, src=qT_ps)
            kt = nl.ndarray((D, KW), dtype=k.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=kt, src=k[b // G, 0:D, k0:k0 + KW])
            ps = nl.ndarray((128, KW), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=qT, moving=kt)
            sc = nl.ndarray((128, KW), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=sc, src=ps)
            s1 = nl.ndarray((128, KW), dtype=nl.float32, buffer=nl.sbuf)  # causal: key k0 + x <= query q0 + p
            nisa.affine_select(dst=s1, pattern=[[-1, KW]], channel_multiplier=1, on_true_tile=sc,
                               on_false_value=-1.0e30, cmp_op=nl.greater_equal, offset=q0 - k0)
            s = nl.ndarray((128, KW), dtype=nl.float32, buffer=nl.sbuf)  # window: key k0 + x > query q0 + p - W
            nisa.affine_select(dst=s, pattern=[[1, KW]], channel_multiplier=-1, on_true_tile=s1,
                               on_false_value=-1.0e30, cmp_op=nl.greater_equal, offset=k0 - q0 + W - 1)
            mx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=mx, op=nl.maximum, data=s, axis=1, keepdims=True)
            nisa.tensor_tensor(dst=mx, data1=mx, data2=sk, op=nl.maximum)
            nmx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=nmx, data=mx, op0=nl.multiply, operand0=-1.0)
            p = nl.ndarray((128, KW), dtype=q.dtype, buffer=nl.sbuf)
            ssum = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(dst=p, op=nl.exp, data=s, reduce_op=nl.add, reduce_res=ssum, bias=nmx)
            es = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.activation(dst=es, op=nl.exp, data=sk, bias=nmx)
            nisa.tensor_tensor(dst=ssum, data1=ssum, data2=es, op=nl.add)
            rs = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.reciprocal(dst=rs, data=ssum)
            acc = nl.ndarray((128, D), dtype=nl.float32, buffer=nl.psum)
            for j in nl.affine_range(KW // 128):
                pT_ps = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=pT_ps, data=p[0:128, j * 128:(j + 1) * 128])
                pT = nl.ndarray((128, 128), dtype=q.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=pT, src=pT_ps)
                vt = nl.ndarray((128, D), dtype=v.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=vt, src=v[b // G, k0 + j * 128:k0 + (j + 1) * 128, 0:D])
                nisa.nc_matmul(dst=acc, stationary=pT, moving=vt)
            o = nl.ndarray((128, D), dtype=q.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o, data=acc, op0=nl.multiply, operand0=rs)
            nisa.dma_copy(dst=out[b, q0:q0 + 128, 0:D], src=o)
    return out
