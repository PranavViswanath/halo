@nki.jit
def kernel(x, w):
    # logits = x @ w; the top K = 8 by max8 + find_index8; affinities = softmax over the chosen logits, dense [T, E]
    T, H = x.shape
    E = w.shape[1]
    K = 8
    P = 128 if T >= 128 else T
    aff = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)
    idx = nl.ndarray((T, K), dtype=nl.int32, buffer=nl.shared_hbm)
    for m in nl.affine_range(T // P):
        xt = nl.ndarray((P, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt, src=x[m * P:(m + 1) * P, 0:H])
        ps = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.psum)
        for k in nl.affine_range(H // 128):
            tp = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=xt[0:P, k * 128:(k + 1) * 128])
            xT = nl.ndarray((128, P), dtype=x.dtype, buffer=nl.sbuf)
            nisa.tensor_copy(dst=xT, src=tp)
            wt = nl.ndarray((128, E), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=w[k * 128:(k + 1) * 128, 0:E])
            nisa.nc_matmul(dst=ps, stationary=xT, moving=wt)
        lg = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lg, src=ps)
        m8 = nl.ndarray((P, 8), dtype=nl.float32, buffer=nl.sbuf)
        nisa.max8(dst=m8, src=lg)
        i8 = nl.ndarray((P, 8), dtype=nl.uint32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=i8, data=lg, vals=m8)
        nmx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nmx, data=m8[0:P, 0:1], op0=nl.multiply, operand0=-1.0)
        ex = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=ex, op=nl.exp, data=lg, bias=nmx)
        keep = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=keep, data=lg, op0=nl.greater_equal, operand0=m8[0:P, K - 1:K])
        sel = nl.ndarray((P, E), dtype=nl.float32, buffer=nl.sbuf)
        ssum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sel, data1=ex, data2=keep, op=nl.multiply)
        nisa.tensor_reduce(dst=ssum, op=nl.add, data=sel, axis=1, keepdims=True)
        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        nisa.tensor_scalar(dst=sel, data=sel, op0=nl.multiply, operand0=rs)
        nisa.dma_copy(dst=aff[m * P:(m + 1) * P, 0:E], src=sel)
        ik = nl.ndarray((P, K), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ik, src=i8[0:P, 0:K])
        nisa.dma_copy(dst=idx[m * P:(m + 1) * P, 0:K], src=ik)
    return aff, idx
