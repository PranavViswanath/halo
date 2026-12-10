@nki.jit
def kernel(attn, w, w_scale):
    # attn [B,S,N,D] -> per head a transposed [D, tokens] tile; fp8 weights widened to bf16 by the load DMA
    B, S, N, D = attn.shape
    H = w.shape[1]
    P = 128 if S >= 128 else S
    out = nl.ndarray((B, S, H), dtype=attn.dtype, buffer=nl.shared_hbm)
    for b in nl.affine_range(B):
        for s in nl.affine_range(S // P):
            aT = nl.ndarray((D, N, P), dtype=attn.dtype, buffer=nl.sbuf)
            for n in nl.affine_range(N):
                at = nl.ndarray((P, D), dtype=attn.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=at, src=attn[b, s * P:(s + 1) * P, n, 0:D])
                tp = nl.ndarray((D, P), dtype=attn.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=at)
                nisa.tensor_copy(dst=aT[0:D, n, 0:P], src=tp)
            for hc in nl.static_range((H + 511) // 512):
                h0 = hc * 512
                hw = min(512, H - h0)
                acc = nl.ndarray((P, hw), dtype=nl.float32, buffer=nl.psum)
                for n in nl.affine_range(N):
                    wt = nl.ndarray((D, hw), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.dma_copy(dst=wt, src=w[n * D:(n + 1) * D, h0:h0 + hw])
                    nisa.nc_matmul(dst=acc, stationary=aT[0:D, n, 0:P], moving=wt)
                sc = nl.ndarray((P, hw), dtype=nl.float32, buffer=nl.sbuf)
                nisa.dma_copy(dst=sc, src=w_scale[0:P, h0:h0 + hw])
                ot = nl.ndarray((P, hw), dtype=attn.dtype, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=ot, data1=acc, data2=sc, op=nl.multiply)
                nisa.dma_copy(dst=out[b, s * P:(s + 1) * P, h0:h0 + hw], src=ot)
    return out
