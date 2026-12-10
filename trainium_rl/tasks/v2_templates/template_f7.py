@nki.jit
def kernel(attn, w):
    B, N, D, S = attn.shape
    H = w.shape[1]
    out = nl.ndarray((B, S, H), dtype=attn.dtype, buffer=nl.shared_hbm)
    for b in nl.affine_range(B):
        for s in nl.affine_range(S // 128):
            for hc in nl.affine_range(H // 512):
                acc = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for n in nl.affine_range(N):
                    at = nl.ndarray((D, 128), dtype=attn.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=at, src=attn[b, n, 0:D, s * 128:(s + 1) * 128])
                    wt = nl.ndarray((D, 512), dtype=w.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=wt, src=w[n * D:(n + 1) * D, hc * 512:(hc + 1) * 512])
                    nisa.nc_matmul(dst=acc, stationary=at, moving=wt)
                ot = nl.ndarray((128, 512), dtype=attn.dtype, buffer=nl.sbuf)
                nisa.tensor_copy(dst=ot, src=acc)
                nisa.dma_copy(dst=out[b, s * 128:(s + 1) * 128, hc * 512:(hc + 1) * 512], src=ot)
    return out
