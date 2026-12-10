@nki.jit
def kernel(x, gate_up, down, aff):
    # routed: per expert, its token list from the nonzero affinities (nonzero_with_count), the tokens gathered by
    # index (indirect DMA), the expert MLP on ceil(count / 128) tiles only, and the affinity-scaled rows scatter-added
    # into an fp32 accumulator (dma_compute read-modify-write; indices are unique within one expert)
    T, H = x.shape
    E, _, _, I = gate_up.shape
    out = nl.ndarray((T, H), dtype=x.dtype, buffer=nl.shared_hbm)
    acc = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.private_hbm)
    lists = nl.ndarray((E, T + 1), dtype=nl.int32, buffer=nl.private_hbm)  # per expert: token ids, padding T, count
    zero = nl.ndarray((128, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zero, value=0.0)
    for m in nl.affine_range(T // 128):
        nisa.dma_copy(dst=acc[m * 128:(m + 1) * 128, 0:H], src=zero)
    for e in nl.sequential_range(E):
        col = nl.ndarray((1, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=col, src=aff.ap(pattern=[[T * E, 1], [E, T]], offset=e))  # aff[:, e] on partition 0
        nz = nl.ndarray((1, T + 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=nz, src=col, index_offset=0, padding_val=T)
        nisa.dma_copy(dst=lists[e:e + 1, 0:T + 1], src=nz)
        cnt = nisa.scalar_load(nz[0:1, T:T + 1])
        ntiles = (cnt + 127) // 128

        def tile(i):
            ids = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)  # this tile's token ids, one per partition
            nisa.dma_copy(dst=ids, src=lists.ap(pattern=[[1, 128], [1, 1]], offset=e * (T + 1), scalar_offset=i * 128,
                                                indirect_dim=1))
            xg = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
            nisa.memset(dst=xg, value=0.0)
            nisa.dma_copy(dst=xg, src=x.ap(pattern=[[H, 128], [1, H]], offset=0, vector_offset=ids, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip)
            ag_ = nl.ndarray((128, 1), dtype=aff.dtype, buffer=nl.sbuf)
            nisa.memset(dst=ag_, value=0.0)
            nisa.dma_copy(dst=ag_, src=aff.ap(pattern=[[E, 128], [1, 1]], offset=e, vector_offset=ids, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip)
            a_f = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=a_f, src=ag_)
            xT = nl.ndarray((128, H // 128, 128), dtype=x.dtype, buffer=nl.sbuf)
            for k in nl.affine_range(H // 128):
                tp = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp, data=xg[0:128, k * 128:(k + 1) * 128])
                nisa.tensor_copy(dst=xT[0:128, k, 0:128], src=tp)
            h = nl.ndarray((128, I), dtype=x.dtype, buffer=nl.sbuf)
            for c in nl.static_range((I + 511) // 512):
                i0 = c * 512
                iw = min(512, I - i0)
                ag = nl.ndarray((128, iw), dtype=nl.float32, buffer=nl.psum)
                au = nl.ndarray((128, iw), dtype=nl.float32, buffer=nl.psum)
                for k in nl.affine_range(H // 128):
                    gt = nl.ndarray((128, iw), dtype=gate_up.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=gt, src=gate_up[e, k * 128:(k + 1) * 128, 0, i0:i0 + iw])
                    ut = nl.ndarray((128, iw), dtype=gate_up.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=ut, src=gate_up[e, k * 128:(k + 1) * 128, 1, i0:i0 + iw])
                    nisa.nc_matmul(dst=ag, stationary=xT[0:128, k, 0:128], moving=gt)
                    nisa.nc_matmul(dst=au, stationary=xT[0:128, k, 0:128], moving=ut)
                sg = nl.ndarray((128, iw), dtype=nl.float32, buffer=nl.sbuf)
                nisa.activation(dst=sg, op=nl.silu, data=ag)
                nisa.tensor_tensor(dst=h[0:128, i0:i0 + iw], data1=sg, data2=au, op=nl.multiply)
            hT = nl.ndarray((128, I // 128, 128), dtype=x.dtype, buffer=nl.sbuf)
            for j in nl.affine_range(I // 128):
                tp2 = nl.ndarray((128, 128), dtype=x.dtype, buffer=nl.psum)
                nisa.nc_transpose(dst=tp2, data=h[0:128, j * 128:(j + 1) * 128])
                nisa.tensor_copy(dst=hT[0:128, j, 0:128], src=tp2)
            y = nl.ndarray((128, H), dtype=nl.float32, buffer=nl.sbuf)
            for n in nl.affine_range(H // 512):
                po = nl.ndarray((128, 512), dtype=nl.float32, buffer=nl.psum)
                for j in nl.affine_range(I // 128):
                    dt = nl.ndarray((128, 512), dtype=down.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(dst=dt, src=down[e, j * 128:(j + 1) * 128, n * 512:(n + 1) * 512])
                    nisa.nc_matmul(dst=po, stationary=hT[0:128, j, 0:128], moving=dt)
                nisa.tensor_scalar(dst=y[0:128, n * 512:(n + 1) * 512], data=po, op0=nl.multiply, operand0=a_f)
            dst = acc.ap(pattern=[[H, 128], [1, H]], offset=0, vector_offset=ids, indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add, oob_mode=nisa.oob_mode.skip)

        nl.fori_loop(0, ntiles, tile)
    for m in nl.affine_range(T // 128):
        ot = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ot, src=acc[m * 128:(m + 1) * 128, 0:H])
        nisa.dma_copy(dst=out[m * 128:(m + 1) * 128, 0:H], src=ot)
    return out
