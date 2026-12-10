"""PE matmul pass (chip/pe.py matmul_pass, order 'ascending'), cache-blocked. Same arithmetic as chip/fast/kernels.py
_matmul_asc: per output element acc[m, n] = fp32(acc[m, n] + fp32(S[k, m] * V[k, n])) for k = 0, 1, ..., K - 1 from
+0.0 (no fastmath: no FMA contraction, no reassociation). Only the loop order across DIFFERENT output elements changes:
rows of acc are processed in blocks of MB so a block (MB x N fp32) stays in L1 while k runs, instead of streaming the
whole accumulator once per k. Each element still sees exactly its K operations in ascending k."""
import numpy as np
import numba as nb

MB = 8


@nb.njit(cache=True, nogil=True)
def _matmul_blk(S, V, acc):
    K, M = S.shape
    N = V.shape[1]
    for m0 in range(0, M, MB):
        m1 = min(M, m0 + MB)
        for k in range(K):
            for m in range(m0, m1):
                s = S[k, m]
                for n in range(N):
                    acc[m, n] = acc[m, n] + s * V[k, n]


def matmul_pass(S, V):
    """exact for FINITE fp32 inputs (see chip/fast/kernels.matmul_pass: the caller falls back to chip.pe otherwise)."""
    S = np.ascontiguousarray(S, np.float32); V = np.ascontiguousarray(V, np.float32)
    acc = np.zeros((S.shape[1], V.shape[1]), np.float32)
    _matmul_blk(S, V, acc)
    return acc


@nb.njit(cache=True, nogil=True, parallel=True)
def _matmul_blk_par(S, V, acc):
    """_matmul_blk with the row blocks spread over threads: each block's rows belong to one thread (disjoint writes),
    each element's operations unchanged (k ascending)."""
    K, M = S.shape
    N = V.shape[1]
    nblk = (M + MB - 1) // MB
    for bi in nb.prange(nblk):
        m0 = bi * MB
        m1 = min(M, m0 + MB)
        for k in range(K):
            for m in range(m0, m1):
                s = S[k, m]
                for n in range(N):
                    acc[m, n] = acc[m, n] + s * V[k, n]


def matmul_pass_par(S, V):
    S = np.ascontiguousarray(S, np.float32); V = np.ascontiguousarray(V, np.float32)
    acc = np.zeros((S.shape[1], V.shape[1]), np.float32)
    _matmul_blk_par(S, V, acc)
    return acc
