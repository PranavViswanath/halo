"""PE (Tensor Engine) matmul-pass numerics, shared by the functional engine (chip.func h_02) and the hooked reference
(tests/diff/gen_si.py): numpy only, so the container imports the same code.
SOURCED: 'accumulations at FP32 precision' (trainium_inferentia2_arch.md:129; trainium3_arch.md:155); weight-stationary
dataflow, the stationary 'stays in place, while the moving tensor streams through the array' (api-nki-isa-tensor.md:127).
NOT SOURCED: the summation order. WORKING reading (prereg/2zw_numerics_rule.md class 3; ARCHITECTURE PE accumulation row;
t5 derivation from the dataflow): a sequential fp32 sum in partition order k = 0 .. K-1; bracket end 'reverse'. Either is
independent of the tile width N (np.matmul is not: its bits change with N). Each product is rounded to fp32 then added
(bf16 x bf16 products are exact in fp32; for fp32 operands a fused multiply-add is not sourced either)."""
import numpy as np

ORDERS = ('ascending', 'reverse')
ORDER = 'ascending'          # working value; the bracket end is selected only by a sensitivity run


def matmul_pass(stationary, moving, order=None):
    """stationary [K, M], moving [K, N] (fp32 values) -> [M, N] fp32 = sum over k of stationary[k, m] * moving[k, n],
    accumulated one k at a time in fp32 (K ordered adds of a rank-1 product, each rounded to fp32)."""
    order = order or ORDER
    if order not in ORDERS: raise ValueError(order)
    S = np.asarray(stationary, np.float32); V = np.asarray(moving, np.float32)
    K = S.shape[0]
    if V.shape[0] != K: raise ValueError(f'K mismatch {S.shape} vs {V.shape}')
    acc = np.zeros((S.shape[1], V.shape[1]), np.float32)
    ks = range(K) if order == 'ascending' else range(K - 1, -1, -1)
    for k in ks:
        acc += np.multiply.outer(S[k], V[k]).astype(np.float32)     # float32 += float32: one rounding per k
    return acc
