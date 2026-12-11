"""Per-task numbers for task suite v2, computed in the toolchain image before training (no device): the template's
and AWS's kernel's emulated time at the production shape through the grading path, the template's correctness on
every graded case (production shape included), and the template's compiler-predicted time (audit reference).

Run: python -m trainium_rl.tasks.v2_precompute <shard> <n_shards> <out.jsonl>   (in halo-nki:cc229)
AWS's kernel time is an eval reference; the reward never reads it.
"""

import hashlib
import json
import os
import resource
import sys
import time
import traceback

import nki
import numpy as np
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.attention.attention_tkg import AttnTKGConfig, attention_tkg
from nkilib.core.mlp.mlp import mlp
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation, MoECTESpec, moe_cte
from nkilib.core.moe.moe_tkg.moe_tkg import moe_tkg
from nkilib.core.output_projection.output_projection_tkg import output_projection_tkg
from nkilib.core.router_topk.router_topk import router_topk
from nkilib.core.output_projection.output_projection_cte import output_projection_cte
from nkilib.core.qkv.qkv import qkv
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.rmsnorm.rmsnorm_quant import RmsNormQuantKernelArgs, rmsnorm_quant_kernel
from nkilib.core.utils.common_types import (ActFnType, ComputationMode, ExpertAffinityScaleMode, NormType,
                                            QuantizationType, RouterActFnType)
from nkilib.core.utils.logging import Logger
from nkilib.experimental.attention.swa_fused_cte import swa_fused_cte

import nki.isa as nisa
import nki.language as nl
from trainium_rl.grader import run_kernel as RK
from trainium_rl.tasks import v2


def _f2_expert(B, H, T, S, D):
    cfg = AttnTKGConfig(B, H, T, S, S, D, 0, tp_k_prior=False, use_pos_id=True, qk_in_sb=True)

    def k(q, ka, va, kp, vp, mask, pos):
        sbm = create_auto_alloc_manager(logger=Logger("SBM"))
        sbm.open_scope()
        out = nl.ndarray((B, H, D, T), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = sbm.alloc_stack((D, B * H * T), dtype=q.dtype, buffer=nl.sbuf)
        ka_sb = sbm.alloc_stack((D, B * T), dtype=ka.dtype, buffer=nl.sbuf)
        for b in range(B):
            nisa.dma_copy(dst=q_sb[0:D, b * H * T:(b + 1) * H * T], src=q[b, 0:D, 0:H, 0:T])
            nisa.dma_copy(dst=ka_sb[0:D, b * T:(b + 1) * T], src=ka[b, 0:D, 0:T])
        o, _ = attention_tkg.func(q_sb, ka_sb, va, kp, vp, mask, out, cfg, sbm, None, pos, None, None, None, None)
        sbm.close_scope()
        return o
    return k


def _a1_expert(d):
    """qkv (ROW fp8, fused RoPE) -> attention_cte -> output_projection_cte (ROW fp8), HBM intermediates; the wrapper's DMAs move
    q / k / v from the projection's [B, S, I] into attention_cte's [B*NQ, S, D] / [B, S, D] and the attention output
    into output_projection_cte's ROW layout [B, S, NQ, D]."""
    B, S, NQ, D = d["B"], d["S"], d["NQ"], d["D"]
    NQD = NQ * D

    def k(x, wqkv, sqkv, wo, so, cos, sin):
        qkv_o = qkv.func(x, wqkv, quantization_type=QuantizationType.ROW, qkv_w_scale=sqkv, fused_rope=True,
                         cos_cache=cos, sin_cache=sin, d_head=D, num_q_heads=NQ, num_kv_heads=1)
        # LNC=2: each library call shards its output over the two cores; every hand-off the other core reads crosses a
        # core_barrier (the library's own pattern, nkilib mlp_tkg_utils / moe_cte bwmm: 'both cores must finish writing')
        nisa.core_barrier(qkv_o, (0, 1))
        q = nl.ndarray((B * NQ, S, D), dtype=x.dtype, buffer=nl.shared_hbm)
        kk = nl.ndarray((B, S, D), dtype=x.dtype, buffer=nl.shared_hbm)
        v = nl.ndarray((B, S, D), dtype=x.dtype, buffer=nl.shared_hbm)
        for b in range(B):
            for h in range(NQ):
                nisa.dma_copy(dst=q[b * NQ + h], src=qkv_o[b, 0:S, h * D:(h + 1) * D])
            nisa.dma_copy(dst=kk[b], src=qkv_o[b, 0:S, NQD:NQD + D])
            nisa.dma_copy(dst=v[b], src=qkv_o[b, 0:S, NQD + D:NQD + 2 * D])
        nisa.core_barrier(q, (0, 1)); nisa.core_barrier(kk, (0, 1)); nisa.core_barrier(v, (0, 1))
        o = attention_cte.func(q, kk, v, scale=D ** -0.5, causal_mask=True, tp_k=True)
        nisa.core_barrier(o, (0, 1))
        o4 = nl.ndarray((B, S, NQ, D), dtype=x.dtype, buffer=nl.shared_hbm)
        for b in range(B):
            for h in range(NQ):
                nisa.dma_copy(dst=o4[b, 0:S, h, 0:D], src=o[b * NQ + h])
        nisa.core_barrier(o4, (0, 1))
        return output_projection_cte.func(o4, wo, quantization_type=QuantizationType.ROW, weight_scales=so)
    return k


def _tkg_decode(B, H, S, D, block_len, swa):
    """attention_tkg for one decode token per sequence (s_active 1) on one KV head: the f2 wrapper with a block KV
    cache (block_len > 0, the active-blocks table) or a sliding window (start_pos_ids)"""
    # both caches token-major [.., S, D]; block KV requires an unstrided first matmul (attention_tkg validation)
    cfg = AttnTKGConfig(B, H, 1, S, S, D, block_len, tp_k_prior=True, use_pos_id=True, qk_in_sb=True,
                        strided_mm1=block_len == 0)

    def run(q, ka, va, kp, vp, table, mask, pos, start):
        sbm = create_auto_alloc_manager(logger=Logger("SBM"))
        sbm.open_scope()
        out = nl.ndarray((B, H, D, 1), dtype=q.dtype, buffer=nl.shared_hbm)
        q_sb = sbm.alloc_stack((D, B * H), dtype=q.dtype, buffer=nl.sbuf)
        ka_sb = sbm.alloc_stack((D, B), dtype=ka.dtype, buffer=nl.sbuf)
        for b in range(B):
            nisa.dma_copy(dst=q_sb[0:D, b * H:(b + 1) * H], src=q[b, 0:D, 0:H, 0])
            nisa.dma_copy(dst=ka_sb[0:D, b:b + 1], src=ka[b, 0:D, 0:1])
        o, _ = attention_tkg.func(q_sb, ka_sb, va, kp, vp, mask, out, cfg, sbm, None, pos, start, None, table, None)
        sbm.close_scope()
        return o

    def paged(q, k_active, v_active, k_cache, v_cache, block_table, mask, pos_f):
        return run(q, k_active, v_active, k_cache, v_cache, block_table, mask, pos_f, None)

    def window(q, k_active, v_active, k_prior, v_prior, pos, mask, pos_f, start_f):  # int32 pos unused: float forms
        return run(q, k_active, v_active, k_prior, v_prior, None, mask, pos_f, start_f)
    return window if swa else paged


def _blocks(aff, block):
    """moe_cte routing metadata from dense affinities [T, E]: each expert's tokens in blocks of ``block`` slots
    (empty slots point at the padding row T), the expert of each block"""
    T, E = aff.shape
    tok, bexp = [], []
    for e in range(E):
        ids = np.nonzero(np.asarray(aff[:, e], np.float32))[0].tolist()
        for i in range(0, len(ids), block):
            chunk = ids[i:i + block]
            tok += chunk + [T] * (block - len(chunk))
            bexp.append(e)
    return np.asarray(tok, np.int32), np.asarray(bexp, np.int32).reshape(-1, 1)


def _c2_expert(d):
    E, H = d["E"], d["H"]
    spec = MoECTESpec(implementation=MoECTEImplementation.shard_on_block)

    def k(x, gu, dn, aff, x_pad, aff_masked, tok, bexp):
        return moe_cte.func(x_pad, aff_masked, gu, dn, tok, bexp, 128, spec, activation_function=ActFnType.SiLU,
                            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)
    pad = lambda p: np.concatenate([p[0], np.zeros((1, H), p[0].dtype)], 0)
    masked = lambda p: np.concatenate([p[3], np.zeros((1, E), p[3].dtype)], 0).reshape(-1, 1)
    return k, [("derive", pad), ("derive", masked), ("derive", lambda p: _blocks(p[3], 128)[0]),
               ("derive", lambda p: _blocks(p[3], 128)[1])]


def _c1_expert(d, pre_norm=True, column_tiling=False):
    """pre_norm: softmax over all experts, top-K, renormalized (ACT1); else top-K, then softmax over the K (ACT2). Both
    equal the task's softmax over the top-K logits. The raw logits are not a task output, so they are not stored
    (skip_store_router_logits); column_tiling is the library's small-T option."""
    T, E = d["T"], d["E"]

    def k(x, w):
        aff = nl.ndarray((T, E), dtype=nl.float32, buffer=nl.shared_hbm)
        idx = nl.ndarray((T, 8), dtype=nl.int32, buffer=nl.shared_hbm)
        r = router_topk.func(x, w, None, None, aff, idx, RouterActFnType.SOFTMAX, 8, 1, 1,
                             router_pre_norm=pre_norm, norm_topk_prob=pre_norm, use_column_tiling=column_tiling,
                             skip_store_router_logits=True)
        return r[2], r[1]
    return k


def _b2_rolling(B, H, W, D):
    """attention_tkg on the rolling cache a sliding-window layer keeps in serving: W slots per sequence (the library takes
    a cache length that is a multiple of 128) holding the W tokens before its position. Slot 0 falls outside the window
    (the active token is its W-th), so the kernel's window starts at slot 1."""
    win = _tkg_decode(B, H, W, D, 0, True)

    def k(q, ka, va, kp, vp, pos, kw, vw, mask, pos_f, start_f):
        return win(q, ka, va, kw, vw, None, mask, pos_f, start_f)
    return k


def _window_rows(cache, pos, W):
    """[B, 1, W, D]: each sequence's W cache rows before its position (ref_b2 reads the last W - 1 of them)"""
    return np.stack([cache[b, 0][int(pos[b, 0]) - W:int(pos[b, 0])] for b in range(cache.shape[0])])[:, None]


def _f8_expert(d):
    """qkv (fused RMSNorm + RoPE, CTE path) -> attention_tkg (flat cache, one active token) -> output_projection_tkg
    -> mlp (DECODE, fused residual add + RMSNorm) -> the final residual add in the wrapper"""
    B, S, H, NQ, D = d["B"], d["S"], d["H"], d["NQ"], d["D"]
    NQD, QI = NQ * D, (NQ + 2) * D
    cfg = AttnTKGConfig(B, NQ, 1, S, S, D, 0, tp_k_prior=False, use_pos_id=True, qk_in_sb=True, out_in_sb=True)

    def k(x, g1, wqkv, cos, sin, kc, vc, wo, g2, wg, wu, wd, mask, pos):
        qkv_o = qkv.func(x.reshape((B, 1, H)), wqkv, fused_norm_type=NormType.RMS_NORM, gamma_norm_weights=g1,
                         norm_eps=1e-6, fused_rope=True, cos_cache=cos.reshape((B, 1, D)),
                         sin_cache=sin.reshape((B, 1, D)), d_head=D, num_q_heads=NQ, num_kv_heads=1)
        nisa.core_barrier(qkv_o, (0, 1))       # LNC=2 hand-off across cores (see _a1_expert)
        qf = qkv_o.reshape((B, QI))
        sbm = create_auto_alloc_manager(logger=Logger("SBM"))
        sbm.open_scope()
        q_sb = sbm.alloc_stack((D, B * NQ), dtype=x.dtype, buffer=nl.sbuf)
        ka_sb = sbm.alloc_stack((D, B), dtype=x.dtype, buffer=nl.sbuf)
        va = nl.ndarray((B, 1, 1, D), dtype=x.dtype, buffer=nl.shared_hbm)
        for b in range(B):
            nisa.dma_copy(dst=q_sb[0:D, b * NQ:(b + 1) * NQ], src=qf.ap(pattern=[[1, D], [D, NQ]], offset=b * QI))
            nisa.dma_copy(dst=ka_sb[0:D, b:b + 1], src=qf.ap(pattern=[[1, D], [1, 1]], offset=b * QI + NQD))
            nisa.dma_copy(dst=va[b, 0, 0:1, 0:D], src=qf[b:b + 1, NQD + D:NQD + 2 * D])
        nisa.core_barrier(va, (0, 1))
        nisa.activation(dst=q_sb, op=nl.copy, data=q_sb, scale=float(D) ** -0.5)  # attention_tkg takes q pre-scaled
        o_sb = sbm.alloc_stack((D, B * NQ), dtype=x.dtype, buffer=nl.sbuf)
        o, _ = attention_tkg.func(q_sb, ka_sb, va, kc, vc, mask, o_sb, cfg, sbm, None, pos, None, None, None, None)
        proj = output_projection_tkg.func(o.reshape((D, B, NQ, 1)), wo)
        nisa.core_barrier(proj, (0, 1))
        sbm.close_scope()
        x1, y = mlp.func(proj.reshape((B, 1, H)), wg, wu, wd, normalization_weights_tensor=g2,
                         normalization_type=NormType.RMS_NORM, fused_add_tensor=x.reshape((B, 1, H)),
                         store_fused_add_result=True, mode=ComputationMode.DECODE)
        nisa.core_barrier(x1, (0, 1)); nisa.core_barrier(y, (0, 1))
        out = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
        a = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.sbuf)
        c = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=a, src=x1.reshape((B, H)))
        nisa.dma_copy(dst=c, src=y.reshape((B, H)))
        nisa.tensor_tensor(dst=a, data1=a, data2=c, op=nl.add)
        nisa.dma_copy(dst=out, src=a)
        return out
    return k


def expert(task):
    """AWS NKI Library kernel on the task's tensors (the bench/f*/check_*.py wrappers): (callable, extra inputs)."""
    f, d = task["family"], task["production"]["dims"]
    if f == "f1":
        return (lambda q, k, v: attention_cte.func(q, k, v, scale=d["D"] ** -0.5, causal_mask=True)), []
    if f == "f2":
        B, H, T, S = d["B"], d["H"], d["T"], d["S"]
        mask = np.zeros((T, B, H, T), np.uint8)
        for kt in range(T):
            mask[kt, :, :, kt:] = 1
        return _f2_expert(B, H, T, S, d["D"]), [mask, np.full((B, T), S, np.float32)]
    if f in ("f3", "f4"):
        return (lambda x, g, wg, wu, wd: mlp.func(x, wg, wu, wd, normalization_weights_tensor=g,
                                                   normalization_type=NormType.RMS_NORM)[0]), []
    if f == "f5":
        return (lambda x, gu, dn, aff, idx, rid: moe_tkg.func(
            x, gu, dn, aff, idx, True, rank_id=rid, activation_fn=ActFnType.SiLU,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)), \
            [np.zeros((d["T"], 4), np.int32), np.zeros((1, 1), np.int32)]
    if f == "f6":
        return (lambda x, g, w: qkv.func(x, w, fused_norm_type=NormType.RMS_NORM, gamma_norm_weights=g, norm_eps=1e-6)), []
    if f == "f7":
        return (lambda a, w: output_projection_cte.func(a, w)), []
    if f == "d1":  # ROW: per-token dynamic e4m3 activations x fp8 weights with [128, I] column scales
        return (lambda x, w, ws: qkv.func(x, w, quantization_type=QuantizationType.ROW, qkv_w_scale=ws)), []
    if f == "d2":  # mode DECODE: AUTO refuses fused norm + quantization
        return (lambda x, g, wg, wu, wd, sg, su, sd: mlp.func(
            x, wg, wu, wd, normalization_weights_tensor=g, normalization_type=NormType.RMS_NORM,
            quantization_type=QuantizationType.ROW, gate_w_scale=sg, up_w_scale=su, down_w_scale=sd,
            mode=ComputationMode.DECODE)[0]), []
    if f == "d3":  # ROW reads attention as [B, S, N, D]
        return (lambda a, w, ws: output_projection_cte.func(a, w, quantization_type=QuantizationType.ROW,
                                                             weight_scales=ws)), []
    if f == "e1":  # rmsnorm_quant takes B <= 2: tokens viewed as [1, B*S, H]; output [1, B*S, H + 4] (scale packed)
        T = d["B"] * d["S"]
        return (lambda x, g: rmsnorm_quant_kernel.func(x.reshape((1, T, d["H"])), g, RmsNormQuantKernelArgs())), []
    if f == "e2":  # fused RoPE routes qkv to its CTE path at every shape
        return (lambda x, w, c, s_: qkv.func(x, w, fused_rope=True, cos_cache=c, sin_cache=s_, d_head=d["D"],
                                             num_q_heads=d["NQ"], num_kv_heads=d["NKV"])), []
    if f == "a1":
        return _a1_expert(d), []
    if f == "b1":
        return _tkg_decode(d["B"], d["H"], d["S"], d["D"], d["BL"], False), \
            [np.ones((1, d["B"], d["H"], 1), np.uint8), np.full((d["B"], 1), d["S"], np.float32)]
    if f == "b2":  # rope_pos_ids = each sequence's position, start_pos_ids = its window start (float32, per query)
        return _tkg_decode(d["B"], d["H"], d["S"], d["D"], 0, True), \
            [np.ones((1, d["B"], d["H"], 1), np.uint8), ("derive", lambda p: p[5].astype(np.float32)),
             ("derive", lambda p: (p[5] - (d["W"] - 1)).astype(np.float32))]
    if f == "b3":
        raise NotImplementedError("no NKI Library kernel covers MLA absorbed decode: attention_tkg / attention_cte "
                                  "take one head dim (<= 512) for K and V, MLA needs K 576 = 512 + 64, V 512; "
                                  "the baseline is the task template (grader baseline_ns fallback)")
    if f == "c1":
        return _c1_expert(d), []
    if f == "c2":
        return _c2_expert(d)
    if f == "c3":
        # the library scales by an fp32 affinity tile: the routing's affinities handed over as float32
        return (lambda x, gu, dn, aff, idx, aff32: moe_tkg.func(
            x, gu, dn, aff32, idx, False, activation_fn=ActFnType.SiLU,
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE)),             [("derive", lambda p: p[3].astype(np.float32))]
    if f == "f8":
        return _f8_expert(d), [np.ones((1, d["B"], d["NQ"], 1), np.uint8), np.full((d["B"], 1), d["S"], np.float32)]
    if f == "d4":
        raise NotImplementedError("the NKI Library MLP takes FP8 in token-generation mode only ('FP8 quantization (static and "
                                  "row-wise, TKG mode only)'): no AWS kernel for fp8 MLP prefill; the baseline is the task "
                                  "template (grader baseline_ns fallback)")
    if f in ("l1", "l2", "l3", "l4", "l5", "l6"):
        raise NotImplementedError("no NKI Library core kernel takes this Level-1 op alone at a [T, N] layout (core/ fuses "
                                  "add / SiLU / softmax / RMSNorm / GEMM into qkv, mlp, attention and rmsnorm_quant): "
                                  "the baseline is the task template (grader baseline_ns fallback)")
    if f == "s2":  # AWS's fused gpt-oss SWA block: it returns (out, k_cache, v_cache), the caches updated in place; the
        # grader judges the caches as the kernel's in-place inputs (task "inplace"), so only out is returned here
        return (lambda x, wqkv, wo, kc, vc, bt, cos, sin, sink, prior, qb, ob: swa_fused_cte.func(
            x, wqkv, wo, kc, vc, bt, cos, sin, sink, prior, qb, ob, scale=d["D"] ** -0.5, sliding_window=v2.SWA_W,
            block_size=v2.SWA_W, num_q_heads=d["NQ"], num_kv_heads=d["NKV"], d_head=d["D"])[0]), []
    if f == "s1":  # attention_cte takes scale 1 with a sliding window: q arrives pre-scaled
        return (lambda q, k, v, sink: attention_cte.func(q, k, v, scale=1.0, causal_mask=True, sink=sink,
                                                         sliding_window=d["W"])), []
    raise KeyError(f)


def expert_variants(task):
    """Every configuration of AWS's kernel that computes the task's exact output: [(name, callable, extra inputs)]. The
    precompute times each and keeps the fastest correct one, so the baseline is the library at its best valid setting."""
    f, d = task["family"], task["production"]["dims"]
    out = [("library default", *expert(task))]
    if f == "b2":
        W = d["W"]
        out.append(("rolling window cache", _b2_rolling(d["B"], d["H"], W, d["D"]),
                    [("derive", lambda p: _window_rows(p[3], p[5], W)), ("derive", lambda p: _window_rows(p[4], p[5], W)),
                     np.ones((1, d["B"], d["H"], 1), np.uint8), np.full((d["B"], 1), W, np.float32),
                     np.full((d["B"], 1), 1, np.float32)]))
    if f == "c1":
        out += [("top-K then softmax (ACT2)", _c1_expert(d, pre_norm=False), []),
                ("ACT1, column tiling", _c1_expert(d, column_tiling=True), []),
                ("ACT2, column tiling", _c1_expert(d, pre_norm=False, column_tiling=True), [])]
    return out


def extra_inputs(task, extra, inputs=None):
    """the expert's extra inputs: fixed arrays, or ("derive", fn) entries built from the case's own inputs (routing
    metadata, padded copies in the library's layout: host-side preparation the NKI Library's contract takes as given);
    ``inputs`` defaults to the production case's"""
    if not any(isinstance(e, tuple) for e in extra):
        return list(extra)
    inputs = v2.build_case(task, task["production"])[0] if inputs is None else inputs
    return [e[1](inputs) if isinstance(e, tuple) else e for e in extra]


def _source_digest(*roots) -> str:
    h = hashlib.sha256()
    for root in roots:
        files = [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.endswith(".py")] if os.path.isdir(root) else [root]
        for p in sorted(files):
            h.update(p.encode()); h.update(open(p, "rb").read())
    return h.hexdigest()


_EXPERT_DIGEST = _source_digest(os.path.abspath(__file__), os.path.dirname(os.path.abspath(sys.modules["nkilib"].__file__)))


def _expert_src(task) -> str:
    """Compile-cache key text for AWS's kernel on a task: the task's dims fix the shapes and closure constants; the digest
    covers this file and the installed nkilib."""
    return f"expert|{task['id']}|{json.dumps(task['production']['dims'], sort_keys=True)}|{_EXPERT_DIGEST}"


def _template_fn(task):
    ns = {"nki": nki, "nisa": nisa, "nl": nl, "np": np}
    exec(task["template"].replace("@nki.jit", ""), ns)
    return ns["kernel"]


def precompute(task):
    row = {"id": task["id"]}
    K = _template_fn(task)
    errs = {}
    for case in [*task["cases"], task["production"]]:
        args, ref = v2.build_case(task, case)
        t0 = time.time()
        run_args = [a.copy() for a in args]    # the launch grid and in-place outputs the grader judges (run_kernel.run)
        out = RK.with_inplace(nki.simulate(K)[RK.LNC](*run_args), run_args, task["inplace"])
        j = RK.judge(task, case, out, ref, args)
        errs[case["name"]] = [j["relerr"], round(time.time() - t0, 1), j["ok"]]
    row["template_relerr"] = errs
    row["template_ok"] = all(e[2] for e in errs.values())
    RK.ncc_driver._reconcile_backend_scheduling_opts = RK._backend_opts_with_program
    args = v2.placeholder_inputs(task)
    # timed on the production case's own inputs and judged there, as the grader times a candidate (run_kernel.run):
    # placeholder values (all ones) send data-dependent programs (positions, routing, block tables) down other paths
    pargs, pref = v2.build_case(task, task["production"])
    # timed, then judged under every production input regime on the compiled program: the grader's path (run_kernel.run)
    tpl = RK.compile_and_emulate(K, args, production=(K, pargs), check=lambda o: RK.judge(task, task["production"], o, pref, pargs),
                                 src=task["template"], regimes=RK.production_regime_checks(task), inplace=tuple(task["inplace"]))
    row.update(chip_hash=(tpl.get("chip") or {}).get("chip_hash"), template_ns=tpl.get("pred_ns"), template_perf_sim_ns=tpl.get("perf_sim_ns"),
               template_alarm=tpl.get("alarm"), template_compile_sec=tpl.get("compile_sec"),
               template_compile_error=tpl.get("compile_error"), template_compile_cache_hit=tpl.get("compile_cache_hit"),
               template_emulate_sec=tpl.get("emulate_sec"), template_regimes_sec=tpl.get("compiled_regimes_sec"),
               template_undefined={k: str(tpl[k])[:300] for k in ("race", "uninitialized_read", "out_of_bounds",
                                                                  "nondeterministic_output") if tpl.get(k)} or None,
               template_chip_mismatch=tpl.get("chip_mismatch"), template_engine=(tpl.get("chip") or {}).get("engine"), template_corners=(tpl.get("chip") or {}).get("corner_totals"), template_profile=(tpl.get("chip") or {}).get("profile"),
               template_held_out=tpl.get("held_out"))
    try:
        variants = expert_variants(task)
    except NotImplementedError as e:  # no AWS kernel for this family: the template is the baseline, the row stands
        row.update(expert_ns=None, expert_none=str(e)[:200])
        return row
    timed = []
    for name, E, extra in variants:
        epargs = pargs + extra_inputs(task, extra)
        unjudged = {}

        def expert_judge(task, case, o, ref, a, unjudged=unjudged):
            """AWS's kernel judged like the template: a wrong output = the chip computing AWS's own kernel wrong (the
            strongest end-to-end check of its semantics). An output in another layout than the task's (a padding row, a
            fused second output) cannot be compared: recorded as unjudged, never as a mismatch."""
            try:
                return RK.judge(task, case, o, ref, a)
            except ValueError as e:
                unjudged["why"] = str(e)[:200]
                return {"ok": True}
        # a regime whose host-prepared metadata takes another shape (routing-sized buffers) cannot run on the program
        # compiled for the production routing: unjudged for AWS's kernel, never an alarm against it
        prod_shapes = [np.shape(e) for e in extra_inputs(task, extra)]
        regimes, skipped = [], []
        for c, a, chk in RK.production_regime_checks(task, expert_judge, lambda a, extra=extra: extra_inputs(task, extra, a)):
            (regimes if [np.shape(x) for x in a[len(args):]] == prod_shapes else skipped).append((c, a, chk))
        ex = RK.compile_and_emulate(E, args + extra_inputs(task, extra), production=(E, epargs),
                                    check=lambda o: expert_judge(task, task["production"], o, pref, pargs),
                                    src=_expert_src(task) + "|" + name, inplace=tuple(task["inplace"]), regimes=regimes)
        ex["regimes_unjudged"] = [c["name"] for c, _, _ in skipped]
        timed.append((name, ex, unjudged.get("why")))
    # a variant counts only when correct and well-defined on every production regime of the compiled program
    bad_keys = ("chip_mismatch", "held_out", "alarm", "race", "uninitialized_read", "out_of_bounds", "nondeterministic_output")
    ok = [v for v in timed if v[1].get("pred_ns") and not any(v[1].get(k) for k in bad_keys)]
    name, ex, why = min(ok, key=lambda v: v[1]["pred_ns"]) if ok else timed[0]
    row.update(expert_variant=name, expert_variants={n: e.get("pred_ns") for n, e, _ in timed},
               expert_ns=ex.get("pred_ns"), expert_perf_sim_ns=ex.get("perf_sim_ns"), expert_alarm=ex.get("alarm"),
               expert_compile_sec=ex.get("compile_sec"), expert_compile_cache_hit=ex.get("compile_cache_hit"),
               expert_emulate_sec=ex.get("emulate_sec"), expert_chip_mismatch=ex.get("chip_mismatch"),
               expert_unjudged=why, expert_engine=(ex.get("chip") or {}).get("engine"), expert_corners=(ex.get("chip") or {}).get("corner_totals"), expert_profile=(ex.get("chip") or {}).get("profile"),
               expert_held_out=ex.get("held_out"), expert_regimes_unjudged=ex.get("regimes_unjudged") or None,
               expert_compile_error=ex.get("compile_error"),
               expert_undefined={k: str(ex[k])[:300] for k in ("race", "uninitialized_read", "out_of_bounds",
                                                               "nondeterministic_output") if ex.get(k)} or None)
    return row


def main():
    shard, n, out_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    job = precompute
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(line)["id"] for line in open(out_path)}
    tasks = [t for i, t in enumerate(v2.all_tasks()) if i % n == shard and t["id"] not in done]
    for t in tasks:
        t0 = time.time()
        try:
            row = job(t)
        except BaseException:  # noqa: BLE001 - record and continue: one shape's failure drops that task
            row = {"id": t["id"], "error": traceback.format_exc()[-1200:]}
        row["sec"] = round(time.time() - t0, 1)
        row["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)   # this shard process's peak so far
        as_cap = resource.getrlimit(resource.RLIMIT_AS)[0]
        row["as_limit_mb"] = None if as_cap == resource.RLIM_INFINITY else as_cap // 2**20  # the cap this row was timed under
        with open(out_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in ("id", "template_ok", "template_ns", "expert_ns", "error", "sec")}),
              flush=True)


if __name__ == "__main__":
    main()
