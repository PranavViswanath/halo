"""Timing engine of the digital Trainium2 (finish-the-chip step 3; brief halo/claude/timing-engine-brief.md).

predict(neff, inputs=None, brackets=None, proposed=False) ->
  {'rows': {(engine, row_index): (start_ns, end_ns)}, 'dma': {queue: [(start, end, bytes)]}, 'ham': [(t, 'n/k')],
   'total_ns', 'brackets_touched': {id: end_used}, 'refused': [...], + 'instances', 'rules_used', 'notes'}

Correctness stays with chip/func.py: timing runs over func's EXECUTED trace (Machine.trace: one record per executed row
instance, loops and branches resolved by func) and never changes data. Every duration comes from chip/costs.py (REGISTRY
rows by id). A point without a registered value refuses the whole run with the id named ('refused' non-empty, rows {}).

Event model (each step cites its row):
- Row times follow the trace's timestamp semantics (LEDGER 2x Q12): a row STARTS when its engine dispatches it (previous
  row's issue interval over, in order) and waits sit inside the row; its work begins at x = max(dispatch, satisfying
  semaphore update + sem.wake, engine constraints); END = x + interval + tail (raw.stall: completion = issue + interval
  + tail); the engine dispatches the next row at x + interval (latency tails overlap the next issue: LEDGER 2x Q5/Q6b).
  The row's semaphore update lands at END (raw.stall). Control / trigger rows (no interval / tail split registered)
  dispatch the next row at their END.
- In flight: Pool 1 (pool.in_flight); Vector / Scalar schedules needing more than the registered LOWER bound
  (dve.in_flight >= 7, act.in_flight >= 3) refuse (max OPEN-SIL).
- DMA (dma.timeline): trigger -> start latency per path (dma.start_hw_act / dma.start_hw_sp / dma.start_sw) -> packets
  (dma.dge_packet_size; dma.packet_setup + bytes / dma.raw_rate, one in flight per engine, dma.setup_overlap) on
  min(16, ceil(N / 8)) engines (dma.engines_per_transfer), queue order per (queue, engine), round robin across queues
  at packet granularity (dma.queue_arbitration) -> 4 B completion packet per engine (dma.completion_pkt) -> semaphore
  += inc after dma.sem_lag -> waiter after sem.wake.
- PE: Ldweights (pe.ldw_interval), Matmul (pe.mm_interval with pe.fp32_passes / pe.fp8 / pe.small_n and throttle.cap
  L), tails pe.latency_tail; pe.excess_l1 at L = 1; tiled rows refuse (pe.tiling); PSUM same-bank overlap across
  engines without a semaphore (psum.same_bank_order) refuses unless the bracket is chosen.
- Throttle (throttle.*): state 4/8 at start, fixed grid of 8,192 PE cycles at a stated phase (default 0, reported),
  next state 8/8 iff u = sum(busy span x K/128) / window over MATMUL + LDW >= theta.
- Kernel time starts at the first kernel instruction: preamble / postamble excluded (launch.preamble, 2y2 contract);
  instruction fetch inside the kernel: none (fetch.preload: all observed fetch is in the preamble).
"""
import collections, itertools, heapq, math, multiprocessing, os

import numpy as np

from chip import frontend as F, func as FN, costs as C, issue_table as IT, issue_laws as IL, decode as D
from chip.costs import Refuse
HBM_CAP_MIN = min(v for v in C.SPEC["hbm.pair_share"]["v"]["cap"].values())   # below every cap end: no share, no value read

DGE_PATH = {'Activation': 'hw_act', 'SP': 'hw_sp', 'Pool': 'sw'}
# DGE queue per issuing engine = the trace's queue names (tools/traces/q_dmaq.py OWN map; LEDGER 2y3, t3)
DGE_QUEUE = {'Activation': 'qScalarDynamicHW', 'SP': 'qSyncDynamicHW', 'Pool': 'qGpSimdDynamic'}
DEPTH_KEY = {'hw_act': 'hw_act', 'hw_sp': 'hw_sp', 'sw': 'sw'}
SKIP = {0xcc: 'xlate.rules', 0xda: 'xlate.da', 0xdd: 'xlate.dd'}       # executed as nothing (0 slots), cited rows
FP32, BF16, FP16, FP8 = 10, 6, 7, (13, 14, 15)
NEG = -1e18
COMPUTE = {('DVE', 0x6c), ('Pool', 0x21), ('Pool', 0x59), ('DVE', 0x41), ('DVE', 0xe5), ('DVE', 0x46), ('DVE', 0x47), ('DVE', 0x42), ('DVE', 0x43), ('DVE', 0x48), ('DVE', 0x49),
           ('Activation', 0x21), ('Activation', 0x46), ('Activation', 0x47), ('Pool', 0x41), ('Pool', 0x46), ('Pool', 0x47),
           ('Pool', 0x42), ('Pool', 0x43), ('Pool', 0x49), ('Pool', 0xe5),
           ('Activation', 0x24), ('DVE', 0x9b), ('Pool', 0x92)}      # read-accumulator rows: no traced group -> labelled same-engine analogue
INFLIGHT = {'DVE': 'dve.in_flight', 'Activation': 'act.in_flight'}
_NEFF = [None]          # the NEFF being classified (static-queue descriptor blocks)
_NEXT_N = {}            # (core, Ldweights row index) -> N of the next Matmul on the stream (pe.ldw_end working key)


_DT16 = {6, 7}                                    # BE dtype codes: bf16, fp16


def _general(c, eng, r):
    """compute.general (2zw-FIN, tier 1): the engine-general cost of a compute instruction no measured law covers.
    trainium_inferentia2_arch.rst:389-404 'the execution cost of an instruction on VectorE is correlated to N': one input
    tile ~ N cycles, two ~ 2N; :499 the same notes apply to ScalarE, which 'can only read up to one input tensor per
    instruction'; :403 'a static instruction overhead of 100 engine cycles' for small-N / dependent instructions; GpSimd
    128 lanes (:561). occupancy = inputs x N / (elements per cycle) / clock + overhead (N <= 128); elements per cycle: Vector
    at the measured half-width mode (doc_slope: fp32 1, bf16 / fp16 2), Scalar 1, GpSimd pool.elementwise. Inputs = the
    instruction's decoded source operands (fields '*_addr' other than dst); N = the largest decoded operand's elements per
    partition. Never a refusal: a form with no measured law is priced here."""
    c.rule('compute.general')
    names = list(D.fields(r.opcode).keys())
    srcs = sorted({n[:-5] for n in names if n.endswith('_addr') and not n.startswith('dst')})
    nums = []
    for n in names:
        if n.endswith('_num') or n.endswith('_nums'):
            try: v = _fv(r, n)
            except Exception: continue
            nums.append(_prod(v) if isinstance(v, (tuple, list)) else int(v or 0))
    N = max([x for x in nums if x > 0] or [1])
    dts = []
    for n in names:
        if 'dtype' in n:
            try: dts.append(int(_fv(r, n)))
            except Exception: pass
    wide = bool(dts) and all(d in _DT16 for d in dts)
    if eng in ('DVE', 'Activation'):
        # compute.trn2_engine (10 Dec): the trn2-measured engine law. Per element (settled on the trn2 laws of every traced
        # Vector / Scalar form): Vector 1 cycle fp32 / 0.5 cycle 16-bit at 0.96 GHz, Scalar 1 cycle at 1.2 GHz, with NO input-
        # count factor (trn2 TensorTensor, two inputs, streams at the one-input Copy rate). Fixed part: a write-only form at
        # the traced Memset's; otherwise the form's class is not traced -> AVERAGED bracket (compute.trn2_class)
        k_in = 1
        if eng == 'DVE':
            epc = 2.0 if wide else 1.0; ghz = c.val('clk.dve', 'ghz'); tail = c.val('dve.latency_tail', 'tail')
            if not srcs: fixed, mult = c.val('compute.trn2_class', 'dve_write_only'), 1.0
            elif 'Scan' in F.opcode_classes().get(r.opcode, ('', ''))[1]:
                # a recurrence along the free axis (each element needs the previous output): the traced scan's class
                fixed, mult = c.val('compute.trn2_class', 'dve_scan_fixed'), 2.0
            else:
                # element-independent (every form that reaches here: selects, shuffles, copies, bit ops, reductions, top-8)
                fixed, mult = c.val('compute.trn2_class', 'dve_stream_fixed'), 1.0
        else:
            epc = 1.0; ghz = c.val('clk.others', 'ghz'); tail = c.val('act.latency_tail', 'tail')
            fixed, mult = c.val('compute.trn2_act_fixed', 'fixed'), 1.0
        iv = fixed + mult * N / epc / ghz
        p = dict(kind='work', interval=iv, tail=tail, label=f'compute.general (trn2 engine law: N {N} / {epc:g} per cycle x {mult:g} + {fixed:g} ns)')
        if eng in INFLIGHT: p['inflight'] = INFLIGHT[eng]
        return p
    k_in = max(1, len(srcs)); cyc = c.val('pool.elementwise', 'cyc'); ghz = c.val('clk.others', 'ghz')
    epc = (2.0 if wide and cyc == C.SPEC['pool.elementwise']['v']['cyc']['lanes'] else 1.0) / cyc   # 16-bit: two per lane
    tail = c.val('pool.elementwise', 'tail')
    iv = k_in * N / epc / ghz
    if N <= 128: iv += c.val('compute.general', 'overhead_cyc') / ghz          # GpSimd: transferred (no traced Pool compute)
    p = dict(kind='work', interval=iv, tail=tail, label=f'compute.general ({k_in} in x N {N} / {epc:g} per cycle, tier-1 rule)')
    if eng in INFLIGHT: p['inflight'] = INFLIGHT[eng]
    return p


def _table(c, eng, r, busy=False):
    """issue.laws (WORKING t3, labelled): occupancy = a + b x elements, tail c -> work plan (chip/issue_laws.py)."""
    c.rule('issue.laws')
    fi = IT.features(r)
    if eng == 'Pool' and r.opcode == 0x59:
        # pool.topk (t1, nki.isa.topk 'Estimated instruction cost: 4*n + k GpSIMD Engine cycles per instruction'; the
        # 16-partition groups run in parallel, one per GpSimd core) at the Pool clock
        n, k = FN._f(r, 'n'), FN._f(r, 'k')
        c.rule('pool.topk')
        p = dict(kind='work', interval=(4 * n + k) / c.val('clk.others', 'ghz'), tail=c.val('pool.elementwise', 'tail'), label='pool.topk (doc 4n + k)')
        if busy: p['busy'] = True; p['K'] = _fv(r, 'K')
        return p
    if eng == 'Pool' and r.opcode == 0x21:
        # pool.activation (2zw-FAM, AVERAGED): GpSimd ACTIVATE, n elements per partition x cycles per element / Pool clock;
        # corners doc4 ('throughput of reverse square root on GpSIMD Engine is 4x lower than Scalar Engine', 1 elem / cycle)
        # and elementwise (1 cycle per element)
        n = fi[2] if fi[2] and fi[2] > 0 else _prod(_fv(r, 'src_num'))
        cyc = c.val('pool.activation', 'cyc'); ghz = c.val('clk.others', 'ghz')
        p = dict(kind='work', interval=n * cyc / ghz, tail=c.val('pool.elementwise', 'tail'), label=f'pool.activation ({cyc} cyc/elem)')
        if busy: p['busy'] = True; p['K'] = _fv(r, 'K')
        return p
    if fi[2] is not None and fi[2] < 0:
        return _general(c, eng, r)       # features undecodable (n = -1): never a 1 ns law; the tier-1 general rule prices it
    corner = c.val('issue.runtime', 'corner') if IL.affected(eng, f'{r.opcode:02x}', fi[0], fi[1], fi[3]) else None
    got = IL.occupancy(eng, f'{r.opcode:02x}', *fi, corner=corner, runtime=RUNTIME if RUNTIME in IL.RT_ORDER else None)
    if got is None and eng == 'Pool':
        # pool.elementwise (WORKING, doc-derived): GpSimd has 128 parallel 32-bit lanes across 8 processors
        # (trainium_inferentia2_arch.rst:561) and no traced compute row: n elements per partition x cycles per element / Pool clock
        n = fi[2] if fi[2] and fi[2] > 0 else _prod(_fv(r, 'dst_num'))
        cyc = c.val('pool.elementwise', 'cyc'); ghz = c.val('clk.others', 'ghz')
        if cyc == C.SPEC['pool.elementwise']['v']['cyc']['lanes'] and str(fi[0]) in IL.DT16 and str(fi[1]) in IL.DT16:
            cyc = cyc / 2        # lanes: 16-bit operands run two per 32-bit lane (trainium_inferentia2_arch.rst:561-565)
        p = dict(kind='work', interval=n * cyc / ghz, tail=c.val('pool.elementwise', 'tail'),
                 label=f'pool.elementwise (doc lanes, working {cyc} cyc/elem)')
        if busy: p['busy'] = True; p['K'] = _fv(r, 'K')
        return p
    if got is None: raise Refuse('issue.laws', f'{eng} {r.opcode:02x} {fi}: no law on this engine')
    iv, tail, lab = got
    if eng == 'DVE' and fi[2] and 0 < fi[2] <= 128:
        # dve.static_overhead (2zw-FAM, AVERAGED): 'a static instruction overhead of 100 engine cycles' for back-to-back
        # Vector instructions with small N (trainium_inferentia2_arch.rst:401-403); silicon: tensor_scalar n 128 runs
        # +132 ns over the law while n 512 is exact (cells/timing/engine_balance.txt). Corners 0 / 100 cycles.
        iv = iv + c.val('dve.static_overhead', 'cyc') / c.val('clk.dve', 'ghz')
    p = dict(kind='work', interval=iv, tail=tail, label=lab)
    if eng in ('DVE', 'Activation') and fi[2] and fi[2] > 0:
        p['per_elem'] = fi[2] * IL.doc_slope(eng, fi[0], fi[1])       # the per-element part at the traced mode (dve.perf4x, sbuf.stride)
        p['dts'] = (fi[0], fi[1])
    if eng in INFLIGHT: p['inflight'] = INFLIGHT[eng]
    if busy: p['busy'] = True; p['K'] = _fv(r, 'K')
    if eng == 'Activation' and r.opcode == 0x21: p['act'] = True
    return p


RUNTIME = None      # None = the pinned runtime's working values; the replay sets the trace's runtime ('2.27', '2.28', ...)


def _static_plan_227(blk, q, c):
    """rt 2.27 static packetization (LEDGER runtime facts: static packets 4,000 / 32,000 B under 2.27; 2zw-T rule POST-HOC
    from cs149 stream fd1k / fd2k / transpose_1024, all three rt-2.27 traces): per descriptor, rows (dim-0 runs) split
    into 16 consecutive groups, one per DMA engine. COPY: consecutive rows merge up to 32 KiB when HBM-contiguous, up to
    4,096 B otherwise (fd1k 4,000 B rows stay single; transpose 8 x 512 = 4,096; fd2k 4 x 8,000 = 32,000); the 4 B
    completion rides on each engine's last packet. CAST: one packet per destination row, separate 4 B completion per
    engine. Plus one descriptor record per descriptor spanning its packets (added after the simulation)."""
    ne = int(c.val('dma.static_packets', 'engines')); engines = [[] for _ in range(ne)]; descs = []; sep = False
    for d in blk.get('desc') or []:
        fs, ft = d.get('from_sizes') or [], d.get('from_steps') or []
        tsz, tst = d.get('to_sizes') or [], d.get('to_steps') or []
        cast = d.get('op') == 'cast'
        hbm_steps, hbm_sizes = (ft, fs) if d.get('to') == 'SB' else (tst, tsz)
        if not (tsz if cast else fs): continue
        run = int((tsz if cast else fs)[0]); nrows = int(np.prod((tsz if cast else fs)[1:])) if len((tsz if cast else fs)) > 1 else 1
        if run <= 0 or nrows <= 0: continue
        contig = len(hbm_sizes) > 1 and int(hbm_steps[1]) == int(hbm_sizes[0])
        cap = 32768 if contig else 4096
        per = -(-nrows // ne); di = []
        for j in range(ne):
            rows = max(0, min(per, nrows - j * per))
            if not rows: continue
            k = 1 if cast else max(1, min(rows, cap // run))
            sizes = [run * k] * (rows // k) + ([run * (rows % k)] if rows % k else [])
            if cast: sep = True
            else: sizes[-1] += 4
            for b in sizes: engines[j].append((c.cost('dma.packet', nbytes=b), b))
            di.append((j, len(engines[j]) - len(sizes), len(engines[j])))
        descs.append(dict(bytes=run * nrows, idx=di))
    return dict(N=sum(len(e) for e in engines), E=None, engines=engines, bytes=sum(d['bytes'] for d in descs), queue='static:' + q,
                merged_completion=not sep, descs=descs)


def _static_rt(c):
    """dma.static_runtime: which runtime's static-DMA path applies. A replay takes its trace's runtime (2.30 static was never
    observed: the 2.28 path); the pinned runtime (2.36, unmeasured) is the bracket {2.27, 2.28}, AVERAGED."""
    if RUNTIME == '2.27': return '2.27'
    if RUNTIME in ('2.28', '2.30'): return '2.28'
    return c.val('dma.static_runtime', 'mode')


def _static_plan(core, eng, r, c):
    """c1 static-queue transfer: descriptor block bytes (func.h_c1's lookup) -> dma.static_packets."""
    n = _NEFF[0]; q = bytes.fromhex(_fv(r, 'queue_name')).split(b'\0')[0].decode('latin1'); bid = _fv(r, 'dbg_sem_index')
    blocks = [d for d in n.dma.get((core, eng), []) if d.get('id') == bid and (d.get('queue') or d.get('instance_name')) == q]
    if len(blocks) != 1: raise Refuse('dma.static_packets', f'c1 queue {q!r} block {bid}: {len(blocks)} descriptor lists')
    # the rt 2.27 rule was derived from copy / cast traces only: DMA-compute (fma) blocks take the general plan at either end
    if _static_rt(c) == '2.27' and not any(d.get('op') in FN.DESC_REDUCE for d in blocks[0].get('desc') or []): return _static_plan_227(blocks[0], q, c)
    nb = 0; cap = c.val('dma.static_packets', 'cap'); ne = int(c.val('dma.static_packets', 'engines')); sizes = []
    for d in blocks[0].get('desc') or []:
        if d.get('op') in FN.DESC_REDUCE:
            # dma.compute_rmw (2zw-FIN, AVERAGED; dma_compute fma and sendrecv_compute add / min / max alike): the engine reads
            # every source and writes the destination; 'bytes' = the
            # bytes moved relative to a copy ((k + 1) / 2 for k sources), 'copy' = priced as one copy
            k = len(d.get('from_arr') or []); f = (k + 1) / 2 if c.val('dma.compute_rmw', 'mode') == 'bytes' else 1.0
            b = int(round(int(np.prod(d.get('to_sizes') or [0])) * f)); nb += b
            sizes += [cap] * (b // cap) + ([b % cap] if b % cap else [])
            continue
        # dma.static_packets + hbm.access_eff: a packet carries CONTIGUOUS bytes only. Rows (dim-0 runs) merge into cap-sized
        # packets when the HBM side is contiguous; otherwise every row is its own packet(s) (the rt 2.27 traced rule,
        # _static_plan_227: '4,000 B rows stay single'); a cast moves one destination row per packet. Small strided rows
        # therefore pay one packet setup each (the doc's overhead-dominated small transfers).
        fs, ft = d.get('from_sizes') or [], d.get('from_steps') or []
        tsz, tst = d.get('to_sizes') or [], d.get('to_steps') or []
        cast = d.get('op') == 'cast'
        hbm_steps, hbm_sizes = (ft, fs) if d.get('to') == 'SB' else (tst, tsz)
        dims = tsz if cast else fs
        if not dims: continue
        run = int(dims[0]); nrows = int(np.prod(dims[1:])) if len(dims) > 1 else 1; b = run * nrows; nb += b
        contig = len(hbm_sizes) <= 1 or int(hbm_steps[1]) == int(hbm_sizes[0])
        if contig and not cast:
            # HBM-contiguous copy rows merge up to the contiguous cap (traced rt 2.28: 2 x 2,048 -> one 4,100 B packet, 2 x 4,096 ->
            # one 8,196 B packet on engine 0; rt 2.27: up to 32,000 B) -- the rt 2.27 rule on every runtime
            cc_ = int(c.val('dma.static_packets', 'contig_cap'))
            sizes += [cc_] * (b // cc_) + ([b % cc_] if b % cc_ else [])
        else:
            per = [cap] * (run // cap) + ([run % cap] if run % cap else [])
            sizes += per * nrows
    # data packets round robin from engine 0, and EVERY one of the ne engines takes part in the transfer's completion (traced
    # rt 2.28 / 2.30, 26 trn2 training traces, 10 Dec: each transfer's data on engine 0.., a 4 B packet on each other engine).
    # COPY: the 4 B rides on a data engine's last packet (b2: 2,048 + 4 = 2,052 B), an engine with no data sends 4 B alone;
    # CAST: separate 4 B on every engine (b3: 1,024 B and 4 B packets; trigger appends dma.completion_pkt) -- the rt 2.27 rule
    cast_blk = any(d.get('op') == 'cast' for d in blocks[0].get('desc') or [])
    eng_sizes = [[] for _ in range(ne)]
    for i, b in enumerate(sizes): eng_sizes[i % ne].append(b)
    if not cast_blk: eng_sizes = [(es[:-1] + [es[-1] + 4]) if es else [4] for es in eng_sizes]
    engines = [[(c.cost('dma.packet', nbytes=b), b) for b in es] for es in eng_sizes]
    return dict(N=sum(len(e) for e in engines), E=cap, engines=engines, bytes=nb, queue='static:' + q, merged_completion=not cast_blk)


ALL_CELLS = frozenset((i, j) for i in range(4) for j in range(4))


def _tiling(c, r):
    """pe.tiling, AVERAGED {serial, concurrent}: the 32 x 32 quarters of the 128 x 128 array a Matmul / Ldweights occupies
    (row_grp / col_grp: 4-bit masks of 32-row / 32-column groups; api tile_position / tile_size). An untiled op (15, 15)
    occupies all 16 and reads no bracket. serial: every tiled op occupies the whole array (no overlap, the upper bound);
    concurrent: only its own quarters, so a tile whose quarters are free streams while another tile on disjoint quarters
    still runs (chip.timing.Sim keeps a free time per quarter). The op's own duration never shrinks: it streams its N
    columns either way; the only gain is overlap with a disjoint tile."""
    rg, cg = _fv(r, 'row_grp') & 15, _fv(r, 'col_grp') & 15
    if (rg, cg) == (15, 15) or c.val('pe.tiling', 'mode') == 'serial': return ALL_CELLS
    return frozenset((i, j) for i in range(4) if rg >> i & 1 for j in range(4) if cg >> j & 1) or ALL_CELLS


def _fv(r, name):
    return FN._f(r, name)


def _prod(t):
    return int(np.prod(t)) if len(t) else 1


def _hdr_update(r):
    return r.raw[7] if (r.opcode != 0xda and r.raw[6]) else None


# ---------------------------------------------------------------- static classification (before func runs)
def _double_row(c, r, dt):
    """pe.fp8_double_row (t1, trainium2_arch.rst arch-trn2-double-fp8): K 256 in the time of a bf16 K 128 matmul. The moving
    AP's outermost dim of 2 is the packed contraction half, so the streamed columns are src_num / 2."""
    v = _fv(r, 'perf_opt')
    if not v: return False
    sn = _fv(r, 'src_num')
    if v != 1 or dt not in (14, 15) or not sn or sn[-1] != 2 or _fv(r, 'col_grp') != 15:
        raise Refuse('pe.fp8_double_row', f'perf_opt {v} dtype {dt} src_num {sn} col_grp {_fv(r, "col_grp")}: only double_row (1) on fp8 e4m3 / e5m2, outer dim 2, no column tiling')
    c.rule('pe.fp8_double_row')
    return True


def classify(core, eng, r, c):
    """row -> plan dict (kind + static costs). Raises Refuse naming the REGISTRY id that lacks a value."""
    op = r.opcode
    if op in SKIP:
        c.rule(SKIP[op])
        # da rows have their own layout (bytes 4-7 = x_src_idx_addr: decode_table da, chip.func 'extension row: different
        # layout'): no semaphore header to check
        if op != 0xda and (r.raw[4] or r.raw[6]): raise Refuse(SKIP[op], f'{op:02x} row with a semaphore wait / update but executed as nothing')
        return dict(kind='skip')
    if (eng, op) in COMPUTE:
        return _table(c, eng, r)
    if op == 0x01 and eng == 'PE':
        # pe.weight_buffer (SETTLED, double-buffered): the load occupies the weight path, not the stream stage
        cells = _tiling(c, r)
        dt = _fv(r, 'dtype'); c.rule('pe.weight_buffer')
        if dt == FP32: load = c.val('pe.ldw_interval', 'fp32_128')
        elif dt in (BF16, FP16) or dt in FP8: load = c.val('pe.ldw_interval', 'bf16_128')     # fp16 at the bf16 rate (t1)
        else: raise Refuse('pe.ldw_interval', f'Ldweights dtype {dt}: load occupancy not registered')
        K, M = _fv(r, 'K'), _fv(r, 'M')
        if _fv(r, 'perf_opt'):
            _double_row(c, r, dt)      # legality; the double-FP8 LoadStationary takes the bf16 load's time (pe.fp8_double_row, t1)
            K = K * c.val('pe.fp8_double_row', 'counter_k')
        load = load * max(M, 1) / 128 if M < 128 else load      # fewer weight columns: proportionally shorter load (labelled law)
        return dict(kind='ldw', cells=cells, load=load, K=K, dt=dt, tmode=int(bool(_fv(r, 'transpose'))), gap=c.val('pe.dispatch_gap', 'gap'))
    if op == 0x02 and eng == 'PE':
        cells = _tiling(c, r)
        dt = _fv(r, 'dtype')
        dr = _double_row(c, r, dt)
        if dt == FP16: passes = c.val('pe.fp32_passes', 'bf16')        # 'roughly 4x higher than BF16/FP16/TF32/cFP8' (t1): fp16 = bf16 rate
        elif dt == FP32: passes = c.val('pe.fp32_passes', 'fp32')        # plain and LowHigh (fp32_mode 3) rows alike: 2 (pe_mech: 853 = 2 x 512 / 2.4 / 0.5)
        elif dt == BF16: passes = c.val('pe.fp32_passes', 'bf16')
        elif dt in FP8: passes = c.val('pe.fp8', 'passes')
        else: raise Refuse('pe.fp32_passes', f'Matmul dtype {dt}: pass count not registered')
        if dt == FP32 and _fv(r, 'transpose'):
            # pe.transpose_mode (trainium2_arch.rst:131-133, t1): 'transpose mode ... 2x speedup in FP32 transpose'
            c.rule('pe.transpose_mode'); passes = passes / 2
        return dict(kind='mm', cells=cells, passes=passes, N=_prod(_fv(r, 'src_num')) // (2 if dr else 1), K=_fv(r, 'K') * (c.val('pe.fp8_double_row', 'counter_k') if dr else 1), gap=c.val('pe.dispatch_gap', 'gap'))
    if op == 0x49 and eng == 'DVE':
        if _fv(r, 'dtype') != FP32: raise Refuse('dve.issue', f'Memset dtype {_fv(r, "dtype")}: only fp32 MEMSET is registered')
        n = _prod(_fv(r, 'dst_num'))
        return dict(kind='work', interval=c.cost('dve.issue', n=n), tail=c.val('dve.latency_tail', 'tail'), inflight='dve.in_flight')
    if op == 0x21 and eng == 'Activation':
        n = _prod(_fv(r, 'src_num'))
        if (_fv(r, 'in_dtype_s'), _fv(r, 'out_dtype'), n) != (FP32, FP32, 512):
            raise Refuse('act.issue', f'Activate in {_fv(r, "in_dtype_s")} out {_fv(r, "out_dtype")} {n} elements: only fp32 512 is registered')
        return dict(kind='work', interval=c.val('act.issue', 'fp32_512'), tail=c.val('act.latency_tail', 'tail'), inflight='act.in_flight', act=True)
    if op == 0x23 and eng == 'Activation':
        return dict(kind='tload', dur=c.val('act.table_load', 'load'))
    if op == 0xb2:
        return dict(kind='ctl', dur=c.val('ctl.move', 'dur'))      # DGE shape move: a sequencer register write (ctl.move)
    if op == 0xa4:
        c.rule('xlate.rules'); return dict(kind='ctl', dur=c.val('ctl.nop_notify', 'nop'))
    if op in (0xd0, 0xde):
        # xlate.d0_de (a): one engine-local slot priced as the measured NOP (no NKI call emits them: 0 rows in 846 sweep
        # kernels incl. rng / dropout / rand_set_state and in the 48 traces; priced, never refused)
        c.rule('xlate.d0_de'); return dict(kind='ctl', dur=c.val('ctl.nop_notify', 'nop'))
    if op in (0xa7, 0xa8):
        # a8 AluOp (register ALU, nki.isa register_alu): a sequencer register operation like a7 Move -> the same row
        # (ctl.move: the measured NOP duration, brackets 13 / 32)
        return dict(kind='ctl', dur=c.val('ctl.move', 'dur'))
    if op == 0xa9:
        if (r.raw[12] & 7) not in (1, 3, 4, 5): raise Refuse('ctl.compare_branch', f'condition {r.raw[12] & 7}: only the compiled conditional forms (IsLT / IsEQ / IsNE / IsGE) are priced')
        return dict(kind='ctl', dur=c.val('ctl.compare_branch', 'cond'))
    if op == 0xb0:
        w = sum(bin(b).count('1') for b in bytes(r.raw[32:64]))
        sems = [32 * i + b for i, v in enumerate(np.frombuffer(bytes(r.raw[32:64]), '<u4')) for b in range(32) if (int(v) >> b) & 1]
        return dict(kind='ctl', dur=c.cost('ctl.range_clear', engine=eng, width=w), clear=sems)
    if op == 0xb1:
        return dict(kind='ctl', dur=c.val('ctl.set_ordering_mode', 'dur'))
    if op == 0xa2:
        return dict(kind='drain', dur=c.val('ctl.drain', 'dur'))
    if op == 0xa0:
        return dict(kind='wait', dur=c.val('ctl.event_wait', eng))
    if op == 0xd5:
        c.rule('xlate.d5'); return dict(kind='d5')
    if op == 0xd4:
        if eng not in DGE_PATH: raise Refuse('dma.start_dist', f'd4 issued on {eng}: no start latency registered for this engine')
        path = DGE_PATH[eng]
        rt = RUNTIME if RUNTIME in ('2.28', '2.30') else 'pinned'        # runtime-bracketed rows (costs.AVERAGED)
        dur = c.val('dma.trigger_hw', rt) if path != 'sw' else c.val('dma.trigger_sw', rt)
        return dict(kind='dge', dur=dur, path=path, xfer=_xfer_plan(r, path, c))
    if op == 0xc1:
        c.rule('xlate.c1_count')
        return dict(kind='dge', dur=_c1_dur(eng, c), path='static', xfer=_static_plan(core, eng, r, c))
    if op in (0xce, 0xcd):
        # ctl.tensor_access (t1, trainium_inferentia2_arch.rst:773-774): a register load / store is one tensor access of
        # one element: 'Initiating a tensor access request ... incurs a static overhead approximately 60 cycles'
        # generation-transferred (inf2 text, no trn2 ce / cd row traced): AVERAGED {doc 60 cycles, move = priced as the
        # traced trn2 register move (ctl.move)}
        ghz = c.val('clk.dve', 'ghz') if eng == 'DVE' else c.val('clk.others', 'ghz')
        if c.val('ctl.tensor_access', 'mode') == 'move': return dict(kind='ctl', dur=c.val('ctl.move', 'dur'))
        return dict(kind='ctl', dur=c.val('ctl.tensor_access', 'cyc') / ghz)
    if op == 0xbf:
        # bf Sb2sbCollective (sendrecv gpsimd_dma): GpSimd's integrated DMA moves this core's tile, B / 153 B/ns + start
        nb = _fv(r, 'num_active_channels') * _prod(_fv(r, 'src_num')) * {6: 2, 7: 2, 10: 4, 8: 4, 9: 4, 2: 1, 3: 1, 4: 2, 5: 2}.get(_fv(r, 'src_dtype'), 4)
        # OPEN (review 9 Dec): the integrated DMA 'can move data in parallel to computation on GpsimdE'
        # (trainium2_arch.rst:190), but chip.func h_bf writes the destination in GpSimd's own program order; releasing
        # GpSimd here without an asynchronous actor in the race detector would time an early read as overlapping while
        # judging it ordered (a false win). GpSimd stays held for the transfer (a false loss) until both halves move.
        return dict(kind='ctl', dur=c.val('dma.gpsimd_integrated', 'fixed') + nb / c.val('dma.gpsimd_integrated', 'rate'))
    if op == 0xd8:
        c.rule('xlate.d8_other')                     # working (a); duration: the c1 doorbell WRITE on the same engine (analogue)
        return dict(kind='ctl', dur=_c1_dur(eng, c))
    if eng in ('DVE', 'Activation', 'Pool'):
        if any(n.endswith('_addr') for n in D.fields(op)):
            return _general(c, eng, r)                  # touches tensors: per-element law (compute.general)
        # no tensor operand (e.g. 69 LoadMaskSelect: an immediate into an engine register): a sequencer register operation
        # (ctl.move: the measured NOP duration, brackets 13 / 32)
        return dict(kind='ctl', dur=c.val('ctl.move', 'dur'))
    raise Refuse(f'cost.{op:02x}.{eng}', f'opcode {op:02x} ({F.opcode_classes().get(op, ("?", "?"))[1]}) on {eng}: no REGISTRY row gives its duration')


C1_DUR = {'SP': 58.0, 'Pool': 46.0}     # c1 doorbell row duration, trace medians (cells/timing/measure.json: SP c1 58, Pool c1 46; t3)


def _c1_dur(eng, c):
    # SP c1 differs by runtime (58 ns rt 2.27, 144 ns rt 2.28, same form): dma.c1_doorbell, pinned = AVERAGED over the two;
    # a replay at a measured runtime takes that runtime's value (like for like)
    if eng == 'SP':
        return c.val('dma.c1_doorbell', _static_rt(c))      # one runtime choice for the whole static path (dma.static_runtime)
    return C1_DUR.get(eng, C1_DUR['SP'])


def _da_of(r):
    for rows in _NEFF[0].streams.values():
        if r.index + 1 < len(rows) and (rows[r.index] is r or bytes(rows[r.index].raw) == bytes(r.raw)) and rows[r.index + 1].opcode == 0xda:
            return rows[r.index + 1]
    raise Refuse('dma.transpose_rate', 'extended d4 without its da row')


def _xfer_plan(r, path, c):
    """packets per engine for one d4 transfer: dma.dge_packet_size (+ dma.dge_packet_above_8k), dma.engines_per_transfer,
    dma.cast_packet. Returns dict(N, E, engines=[[(dur, bytes), ...] per engine])."""
    raw = r.raw
    if raw[15] in (2, 3):
        # dma.transpose_rate (2zw-FAM): the tile is in the da row (x_tile_rows x x_tile_cols); 'doc' = the bytes as a copy of
        # tile rows at the documented throughput share (trainium2_arch.rst:264 HBM source 'up to 90%', :283 SBUF2SBUF 'up
        # to 50%'); 'element' = one packet per destination row (the lower bound). Averaged (costs.AVERAGED).
        es = {6: 2, 7: 2, 10: 4}.get(raw[62], 2)
        if raw[15] == 2:   # src_num[1] tiles per instruction (1 on SBUF -> SBUF; the HBM-source form packs several)
            da = _da_of(r); R, Cn = FN._f(da, 'x_tile_rows') * FN._f(r, 'src_num')[1], FN._f(da, 'x_tile_cols')
        else:   # gather-transpose: src_num[1] gathered source rows of src_bytes (FN.d4_extended dge_op 3)
            R, Cn = FN._f(r, 'src_num')[1] * FN._f(r, 'src_num')[0], FN._f(r, 'src_bytes') // es    # G row groups (2-D form)
        hbm_src = (raw[23] & 0xf0) == 0x20 and FN._f(r, 'src_ref') != 0
        if raw[15] == 2 and hbm_src: R *= FN._f(r, 'src_num')[0]    # the 2-D block grid: src_num[0] groups of those tiles
        mode = c.val('dma.transpose_rate', 'mode')
        shape = (R, Cn * es) if mode == 'doc' else (Cn, R * es)
        rr = bytearray(raw); rr[56:58] = shape[0].to_bytes(2, 'little'); rr[58:60] = (1).to_bytes(2, 'little')
        rr[60:62] = shape[1].to_bytes(2, 'little'); rr[36:38] = shape[1].to_bytes(2, 'little'); rr[15] = 0
        class _R: pass
        q = _R(); q.raw = bytes(rr); q.index = r.index; q.opcode = r.opcode
        pl = _xfer_plan(q, path, c)
        if mode == 'doc':
            f = c.val('dma.transpose_rate', 'hbm_share' if hbm_src else 'sbuf_share')
            pl['engines'] = [[(d / f, b) for d, b in e] for e in pl['engines']]
        return pl
    if raw[15] == 1 and r.opcode == 0xd4 and FN._f(_da_of(r), 'x_compute_op') and not getattr(r, '_rmw_done', False):
        # dma.compute_rmw: gather / scatter RMW reads both sources (the indexed rows and the destination) and writes one
        class _R: pass
        q = _R(); q.raw = raw; q.index = r.index; q.opcode = r.opcode; q._rmw_done = True
        pl = _xfer_plan(q, path, c)
        f = 1.5 if c.val('dma.compute_rmw', 'mode') == 'bytes' else 1.0
        pl['engines'] = [[(d * f, b) for d, b in e] for e in pl['engines']]
        return pl
    n0, n1 = int.from_bytes(raw[56:58], 'little'), int.from_bytes(raw[58:60], 'little')
    E = int.from_bytes(raw[60:62], 'little') or 65536; Es = int.from_bytes(raw[36:38], 'little') or 65536
    if n0 * n1 == 0 and raw[47] & 0x40:
        # dst side in a DGE shape slot (mode 0x60, counts 0): the transfer moves the source side's rows
        n0, n1 = int.from_bytes(raw[32:34], 'little'), int.from_bytes(raw[34:36], 'little')
    N = n0 * n1
    cast = Es != E
    if N < c.val('dma.dge_packet_size', 'min_n') or E > c.val('dma.dge_packet_size', 'max_e'):
        # outside the traced shapes: the rule's own terms are documented (engines per 8 partitions, 4 KiB packets), so the
        # formula extends as the WORKING value; the bracket is one packet per element (the hw-DGE form)
        if c.val('dma.dge_packet_extrap', 'mode') == 'element':
            ne = int(min(c.val('dma.dge_packet_size', 'engines'), math.ceil(N / c.val('dma.engines_per_transfer', 'parts'))))
            per = [N // ne + (1 if j < N % ne else 0) for j in range(ne)]
            engines = [[(c.cost('dma.cast_packet', src_bytes=Es, dst_bytes=E) if cast else c.cost('dma.packet', nbytes=E), E)] * cnt for cnt in per]
            return dict(N=N, E=E, engines=engines, bytes=N * E)
    if N == 0: raise Refuse('dma.indirect_shape', f'd4 with dst counts ({n0}, {n1}) (dge_op {FN._f(r, "dge_op") if raw[15] else 0}): the transfer shape is in the extension row; decode not established (Stage 1)')
    ne = int(min(c.val('dma.dge_packet_size', 'engines'), math.ceil(N / c.val('dma.engines_per_transfer', 'parts'))))
    per = [N // ne + (1 if j < N % ne else 0) for j in range(ne)]
    cap = c.val('dma.dge_packet_size', 'cap')

    def pk(nb_dst, nb_src):
        return (c.cost('dma.cast_packet', src_bytes=nb_src, dst_bytes=nb_dst) if cast else c.cost('dma.packet', nbytes=nb_dst), nb_dst)
    engines = []
    if path != 'sw' or E >= cap or cast:
        if path == 'sw' and E > 8192 and not cast:
            mode = c.val('dma.dge_packet_above_8k', 'pkt')
            chunk = E if mode == 'element' else mode
        else:
            chunk = E
        for cnt in per:
            pkts = []
            for _ in range(cnt):
                left = E
                while left > 0:
                    b = min(chunk, left); pkts.append(pk(b, b * Es // E)); left -= b
            engines.append(pkts)
    else:
        size = min(cap, N * E / ne)
        for cnt in per:
            tot = cnt * E; pkts = []
            while tot > 0:
                b = min(size, tot); pkts.append(pk(b, b)); tot -= b
            engines.append(pkts)
    return dict(N=N, E=E, engines=engines, bytes=N * E)


# ---------------------------------------------------------------- the executed trace
def executed(neff, inputs, proposed):
    from chip import pinned as P
    tr = P.translate_pinned(neff)
    if tr.faults: raise Refuse('func.load', f'load error: {tr.faults[0]}')
    if tr.unmodeled: raise Refuse('func.translation', f'{tr.unmodeled[0]}')
    pre = FN.prescan(neff, proposed)
    if pre: raise Refuse('func.not_modeled', f"{pre[0]['opcode']} {pre[0]['field']}: {pre[0]['reason']}")
    m = FN.Machine(neff, inputs, proposed=proposed, policy='eager'); m.trace = []
    try:
        st = m.run()
    except FN.ValueDependency as x:
        raise Refuse(x.field, f'{x.opcode}: {x.reason}')
    except FN.NotModeled as x:
        raise Refuse('func.not_modeled', f'{x.opcode} {x.field}: {x.reason}')
    if st != 'done': raise Refuse('func.' + st, '; '.join(e.reason for e in m.events if e.kind in ('HANG', 'STEP_LIMIT'))[:300])
    bad = [e for e in m.events if e.kind in ('OOB', 'LOAD_ERROR')]
    if bad: raise Refuse('func.fault', f'{bad[0].kind} {bad[0].opcode} row {bad[0].index}: {bad[0].reason}')
    # undefined behaviour on the SCORED path: happens-before race detection over the logged pass (exact semaphore edges)
    # and the end-of-kernel output checks (output bytes never written / last write not ordered before kernel end)
    m.hb.analyze(); m.outputs(check=True)
    return m


def throttle_step(L, pending, u, K):
    """one throttle-grid boundary for one PE: (state now, pending decision, window utilization u, constants) ->
    (state after the boundary, pending decision after it). The one place the decision arithmetic lives (Sim.grid and the
    fast engine's phase shortcut both call it). throttle.threshold: u >= theta releases to `hi`, else `low`;
    throttle.rethrottle: a released PE returns to `low` on any window below theta ('current'), never ('never'), or only
    after a fully idle window ('idle', AWS hardware_config.py:34-50 'after engine becomes idle'); throttle.apply_delay: the
    state decided on window k takes effect one boundary later."""
    new = K['hi'] if u >= K['theta'] else K['low']
    if new == K['low'] and L == K['hi']:
        rt = K['rethrottle']()           # read only here: the bracket is touched only when it can act
        if rt == 'never' or (rt == 'idle' and u > 0.0): new = K['hi']
    if K['delay'] >= 1:
        if pending is None: return L, new
        return pending, new
    return new, pending


# ---------------------------------------------------------------- the event engine
class Sim:
    def __init__(self, m, plans, c, phase):
        self.m = m; self.c = c; self.plans = plans; self.phase = phase
        self.h = []; self.seq = 0
        self.inst = collections.defaultdict(list)            # engine key -> [record]
        for rec in m.trace:
            if rec['d8_half']: continue
            self.inst[rec['key']].append(rec)
        self.ptr = {k: 0 for k in self.inst}; self.tnext = {k: 0.0 for k in self.inst}
        self.ends = {k: [] for k in self.inst}               # (x, end) of executed instances per engine
        self.sem = collections.defaultdict(lambda: [(NEG, 0)])   # (core, s) -> [(t, value)]
        self.waiters = collections.defaultdict(set)
        self.out = []                                        # executed instance records
        self.d5 = collections.defaultdict(dict)              # (core, n) -> {key: (arrival, rec)}
        self.d5n = collections.defaultdict(int)
        self.ntload = collections.defaultdict(int); self.act_ready = collections.defaultdict(lambda: NEG)
        self.pool_occ = collections.defaultdict(lambda: NEG)  # core -> earliest next Pool issue after a sw trigger
        self.swdge_init = set()                                # cores whose first sw-DGE trigger has issued (dma.swdge_init)
        self.psum = collections.defaultdict(list)            # (core, bank) -> [(engine, x, end, writes)]
        self.sbport = collections.defaultdict(list)          # core -> [(engine, x, end)] shared Vector / GpSimd SBUF port holds
        self.cmp_end = collections.defaultdict(lambda: NEG)   # core -> latest end of an SBUF-streaming compute occupancy (sbuf.dma_compute)
        self.sbdma_end = collections.defaultdict(lambda: NEG) # core -> latest end of an SBUF-side DMA packet (sbuf.dma_compute)
        # fetch.large: engine streams longer than the largest traced program fetch the rest during execution (bracket)
        self.fetch_rate = {}
        over = collections.defaultdict(list)
        for (cc, ee), recs in self.inst.items():
            nb = FETCH_ROW_BYTES * (max((r_['row'].index for r_ in recs), default=-1) + 1)
            if nb > FETCH_BUFFER_BYTES: over[cc].append(ee)
        for cc, es in over.items():
            for ee in es: self.fetch_rate[(cc, ee)] = FETCH_RATE_B_NS / len(es)
        self.L = None; self.pending_L = {}; self.busy = []; self.ham = []; self.grid_on = False   # L / pending_L: core -> state
        self.pe_load_end = collections.defaultdict(lambda: NEG); self.pe_stream_free = collections.defaultdict(lambda: NEG)   # (core, quarter)
        # DMA
        self.fifo = collections.defaultdict(collections.deque)   # (core, queue, j) -> jobs
        self.dbusy = collections.defaultdict(float); self.rr = collections.defaultdict(int)
        self.dqueues = collections.defaultdict(list)          # (core, j) -> [queue names in first-use order]
        self.packets = collections.defaultdict(list)
        self.eng_first = set(); self.eng_last_end = {}; self.static_seen = set()
        self.packet_xfer = collections.defaultdict(list); self.xfer_seq = 0     # per packet: its transfer's serial id (record only)
        self.outstanding = collections.defaultdict(list)       # (core, queue) -> [transfer]
        self.depth_wait = collections.defaultdict(list)        # (core, queue) -> engines holding a trigger (dma.queue_depth block)
        self.xfers = []; self.first_on_q = set(); self.hbm_live = []; self.hbm_log = []
        self.xarr = {}; self.xcount = collections.defaultdict(int)   # d8 / bf cross-core rendezvous (eng_step)

    def sb_contend_compute(self, core, x, iv):
        """sbuf.dma_compute (AVERAGED {none, split}): a compute occupancy that streams SBUF while an SBUF-side DMA packet
        of its core is in flight shares the SBUF bandwidth for the overlap (conservative physical bound: the port split
        between the two requesters); the bracket is read only when they overlap."""
        ov = min(iv, self.sbdma_end[core] - x)
        if ov > 0 and self.c.val('sbuf.dma_compute', 'mode') == 'split': iv += ov
        self.cmp_end[core] = max(self.cmp_end[core], x + iv)
        return iv

    def sb_contend_dma(self, core, t, dur):
        ov = min(dur, self.cmp_end[core] - t)
        if ov > 0 and self.c.val('sbuf.dma_compute', 'mode') == 'split': dur += ov
        self.sbdma_end[core] = max(self.sbdma_end[core], t + dur)
        return dur

    def push(self, t, prio, kind, data):
        self.seq += 1; heapq.heappush(self.h, (t, prio, self.seq, kind, data))

    # -- semaphores
    def sem_val(self, core, s): return self.sem[(core, s)][-1][1]

    def crossing(self, core, s, v):
        h = self.sem[(core, s)]
        if h[-1][1] < v: return None
        t = h[-1][0]
        for tt, val in reversed(h):
            if val >= v: t = tt
            else: break
        return t

    def sem_event(self, t, core, s, delta=None, setv=None):
        cur = self.sem_val(core, s); nv = setv if setv is not None else cur + delta
        self.sem[(core, s)].append((t, nv))
        for k in list(self.waiters[(core, s)]):
            self.push(t, 3, 'eng', k)
        self.waiters[(core, s)].clear()

    # -- throttle
    def Lnow(self, core):
        """the PE throttle state of `core`: each physical NeuronCore's PE throttles on its own utilization (the
        throttle.rethrottle row: 'If utilization drops below 50% over any such window ... the limit re-engages')."""
        if self.L is None: self.L = {}
        if core not in self.L:
            self.L[core] = self.c.val('throttle.start', 'L'); self.c.rule('throttle.states')
        return self.L[core]

    def main_core(self):
        cores = {k[0] for k in self.inst}
        return 'sg00' if 'sg00' in cores else min(cores)

    def start_grid(self, x):
        if self.grid_on: return
        self.grid_on = True
        P = self.period()
        k = math.floor((x - self.phase) / P) + 1
        self.push(self.phase + k * P, 1, 'grid', None)

    def period(self):
        return self.c.val('throttle.period', 'cycles') / self.c.val('clk.pe', 'ghz')

    def throttle_consts(self):
        c = self.c
        return dict(rows=c.val('throttle.counter', 'rows'), hi=c.val('throttle.states', 'high'), low=c.val('throttle.states', 'low'),
                    theta=c.val('throttle.threshold', 'theta'), rethrottle=lambda: c.val('throttle.rethrottle', 'mode'),
                    delay=c.val('throttle.apply_delay', 'windows'))

    def grid(self, g):
        P = self.period(); lo = g - P
        self.busy = [b for b in self.busy if b[1] > lo]
        K = self.throttle_consts(); main = self.main_core()
        for core in sorted(self.L or {}):
            u = sum(max(0.0, min(e, g) - max(x, lo)) * k for x, e, k, cc in self.busy if cc == core) / (K['rows'] * P)
            new, self.pending_L[core] = throttle_step(self.L[core], self.pending_L.get(core), u, K)
            if new != self.L[core]:
                self.L[core] = new
                if core == main: self.ham.append((g, f'{int(round(new * 8))}/8'))
        if self.pending_work(): self.push(g + P, 1, 'grid', None)

    def pending_work(self):
        return any(kind != 'grid' for _, _, _, kind, _ in self.h) or any(self.ptr[k] < len(self.inst[k]) for k in self.inst)

    # -- run
    def run(self):
        # kernel.engine_start: the engines are released one after another at kernel start (each engine's first row, offset from
        # the first kernel instruction, identical within 2 ns on every trn2 trace)
        ES = C.SPEC['kernel.engine_start']['v']; self.c.used.add('kernel.engine_start')
        for k in sorted(self.inst):
            o = float(ES.get(k[1], {'working': 0.0})['working']); self.tnext[k] = max(self.tnext[k], o); self.push(o, 3, 'eng', k)
        while self.h:
            t, prio, _, kind, data = heapq.heappop(self.h)
            if kind == 'sem': self.sem_event(t, *data)
            elif kind == 'grid': self.grid(t)
            elif kind == 'dma': self.dma_step(t, data)
            elif kind == 'eng': self.eng_step(t, data)
        left = [k for k in self.inst if self.ptr[k] < len(self.inst[k])]
        if left:
            k = left[0]; rec = self.inst[k][self.ptr[k]]
            raise Refuse('sem.wake', f'timing replay deadlocked at {k} row {rec["row"].index} (func executed it): event model inconsistent')

    def eng_step(self, t, k):
        if self.ptr[k] >= len(self.inst[k]): return
        rec = self.inst[k][self.ptr[k]]; core, eng = k; r = rec['row']; p = self.plans[(core, eng, r.index)]
        self.c.trace_ids = set()
        d = self.tnext[k]
        if d > t + 1e-9: return                              # a stale wake: the dispatch event at d is pending
        if p['kind'] == 'skip':
            self.ptr[k] += 1; self.push(t, 3, 'eng', k); return
        if p['kind'] == 'd5' and k in self.d5[(core, self.d5n[k])]: return     # already arrived at this barrier
        xs = [d]
        for s, v in rec['waits']:
            cr = self.crossing(core, s, v)
            if cr is None: self.waiters[(core, s)].add(k); return
            xs.append(cr + self.c.val('sem.wake', 'wake'))
        blocked = max(xs[1:], default=NEG) > d
        if eng == 'Pool' and self.ends[k]:
            self.c.val('pool.in_flight', 'n'); xs.append(self.ends[k][-1][1])
        if eng == 'Pool' and p['kind'] != 'skip':
            occ = self.pool_occ[core]
            if occ > NEG:
                if p['kind'] == 'dge' and p['path'] == 'sw': xs.append(occ)
                elif self.c.val('dma.swdge_pool_occupancy', 'compute') == 'a': xs.append(occ)
        if eng == 'Pool' and p['kind'] == 'dge' and p['path'] == 'sw' and core not in self.swdge_init:
            # dma.swdge_init: GpSimd's FIRST sw-DGE trigger starts a fixed time after its previous row ends (no wait)
            self.swdge_init.add(core)
            prev = max((e for _, e in self.ends[k]), default=0.0)
            xs.append(prev + self.c.val('dma.swdge_init', RUNTIME if RUNTIME in ('2.28', '2.30') else 'pinned'))
        if p['kind'] == 'drain' and self.ends[k]: xs.append(max(e for _, e in self.ends[k]))
        if k in self.fetch_rate:
            # fetch.large (AVERAGED {hidden, stall}): row i needs its 64 bytes fetched; the first FETCH_BUFFER_BYTES come in
            # the preamble, the rest stream from HBM at the core's instruction-fetch rate shared by the long streams
            need = FETCH_ROW_BYTES * (r.index + 1) - FETCH_BUFFER_BYTES
            if need > 0 and self.c.val('fetch.large', 'mode') == 'stall': xs.append(need / self.fetch_rate[k])
        if p.get('act'): xs.append(self.act_ready[core])
        if p['kind'] == 'mm':      # pe.weight_buffer + pe.tiling: the weights of its quarters loaded, its quarters free
            cl = p.get('cells') or ALL_CELLS
            xs += [max(self.pe_load_end[(core, q)] for q in cl), max(self.pe_stream_free[(core, q)] for q in cl)]
        x = max(xs)
        # PSUM same-bank accesses on other engines still executing (psum.same_bank_order)
        banks = {(core, b): wr for (mode, p0, parts, bs) in rec['psum'] for b in bs for wr in [mode == 'w']}
        conf = []
        for key, wr in banks.items():
            for (e2, x2, end2, w2) in self.psum[key]:
                if e2 != eng and x2 <= x < end2 and (wr or w2): conf.append(end2)
        if conf:
            o = self.c.val('psum.same_bank_order', 'order')
            if o == 'ordered': x = max(x, max(conf))
        if p.get('sbport'):
            # sbuf.shared_ports: the other engine's port-holding instruction still executing stalls this one
            held = [e2 for (g2, x2, e2) in self.sbport[core] if g2 != eng and x2 <= x < e2]
            if held: self.c.rule('sbuf.shared_ports'); x = max(x, max(held))
        if x > t + 1e-9: self.push(x, 3, 'eng', k); return
        x = max(x, t)
        if r.opcode in (0xd8, 0xbf):
            # LNC=2 rendezvous (func.h_d8 PseudoCoreBarrier / h_bf sendrecv): arriving WRITEs the peer core's semaphore;
            # the row completes only once the peer's matching (positional) row has arrived, + the semaphore wake law
            key = ('xcore', FN._f(r, 'engine_id') if r.opcode == 0xd8 else 'bf')
            peers = sorted({kk[0] for kk in self.inst} - {core})
            if peers:
                if (k, self.ptr[k]) not in self.xarr:
                    self.xarr[(k, self.ptr[k])] = x; self.sem_event(x, peers[0], key, delta=1)
                cr = self.crossing(core, key, self.xcount[(core, key)] + 1)
                if cr is None: self.waiters[(core, key)].add(k); return
                x2 = max(x, cr + self.c.val('sem.wake', 'wake'))
                if x2 > t + 1e-9: self.push(x2, 3, 'eng', k); return
                x = max(x2, t); self.xcount[(core, key)] += 1; del self.xarr[(k, self.ptr[k])]
        kind = p['kind']
        if kind == 'd5':
            n = self.d5n[k]; grp = self.d5[(core, n)]; grp[k] = (x, rec, d)
            parts = [kk for kk in self.inst if kk[0] == core]
            if len(grp) < len(parts): return
            rel = max(a for a, _, _ in grp.values()) + self.c.cost('ctl.d5_latency', p=len(parts))
            for kk, (a, rr, dd) in grp.items():
                self.finish(kk, rr, dd, a, rel, rel); self.d5n[kk] += 1
            return
        if kind == 'wait':
            self.finish(k, rec, d, x, x + p['dur'], x + p['dur']); return
        if kind == 'mm':
            L = self.Lnow(core); iv = self.c.cost('pe.mm_interval', passes=p['passes'], N=p['N'], L=L)
            iv += self.c.val('pe.excess_l1', 'l05' if L < 1 else 'l1')
            iv = self.sb_contend_compute(core, x, iv)
            tail = self.c.val('pe.latency_tail', 'mm_l05' if L < 1 else 'mm_l1')
            for q in (p.get('cells') or ALL_CELLS): self.pe_stream_free[(core, q)] = x + iv
            self.busy.append((x, x + iv, p['K'], core)); self.start_grid(x)
            self.finish(k, rec, d, x, x + iv + tail, x + p['gap']); return
        if kind == 'ldw':
            L = self.Lnow(core); ld = self.sb_contend_compute(core, x, p['load'])      # the weight load streams SBUF
            for q in (p.get('cells') or ALL_CELLS): self.pe_load_end[(core, q)] = x + ld
            # pe.ldw_end: by dtype x transpose mode x throttle state (10 Dec census, every trn2 trace with PE rows; the old next-N
            # split was the transpose flag confounded with N)
            key = f"{'f32' if p['dt'] == FP32 else 'bf16'}_t{p['tmode']}_{'05' if L < 1 else '1'}"
            end = x + max(ld, self.c.val('pe.ldw_end', key))
            self.busy.append((x, x + ld, p['K'], core)); self.start_grid(x)
            self.finish(k, rec, d, x, end, x + p['gap']); return
        if kind == 'work':
            iv = self.sb_contend_compute(core, x, p['interval']) if eng in ('DVE', 'Activation', 'Pool', 'PE') else p['interval']
            end = x + iv + p['tail']
            if p.get('busy'):
                self.Lnow(core); self.busy.append((x, x + iv, p['K'], core)); self.start_grid(x)
            if p.get('inflight'):
                n = sum(1 for _, e in self.ends[k] if e > x) + 1
                bound = self.c.val(p['inflight'], 'min_bound')
                if n > bound and self.c.val(p['inflight'], 'beyond') == 'block':
                    # beyond the observed maximum: WORKING = the engine holds the next issue until the oldest in-flight
                    # instruction completes (bracket 'no_stall'); re-enter at that time
                    live = sorted(e for _, e in self.ends[k] if e > x)
                    self.push(live[len(live) - int(bound)], 3, 'eng', k); return
            self.finish(k, rec, d, x, end, x + iv); return
        if kind == 'ctl':
            end = x + p['dur']
            for s in p.get('clear', []): self.push(end, 0, 'sem', (core, s, None, 0))
            self.finish(k, rec, d, x, end, end); return
        if kind == 'drain':
            self.finish(k, rec, d, x, x + p['dur'], x + p['dur']); return
        if kind == 'tload':
            n = self.ntload[core]; self.ntload[core] += 1; end = x + p['dur']
            if n == 0:
                self.finish(k, rec, d, x, end, end + self.c.val('act.table_double_buffer', 'first_gap')); return
            mode = self.c.val('act.table_double_buffer', 'later')
            if mode == 'blocking': self.finish(k, rec, d, x, end, end); return
            self.act_ready[core] = end; self.finish(k, rec, d, x, end, x); return
        if kind == 'dge':
            path = p['path']
            if path in DEPTH_KEY:
                q = DGE_QUEUE[eng]; live = [tr for tr in self.outstanding[(core, q)] if tr['done'] is None]
                if len(live) + 1 > self.c.val('dma.queue_depth', DEPTH_KEY[path]) and self.c.val('dma.queue_depth', 'beyond') == 'block':
                    # dma.queue_depth 'block' (2zw-FAM, AVERAGED with no_stall): the trigger holds its engine until a transfer
                    # on its queue completes (silicon: every no-wait hw trigger issued onto a deep ring ran 719-871 ns long,
                    # cells/timing/trigger_outliers.txt); re-checked at each completion on the queue
                    self.depth_wait[(core, q)].append(k); return
            end = x + p['dur']
            self.trigger(core, eng, p, rec, x)
            if p['path'] == 'sw': self.pool_occ[core] = end + self.c.val('dma.swdge_pool_occupancy', 'gap')
            self.finish(k, rec, d, x, end, end); return
        raise Refuse('timing', f'kind {kind}')

    def finish(self, k, rec, d, x, end, nxt):
        core, eng = k; r = rec['row']
        self.c.rule('trace.wait_outside_row')     # the trace's row start = work begin (after the wait), not dispatch
        self.out.append(dict(core=core, engine=eng, index=r.index, op=f'{r.opcode:02x}', start=x, dispatch=d, x=x, end=end,
                             law=self.plans[(core, eng, r.index)].get('label'),
                             working=sorted(set(self.plans[(core, eng, r.index)].get('wids') or ()) | set(self.c.trace_ids or ()))))
        self.c.trace_ids = None
        self.ends[k].append((x, end))
        for (mode, p0, parts, bs) in rec['psum']:
            for b in bs: self.psum[(core, b)].append((eng, x, end, mode == 'w'))
        if self.plans[(core, eng, r.index)].get('sbport'): self.sbport[core].append((eng, x, end))
        u = _hdr_update(r)
        if u is not None: self.push(end, 0, 'sem', (core, u, 1, None))
        self.ptr[k] += 1; self.tnext[k] = nxt
        self.push(max(nxt, x), 3, 'eng', k)

    # -- DMA
    def trigger(self, core, eng, p, rec, x):
        path = p['path']; X = p['xfer']; c = self.c
        q = X['queue'] if path == 'static' else DGE_QUEUE[eng]
        outq = [tr for tr in self.outstanding[(core, q)] if tr['done'] is None]
        bound = c.val('dma.queue_depth', DEPTH_KEY[path]) if path in DEPTH_KEY else 1 << 30   # static rings: depth not a refusal
        if len(outq) + 1 > bound:
            # 2zw-T WORKING (REGISTRY dma.queue_depth): beyond the measured maximum the transfer proceeds without a stall
            # (the depth is a proven LOWER bound); bracket 'block' (a hardware queue of exactly that depth) not built
            if c.val('dma.queue_depth', 'beyond') not in ('no_stall', 'block'):
                raise Refuse('dma.queue_depth', f'{len(outq) + 1} outstanding transfers on {q} at {x:.1f} ns: unknown beyond-bound rule')
        first = (core, q) not in self.first_on_q; self.first_on_q.add((core, q))
        if path == 'hw_act':
            start = c.val('dma.start_hw_act', 'start')
            # descriptors N: measured at 128 (base) and 256 (+d256); between them linear interpolation; outside, the
            # AVERAGED bracket dma.start_hw_n: 'flat' (the nearest measured value) / 'linear' (the measured slope continued)
            N, d = X['N'], c.val('dma.start_hw_first', 'd256')
            lin = d * (N - 128) / 128.0
            if 128 <= N <= 256: start += lin
            else: start += lin if c.val('dma.start_hw_n', 'outside') == 'linear' else (0.0 if N < 128 else d)
            if first: start += c.val('dma.start_hw_first', 'first')
        elif path == 'hw_sp':
            start = c.val('dma.start_hw_sp', 'start')
        elif path == 'static':
            if _static_rt(c) == '2.27':
                # rt 2.27 static (cells/timing/static_227.py, training): doorbell -> first data packet, cold (the core's first
                # static transfer: every engine's first descriptor fetch) 882 / warm 782
                start = c.val('dma.static_runtime', 'cold227' if core not in self.static_seen else 'warm227')
            else:
                start = c.val('dma.start_static', 'first') if first else c.val('dma.start_static', 'start')
        else:
            pool_prior = any(e > x - 1000 for _, e in self.ends.get((core, 'Pool'), []))   # GpSimd work in the prior 1 us
            slow_first, slow_pool = first, pool_prior
            end_sel = c.brackets.get('dma.start_sw')
            if slow_first or slow_pool:
                # 2zw-T WORKING (REGISTRY dma.start_sw): the two causes are confounded in every trace (both hold), so the
                # working reading is EITHER cause; brackets 'first_*' / 'pool_*' take one cause alone
                if end_sel is None: use = True
                else: use = slow_first if end_sel.startswith('first') else slow_pool
                start = c.val('dma.start_sw', 'first') if use else c.val('dma.start_sw', 'start')
            else:
                start = c.val('dma.start_sw', 'start')
        tr = dict(core=core, q=q, path=path, x=x, ready=x + start, started=None, done=None, data_end=None, sem=None, inc=None,
                  pending=len(X['engines']), data_left=len(X['engines']), waiters=[])
        tr['id'] = self.xfer_seq; self.xfer_seq += 1; tr['row'] = (eng, rec['row'].index)
        dm = rec['dma'][0] if rec['dma'] else None
        tr['hbm'] = dm.get('hbm', True) if dm is not None and path != 'static' else True     # unknown side: counted (as before)
        # hbm.pair_share demand = the bytes crossing the HBM interface, per byte the packets carry: an HBM -> HBM copy reads
        # and writes the stack (2), an fma with k HBM sources and an HBM destination k + 1 times its destination bytes
        if dm is not None and path == 'static' and dm.get('hbm_bytes') is not None:
            tr['hbm_f'] = dm['hbm_bytes'] / X['bytes'] if X['bytes'] else 0.0
        elif dm is not None and dm.get('hbm_sides') is not None:
            tr['hbm_f'] = float(dm['hbm_sides'])
        else:
            tr['hbm_f'] = 1.0
        tr['sbuf'] = dm.get('p0') is not None if dm is not None and path != 'static' else True   # an SBUF side (sbuf.dma_compute)
        if dm is None: raise Refuse('dma.timeline', 'd4 executed without a func transfer record')
        tr['sem'], tr['inc'] = dm['sem'], dm['inc']
        if path in ('hw_act', 'hw_sp'):
            other = [o for o in self.xfers if o['core'] == core and o['path'] not in ('sw', 'static', path) and o['x'] < x and o['started'] is None]
            if other:
                mode = c.val('dma.hw_dge_contention', 'mode')
                if mode == 'b': tr['ready'] = max(tr['ready'], x + c.val('dma.hw_dge_contention', 'floor'))
                else:
                    tr['ready'] = None; tr['base'] = x + start; tr['need'] = len(other)
                    for o in other: o['waiters'].append(tr)
        self.xfers.append(tr); self.outstanding[(core, q)].append(tr)
        if X.get('descs'): tr['descs'] = X['descs']; tr['pk_log'] = {}
        # dma.engines_per_transfer: a DGE transfer's lanes sit on the engines of the SBUF partitions it touches (8 partitions per
        # engine, nki-dma-overview.md:27,70), from the executed start partition; static transfers keep lanes 0.. (their
        # descriptor lists span the partitions)
        p0 = rec['dma'][0].get('p0') if path != 'static' and rec.get('dma') else None
        off = int(p0 // c.val('dma.engines_per_transfer', 'parts')) if p0 is not None else 0
        nall = int(c.val('dma.dge_packet_size', 'engines'))
        # dma.lane_stagger: a transfer's engines start one after another: the k-th engine (lane order) starts curve[k] after the
        # first; the curve per DGE kind (static / hw / sw) = the median k-th start offset over the clean transfers (no other
        # queue's packet on the engine) of the trn2 training traces
        LS = C.SPEC['dma.lane_stagger']['v']; kd_ = {'static': 'static', 'sw': 'sw'}.get(path, 'hw'); c.used.add('dma.lane_stagger')
        lanes = [pk for pk in X['engines'] if pk or not X.get('merged_completion')]
        data = [any(b > 4 for _, b in pk) for pk in lanes]; nd = sum(data); mixed = 0 < nd < len(data)
        if kd_ == 'static':
            # static data lanes: cold (the core's first static transfer) vs warm curve (rt 2.27 training, the only all-data
            # static evidence: rt 2.28 has 1 all-data transfer); mixed transfers anchor the data lane at 0 (dma.start_static)
            cd_ = LS['static_data_cold' if core not in self.static_seen else 'static_data_warm']['working']
            self.static_seen.add(core)
        else:
            cd_ = LS[kd_ + ('_data_mixed' if mixed and kd_ != 'hw' else '_data')]['working']
        cc_ = LS[kd_ + '_comp']['working'] if kd_ + '_comp' in LS else cd_
        kd = kc = 0; enq = enq_data = 0
        # dma.contended_start (AVERAGED {mech, bound}): mech = the training curves; bound = lane offsets scaled per kind to cover
        # the held-out attention silicon (late lane starts, longer transfers)
        sc_ = C.SPEC['dma.contended_start']['v']['start_scale'][kd_] if c.val('dma.contended_start', 'mode') == 'bound' else 1.0
        for j0, pk in enumerate(X['engines']):
            j = (j0 + off) % nall
            if not pk and X.get('merged_completion'): continue
            jobs = list(pk) + ([] if X.get('merged_completion') else [(c.val('dma.completion_pkt', 'dur'), c.val('dma.completion_pkt', 'bytes'))])
            if any(b > 4 for _, b in pk): lag = cd_[min(kd, len(cd_) - 1)]; kd += 1
            else: lag = cc_[min(kc, len(cc_) - 1)]; kc += 1
            self.fifo[(core, q, j)].append(dict(tr=tr, pk=jobs, i=0, ndata=len(pk), lag=float(lag) * sc_)); enq += 1; enq_data += bool(pk)
            if q not in self.dqueues[(core, j)]: self.dqueues[(core, j)].append(q)
            if tr['ready'] is not None: self.push(max(x, tr['ready'] + self.fifo[(core, q, j)][-1]['lag']), 2, 'dma', (core, j))
        # completion counts the lanes actually enqueued (an empty lane with a merged completion is not one); data_left counts
        # the lanes that carry data. No lane at all (a static block with no bytes): complete at the ready time.
        tr['pending'] = enq; tr['data_left'] = enq_data
        if enq == 0:
            if tr['ready'] is None: raise Refuse('dma.timeline', f'{q}: empty transfer waiting on another DGE (no lane to release)')
            self.finish_xfer(tr, tr['ready'])
        c.rule('dma.queue_arbitration'); c.rule('raw.stall')

    def finish_xfer(self, tr, t):
        """a transfer's last lane finished at t (or, with no lane at all, its ready time): completion, the queue-depth waiters,
        the semaphore (dma.sem_lag later). A transfer that moved no data has its data end at completion."""
        tr['done'] = t
        if tr['data_end'] is None: tr['data_end'] = t
        for kw in self.depth_wait.pop((tr['core'], tr['q']), ()): self.push(t, 3, 'eng', kw)
        self.push(t + self.c.val('dma.sem_lag', 'lag'), 0, 'sem', (tr['core'], tr['sem'], tr['inc'], None))

    def hbm_share(self, t, dur, nb, core):
        """hbm.pair_share (WORKING, 2zw): the two cores of an LNC2 pair share one stack. When the in-flight packets' summed
        demand (bytes / nominal duration, this packet included) exceeds the pair cap, this packet runs at its share:
        proportional to demand (working) or the core's equal half (bracket 'equal'); cap 599 B/ns (AWS HBM->SBUF ubench,
        both cores, via neffsim cost_model.py, LEDGER 2w; bracket 716). Under the cap nothing changes (exact)."""
        if not nb or dur <= 0: return dur
        r = nb / dur
        live = self.hbm_live = [p for p in self.hbm_live if p[0] > t + 1e-9]
        D = sum(p[1] for p in live) + r
        f = 1.0
        if D > HBM_CAP_MIN:
            cap = self.c.val('hbm.pair_share', 'cap')
            if D > cap:
                if self.c.val('hbm.pair_split', 'split') == 'equal':
                    Dc = sum(p[1] for p in live if p[2] == core) + r
                    f = max(1.0, Dc / max(cap / 2, cap - (D - Dc)))
                else:
                    f = D / cap
        live.append((t + dur * f, r, core)); self.hbm_log.append((t, t + dur * f, r))
        return dur * f

    def dma_step(self, t, cj):
        core, j = cj
        if self.dbusy[cj] > t + 1e-9: return
        qs = self.dqueues[cj]; n = len(qs); nxt_ready = None
        for i in range(n):
            q = qs[(self.rr[cj] + i) % n]; f = self.fifo[(core, q, j)]
            if not f: continue
            job = f[0]; rd = job['tr']['ready']
            if rd is None: continue
            if job['i'] == 0: rd += job.get('lag', 0.0)
            if rd > t + 1e-9: nxt_ready = rd if nxt_ready is None else min(nxt_ready, rd); continue
            dur, nb = job['pk'][job['i']]
            if job['tr'].get('hbm', True): dur = self.hbm_share(t, dur, nb * job['tr'].get('hbm_f', 1.0), core)   # SBUF <-> SBUF moves never touch the stack
            if job['tr'].get('sbuf', True): dur = self.sb_contend_dma(core, t, dur)
            if job['tr'].get('path') == 'sw' and nb > 4 and self.c.val('dma.contended_start', 'mode') == 'bound':
                dur *= C.SPEC['dma.contended_start']['v']['sw_packet_scale']
            if job['tr'].get('path') == 'static' and cj not in self.eng_first and _static_rt(self.c) == '2.27':
                # dma.first_fetch_227: the kernel's first packet on a DMA engine waits for the first descriptor read from its HBM
                # ring (static descriptors live in HBM); measured mean over 32 engines of the rt 2.27 traces
                dur += self.c.val('dma.first_fetch_227', 'extra')
            self.eng_first.add(cj)
            path_ = job['tr'].get('path')
            if job['i'] == 0 and nb >= 512 and path_ != 'static':
                # dma.cold_first_packet: the first data packet of a transfer on an engine pays a read / descriptor-fetch latency
                # that depends on how long the engine sat idle (training-trace class means, kind x idle x packet size)
                idle = t - self.eng_last_end.get(cj, -1e18)
                b_ = 'busy' if idle < 20 else ('i20' if idle < 200 else ('i200' if idle < 1000 else ('i1k' if idle < 5000 else 'i5k')))
                CF = C.SPEC['dma.cold_first_packet']['v']['sw' if path_ == 'sw' else 'hw']
                dur += CF[b_][0 if nb <= 2048 else 1]; self.c.used.add('dma.cold_first_packet')
            self.eng_last_end[cj] = t + dur
            self.packets[(core, q, j)].append((t, t + dur, nb))
            self.packet_xfer[(core, q, j)].append((t, job['tr'].get('id')))
            tr = job['tr']
            if 'pk_log' in tr: tr['pk_log'][(j, job['i'])] = (t, t + dur)
            if tr['started'] is None: tr['started'] = t
            job['i'] += 1; self.dbusy[cj] = t + dur; self.rr[cj] = (self.rr[cj] + i + 1) % n
            if job['i'] == job['ndata']:
                tr['data_left'] -= 1
                if tr['data_left'] == 0:
                    tr['data_end'] = t + dur
                    for w in tr['waiters']:
                        w['need'] -= 1; w['base'] = max(w['base'], t + dur)
                        if w['need'] == 0:
                            w['ready'] = w['base']
                            for (cc, qq, jj), ff in self.fifo.items():
                                for jb in ff:
                                    if cc == w['core'] and jb['tr'] is w: self.push(max(t, w['ready'] + jb.get('lag', 0.0)), 2, 'dma', (cc, jj))
            if job['i'] == len(job['pk']):
                f.popleft(); tr['pending'] -= 1
                if tr['pending'] == 0: self.finish_xfer(tr, t + dur)
            self.push(t + dur, 2, 'dma', cj); return
        if nxt_ready is not None: self.push(nxt_ready, 2, 'dma', cj)


def hbm_peak_demand(packets):
    """the largest sum, over all packets in flight at one instant on any core, of bytes / duration (B/ns)."""
    ev = []
    for v in packets.values():
        for t0, t1, nb in v:
            if t1 > t0 and nb: r = nb / (t1 - t0); ev.append((t0, r)); ev.append((t1, -r))
    ev.sort(key=lambda e: (e[0], e[1]))          # ends before starts at one instant: back-to-back packets do not overlap
    cur = peak = 0.0
    for _, r in ev:
        cur += r; peak = max(peak, cur)
    return peak


def hbm_time_over(log, cap):
    """wall time during which the in-flight packets' summed nominal demand exceeds cap (the regime the working share rules)."""
    ev = sorted([(t0, r) for t0, t1, r in log] + [(t1, -r) for t0, t1, r in log], key=lambda e: (e[0], e[1]))
    cur = 0.0; over = 0.0; last = None
    for t, r in ev:
        if last is not None and cur > cap + 1e-9: over += t - last
        cur += r; last = t
    return over


def _main_total(sim, main):
    """the kernel time: first instruction start on EITHER physical core to the last end on either (an LNC=2 logical core
    finishes when both of its cores do; the main core alone let all work moved to core 1 score as free). `main` unused."""
    s = [o['start'] for o in sim.out]; e = [o['end'] for o in sim.out]
    return (max(e) - min(s)) if s else None


PSUM_BASE = 0x2000000           # partition-address space at and above this is PSUM (issue_table ACTIVATE form 'psum')
TWO_INPUT_DVE = (0x41, 0x9d, 0xe5, 0xea)   # tensor_tensor, scalar_tensor_tensor, tensor_tensor_scan, select_reduce
PERF_DVE = (0x43, 0x46)                     # tensor_scalar, tensor_copy


def _stride(p, eng, r, c):
    """sbuf.stride (SETTLED by the doc): 'If the most-minor F dimension stride exceeds 16 bytes, the achievable bandwidth
    of each tensor read/write interface will be half of the peak bandwidth' (trainium_inferentia2_arch.rst:760-761, a
    NeuronCore-v2 statement; trn2 unstated): a Vector / Scalar instruction with an operand whose inner-most step exceeds 16 B
    streams its elements at half rate (the per-element part doubles). Read only when an operand is that strided."""
    if p.get('kind') != 'work' or eng not in ('DVE', 'Activation') or not p.get('per_elem'): return
    try:
        isz = max(FN.npdt(int(d), f'{r.opcode:02x}', 'dtype').itemsize for d in p['dts'])
    except Exception:
        return
    for name in D.fields(r.opcode):
        if not name.endswith('step'): continue
        try: st = _fv(r, name)
        except Exception: continue
        inner = st[0] if isinstance(st, (tuple, list)) and st else st
        if isinstance(inner, int) and abs(inner) * isz > 16:
            if c.val('sbuf.stride', 'mode') == 'doc':
                # trn2 traces: the per-element part at half rate, plus a fixed extra occupancy per instruction
                p['interval'] += p['per_elem'] + c.val('sbuf.stride', 'fixed_ns')
                if p['dts'][1] == FP32 and 'tail' in p:       # measured: an fp32-output strided instruction completes sooner
                    p['tail'] = max(0.0, p['tail'] + c.val('sbuf.stride', 'tail_fp32_ns'))
                p['label'] = p.get('label', '') + '; sbuf.stride half rate'
            return


def _vector_ports(p, eng, r, c):
    """sbuf.shared_ports (trainium2_arch.rst:209-213, tier 1): VectorE holds the SBUF ports it shares with GpSimdE for its
    whole instruction when it reads two input tensors from SBUF (tensor_tensor, scalar_tensor_tensor, tensor_tensor_scan,
    select_reduce) or runs in performance mode with input and output in SBUF; a GpSimdE instruction that accesses SBUF
    holds them too; the other engine's instruction stalls until the holder finishes. A PSUM input uses separate ports.
    dve.perf4x (trainium2_arch.rst:158-163, tier 1, AVERAGED with the traced 2x rate): tensor_copy / tensor_scalar with
    input and output in SBUF, both BF16 / FP16, inner-most free dimension contiguous: the per-element part at 4x."""
    if p.get('kind') != 'work' or eng not in ('DVE', 'Pool'): return
    if eng == 'Pool':
        p['sbport'] = True; return
    f = lambda n: _fv(r, n)
    try:
        if r.opcode in TWO_INPUT_DVE:
            p['sbport'] = f('src0_addr') < PSUM_BASE and f('src1_addr') < PSUM_BASE
        elif r.opcode in PERF_DVE:
            sb = f('src_addr') < PSUM_BASE and f('dst_addr') < PSUM_BASE
            p['sbport'] = sb
            if sb and str(f('in_dtype')) in IL.DT16 and str(f('out_dtype')) in IL.DT16 and f('src_step')[0] == 1 and f('dst_step')[0] == 1:
                if c.val('dve.perf4x', 'mode') == 'doc4x' and p.get('per_elem'):
                    p['interval'] -= p['per_elem'] / 2; p['label'] = p.get('label', '') + '; dve.perf4x doc 4x'
    except Exception:
        p['sbport'] = True        # an undecodable operand: assume the shared ports (the conservative reading)


def _classify_all(neff, c):
    plans, ref = {}, []
    for (core, eng), rows in sorted(neff.streams.items()):
        for r in rows:
            try:
                c.trace_ids = set()
                plans[(core, eng, r.index)] = classify(core, eng, r, c)
                _vector_ports(plans[(core, eng, r.index)], eng, r, c)
                _stride(plans[(core, eng, r.index)], eng, r, c)
                plans[(core, eng, r.index)]['wids'] = c.trace_ids; c.trace_ids = None
            except Refuse as x:
                ref.append(dict(id=x.id, reason=x.reason, core=core, engine=eng, index=r.index, opcode=f'{r.opcode:02x}'))
    if not ref: _dma_extras(plans, c)
    return plans, ref


def _dma_extras(plans, c):
    """dma.doc_extra (per transfer, on the first packet of every engine lane) and dma.early_transfer_excess (every packet of
    each core's first Pool sw-DGE transfer): AVERAGED brackets {0, the row's value}; read only when the kernel has DMA."""
    dge = {k: p for k, p in plans.items() if p.get('kind') == 'dge' and p.get('xfer')}
    if not dge: return
    extra = c.val('dma.doc_extra', 'extra')
    first = {}
    for (core, eng, idx), p in dge.items():
        if eng == 'Pool' and p.get('path') == 'sw' and (core not in first or idx < first[core]): first[core] = idx
    exc = c.val('dma.early_transfer_excess', 'pkt') if first else 0.0
    for (core, eng, idx), p in dge.items():
        add_all = exc if first.get(core) == idx and eng == 'Pool' else 0.0
        if not (extra or add_all): continue
        lanes = []
        for lane in p['xfer']['engines']:
            lane = [(d + add_all, b) for d, b in lane]
            if lane and extra: lane[0] = (lane[0][0] + extra, lane[0][1])
            lanes.append(lane)
        p['xfer'] = dict(p['xfer'], engines=lanes)


CORNER_HOOK = None      # chip.fast.timing_bridge: called before each non-working corner's Sims (FastSim phase state reset)
FETCH_ROW_BYTES = 64          # one instruction row (fetch.large)
FETCH_BUFFER_BYTES = 28160    # fetch.large: the largest traced engine program, 27.5 KB, all fetched in the preamble (LEDGER 2zx-LEAD)
FETCH_RATE_B_NS = 9.0         # fetch.large: traced instruction-fetch DMA, queue 14, ~9 B/ns (LEDGER 2zx-LEAD)
MAX_POINTS = 32         # corner x phase design points before the balanced (fewer phases per corner) design is used


def _hadamard(n):
    """Sylvester Hadamard matrix of order n (a power of two), entries +1 / -1; row 0 and column 0 all +1."""
    h = np.ones((1, 1), int)
    while h.shape[0] < n: h = np.block([[h, h], [h, -h]])
    return h


def _corner_design(ids):
    """the corners averaged. Full factorial while it fits MAX_POINTS corners; beyond that (6..31 two-level brackets) the
    MAX_POINTS-run two-level orthogonal array from a Sylvester Hadamard matrix (columns 1..k): every end of every bracket
    in exactly half the runs, every pair of brackets balanced, run 0 = every first end (the working corner). Its mean
    equals the full-factorial mean for main effects and two-bracket interactions (aliases start at three-bracket terms)."""
    ends = [C.corner_ends(i) for i in ids]
    full = list(itertools.product(*ends))
    if len(full) <= MAX_POINTS: return full, 'full factorial'
    two = [j for j, e in enumerate(ends) if len(e) == 2]; multi = [j for j, e in enumerate(ends) if len(e) != 2]
    if not multi:
        if len(ids) >= MAX_POINTS: return full, 'full factorial'
        h = _hadamard(MAX_POINTS)
        return [tuple(e[0] if h[t, j + 1] > 0 else e[1] for j, e in enumerate(ends)) for t in range(MAX_POINTS)],             f'orthogonal array {MAX_POINTS} runs x {len(ids)} two-level brackets (Sylvester Hadamard)'
    # a bracket of more than two ends (issue.runtime: three explanations): every combination of the multi-end brackets
    # crossed with the smallest two-level orthogonal array that holds the two-end ones (16 runs up to 15 brackets, else 32):
    # every end of every bracket equally weighted, two-level pairs balanced, each multi-end level crossed with all of them
    n2 = len(two); R = next((r for r in (4, 8, 16, 32, 64) if r > n2), None)
    if R is None: return full, 'full factorial'
    h = _hadamard(R); out = []
    sub2 = [tuple(ends[j][0] if h[t, k + 1] > 0 else ends[j][1] for k, j in enumerate(two)) for t in range(R)] if n2 else [()]
    for mv in itertools.product(*[ends[j] for j in multi]):
        for tv in sub2:
            row = [None] * len(ends)
            for k, j in enumerate(two): row[j] = tv[k]
            for k, j in enumerate(multi): row[j] = mv[k]
            out.append(tuple(row))
    return out, f'{len(out)} runs: multi-end brackets {[ids[j] for j in multi]} crossed with a {R}-run orthogonal array x {n2} two-level brackets'


CORNER_MEMO = True
CORNER_WORKERS = int(os.environ.get('HALO_CORNER_WORKERS', '0') or 0) or min(32, os.cpu_count() or 1)
_CJ = {}


def _corner_job(j):
    label, brk, pl, ks = _CJ['jobs'][j]
    m, phase, P, N, main = _CJ['ctx']
    if CORNER_HOOK: CORNER_HOOK()
    cc = C.Costs(brk); tots = []
    for k in ks:
        sk = Sim(m, pl, cc, phase + k * P / N); sk.run(); tots.append(_main_total(sk, main))
    return label, tots, dict(cc.touched)


def _run_corners(jobs, m, phase, P, N, main):
    """[(label, totals, touched)] in job order; a fork pool when there are several jobs and workers, else serial."""
    _CJ['jobs'] = jobs; _CJ['ctx'] = (m, phase, P, N, main)
    w = min(CORNER_WORKERS, len(jobs))
    try:
        if w > 1 and 'fork' in multiprocessing.get_all_start_methods():
            with multiprocessing.get_context('fork').Pool(w) as pool:
                return pool.map(_corner_job, range(len(jobs)), chunksize=1)
        return [_corner_job(j) for j in range(len(jobs))]
    finally:
        _CJ.clear()


def _corners(res, c, m, neff, br, phase, phases, main):
    """C.AVERAGED: the kernel time averaged over every corner of the averaged brackets the kernel touched (each corner =
    one end per id; the working combination is one of them). Design: all corners x all phases when that is <= MAX_POINTS
    points, else q = max(1, MAX_POINTS // corners) phases per corner, phase k of corner i = (5 i + k N / q) mod N (fixed,
    balanced). Reported: per-corner means, the working-corner mean, the design."""
    ids = [i for i in C.AVERAGED if i in c.touched and i not in br]
    if not ids: return
    combos, design = _corner_design(ids)
    N = max(1, phases or 1)
    q = N if len(combos) * N <= MAX_POINTS else max(1, MAX_POINTS // len(combos))
    P = c.val('throttle.period', 'cycles') / c.val('clk.pe', 'ghz')
    base = res.get('phase_totals') or [res['total_ns']]
    per = {}
    # (1) pricing per corner, reused EXACTLY: the pricing is a deterministic function of the bracket ends it reads, so a corner
    # that agrees with an earlier one on every bracket that one's pricing read prices identically (CORNER_MEMO)
    jobs, memo = [], []
    for i, combo in enumerate(combos):
        ks = sorted({(5 * i + k * N // q) % N for k in range(q)}) if q < N else list(range(N))
        label = ','.join(f'{a}={b}' for a, b in zip(ids, combo))
        if all(b == 'working' for b in combo) and len(base) == N:
            per[label] = [base[k] for k in ks]; continue
        ends = dict(zip(ids, combo)); brk = {**br, **{a: b for a, b in ends.items() if b != 'working'}}
        pl = next((p_ for R, p_ in memo if all(ends.get(x) == e for x, e in R.items())), None) if CORNER_MEMO else None
        if pl is None:
            cc = C.Costs(brk)
            pl, rf = _classify_all(neff, cc)
            if rf: raise Refuse(rf[0]['id'], f'corner {label}: ' + rf[0]['reason'])
            memo.append(({x: cc.touched[x] for x in ids if x in cc.touched}, pl))
            for kk, v in cc.touched.items(): c.touched.setdefault(kk, v)
        jobs.append((label, brk, pl, ks))
    # (2) the corners' simulations, independent of one another: in parallel worker processes (fork: the executed machine and
    # the pricings are shared, nothing is pickled in), results gathered in corner order -> the same numbers as a serial run
    for label, tots, touched in _run_corners(jobs, m, phase, P, N, main):
        per[label] = tots
        for kk, v in touched.items(): c.touched.setdefault(kk, v)
    pts = [x for v in per.values() for x in v]
    res['total_ns_working'] = res['total_ns']
    res['total_ns'] = sum(pts) / len(pts)
    res['corner_totals'] = {k: round(sum(v) / len(v), 1) for k, v in per.items()}
    res['corner_design'] = dict(ids=ids, corners=len(combos), phases_per_corner=q, points=len(pts), design=design)


def predict(neff, inputs=None, brackets=None, proposed=False, phases=None):
    """see module docstring. brackets: {registry id: end}; 'throttle.phase': a number in [0, period) (default 0, a stated
    fixed phase per the throttle.phase row; reported)."""
    neff = F.load(neff) if isinstance(neff, str) else neff
    br = dict(brackets or {}); phase = float(br.pop('throttle.phase', 0.0))
    c = C.Costs(br)
    res = dict(rows={}, dma={}, ham=[], total_ns=None, brackets_touched={}, refused=[], instances=[], rules_used=[], notes=[])
    _NEFF[0] = neff; _NEXT_N.clear()
    for (core, eng), rows in neff.streams.items():
        if eng != 'PE': continue
        nxt = 128
        for r in reversed(rows):
            if r.opcode == 0x02:
                try: nxt = _prod(FN._f(r, 'src_num'))
                except Exception: pass
            elif r.opcode == 0x01: _NEXT_N[(core, r.index)] = nxt
    plans, ref = _classify_all(neff, c)
    if ref:
        res['refused'] = _dedup(ref); res['brackets_touched'] = dict(c.touched); return res
    try:
        m = executed(neff, inputs, proposed)
        res['events'] = [dict(kind=e.kind, engine=getattr(e, 'engine', None), reason=str(getattr(e, 'reason', ''))[:200]) for e in m.events]
        # the compiled program's own results (HBM output tensors by NEFF name, output_<i> = the kernel's i-th return):
        # the reward judges correctness on these, not only on the source-level simulator (lowering, rounding order)
        res['outputs'] = m.outputs(check=False)
        # output bytes written by an instruction executed access-only (numerics unsourced): values unknown, never judged
        res['outputs_unknown'] = sorted(n for n, v in m.hbm.items() if v.type == 'output' and v.u.any())
        res['unknowns'] = list(getattr(m, 'unknowns', []))[:5]
        res['unknown_kinds'] = sorted({u.get('kind', 'unsourced') for u in getattr(m, 'unknowns', [])})   # 'rng': func._rng_unknown
        sim = Sim(m, plans, c, phase); sim.run()
        if len({x['core'] for x in sim.xfers}) > 1:
            # the two physical cores of an LNC2 pair share one HBM stack (logical-neuroncore-config.rst:65). The sharing law
            # is OPEN, but while the two cores' concurrent packet demand stays within the stack bandwidth there is nothing
            # to share: every candidate law (fair share / first-come / per-engine RR) gives these same times. SBUF-side
            # packets are counted as HBM demand too (overstates demand: errs toward refusing).
            res['hbm_peak_B_per_ns'] = round(hbm_peak_demand(sim.packets), 1)
            res['hbm_over_cap_ns'] = round(hbm_time_over(sim.hbm_log, c.val('hbm.pair_share', 'cap')), 1)
    except Refuse as x:
        res['refused'] = [dict(id=x.id, reason=x.reason)]; res['brackets_touched'] = dict(c.touched); return res
    main = 'sg00' if 'sg00' in neff.cores else sorted(neff.cores)[0]
    rows = {}
    for o in sim.out:
        if o['core'] != main: continue
        kk = (o['engine'], o['index'])
        rows[kk] = (min(rows[kk][0], o['start']), max(rows[kk][1], o['end'])) if kk in rows else (o['start'], o['end'])
    res['rows'] = rows; res['instances'] = sim.out
    use = collections.Counter(); tot = 0.0           # time on laws by class (main core): in range / extrapolated / doc slope / analogue
    for o in sim.out:
        if o['core'] != main or not o.get('law'): continue
        t_ = o['end'] - o['x']; tot += t_; lab = o['law']
        cls = ('analogue ' if 'analogue' in lab else '') + ('extrapolated' if 'extrapolated' in lab else 'in range') + (' (doc slope)' if 'docs' in lab else '')
        use[cls] += t_
    res['law_use'] = {k: round(v / tot, 4) for k, v in use.items()} if tot else {}
    wt = collections.Counter(); tall = 0.0               # time on instructions whose cost read a WORKING (bracketed) value
    for o in sim.out:
        if o['core'] != main: continue
        t_ = o['end'] - o['x']; tall += t_
        if o.get('working'): wt['any'] += t_
        for w in o.get('working') or (): wt[w] += t_
    res['working_use'] = {k: round(v / tall, 4) for k, v in wt.most_common(12)} if tall else {}
    res['dma'] = {f'{q}-E{j}': sorted(v) for (core, q, j), v in sim.packets.items() if core == main}
    res['xfers'] = [dict(id=tr.get('id'), row=tr.get('row'), q=tr['q'], path=tr['path'], x=tr['x'], started=tr['started'], done=tr['done'])
                    for tr in sim.xfers if tr['core'] == main and tr.get('id') is not None]      # record only
    res['dma_xfer'] = {f'{q}-E{j}': [i_ for _, i_ in sorted(v, key=lambda z: z[0])] for (core, q, j), v in sim.packet_xfer.items() if core == main}
    for tr in sim.xfers:          # rt 2.27 descriptor records (one per descriptor: its first packet start .. last packet end)
        if tr['core'] != main or not tr.get('descs'): continue
        for d in tr['descs']:
            sp = [tr['pk_log'][(j, i)] for j, a, b in d['idx'] for i in range(a, b) if (j, i) in tr['pk_log']]
            if sp: res['dma'].setdefault(tr['q'] + '-desc', []).append((min(x[0] for x in sp), max(x[1] for x in sp), d['bytes']))
    res['ham'] = sim.ham
    if rows:
        res['total_ns'] = _main_total(sim, main)        # both cores (rows / replay stay on the main core: traced core 0)
        res['total_ns_main_core'] = max(e for _, e in rows.values()) - min(s for s, _ in rows.values())
    if phases and phases > 1 and sim.L is not None and 'throttle.phase' not in (brackets or {}):
        # throttle.phase: the grid is free-running (uniform over one period), so the reward is the expectation over phase:
        # the same execution re-timed at `phases` evenly spaced phases (rectangle rule on a periodic function); spread kept
        P = sim.period(); tots = [res.get('total_ns')]
        for k in range(1, phases):
            sk = Sim(m, plans, c, phase + k * P / phases); sk.run(); tots.append(_main_total(sk, main))
        if all(x is not None for x in tots):
            res['phase_totals'] = [round(x, 1) for x in tots]; res['total_ns_phase0'] = res['total_ns']
            res['total_ns'] = sum(tots) / len(tots)
    _corners(res, c, m, neff, br, phase, phases, main)
    _start_finish(res, c, br)
    t = dict(c.touched)
    for i in (res.get('corner_design') or {}).get('ids', ()): t[i] = 'average over corners'
    if sim.L is not None: t['throttle.phase'] = f'expectation over {phases} phases' if res.get('phase_totals') else phase
    t['fetch.during_exec'] = 'none (fetch.preload)'
    c.rule('fetch.preload'); c.rule('launch.preamble')
    res['brackets_touched'] = t; res['rules_used'] = sorted(c.used)
    res['notes'] = ['kernel time from the first kernel instruction (launch.preamble / postamble excluded, 2y2 contract)',
                    'DMA queue keys are <queue name>-E<engine slot 0..15>: the trace q_idx / physical engine numbering is not registered (REGISTRY_GAPS G-Q)']
    return res


def _start_finish(res, c, br):
    """kernel.start_finish (9 Dec review item 3, lifts the decode gate): the small-kernel replay residual is explained across
    trace families by a constant per kernel (cells/timing/decode_mech.py; 13 traces, 2 families). Bracket {mech, none}
    AVERAGED; purely additive, so the corner average is the mean of the two ends (no Sim re-run); brackets= picks an end."""
    if 'kernel.start_finish' in c._bad: raise Refuse('kernel.start_finish', 'REGISTRY quote drifted')
    ends = C.SPEC['kernel.start_finish']['v']['extra']; end = br.get('kernel.start_finish')
    add = ends[end] if end in ends else sum(ends.values()) / len(ends)
    for k in ('total_ns', 'total_ns_working'):
        if res.get(k) is not None: res[k] += add
    if res.get('corner_totals'): res['corner_totals'] = {k: round(v + add, 1) for k, v in res['corner_totals'].items()}
    res['start_finish_ns'] = add; c.used.add('kernel.start_finish')
    c.touched['kernel.start_finish'] = end if end in ends else 'working'


def _dedup(ref):
    seen = {}
    for x in ref:
        k = (x['id'], x['opcode'], x['engine'], x['reason'])
        if k in seen: seen[k]['count'] += 1
        else: seen[k] = dict(x, count=1)
    return list(seen.values())
