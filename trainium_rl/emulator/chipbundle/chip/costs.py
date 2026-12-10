"""REGISTRY accessor for the timing engine (finish-the-chip step 3; brief halo/claude/timing-engine-brief.md).

cost(id, **operands) -> ns. Every duration chip/timing.py uses comes through here, from a REGISTRY.md row by id.

Transcription rule (stated, checked): each id's numbers are transcribed by hand in SPEC below together with the exact
REGISTRY text they come from ('quote'); load() checks every quote is still in that row and refuses the id if not (a
REGISTRY edit then fails loudly instead of drifting). Which number is the WORKING value:
  1. the value the row labels WORKING (e.g. ctl.range_clear (a), ctl.compare_branch 144.5);
  2. else the row's single headline value when the value cell starts with one number (e.g. sem.wake '31 ns (24-39)',
     dma.sem_lag '~350 ns (269-932)', dma.swdge_pool_occupancy '~0.5 us');
  3. else NONE: a range ('75-85 ns') or open choices with no working one. The default run then REFUSES that point,
     naming the id; brackets={id: end} selects one of the row's own ends ('lo' / 'hi' / 'a' / 'b' ...).
Never a default, never 0 unless the row says 0 with its source (pe.excess_l1 '0 at L = 0.5'; xlate.rules cc ->
nothing; xlate.da (a) 0 slots). Every bracket end used is reported (touched)."""
import functools, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')


class Refuse(Exception):
    """a timing point with no registered value (or an unselected bracket): the whole run is refused, id named."""
    def __init__(self, id_, reason):
        super().__init__(f'{id_}: {reason}'); self.id = id_; self.reason = reason


@functools.lru_cache(maxsize=1)
def registry():
    """{id: full row text} from REGISTRY.md tables (6 cells: id | mechanism | value | evidence | dep | status)."""
    out = {}
    for line in open(os.path.join(ROOT, 'REGISTRY.md'), encoding='utf-8'):
        if not line.startswith('| ') or line.startswith('| id ') or line.startswith('|---'): continue
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) >= 6: out[c[0]] = line
    return out


# id -> transcription. 'v' = named constants (each a dict of ends: 'working' present only per the rule above);
# 'quote' = REGISTRY substrings that carry those numbers.
SPEC = {
    'clk.pe': dict(quote=['2.4 GHz'], v=dict(ghz=dict(working=2.4))),
    'clk.dve': dict(quote=['0.96 GHz'], v=dict(ghz=dict(working=0.96))),
    'pe.mm_interval': dict(quote=['P x max(64, N) / clk.pe / throttle.L'], v={}),
    'pe.small_n': dict(quote=['max(64, N)'], v=dict(floor=dict(working=64))),
    'pe.fp32_passes': dict(quote=['2 (bf16 = 1)'], v=dict(fp32=dict(working=2), bf16=dict(working=1))),
    'pe.fp8_double_row': dict(quote=['K 256 in the time of a bf16 K 128 matmul'], v=dict(counter_k=dict(working=1, double=2))),
    'pe.fp8': dict(quote=['2x only with double_row; fp8 x bf16 = bf16 rate'], v=dict(passes=dict(working=1))),
    'pe.excess_l1': dict(quote=['0-6 ns', '0 at L = 0.5', '3 ns midpoint'], v=dict(l1=dict(working=3, lo=0, hi=6), l05=dict(working=0))),
    'pe.ldw_interval': dict(quote=['fp32 128 rows ~109-112 ns, bf16 ~55 ns', 'weight-LOAD occupancy, NOT throttled: fp32 112'],
                            v=dict(fp32_128=dict(working=112, lo=109, hi=112), bf16_128=dict(working=55))),
    'pe.latency_tail': dict(quote=['MATMUL 163 or 208 ns; LDW 13-120 ns', '208 at L 0.5, 163 at L 1'],
                            v=dict(mm=dict(lo=163, hi=208), mm_l05=dict(working=208), mm_l1=dict(working=163), ldw=dict(lo=13, hi=120))),
    'pe.weight_buffer': dict(quote=['DOUBLE-BUFFERED (2zw-T, settled)'], v={}),
    'pe.dispatch_gap': dict(quote=['2 ns (median and p90, 99,441 chains)'], v=dict(gap=dict(working=2))),
    'pe.ldw_end': dict(quote=['plain fp32 L0.5 333', 'transpose fp32 L0.5 229', 'L1 140', 'bf16 plain L0.5 104', 'transpose L0.5 149, L1 98 both'],
                       v=dict(f32_t0_05=dict(working=333), f32_t0_1=dict(working=191), f32_t1_05=dict(working=229), f32_t1_1=dict(working=140),
                              bf16_t0_05=dict(working=104), bf16_t1_05=dict(working=149), bf16_t0_1=dict(working=98), bf16_t1_1=dict(working=98))),
    'throttle.period': dict(quote=['8,192 PE cycles = 3,413.3 ns'], v=dict(cycles=dict(working=8192))),
    'throttle.states': dict(quote=['{4/8, 8/8}'], v=dict(low=dict(working=0.5), high=dict(working=1.0))),
    'throttle.start': dict(quote=['| 4/8 |'], v=dict(L=dict(working=0.5))),
    'throttle.cap': dict(quote=['every MATMUL interval x 1/L'], v={}),
    'throttle.counter': dict(quote=['u = sum(busy span x K/128)/window, MATMUL + LDW'], v=dict(rows=dict(working=128))),
    'throttle.threshold': dict(quote=['0.5, boundary 0.44-0.51'], v=dict(theta=dict(working=0.5, lo=0.44, hi=0.51))),
    'dve.issue': dict(quote=['~10 ns + elements / clk.dve (fp32 MEMSET)'], v=dict(fixed=dict(working=10))),
    'dve.latency_tail': dict(quote=['75-85 ns', 'WORKING (2zw-T): 80 ns midpoint'], v=dict(tail=dict(working=80, lo=75, hi=85))),
    'dve.in_flight': dict(quote=['>= 8 (2-4 typical)', 'beyond: WORKING block'], v=dict(min_bound=dict(working=8), beyond=dict(working='block', block='block', no_stall='no_stall'))),
    'act.issue': dict(quote=['612 (rt 2.30) / 720 (rt 2.28) ns'], v=dict(fp32_512=dict(a=612, b=720))),
    'act.latency_tail': dict(quote=['93-104 ns (CAST 104-163)'], v=dict(tail=dict(lo=93, hi=104))),
    'act.in_flight': dict(quote=['Scalar instructions in flight | >= 3', 'beyond: WORKING block'], v=dict(min_bound=dict(working=3), beyond=dict(working='block', block='block', no_stall='no_stall'))),
    'act.table_load': dict(quote=['1,283 ns'], v=dict(load=dict(working=1283))),
    'act.table_double_buffer': dict(quote=['next instruction issues at load end + 13 ns', '(a) blocking, 1,283 ns in the ACT queue', 'WORKING (a)'],
                                    v=dict(first_gap=dict(working=13), later=dict(working='blocking', a='blocking', b='overlapped'))),
    'pool.in_flight': dict(quote=['GpSimd instructions in flight | 1 (WORKING, serialised)'], v=dict(n=dict(working=1))),
    'sem.wake': dict(quote=['31 ns (24-39)'], v=dict(wake=dict(working=31, lo=24, hi=39))),
    'raw.stall': dict(quote=['completion = issue + interval + tail'], v={}),
    'psum.same_bank_order': dict(quote=['choices {ordered, unordered}', 'SETTLED ordered (t1'], v=dict(order=dict(working='ordered', ordered='ordered', unordered='unordered'))),
    'pe.tiling': dict(quote=['rules t1 (tiles 64/32)'], v={}),
    'dma.raw_rate': dict(quote=['27.2 B/ns'], v=dict(rate=dict(working=27.2))),
    'dma.packet_setup': dict(quote=['8 ns (5.6-9.4)'], v=dict(setup=dict(working=8, lo=5.6, hi=9.4))),
    'dma.completion_pkt': dict(quote=['4 B semaphore write per engine | 9 ns'], v=dict(dur=dict(working=9), bytes=dict(working=4))),
    'dma.engines_per_transfer': dict(quote=['one engine per 8 partitions'], v=dict(parts=dict(working=8))),
    'dma.dge_packet_size': dict(quote=['hw DGE: packet = dst element bytes E', 'min(4,096, N x E / min(16, ceil(N / 8)))',
                                       'N >= 128 elements, E <= 32 KiB'],
                                v=dict(cap=dict(working=4096), engines=dict(working=16), min_n=dict(working=128),
                                       max_e=dict(working=32768))),
    'dma.dge_packet_extrap': dict(quote=['WORKING: the rule formula extends', 'bracket: one packet per element'],
                                  v=dict(mode=dict(working='rule', rule='rule', element='element'))),
    'dma.dge_packet_above_8k': dict(quote=['(a) one packet per element, (b) 8,192 B packets, (c) 4,096 B packets', 'WORKING (c)'],
                                    v=dict(pkt=dict(working=4096, a='element', b=8192, c=4096))),
    'dma.cast_packet': dict(quote=["LARGER side's bytes / dma.raw_rate + 13-32 ns", 'extra 22.5 ns midpoint', 'bracket low end -> 12.7'], v=dict(extra=dict(working=22.5, lo=12.7, hi=32))),
    'dma.trigger_hw': dict(quote=['~524-602 ns', '563 ns = midpoint of the range', 'rt 2.28 512 ns'],
                           v={'2.28': dict(working=512), '2.30': dict(working=563), 'pinned': dict(rt228=512, rt230=563)}),
    'dma.trigger_sw': dict(quote=['20-62 ns (some ~0.5 us)', '41 ns = midpoint of 20-62', 'rt 2.28 8 ns'],
                           v={'2.28': dict(working=8), '2.30': dict(working=41), 'pinned': dict(rt228=8, rt230=41)}),
    'dma.start_static': dict(quote=['floor 961 ns', 'first transfer on queue 1,027', 'mode centre 1,000 ns', 'p90 (1,194)'],
                             v=dict(start=dict(working=1000, floor=961, p90=1194), first=dict(working=1027))),
    'dma.cold_first_packet': dict(quote=['by DGE kind x engine idle before the packet'],
                                  v=dict(sw=dict(busy=(11, 30), i20=(141, 101), i200=(137, 194), i1k=(110, 177), i5k=(91, 165)),
                                         hw=dict(busy=(22, 10), i20=(44, 70), i200=(51, 85), i1k=(34, 35), i5k=(53, 66)))),
    'dma.contended_start': dict(quote=['bracket {mech, bound} AVERAGED'],
                                v=dict(mode=dict(mech='mech', bound='bound'), start_scale=dict(hw=3.2, static=1.42, sw=1.13), sw_packet_scale=1.34)),
    'kernel.engine_start': dict(quote=['SP 0, DVE 63, Pool 101, Activation 171, PE 243 ns'],
                                v=dict(SP=dict(working=0.0), DVE=dict(working=63.0), Pool=dict(working=101.0), Activation=dict(working=171.0), PE=dict(working=243.0))),
    'dma.static_runtime': dict(quote=['doorbell -> first data packet cold 882 ns', 'warm 782'],
                               v=dict(mode=dict(rt227='2.27', rt228='2.28'), cold227=dict(working=882), warm227=dict(working=782))),
    'dma.lane_stagger': dict(quote=["by DGE kind and lane type"],
                             v=dict(hw_data=dict(working=[0, 8, 17, 35, 40, 47, 77, 141, 166, 186, 202, 223, 251, 266, 300, 343]),
                                    static_data_cold=dict(working=[0, 30, 46, 86, 110, 160, 192, 222, 258, 332, 480, 606, 634, 644, 826, 1065]),
                                    static_data_warm=dict(working=[0, 1, 14, 14, 17, 37, 46, 60, 102, 115, 120, 124, 127, 159, 172, 200]),
                                    
                                    static_comp=dict(working=[-271, -264, -262, -250, -246, -227, -198, -178, -159, -144, -137, -125, -102, -80, -67]),
                                    sw_data=dict(working=[0, 11, 24, 40, 56, 74, 102, 137, 164, 185, 220, 246, 275, 310, 382, 463]),
                                    sw_data_mixed=dict(working=[0, 6, 13, 18, 26, 60, 80, 95, 107, 120, 134, 147, 168, 191, 230]),
                                    sw_comp=dict(working=[97, 166, 206, 239, 267, 326, 358, 406, 432, 523, 608, 694, 730, 781]))),
    'dma.first_fetch_227': dict(quote=['mean 526 ns over the 32 DMA engines'], v=dict(extra=dict(working=526.0))),
    'dma.static_packets': dict(quote=['4,096 B packets round robin over 16 DMA engines', 'merge up to 32,768 B'], v=dict(cap=dict(working=4096), engines=dict(working=16), contig_cap=dict(working=32768))),
    'issue.laws': dict(quote=['occupancy = a + b x elements per partition, tail = c'], v={}),
    'dma.start_hw_act': dict(quote=['1,185 ns min'], v=dict(start=dict(working=1185))),
    'dma.start_hw_sp': dict(quote=['1,326 ns min'], v=dict(start=dict(working=1326))),
    'dma.start_hw_first': dict(quote=['Scalar: +23 ns first-on-queue', '+49 ns at 256 vs 128 descriptors'],
                               v=dict(first=dict(working=23), d256=dict(working=49))),
    'dma.start_hw_n': dict(quote=['+49 ns at 256 vs 128 descriptors', 'flat / linear outside the measured 128-256'],
                           v=dict(outside=dict(flat='flat', linear='linear'))),
    'dma.start_sw': dict(quote=['624 ns min', 'FIRST transfer on the queue 753-768', '+130 when EITHER cause holds'],
                         v=dict(start=dict(working=624), first=dict(working=760, first_lo=753, first_hi=768, pool_lo=753, pool_hi=768))),
    'dma.swdge_init': dict(quote=['rt 2.30 1,227-1,256 ns (median 1,234, 10 traces)', 'rt 2.28 7,318-7,519 ns'],
                           v={'2.30': dict(working=1234), '2.28': dict(working=7322), 'pinned': dict(rt228=7322, rt230=1234)}),
    'dma.c1_doorbell': dict(quote=['SP c1 (static DMA doorbell) row duration', 'rt 2.27 58 ns', 'rt 2.28 144 ns'],
                            v={'2.27': dict(working=58.0), '2.28': dict(working=144.0), 'pinned': dict(rt227=58.0, rt228=144.0)}),
    'pe.transpose_mode': dict(quote=['2x speedup in FP32 transpose'], v=dict(rule=dict(working='rule'))),
    'sbuf.dma_compute': dict(quote=['NO document gives it'], v=dict(mode=dict(working='none'))),
    'fetch.large': dict(quote=['programs longer than the largest traced one'], v=dict(mode=dict(hidden='hidden', stall='stall'))),
    'sbuf.stride': dict(quote=['will be half of the peak bandwidth', '8.9 ns of extra occupancy', 'completes 16.7 ns sooner'], v=dict(mode=dict(working='doc'), fixed_ns=dict(working=8.9), tail_fp32_ns=dict(working=-16.7))),
    'dve.perf4x': dict(quote=['could see a 4x throughput lift', 'traced Vector bf16 rate 2 elements per cycle'], v=dict(mode=dict(traced='traced', doc4x='doc4x'))),
    'sbuf.shared_ports': dict(quote=['holds them for its whole instruction'], v=dict(rule=dict(working='rule'))),
    'hbm.pair_split': dict(quote=['split in proportion to demand', 'equal split'], v=dict(split=dict(prop='prop', equal='equal'))),
    'issue.runtime': dict(quote=['average over the explanations', 'corners {form, old, new}'], v=dict(corner=dict(form='form', old='old', new='new'))),
    'kernel.start_finish': dict(quote=['REMOVED on trn2 evidence'], v=dict(extra=dict(working=0))),
    'dma.swdge_pool_occupancy': dict(quote=['not before ~0.5 us after the previous trigger', 'priced at (a)'],
                                     v=dict(gap=dict(working=500), compute=dict(working='a', a='a', b='b'))),
    'dma.sem_lag': dict(quote=['~350 ns (269-932)'], v=dict(lag=dict(working=350, lo=269, hi=932))),
    'dma.queue_depth': dict(quote=['>= 4 (Act hw), >= 9 (SP hw), >= 16 (Pool sw)', 'Beyond the bound: MODELLED block'],
                            v=dict(hw_act=dict(working=4), hw_sp=dict(working=9), sw=dict(working=16), beyond=dict(working='block', no_stall='no_stall', block='block'))),
    'dma.queue_arbitration': dict(quote=['round robin at packet granularity'], v={}),
    'dma.hw_dge_contention': dict(quote=['(a) wait for the other transfer', '(b) 2,291 ns floor', 'WORKING (a)'],
                                  v=dict(mode=dict(working='a', a='a', b='b'), floor=dict(working=2291))),
    'ctl.d5_latency': dict(quote=['54 + 2(p - 1) x 40.5', '(b) 31 ns kept as the sensitivity end'],
                           v=dict(token=dict(working=54, a=54), hop=dict(working=40.5, a=40.5), b=dict(b=31))),
    'ctl.range_clear': dict(quote=['Sync 2.0-2.3, Scalar 5.1-5.4, GpSimd 5.6-5.8, Vector 6.1-6.4, Tensor 7.35 ns per semaphore',
                                   'Sync (width 49) 99-116, Scalar (51) 252-272, GpSimd (51) 283-298, Vector (51) 307-324, Tensor (51) 373-376'],
                            v=dict(rate=dict(SP=(2.0, 2.3), Activation=(5.1, 5.4), Pool=(5.6, 5.8), DVE=(6.1, 6.4), PE=(7.35, 7.35)),
                                   unscaled=dict(SP=(99, 116), Activation=(252, 272), Pool=(283, 298), DVE=(307, 324), PE=(373, 376)))),
    'ctl.compare_branch': dict(quote=['median 144.5 ns', '123 (EQ min) to 242 (EQ max)'],
                               v=dict(cond=dict(working=144.5, lo=123, hi=242))),
    'ctl.drain': dict(quote=['median 13 (1,886 rows)'], v=dict(dur=dict(working=13))),
    'ctl.event_wait': dict(quote=['Sync 20, Tensor 53, Vector 24, Scalar 40, GpSimd 20 ns'],
                           v=dict(SP=dict(working=20), PE=dict(working=53), DVE=dict(working=24), Activation=dict(working=40), Pool=dict(working=20))),
    'trace.wait_outside_row': dict(quote=['the row STARTS when its wait is satisfied'], v={}),
    'ctl.set_ordering_mode': dict(quote=['CORE 0: 15-54 (min-p90), median 42', 'the core-0 median 42 ns'], v=dict(dur=dict(working=42, lo=15, hi=54))),
    'ctl.nop_notify': dict(quote=['NOP median 19 (13-32)'], v=dict(nop=dict(working=19, lo=13, hi=32))),
    'clk.others': dict(quote=['1.2 GHz'], v=dict(ghz=dict(working=1.2))),
    'pool.elementwise': dict(quote=['lanes: 1 cycle per 32-bit element, 0.5 per 16-bit element', 'bracket 5 (cheapest listed GpSimd function, rsqrt)'],
                             v=dict(cyc=dict(lanes=1.0, slow=5.0), tail=dict(working=83.0))),
    'pe.tiling': dict(quote=['WORKING serial', 'bracket concurrent (disjoint tiles overlap; not implemented'],
                      v=dict(mode=dict(working='serial', serial='serial', concurrent='concurrent'))),
    'dve.static_overhead': dict(quote=['static instruction overhead of 100 engine cycles'], v=dict(cyc=dict(working=100.0))),
    'dma.gpsimd_integrated': dict(quote=['(153 GB/s per read/write direction)', 'none 0 / swdge 624 ns'], v=dict(rate=dict(working=153.0), fixed=dict(none=0.0, swdge=624.0))),
    'dma.doc_extra': dict(quote=['doc A[4,4096] 1,416 ns vs law 1,278', 'SETTLED none'], v=dict(extra=dict(working=0.0))),
    'dma.early_transfer_excess': dict(quote=['+29 ns per 4 KiB packet', 'none 0 / excess 29 ns'], v=dict(pkt=dict(none=0.0, excess=29.0))),
    'dma.compute_rmw': dict(quote=['The DMA engines perform all computations in float32'], v=dict(mode=dict(working='bytes', copy='copy'))),
    'compute.general': dict(quote=['the execution cost of an instruction on VectorE is correlated to', 'static instruction overhead of 100 engine cycles'],
                            v=dict(overhead_cyc=dict(working=100.0, none=0.0))),
    'ctl.tensor_access': dict(quote=['a static overhead approximately 60 cycles'], v=dict(cyc=dict(working=60.0), mode=dict(doc='doc', move='move'))),
    'compute.trn2_class': dict(quote=['the 7 traced tensor-reading Vector laws'], v=dict(dve_stream_fixed=dict(lo=64.7, hi=74.3), dve_scan_fixed=dict(working=120.5), dve_write_only=dict(working=6.7))),
    'compute.trn2_act_fixed': dict(quote=['traced Scalar non-activate forms'], v=dict(fixed=dict(lo=50.3, hi=89.1))),
    'pool.topk': dict(quote=['4*n + k GpSIMD Engine cycles per instruction'], v={}),
    'pool.activation': dict(quote=['4x lower than Scalar Engine'], v=dict(cyc=dict(working=4.0, elementwise=1.0))),
    'dma.transpose_rate': dict(quote=['up to 90% DMA throughput utilization', 'up to 50% of DMA throughput'],
                               v=dict(mode=dict(working='doc', element='element'), hbm_share=dict(working=0.9), sbuf_share=dict(working=0.5))),
    'throttle.apply_delay': dict(quote=['state decided on window k applies one boundary later'], v=dict(windows=dict(working=1))),
    'throttle.rethrottle': dict(quote=['current = any window below theta', 'If utilization drops below 50% over any such window'], v=dict(mode=dict(working='current', idle='idle'))),
    'ctl.move': dict(quote=['NOP durations (analogue) 13 / 32 ns'], v=dict(dur=dict(lo=13, hi=32))),
    'throttle.phase': dict(quote=['free-running: uniform [0, 3,413 ns)', 'a stated fixed phase'], v={}),
    'fetch.preload': dict(quote=['all observed fetch is in the preamble'], v={}),
    'launch.preamble': dict(quote=['start -> first compute instruction'], v={}),
    'xlate.rules': dict(quote=['cc -> nothing', 'a4 -> NOP', 'd4 -> DMA_DIRECT2D'], v={}),
    'xlate.da': dict(quote=['(a) consumed at load, 0 executed slots'], v={}),
    'xlate.dd': dict(quote=['(a) nothing (0 slots, like cc)'], v={}),
    'xlate.d5': dict(quote=['(a) the runtime ring'], v={}),
    'xlate.c1_count': dict(quote=['working: 2 WRITEs'], v={}),
    'xlate.d8_other': dict(quote=['working (a)'], v={}),
    'hbm.pair_share': dict(quote=['WORKING (2zw): pair cap 599 B/ns', 'split in proportion to demand', 'brackets: cap 716 B/ns; equal split'],
                           v=dict(cap=dict(c599=599.0, c716=716.0))),
    'hbm.stack_bw': dict(quote=['716 GB/s'], v=dict(bw=dict(working=716.0))),
}


def check_quotes():
    """[(id, quote)] missing from REGISTRY.md (a drifted transcription): those ids refuse."""
    R = registry(); bad = []
    for i, s in SPEC.items():
        row = R.get(i)
        if row is None: bad.append((i, '<row missing>')); continue
        for q in s['quote']:
            if q not in row: bad.append((i, q))
    return bad


# Brackets the reward AVERAGES over (participant ruling 8 Dec, 2zw-FAM: 'the reward is the average over the bracket's
# corners'; never an end picked, nothing masked): {registry id: value key}. Every key of that value (working included) is
# a corner; chip.timing.predict averages the kernel time over the corners of the ids the kernel touches.
AVERAGED = {'dma.static_runtime': 'mode', 'dma.contended_start': 'mode', 'throttle.rethrottle': 'mode', 'pe.fp8_double_row': 'counter_k',
            'dma.transpose_rate': 'mode', 'pool.activation': 'cyc', 'dma.compute_rmw': 'mode', 'compute.general': 'overhead_cyc', 'ctl.range_clear': 'rate',
            'act.latency_tail': 'tail', 'dma.early_transfer_excess': 'pkt', 'dma.gpsimd_integrated': 'fixed', 'dma.start_hw_n': 'outside',
            # runtime brackets (9 Dec review point 3): rows whose 2.28 and 2.30 anchors differ; the pinned runtime 2.36 is
            # unmeasured, so its value spans both (cells/timing/runtime_anchors.py); replays read their trace's runtime
            'dma.trigger_hw': 'pinned', 'dma.trigger_sw': 'pinned', 'dma.swdge_init': 'pinned',
            # every bracket the registry carries is averaged (9 Dec review: zero OPEN rows)
            'pe.tiling': 'mode', 'act.table_double_buffer': 'later', 'hbm.pair_share': 'cap', 'hbm.pair_split': 'split', 'pool.elementwise': 'cyc',
            'ctl.move': 'dur', 'dma.dge_packet_extrap': 'mode', 'issue.runtime': 'corner', 'dma.c1_doorbell': 'pinned', 'dve.perf4x': 'mode', 'fetch.large': 'mode', 'ctl.tensor_access': 'mode', 'compute.trn2_class': 'dve_stream_fixed', 'compute.trn2_act_fixed': 'fixed'}


def corner_ends(id_):
    """one corner per distinct VALUE (an end that repeats the working value is the same corner, never double-weighted)."""
    if id_ == 'ctl.range_clear': return ['a_lo', 'a_hi']          # mechanism (a) with the measured r_E range's two ends
    out, seen = [], []
    for k, v in SPEC[id_]['v'][AVERAGED[id_]].items():
        if v not in seen: seen.append(v); out.append(k)
    return out


class Costs:
    """one run's accessor: brackets = {id: end}; touched = {id: end used} for every bracket-bearing value read."""
    def __init__(self, brackets=None):
        self.brackets = dict(brackets or {}); self.touched = {}; self.used = set()
        self.trace_ids = None          # when a set: bracket-bearing ids read (per-instruction working-value attribution)
        self._bad = {i for i, _ in check_quotes()}

    def val(self, id_, name):
        """the value of constant `name` of row `id_`: the end selected by brackets[id_] if this constant has it, else the
        WORKING value; neither -> Refuse naming the id."""
        if id_ not in SPEC or id_ in self._bad:
            raise Refuse(id_, 'no REGISTRY row / transcription for this point (or its quoted text changed)')
        ends = SPEC[id_]['v'].get(name)
        if ends is None: raise Refuse(id_, f'constant {name!r} not registered')
        self.used.add(id_)
        end = self.brackets.get(id_)
        if end is not None and end not in _all_ends(id_):
            raise Refuse(id_, f'bracket end {end!r} not one of {sorted(_all_ends(id_))}')
        if end is not None and end in ends:
            self.touched[id_] = end; return ends[end]
        if 'working' not in ends and id_ in AVERAGED and AVERAGED[id_] == name:
            # an averaged bracket with no working value: the main pass reads its first corner; predict replaces the total
            # by the average over every corner (timing._corners), so no end is picked
            first = corner_ends(id_)[0]; self.touched[id_] = first; return ends[first]
        if 'working' not in ends:
            raise Refuse(id_, f'{name}: the row gives {sorted(ends)} and no WORKING value; select an end with brackets={{{id_!r}: ...}}')
        if len(ends) > 1:
            self.touched.setdefault(id_, 'working')
            if self.trace_ids is not None: self.trace_ids.add(id_)
        return ends['working']

    def rule(self, id_):
        """a structural rule row (no constant): checked present, marked used."""
        if id_ not in SPEC or id_ in self._bad: raise Refuse(id_, 'rule row missing or its quoted text changed')
        self.used.add(id_)

    def cost(self, id_, **ops):
        f = LAWS.get(id_)
        if f is None: raise Refuse(id_, 'no cost law for this id')
        v = f(self, **ops)
        if not (isinstance(v, (int, float)) and v > 0 and math.isfinite(v)):
            raise Refuse(id_, f'non-positive or non-finite duration {v!r} (no hidden zero)')
        return float(v)


def _all_ends(id_):
    return {e for ends in SPEC[id_]['v'].values() if isinstance(ends, dict) for e in ends}


# ---------------------------------------------------------------- laws (each cites its row by id)
def _mm_interval(c, passes, N, L):
    """pe.mm_interval: P x max(64, N) / clk.pe / L (L from throttle.cap)."""
    c.rule('pe.mm_interval'); c.rule('throttle.cap')
    return passes * max(c.val('pe.small_n', 'floor'), N) / c.val('clk.pe', 'ghz') / L


def _dve_memset(c, n):
    """dve.issue fp32 MEMSET: ~10 ns + elements / clk.dve (elements per partition)."""
    return c.val('dve.issue', 'fixed') + n / c.val('clk.dve', 'ghz')


def _packet(c, nbytes):
    """dma.packet_setup + bytes / dma.raw_rate (dma.setup_overlap: one packet in flight per engine)."""
    return c.val('dma.packet_setup', 'setup') + nbytes / c.val('dma.raw_rate', 'rate')


def _cast_packet(c, src_bytes, dst_bytes):
    """dma.cast_packet (a): setup + LARGER side's bytes / rate + extra (13-32 ns, no working value)."""
    return c.val('dma.packet_setup', 'setup') + max(src_bytes, dst_bytes) / c.val('dma.raw_rate', 'rate') + c.val('dma.cast_packet', 'extra')


def _range_clear(c, engine, width):
    """ctl.range_clear: (a) width x r_E (WORKING; r_E single only for Tensor), (b) engine value at width ~50 unscaled.
    Ends: 'a' (working: needs a single r_E), 'a_lo' / 'a_hi' (r_E range ends), 'b_lo' / 'b_hi'."""
    id_ = 'ctl.range_clear'
    if id_ not in SPEC or id_ in c._bad: raise Refuse(id_, 'row missing or quoted text changed')
    c.used.add(id_)
    rate = SPEC[id_]['v']['rate'].get(engine); un = SPEC[id_]['v']['unscaled'].get(engine)
    if rate is None: raise Refuse(id_, f'no value for engine {engine}')
    end = c.brackets.get(id_, 'a')
    if end == 'a':
        if rate[0] != rate[1]:
            # the measured r_E range is AVERAGED over its ends (timing._corners: corners a_lo / a_hi); main pass = a_lo
            c.touched[id_] = 'a_lo'; return width * rate[0]
        c.touched[id_] = 'a'; return width * rate[0]
    if end in ('a_lo', 'a_hi'): c.touched[id_] = end; return width * rate[0 if end == 'a_lo' else 1]
    if end in ('b_lo', 'b_hi'): c.touched[id_] = end; return un[0 if end == 'b_lo' else 1]
    raise Refuse(id_, f'bracket end {end!r} not one of a / a_lo / a_hi / b_lo / b_hi')


def _d5(c, p):
    """ctl.d5_latency: (a) WORKING 54 + 2(p - 1) x 40.5 (p participants); (b) 31 ns."""
    if c.brackets.get('ctl.d5_latency') == 'b':
        return c.val('ctl.d5_latency', 'b')
    return c.val('ctl.d5_latency', 'token') + 2 * (p - 1) * c.val('ctl.d5_latency', 'hop')


LAWS = {
    'pe.mm_interval': _mm_interval,
    'dve.issue': _dve_memset,
    'dma.packet': _packet,
    'dma.cast_packet': _cast_packet,
    'ctl.range_clear': _range_clear,
    'ctl.d5_latency': _d5,
}


def cost(id_, brackets=None, **ops):
    """module-level accessor: cost(id, **operands) with a fresh Costs (brackets optional)."""
    return Costs(brackets).cost(id_, **ops)
