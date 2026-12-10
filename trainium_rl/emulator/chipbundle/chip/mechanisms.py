"""[v2, prereg/2zu_mechanisms_add1.md] Coverage level 2 (round 'coverage redefined', halo/claude/frontier-workloads.md section 4): which MECHANISMS a compiled
kernel exercises, and each mechanism's evidence status from REGISTRY.md.

exercised(neff) -> {mechanism: {'rows': [registry ids], 'count': n, 'why': str}}
status(mech)    -> 'established' | 'bracket_queued' | 'bracket_unqueued' | 'held'  (+ provisional flag)
level2(neff)    -> {'mechanisms': {...}, 'held': [...], 'bracket': [...], 'provisional': [...], 'L2': bool, 'L2_strict': bool}

Rules (written before any suite kernel is scored; LEDGER 2zu-M):
- A mechanism with NO registry row, or whose rows are OPEN / OPEN-SIL / OPEN-DOC / PART, is HELD (level 2 fails).
- BOUNDED rows are brackets; a bracket counts toward level 2 only if its id is queued in silicon-plan.md.
- SETTLED / RULE rows are established. A [PROV: ...] tag (per-core audit pending) does not change the class but is
  reported; L2_strict also requires no provisional row.
- Per-opcode cost: the registry has an issue law only for PE Ldweights/Matmul, ACT ActivationTableLoad, DVE fp32 Memset
  (dve.issue: 'other opcodes per-op OPEN'), and the control rows. Every other (opcode, engine) cost is its own mechanism
  'cost.<op>.<engine>' with no row -> HELD. This is the honest state of the registry, not a judgement on the kernel.
- Applicability is CONSERVATIVE where the registry's own condition is undecoded (e.g. DVE performance modes): the
  mechanism is listed as exercised and the reason says why.
"""
import functools, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
ENG_PE, ENG_ACT, ENG_DVE, ENG_POOL, ENG_SP = 'PE', 'Activation', 'DVE', 'Pool', 'SP'
FP32 = {10, 11}; FP8 = {13, 14, 15}; NARROW = {2, 3, 4, 5, 6, 7, 13, 14, 15}   # Dtype codes (arch/enums_by_class.json)


@functools.lru_cache(maxsize=1)
def registry():
    out = {}
    for line in open(os.path.join(ROOT, 'REGISTRY.md'), encoding='utf-8'):
        if not line.startswith('| ') or line.startswith('| id ') or line.startswith('|---'): continue
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) == 6: out[c[0]] = c
    return out


@functools.lru_cache(maxsize=1)
def queued():
    txt = open(os.path.join(ROOT, 'silicon-plan.md'), encoding='utf-8').read()
    return set(re.findall(r'\b([a-z0-9_]+\.[a-z0-9_]+)\b', txt)) & set(registry())


@functools.lru_cache(maxsize=1)
def opnames():
    E = json.load(open(os.path.join(ROOT, 'arch', 'enums_by_class.json')))['neuron_isa']['Opcode']
    return {v: k for k, v in E.items()}


@functools.lru_cache(maxsize=1)
def dtype_fields():
    T = json.load(open(os.path.join(ROOT, 'tests', 'decode_table.json')))['opcodes']
    return {int(op, 16): [f['offset'] for f in fs.values() if f.get('kind') == 'dtype'] for op, fs in T.items()}


# (opcode, engine or None) -> registry rows giving its issue cost. Absent -> 'cost.<op>.<engine>' with no row.
COST_ROWS = {
    (0x01, ENG_PE): ['pe.ldw_interval', 'pe.latency_tail'],
    (0x02, ENG_PE): ['pe.mm_interval', 'pe.latency_tail', 'pe.small_n', 'psum.banks', 'psum.addr'],
    (0x23, ENG_ACT): ['act.table_load', 'act.table_reload_rule'],
    (0x21, ENG_ACT): ['act.issue', 'act.latency_tail', 'act.in_flight'],
    (0x49, ENG_DVE): ['dve.issue', 'dve.latency_tail', 'dve.in_flight'],
    (0xa2, None): ['ctl.drain'], (0xa4, None): ['ctl.nop_notify'], (0xa6, None): ['ctl.nop_notify'],
    (0xa9, None): ['ctl.compare_branch'], (0xb0, None): ['ctl.range_clear'], (0xb1, None): ['ctl.set_ordering_mode'],
    (0xd5, None): ['ctl.d5_semantics', 'ctl.d5_latency', 'xlate.d5'], (0xcc, None): ['xlate.rules'],
    (0xc1, None): ['dma.start_static', 'dma.trigger_hw', 'xlate.c1_count', 'xlate.c1_untraced'],
    (0xd4, None): [],   # DMA: handled below
    (0xda, None): ['xlate.da'], (0xdd, None): ['xlate.dd'], (0xce, None): ['xlate.reg_mem'], (0xcd, None): ['xlate.reg_mem'],
    (0xd8, None): ['xlate.d8_other'], (0xd0, None): ['xlate.d0_de'], (0xde, None): ['xlate.d0_de'],
    (0xa0, None): ['sem.wake'],
}
DMA_ALWAYS = ['dma.raw_rate', 'dma.packet_setup', 'dma.setup_overlap', 'dma.completion_pkt', 'dma.engines_per_transfer',
              'dma.sem_lag', 'dma.timeline', 'dma.queue_depth', 'dma.queue_arbitration', 'hbm.stack_bw', 'hbm.access_eff']
PROGRAM_ALWAYS = ['clk.others', 'pipeline.static_overhead', 'raw.stall', 'launch.preamble', 'fetch.preload', 'fetch.packet',
                  'xlate.rt_pin', 'xlate.wrapper', 'xlate.rules', 'data.power']
PE_ALWAYS = ['clk.pe', 'throttle.period', 'throttle.states', 'throttle.start', 'throttle.cap', 'throttle.counter',
             'throttle.threshold', 'throttle.phase', 'throttle.power', 'throttle.zero_inputs', 'pe.excess_l1']


def _add(m, key, rows, why):
    e = m.setdefault(key, {'rows': list(rows), 'count': 0, 'why': why})
    e['count'] += 1


def exercised(neff, core='sg00'):
    m = {}
    names = opnames(); dtf = dtype_fields()
    streams = {e: rows for (c, e), rows in neff.streams.items() if c == core}
    for k in PROGRAM_ALWAYS: _add(m, k, [k], 'every program')
    # both cores carry kernel work -> shared HBM stack between the two physical cores
    other = [rows for (c, e), rows in neff.streams.items() if c != core and len(rows) > 0]
    if other:
        _add(m, 'lnc2.both_cores', ['lnc2.core1', 'hbm.pair_share'], 'second core has instruction streams in the NEFF')
    longest = max((len(r) for r in streams.values()), default=0)
    if longest > 0:
        _add(m, 'fetch.during_exec', ['fetch.during_exec'],
             f'longest stream {longest} rows: fetch during execution is OPEN for any program (buffer B unknown)')
    n_tables = 0
    for e, rows in streams.items():
        for j, r in enumerate(rows):
            raw = r.raw; op = raw[0]
            if raw[4] == 5 or (op == 0xa0 and raw[32] == 5): _add(m, 'sem.wait', ['sem.wake'], 'semaphore wait')
            key = (op, e) if (op, e) in COST_ROWS else (op, None)
            if op == 0xd4:
                sw = e == ENG_POOL
                base = ['dma.start_sw', 'dma.trigger_sw'] if sw else (['dma.start_hw_act', 'dma.trigger_hw', 'dma.start_hw_first',
                         'dma.hw_dge_contention'] if e == ENG_ACT else ['dma.start_hw_sp', 'dma.trigger_hw', 'dma.start_hw_first',
                         'dma.hw_dge_contention'])
                _add(m, f'dma.dge.{"sw" if sw else "hw"}.{e}', base + ['dma.dge_packet_size'] + DMA_ALWAYS, 'd4 PseudoDmaDirect2d')
                if raw[62] and raw[63] and raw[62] != raw[63]: _add(m, 'dma.cast', ['dma.cast_packet'], 'd4 src dtype != dst dtype')
                if (raw[23] | raw[47]) & 0x48:
                    _add(m, 'dma.dynamic_addr', ['data.dependent_time', 'dma.dge_packet_size'],
                         'd4 address from a register (0x08) or a DGE shape register (0x40): same DGE law on run-time values')
                if j + 1 < len(rows) and rows[j + 1].raw[0] == 0xda:
                    _add(m, 'dma.indirect', ['data.dependent_time', '__none__:dma.indirect_cost'],
                         'd4 + da extension (indirect / gather / transpose): per-index descriptor cost law has no row')
                el = int.from_bytes(bytes(raw[60:62]), 'little') or 65536
                if el > 8192: _add(m, 'dma.packet_gt8k', ['dma.dge_packet_above_8k'], f'DGE dst element {el} B > 8 KiB')
                continue
            if op == 0xc1:
                _add(m, 'dma.static', COST_ROWS[(0xc1, None)] + ['dma.descriptor_fetch'] + DMA_ALWAYS, 'c1 static DMA queue trigger')
                continue
            if op in (0xd9, 0xd7, 0xc7, 0xc8, 0xcb, 0xbf):     # v2: bf Sb2sbCollective (validator name, 2zu-B)
                _add(m, f'collective.{op:02x}', [f'__none__:collective.{names.get(op, op)}'],
                     f'{names.get(op, hex(op))}: collectives across cores / devices have no registry row')
                continue
            if op == 0xcf:
                _add(m, 'dma.swap_queue_set', ['__none__:dma.swap_queue_set'], 'cf PseudoDMASwapQueueSet: no semantics, no row')
                continue
            if op == 0x23: n_tables += 1
            if key in COST_ROWS:
                rows_ = COST_ROWS[key]
                _add(m, f'cost.{op:02x}.{e}' if key[1] else f'ctl.{op:02x}', rows_, names.get(op, hex(op)))
            else:
                _add(m, f'cost.{op:02x}.{e}', [f'__none__:cost.{op:02x}.{e}'],
                     f'{names.get(op, hex(op))} on {e}: issue cost per opcode has no registry row')
            if e == ENG_PE and op in (0x01, 0x02):
                dts = {raw[o] for o in dtf.get(op, [])}
                if dts & FP32: _add(m, 'pe.fp32', ['pe.fp32_passes', 'pe.onezero'], 'fp32 matmul / ldweights')
                if dts & FP8: _add(m, 'pe.fp8', ['pe.fp8'], 'fp8 operand')
                if raw[34]: _add(m, 'pe.transpose', ['__none__:pe.transpose'], 'transpose flag (byte 34): cost law has no row')
                if op == 0x02: _add(m, 'psum.cross_engine', ['psum.same_bank_order'], 'PE writes PSUM read by another engine')
                if (raw[44] and raw[44] != 15) or (raw[45] and raw[45] != 15):     # v2: PETILE quadrant masks below the full array
                    _add(m, 'pe.tiling', ['pe.tiling'], f'PE row/col quadrant mask {raw[44]:#x}/{raw[45]:#x} (tile_position): concurrency OPEN')
            if e == ENG_PE:
                for k in PE_ALWAYS: _add(m, k, [k], 'PE active: throttle regime')
            if e == ENG_DVE and op != 0x49:
                dts = {raw[o] for o in dtf.get(op, [])} - {0}
                if dts and dts <= NARROW:
                    _add(m, 'dve.perf_mode', ['__none__:dve.perf_mode'],
                         'DVE op on <= 16-bit dtypes: performance-mode (2x / 4x) applicability and cost have no row')
            if e == ENG_POOL: _add(m, 'pool.in_flight', ['pool.in_flight'], 'GpSimd instruction')
            if e == ENG_DVE: _add(m, 'clk.dve', ['clk.dve'], 'DVE instruction')
    if n_tables > 1: _add(m, 'act.table_switch', ['act.table_double_buffer'], f'{n_tables} table loads (ping-pong)')
    return m


def row_status(rid):
    """-> (class, provisional) for one registry id (or a '__none__:' placeholder)."""
    if rid.startswith('__none__'): return 'held', False
    c = registry().get(rid)
    if c is None: return 'held', False
    st = c[5]; prov = '[PROV:' in st
    if st.startswith(('SETTLED', 'RULE')): return 'established', prov
    if st.startswith('BOUNDED'): return ('bracket_queued' if rid in queued() else 'bracket_unqueued'), prov
    return 'held', prov


def level2(neff, core='sg00'):
    m = exercised(neff, core)
    out = {'mechanisms': {}, 'held': [], 'bracket_unqueued': [], 'bracket_queued': [], 'provisional': []}
    order = ['established', 'bracket_queued', 'bracket_unqueued', 'held']
    for k, v in m.items():
        sts = [(r,) + row_status(r) for r in v['rows']]
        worst = max(sts, key=lambda s: order.index(s[1]))[1] if sts else 'held'
        prov = any(s[2] for s in sts)
        out['mechanisms'][k] = {'status': worst, 'provisional': prov, 'count': v['count'], 'why': v['why'],
                                'rows': {r: s for r, s, _ in sts}}
        if worst in ('held', 'bracket_unqueued', 'bracket_queued'): out[worst].append(k)
        if prov: out['provisional'].append(k)
    out['L2'] = not out['held'] and not out['bracket_unqueued']
    out['L2_strict'] = out['L2'] and not out['provisional']
    return out
