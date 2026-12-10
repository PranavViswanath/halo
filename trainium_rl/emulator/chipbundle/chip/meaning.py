"""Meaning gates (LEDGER 2zs, reviewer round 2zr item 2): every decoded field is checked by WHAT IT MEANS against PHYSICAL
bounds and the NEFF's own allocation records, not against values observed in our small-kernel corpus.

INTEGRATION (for the coordinator; chip/frontend.py is not edited here):
    from chip import meaning as M
    ctx = M.build_ctx(neff)                     # once per NEFF (def.json, engine .json DMA lists, streams)
    reasons = M.scope_reasons(neff, ctx)        # [(core, engine, index, opcode, reason)] = row gates + program gates
  replaces the loop `for w in gate_row(r)` in frontend.scope() (keep the opcode-class / FORMS checks before it). Per row:
    M.gate_row(raw_row_bytes, ctx, engine=None)  -> [reason]  (meaning checks + the observed-value gates G1 / G2 / G3 limited
                                                                to bytes / enums that have no sourced meaning)
  Program-level (cross-row) checks: M.check_program(neff, ctx) -> [(core, engine, index, opcode, reason)].
  Every reason string starts with its gate name: 'M-ADDR', 'M-PART', 'M-PSUM', 'M-DRAM', 'M-SEM', 'M-WAIT', 'M-REG', 'M-LABEL',
  'M-ENUM', 'M-FLAG', 'M-NUM', 'G1', 'G2', 'G3'.

WHAT A NEFF HOLDS (read from the fixtures and the coverage corpus; chip/frontend.load keeps every member):
  sg<NN>/def.json : 'var' {name: {type: input | output | state-buffer | dge-table | ..., var_id, size (bytes), shape, list}},
                    'dma_queue' {name: {type, owner, semaphore_set [ids], num_queues}}, runtime_semaphore_count,
                    runtime_event_count, runtime_statebuffer_reservation [{base_partition, offset, partitions, size}].
  sg<NN>/<Engine>[0].json : 'dma' = the static DMA queues' descriptor lists ({queue, semaphore, blocks/desc ...}).
  sg<NN>/tensor_map.json : I/O tensors (dtype, shape).  debug_info*: protobuf BIR names (not used).
  It holds NO allocation map of SBUF / PSUM tiles and no compute-semaphore list: SBUF / PSUM are checked against the physical
  sizes, compute semaphores against the field width and the program's own updates.

BOUNDS (each cited):
  SBUF  128 partitions x 224 KiB = 229,376 B per partition: aws-neuron-sdk nki/guides/architecture/trainium2_arch.rst:39
        ("NeuronCore-v3 SBUF capacity is 28MiB (or, 128 partitions of 224KiB)"); the NEFF's own def.json
        runtime_statebuffer_reservation at offset 229,368 + 8 B ends exactly there.
  PSUM  address marker 0x2000000 (LEDGER 2j, = partition field 128); 16 KiB per partition in 8 banks of 2 KiB:
        trainium_inferentia2_arch.rst:78 ("one PSUM partition has 16KiB"), :790 ("Each partition is further divided into 8 PSUM
        banks"); trainium2_arch.rst:39 ("PSUM capacity remains the same at 2MiB"). A Matmul's output stays in one bank
        (:790, a bank holds 512 fp32 = 2 KiB; F_MAX = 512).
  address = (start partition << 18) | byte offset (LEDGER 2i, tested); the start element is the LAST one for reversed
        traversal (2zr address rule), so a pattern covers [addr + es * sum((n-1) s, s < 0), addr + es * sum((n-1) s, s > 0) + es).
  Matmul sizes: moving free size <= 512 (nl.tile_size.gemm_moving_fmax), stationary columns <= 128 (gemm_stationary_fmax),
        contraction partitions <= 128 (pmax): aws-neuron-sdk nki/guides/tutorials/kernel-optimization.rst:233-235.
  registers 64 x 32-bit per engine sequencer: api-nki-isa-misc.md:1100 (nad/skills/neuron-nki-docs/references/programming/api).
  semaphores: u8 id field (libwalrus "u8 width of the dedicated semaphore field", LEDGER 2e); the runtime itself uses ids up to
        255 (profiler: EVENT_SEMAPHORE_RANGE_CLEAR first=207 last=255 in every trace), so the count is 256. DMA completion
        semaphores (d4 byte 13) must lie in a DMA queue's semaphore_set of the NEFF's def.json.
  compute num_elem: uint16, and 65,536 is NOT encoded as 0: a 65,536-element free dim makes neuronx-cc 2.29 crash with
        "[NCC_IBTN021] convertAccessPattern: num out of uint16 range" (prereg/2zs_variants_2.md V1', REFUSALS row 26), so a 0 in
        a compute num is never compiler output: M-NUM holds it out.
  d4 bytes per partition: 0 encodes 65,536 (LEDGER 2e: 98,304 B split into 65,536 (encoded 0) + 32,768); DRAM extents
        against def.json var 'size' (bytes); d4 modes from the profiler (0x10 var_id / var_offset, 0x20 table_index /
        table_offset_imm) and 2e (0x08 bit: address in the register at byte 16 / 40).
"""
import functools, json, os, struct

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
PARTITIONS = 128
SBUF_PART_BYTES = 224 * 1024
PSUM_MARK = 0x2000000
PSUM_PART_BYTES = 16 * 1024
PSUM_BANK_BYTES = 2048
REGISTERS = 64
GEMM_MOVING_FMAX = 512        # nki/guides/tutorials/kernel-optimization.rst:235 (nl.tile_size.gemm_moving_fmax  # 512)
GEMM_STATIONARY_FMAX = 128    # kernel-optimization.rst:233 (gemm_stationary_fmax  # 128)
SEMAPHORES = 256
DT_SIZE = {1: 8, 2: 1, 3: 1, 4: 2, 5: 2, 6: 2, 7: 2, 8: 4, 9: 4, 10: 4, 11: 4, 12: 8, 13: 1, 14: 1, 15: 1}   # BE Dtype codes
OBS_ENUMS = os.path.join(ROOT, 'tests', 'observed_enums_2zs.json')


@functools.lru_cache(maxsize=1)
def table():
    return json.load(open(os.path.join(ROOT, 'tests', 'decode_table.json')))


@functools.lru_cache(maxsize=1)
def observed():
    p = os.path.join(ROOT, 'tests', 'observed_sets.json')
    return json.load(open(p)) if os.path.exists(p) else None


@functools.lru_cache(maxsize=1)
def observed_enums():
    return json.load(open(OBS_ENUMS)) if os.path.exists(OBS_ENUMS) else {}


def val(e, row):
    """raw value of a decode-table entry (codes, not names)."""
    off, w, enc = e['offset'], e['width'], e['encoding']
    b = bytes(row[off:off + w])
    if enc.startswith(('u16x', 'i16x')):
        return [int.from_bytes(b[i:i + 2], 'little', signed=enc[0] == 'i') for i in range(0, w, 2)]
    if enc.startswith('u8x'): return list(b)
    if enc.startswith('u32x'): return [int.from_bytes(b[i:i + 4], 'little') for i in range(0, w, 4)]
    if enc.startswith(('ascii', 'raw')): return b
    if enc in ('u8', 'u16', 'u32', 'u64'): return int.from_bytes(b, 'little')
    if enc in ('i8', 'i16', 'i32'): return int.from_bytes(b, 'little', signed=True)
    if enc == 'f32': return struct.unpack('<f', b)[0]
    if enc == 'bf16': return struct.unpack('<f', b'\0\0' + b)[0]
    if enc == 'nib_lo': return b[0] & 15
    if enc == 'nib_hi': return b[0] >> 4
    if enc == 'lo3': return b[0] & 7
    if enc.startswith('bit'): return (b[0] >> int(enc[3:])) & 1
    raise ValueError(enc)


def u32(row, o): return int.from_bytes(bytes(row[o:o + 4]), 'little')


# ---------------------------------------------------------------- context
class Ctx:
    """per-core context built from the NEFF alone."""
    def __init__(self, defs=None, engine_json=None):
        d = defs or {}
        self.has_def = bool(defs)
        self.vars = {v.get('var_id'): dict(v, name=k) for k, v in (d.get('var') or {}).items() if isinstance(v, dict)}
        self.dge_tables = [v.get('list') or [] for v in self.vars.values() if v.get('type') == 'dge-table']
        self.dma_sems = set()
        for q in (d.get('dma_queue') or {}).values():
            self.dma_sems |= set(q.get('semaphore_set') or [])
        self.has_dma_queues = bool(d.get('dma_queue'))
        self.static_queues = {}      # queue name -> set of descriptor block ids, from <Engine>.json 'dma' ({id, queue | instance_name, semaphore, desc})
        self.static_sems = set()
        self.has_engine_json = engine_json is not None
        for lst in (engine_json or {}).values():
            for q in lst or []:
                nm = q.get('queue') or q.get('instance_name') or q.get('name')
                if nm: self.static_queues.setdefault(nm, set()).add(q.get('id'))
                if isinstance(q.get('semaphore'), int): self.static_sems.add(q['semaphore'])


def build_ctx(neff, core='sg00'):
    m = neff.members
    defs = json.loads(m[f'{core}/def.json']) if f'{core}/def.json' in m else None
    ej = {e: v for (c, e), v in neff.dma.items() if c == core}
    return Ctx(defs, ej)


def ctx_from_def(def_json_text):
    return Ctx(json.loads(def_json_text) if def_json_text else None)


# ---------------------------------------------------------------- row gates
def _entry_kind(e, row):
    w = e.get('when')
    if w and row[w['byte']] == w['eq']: return w['kind'], w.get('space', 'sbuf')
    return e['kind'], e.get('space')


def _extent(addr_off, step, num, es):
    lo = sum((n - 1) * s for s, n in zip(step, num) if s < 0 and n > 0)
    hi = sum((n - 1) * s for s, n in zip(step, num) if s > 0 and n > 0)
    return addr_off + es * lo, addr_off + es * hi + es


def _space(a):
    """('sbuf'|'psum'|None, partition, offset)"""
    if a >= PSUM_MARK:
        w = a - PSUM_MARK
        return 'psum', w >> 18, w & 0x3ffff
    return 'sbuf', a >> 18, a & 0x3ffff


def check_slot(op, s, fs, row, why):
    e = fs[s['addr']]
    a = val(e, row); st = val(fs[s['step']], row); nm = val(fs[s['num']], row)
    st = st if isinstance(st, list) else [st]; nm = nm if isinstance(nm, list) else [nm]
    if any(n == 0 for n in nm):
        why.append(f"M-NUM {op} {s['slot']}: num {nm} has a 0 (never emitted: 2.29 refuses 65,536 as 'num out of uint16 range')"); return
    es = 1
    if s.get('dtype_size'): es = s['dtype_size']
    elif s.get('dtype') and s['dtype'] in fs:
        c = val(fs[s['dtype']], row); es = DT_SIZE.get(c)
        if es is None: why.append(f"M-ENUM {op} {s['slot']}: dtype code {c} has no size (BE Dtype)"); return
    if (a >> 24) & 0x80:    # AddrReg4 (L2: regnum in byte 0, marker in byte 3); 2.29 dynamic addresses: 0x8000003d
        if (a & 0xff) >= REGISTERS or (a >> 8) & 0xffff:
            why.append(f"M-REG {op} {s['slot']}: register-form address {a:#x} (register < {REGISTERS}, bytes 1-2 zero)")
        return
    sp, part, off = _space(a)
    if a >> 18 >= 2 * PARTITIONS or (sp == 'psum' and part >= PARTITIONS):
        why.append(f"M-ADDR {op} {s['slot']}: address {a:#x} is outside SBUF / PSUM (partition field {a >> 18})"); return
    lo, hi = _extent(off, st, nm, es)
    lim = PSUM_PART_BYTES if sp == 'psum' else SBUF_PART_BYTES
    if lo < 0 or hi > lim:
        why.append(f"M-{'PSUM' if sp == 'psum' else 'ADDR'} {op} {s['slot']}: bytes [{lo}, {hi}) of partition outside 0..{lim} "
                   f"(addr {a:#x}, step {st}, num {nm}, {es} B elements)")
    tot = 1
    for n_ in nm: tot *= n_
    # (no moving-size gate: isa_args mm_fp8e4_double_row moves 1,024 fp8 elements; gemm_moving_fmax 512 is not a row limit)
    if op == '01' and tot > GEMM_STATIONARY_FMAX * PARTITIONS:
        why.append(f"M-NUM 01 stationary: {tot} elements > {GEMM_STATIONARY_FMAX} x {PARTITIONS}")
    if sp == 'psum' and op == '02' and s['role'] == 'out' and (off // PSUM_BANK_BYTES) != ((hi - 1) // PSUM_BANK_BYTES):
        why.append(f"M-PSUM {op} {s['slot']}: matmul output [{off}, {hi}) crosses a 2 KiB PSUM bank")
    if s.get('parts') and s['parts'] in fs:
        p = val(fs[s['parts']], row)
        if not 1 <= p <= PARTITIONS:
            why.append(f"M-PART {op} {s['slot']}: partition count {p} outside 1..{PARTITIONS}")
        elif part + p > PARTITIONS:
            why.append(f"M-PART {op} {s['slot']}: start partition {part} + {p} partitions > {PARTITIONS}")


def check_d4(row, ctx, why):
    t = table()['opcodes']['d4']; dom = set(table()['domains']['D4MODE']['codes'].values())
    sem = row[13]
    if ctx is not None and ctx.has_dma_queues and sem not in ctx.dma_sems:
        why.append(f"M-SEM d4: completion semaphore {sem} is in no DMA queue semaphore_set of def.json {sorted(ctx.dma_sems)[:6]}...")
    for side, o in (('src', 16), ('dst', 40)):
        mode, ref = row[o + 7], row[o + 4]
        if mode not in dom:
            why.append(f"M-ENUM d4 {side}: address mode {mode:#x} not in {sorted(hex(x) for x in dom)}"); continue
        if row[o + 5] or row[o + 6]:
            why.append(f"G2 d4 {side}: bytes {o + 5}-{o + 6} non-zero (unknown bytes)")
        if mode & 0x08:
            if row[o] >= REGISTERS: why.append(f"M-REG d4 {side}: address register {row[o]} >= {REGISTERS}")
            continue
        if mode & 0x40:     # 2zt-D (NIR R7): pattern from a DGE shape register (written by b2 MoveShape); step0 = its id, nums 0
            continue
        if row[t['dge_op']['offset']]:
            # an extended DGE row (dge_op != 0: gather / transpose descriptors, func.d4_extended): its pattern bytes are the
            # operation's own operands, not a plain (step, num, elem) pattern; every access is bounds-checked when it runs
            continue
        off = u32(row, o)
        s0, s1 = u32(row, o + 8), u32(row, o + 12)
        n0, n1 = int.from_bytes(bytes(row[o + 16:o + 18]), 'little'), int.from_bytes(bytes(row[o + 18:o + 20]), 'little')
        el = int.from_bytes(bytes(row[o + 20:o + 22]), 'little') or 65536
        if n0 == 0 or n1 == 0:
            why.append(f"M-NUM d4 {side}: pattern num ({n0}, {n1}) has a 0"); continue
        last = off + (n0 - 1) * s0 + (n1 - 1) * s1
        var = None
        if ctx is not None and ctx.has_def:
            if mode & 0xf0 == 0x10:
                var = ctx.vars.get(ref)
                if var is None: why.append(f"M-DRAM d4 {side}: var_id {ref} not in def.json"); continue
            elif len(ctx.dge_tables) == 1:
                lst = ctx.dge_tables[0]
                if ref >= len(lst): why.append(f"M-DRAM d4 {side}: table_index {ref} outside the DGE table {lst}"); continue
                var = ctx.vars.get(lst[ref])
        if var is not None and var.get('type') == 'state-buffer':
            for a in (off, last):
                part, po = a >> 18, a & 0x3ffff
                if part >= PARTITIONS or po + el > SBUF_PART_BYTES:
                    why.append(f"M-ADDR d4 {side}: SBUF address {a:#x} + {el} B outside 128 x 224 KiB"); break
        elif var is not None and isinstance(var.get('size'), int):
            if last + el > var['size']:
                why.append(f"M-DRAM d4 {side}: bytes up to {last + el} beyond {var['name']} ({var['size']} B)")
    for b in (38, 39):    # 2zt-D NIR: src / dst bound-check register: bit 7 enabled, bits 0-5 register (profiler name 'shape_reg')
        if row[b] and not row[b] & 0x80:
            why.append(f"M-REG d4: bound-check byte {b} = {row[b]:#x} without the enable bit 7 (bit 6 / register bits set while disabled)")
    if row[15] not in set(table()['domains']['DGEOP']['codes'].values()):
        why.append(f"M-ENUM d4.dge_op: code {row[15]} not in the NIR dge_op set {sorted(table()['domains']['DGEOP']['codes'].values())}")


CTX_OPS = {'da': ('d4', 'd9')}     # 2zt-D: opcodes whose layout is chosen by the row before them on the same stream


_NOCTX = object()


def gate_row(row, ctx=None, engine=None, prev=_NOCTX):
    """all ROW-level reasons for one 64-byte row (bytes or a frontend.Row). prev: the row before it on the same stream (bytes,
    a frontend.Row or None); it selects the layout of context-dependent opcodes (da: d4 -> PseudoDmaExt, d9 -> collective Ext)."""
    raw = getattr(row, 'raw', row); row = raw
    op = f'{row[0]:02x}'
    T = table(); fs = T['opcodes'].get(op, {}); why = []
    known = prev is not _NOCTX          # prev not supplied: layout = union of the contexts, no adjacency check
    pv = getattr(prev, 'raw', prev) if known else None
    pop = f'{pv[0]:02x}' if pv else None          # None = first row of its stream (b'' / None passed)
    if op in CTX_OPS and known:
        if pop is None or pop not in CTX_OPS[op]:
            why.append(f"M-EXT {op}: extension row not directly after a {' / '.join(CTX_OPS[op])} on its stream (prev {pop}); libnrt "
                       "'extensions must be adjacent to the pseudo they extend', libwalrus 'an unpaired Ext is unsupported'")
    if op in CTX_OPS and known:
        fs = {n: e for n, e in fs.items() if e.get('after') in (None, pop)}
        if op == 'da' and pop == 'd4':
            fl = row[1]
            if fl & 3 == 3: why.append(f"M-ENUM da.flags: indirect_mode {fl & 3} not in INDIRECT_DMA_ADDRESSING_MODE (SRC 0, DST 1, SRC_DST 2)")
    for name, e in fs.items():
        k, space = _entry_kind(e, row)
        v = val(e, row)
        if k == 'dtype' and isinstance(v, int) and v not in DT_SIZE and v != 0:
            why.append(f"M-ENUM {op}.{name}: dtype code {v} not in the toolchain Dtype enum")
        elif k == 'enum':
            dom = e.get('domain')
            if v == 0 and e.get('allow_zero'):
                pass                         # 2zw: the field definition says 0 = unused (e.g. d9.src1_mode when src1 is absent)
            elif dom:
                codes = set(T['domains'][dom]['codes'].values())
                if v not in codes: why.append(f"M-ENUM {op}.{name}: code {v} not in {T['domains'][dom]['source'][:40]} {sorted(codes)[:12]}")
            else:
                obs = observed_enums().get(f'{op}.{name}')
                if obs is not None and (list(v) if isinstance(v, list) else v) not in obs:
                    why.append(f"G1 {op}.{name}: code {v!r} never observed (no toolchain enum; observed {obs[:8]})")
        elif k == 'flag':
            ok = e.get('values', [0, 1])
            if v not in ok: why.append(f"M-FLAG {op}.{name}: value {v} not in {ok}")
        elif k == 'register':
            if op == 'b2' and name == 'data_regs':
                # 2zu-B: TensorShapeMoveType Immediate (0) carries u32 steps (32-47) and u32 nums (48-63), not registers
                # (libwalrus 2.29: 'InstMoveShape slot {} step/num must be int32/uint32 registers or immediates'); RegToShape (1)
                # reads 8 registers per moved shape, ShapeToReg (2) writes them.
                if row[12] == 0:
                    nums = struct.unpack('<4I', bytes(row[48:64]))
                    if 0 in nums: why.append(f"M-NUM b2 Immediate: pattern num {nums} has a 0")
                    continue
                v = list(row[32:32 + 8 * max(1, min(4, row[13]))])
            if isinstance(v, list):
                bad = [x for x in v if x >= REGISTERS]
                if bad: why.append(f"M-REG {op}.{name}: register(s) {bad[:4]} >= {REGISTERS}")
                continue
            r = v & e.get('reg_mask', 0xff)
            if e.get('valid_bit') is not None:
                if v and not v & e['valid_bit']: why.append(f"M-REG {op}.{name}: {v:#x} without the valid bit")
            elif r >= REGISTERS: why.append(f"M-REG {op}.{name}: register {r} >= {REGISTERS}")
        elif k == 'semaphore_id' and e.get('sub') == 'mask':
            pass
        elif k == 'address' and space == 'sbuf' and name not in {s['addr'] for s in T['slots'].get(op, [])}:
            a = v if isinstance(v, int) else 0
            sp, part, off = _space(a)
            if sp != 'sbuf' or part >= PARTITIONS or off + 4 > SBUF_PART_BYTES:
                why.append(f"M-ADDR {op}.{name}: SBUF scalar address {a:#x} outside 128 x 224 KiB")
        elif k == 'partitions' and isinstance(v, int) and not (1 <= v <= PARTITIONS or (v == 0 and e.get('allow_zero'))):
            why.append(f"M-PART {op}.{name}: {v} outside 1..{PARTITIONS}")
        elif op in ('01', '02') and name in ('M', 'M_s') and not 1 <= v <= GEMM_STATIONARY_FMAX:
            why.append(f"M-NUM {op}.{name}: stationary columns {v} outside 1..{GEMM_STATIONARY_FMAX}")
    if op == 'c1' and ctx is not None and ctx.has_engine_json:
        q = bytes(row[12:32]).rstrip(b'\0').decode('latin1')
        if q not in ctx.static_queues: why.append(f"M-LABEL c1: queue {q!r} has no descriptor list in the NEFF's engine .json")
        elif row[48] not in ctx.static_queues[q]: why.append(f"M-LABEL c1: block_id {row[48]} not a descriptor block of {q} {sorted(ctx.static_queues[q])[:8]}")
    if op == 'd4':
        check_d4(row, ctx, why)
    else:
        for s in T['slots'].get(op, []):
            check_slot(op, s, fs, row, why)
    # header semaphores (bytes 4-11, LEDGER 2e): ids < 256 by width; modes seen: wait 0 / 5, update 0 / 0x13 / 3
    # observed-value gates on bytes WITHOUT a sourced meaning only
    bk = T.get('byte_kinds_ctx', {}).get(f'{op}<{pop}') or T['byte_kinds'].get(op)
    obs = observed(); o = obs['opcodes'].get(op) if obs else None
    if o is None:
        why.append(f'G2 opcode {op} has no observed 2.29 row')
    else:
        unk = {int(i) for i, k in (bk or {}).items() if k == 'unknown'} if bk else set(range(12, 64))
        for i in o['zero_bytes']:
            if i in unk and row[i]: why.append(f'G2 {op} byte {i} = {row[i]:#04x}, zero in all {o["rows"]} observed rows (no sourced field)')
        for i, vals in o.get('open_byte_values', {}).items():
            if int(i) in unk and row[int(i)] not in vals:
                why.append(f'G3 {op} undecoded byte {i} = {row[int(i)]:#04x} outside its observed set {[hex(x) for x in vals[:8]]}')
    return why


# ---------------------------------------------------------------- program gates
def TABLE_SLOTS():
    return table()['slots']


def _streams(neff, core):
    return {e: rows for (c, e), rows in neff.streams.items() if c == core}


def check_program_streams(streams, ctx=None, stats=None):
    """streams: {engine: [64-byte rows]} of ONE core. Returns [(engine, index, opcode, reason)]. stats (dict) counts the checks
    actually made (waits_checked, waits_skipped, reads_checked)."""
    out = []; stats = stats if stats is not None else {}
    for k in ('waits_checked', 'waits_skipped', 'reads_checked'): stats.setdefault(k, 0)
    # loops: a9 at i branching to a cc label at j <= i -> body [j, i]
    loops, labels = {}, {}
    for e, rows in streams.items():
        lab = {}
        for i, r in enumerate(rows):
            if r[0] == 0xcc: lab.setdefault(r[12], []).append(i)
        labels[e] = lab
        rng = []
        for i, r in enumerate(rows):
            if r[0] == 0xa9:
                t = u32(r, 48)
                if t not in lab: out.append((e, i, 0xa9, f'M-LABEL a9 target label {t} has no cc row in the {e} stream'))
                else:
                    for j in lab[t]:
                        if j <= i: rng.append((j, i))
            if r[0] == 0xdd:
                si = u32(r, 16)
                if si >= len(rows) or rows[si][0] != 0xa9:
                    out.append((e, i, 0xdd, f'M-LABEL dd stream index {si} is not an a9 row of the {e} stream'))
        loops[e] = rng
    in_loop = lambda e, i: any(a <= i <= b for a, b in loops[e])
    # registers written before read (per engine, stream order)
    for e, rows in streams.items():
        written = set()
        for i, r in enumerate(rows):
            op = r[0]; reads, writes = [], []
            if op == 0xda: continue         # 2zt-D: extension words, no register / header fields of their own
            if op == 0xa7:                  # 2zt-D NIR Move: num_mov (12) dst registers at 24.., src registers at 16.. when move_source != Immediate (1)
                n_ = max(1, min(8, r[12])); writes = list(r[24:24 + n_])
                if r[14] != 1: reads = list(r[16:16 + n_])
            elif op == 0xb2:                # 2zt-D NIR MoveShape: 8 data registers per moved shape (4 steps + 4 nums); 2zu-B by move_type:
                regs = list(r[32:32 + 8 * max(1, min(4, r[13]))])   # RegToShape (1) reads them, ShapeToReg (2) writes them,
                if r[12] == 1: reads = regs                          # Immediate (0) has u32 immediates there, no registers
                elif r[12] == 2: writes = regs
            elif op == 0xa8: reads = [r[16]] + ([r[18]] if r[14] == 0 else []); writes = [r[20]]
            elif op == 0xce: writes = [r[32]]
            elif op == 0xcd: reads = [r[32]]
            elif op == 0xd0: reads = [r[16]]
            elif op == 0xa9: reads = [r[32]] + ([r[33]] if r[12] & 0x08 else [])
            elif op == 0xd4:
                # bound-check registers (bytes 38 / 39) are NOT counted as program reads: for scalar DGE the program never writes them
                # (isa_sweep fori_static: r60 bound register, no writer) -- libnrt inserts the bound check at load ('Failed to add src
                # bound check for pseudo dma direct 2d (scalar DGE)'); the vector-DGE gather writes its own (Move r61 = rows - 1).
                reads = [r[o] for o in (16, 40) if r[o + 7] & 0x08]
            for s_ in TABLE_SLOTS().get(f'{op:02x}', []):      # AddrReg4 form of a tensor start address (marker 0x80 in its byte 3)
                if 'addr' in s_ and not s_.get('dma'):
                    o_ = table()['opcodes'][f'{op:02x}'][s_['addr']]['offset']
                    if r[o_ + 3] & 0x80: reads.append(r[o_])
            for g in reads:
                stats['reads_checked'] += 1
                if g not in written:
                    out.append((e, i, op, f'M-REG register {g} read before any write in the {e} stream'))
            written |= set(writes)
    # semaphore waits reachable by the program's increments (upper bound over all engines; order ignored across engines)
    inc = {}      # id -> list of (engine, index, amount or None=unbounded)
    for e, rows in streams.items():
        for i, r in enumerate(rows):
            if r[0] == 0xda: continue       # 2zt-D: bytes 1-11 of an extension row are not an event header
            if r[6] == 0x13: inc.setdefault(r[7], []).append((e, i, 1))
            elif r[6]: inc.setdefault(r[7], []).append((e, i, None))
            if r[0] == 0xd4: inc.setdefault(r[13], []).append((e, i, r[14]))     # 2zt-D: sem_increment is u8 (byte 15 = dge_op)
            if r[0] == 0xc1: inc.setdefault(('queue', bytes(r[12:32]).rstrip(b'\0')), []).append((e, i, None))
    unbounded = set(ctx.static_sems) if ctx is not None else set()
    for e, rows in streams.items():
        for i, r in enumerate(rows):
            waits = []
            if r[0] == 0xda: continue
            if r[4] == 5: waits.append((r[5], u32(r, 8)))
            if r[0] == 0xa0 and r[32] == 5: waits.append((r[33], u32(r, 36)))
            for sid, v in waits:
                if sid in unbounded or (any(isinstance(c1, tuple) for c1 in inc) and not (ctx is not None and ctx.static_sems)):
                    stats['waits_skipped'] += 1; continue     # static DMA queue completions: amounts per descriptor not decoded
                src = inc.get(sid, [])
                if any(a is None for _, _, a in src) or any(in_loop(e2, i2) for e2, i2, _ in src):
                    stats['waits_skipped'] += 1; continue
                stats['waits_checked'] += 1
                reach = sum(a for e2, i2, a in src if e2 != e or i2 < i or in_loop(e, i))
                if v > reach:
                    out.append((e, i, r[0], f'M-WAIT wait semaphore {sid} >= {v} unreachable: the program adds at most {reach} to it'))
    return out


def check_program(neff, ctx=None, core='sg00'):
    st = {e: [r.raw for r in rows] for e, rows in _streams(neff, core).items()}
    return [(core, e, i, op, w) for e, i, op, w in check_program_streams(st, ctx)]


def scope_reasons(neff, ctx_by_core=None):
    """row + program gates over every core: [(core, engine, index, opcode, reason)]."""
    out = []
    for c in neff.cores:
        ctx = (ctx_by_core or {}).get(c) or build_ctx(neff, c)
        for (cc, e), rows in sorted(neff.streams.items()):
            if cc != c: continue
            for j, r in enumerate(rows):
                for w in gate_row(r.raw, ctx, e, rows[j - 1].raw if j else b''): out.append((c, e, r.index, r.opcode, w))
        out += check_program(neff, ctx, c)
    return out


# ---------------------------------------------------------------- 2zt-D: reason classes and modeled semantics (round 2zs item 3)
# Out-of-range values are MODELED, not rejected. Every scope reason gets a machine-readable class:
#   'decode_gap' : unknown byte / code / opcode / form: OUR work (G1 / G2 / G3, no observed row, opcode class, FORMS);
#   'ub'         : a value outside the hardware's / runtime's legal range per a cited bound: modeled as the outcome SEMANTICS
#                  names (a load-time error, an execution timeout, or undefined_behaviour with the silicon trace that settles it);
#   'bracket'    : semantics known, cost open (translation / wrapper brackets awaiting silicon; collectives across devices).
# The front end keeps the reason strings; semantics(reason) returns the label it should carry instead of a hold-out.
from chip.semantics import RT, UB as SEMANTICS  # noqa: E402  (2zv: moved, unchanged)
GAP_PREFIX = ('G1', 'G2', 'G3', 'opcode ', 'class ', 'no FORMS', 'byte ', 'undecoded', 'enum field')


def classify(reason):
    """machine-readable class of a scope reason (string or (core, engine, index, opcode, reason) tuple):
    'decode_gap' | 'ub' | 'bracket'."""
    r = reason[4] if isinstance(reason, (tuple, list)) else reason
    if r.startswith('M-'): return 'ub'
    if r.startswith(GAP_PREFIX): return 'decode_gap'
    if r.startswith('runtime') or r.startswith('nki.collectives') or 'translation' in r: return 'bracket'
    return 'decode_gap'


def semantics(reason):
    """modeled outcome of a scope reason: {'class', 'model', 'source', 'silicon'} (model None for decode gaps / brackets)."""
    r = reason[4] if isinstance(reason, (tuple, list)) else reason
    c = classify(r)
    if c != 'ub': return {'class': c, 'model': None, 'source': None, 'silicon': None}
    g = r.split()[0]
    m, s, sil = SEMANTICS.get(g, ('undefined_behaviour', 'no source', 'raw row through inline_asm_bytes; sentinel read-back'))
    return {'class': c, 'model': m, 'source': s, 'silicon': sil}


def classified_reasons(neff, ctx_by_core=None):
    """scope_reasons with the class appended: [(core, engine, index, opcode, reason, class)]."""
    return [x + (classify(x),) for x in scope_reasons(neff, ctx_by_core)]
