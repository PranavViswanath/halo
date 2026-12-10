"""Build step 2: the front end. NEFF unpacking, both cores' instruction streams, DMA descriptors, and the scope check
that flags held-out rows with a reason (ARCHITECTURE §0 status held_out; LEDGER 2n / 2o / 2p / 2y5).

No timing and no defaults here: the front end only reads the program and says what is in scope.
Field-level scope (every field value inside its decoded + observed set, 2o) needs the verified decode table
(tests/decode_table.json, 2z); until that is verified the check reports field_check='pending', never 'ok'."""
import io, json, os, re, tarfile, zlib, functools
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
ROW = 64
HEADER = 1024
ENGINE_FILES = ('Activation', 'DVE', 'PE', 'Pool', 'SP')
FORMS_ENGINE = {'Activation': 'Activation0', 'DVE': 'DVE0', 'PE': 'PE0', 'Pool': 'Pool0', 'SP': 'SP0'}


class NeffError(Exception):
    """The file is not a NEFF the front end can read (refuse, never guess)."""


@dataclass
class Row:
    core: str
    engine: str
    index: int
    raw: bytes

    @property
    def opcode(self):
        return self.raw[0]


@dataclass
class Neff:
    path: str
    header: bytes
    members: dict
    info: dict
    streams: dict = field(default_factory=dict)       # (core, engine) -> [Row]
    dma: dict = field(default_factory=dict)            # (core, engine) -> [queue descriptor dicts]
    act_info: dict = field(default_factory=dict)       # core -> act_info.json
    cores: tuple = ()


def load(path):
    raw = open(path, 'rb').read()
    off = raw.find(b'\x1f\x8b')
    if off != HEADER:
        raise NeffError(f'{path}: gzip payload at {off}, expected {HEADER}')
    try:
        tb = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw[off:])
        with tarfile.open(fileobj=io.BytesIO(tb)) as t:
            mem = {m.name: t.extractfile(m).read() for m in t.getmembers() if m.isfile()}
    except (zlib.error, tarfile.TarError) as e:
        raise NeffError(f'{path}: {e}')
    if 'info.json' not in mem:
        raise NeffError(f'{path}: no info.json')
    n = Neff(path=path, header=raw[:HEADER], members=mem, info=json.loads(mem['info.json']))
    cores = sorted({m.split('/')[0] for m in mem if re.fullmatch(r'sg\d+/.+', m)})
    n.cores = tuple(cores)
    for c in cores:
        for name in sorted(mem):
            m = re.fullmatch(re.escape(c) + r'/([A-Za-z]+)(\d*)\.bin', name)
            if not m or m.group(1) not in ENGINE_FILES:
                continue
            e = m.group(1); b = mem[name]
            if len(b) % ROW:
                raise NeffError(f'{path}: {name} is {len(b)} B, not a multiple of {ROW}')
            n.streams[(c, e)] = [Row(c, e, i, b[i * ROW:(i + 1) * ROW]) for i in range(len(b) // ROW)]
            j = mem.get(name[:-4] + '.json')
            n.dma[(c, e)] = json.loads(j).get('dma', []) if j else []
        if f'{c}/act_info.json' in mem:
            n.act_info[c] = json.loads(mem[f'{c}/act_info.json'])
    if not n.streams:
        raise NeffError(f'{path}: no engine streams')
    return n


def pack(neff, out_path, replace=None):
    """Write a NEFF back (same 1024-B header, gzip tar). replace: {member name: bytes}. Used by tests to build
    held-out fixtures from a real NEFF."""
    mem = dict(neff.members); mem.update(replace or {})
    bio = io.BytesIO()
    with tarfile.open(fileobj=bio, mode='w') as t:
        for name, data in mem.items():
            ti = tarfile.TarInfo(name); ti.size = len(data); t.addfile(ti, io.BytesIO(data))
    gz = zlib.compressobj(9, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
    open(out_path, 'wb').write(neff.header + gz.compress(bio.getvalue()) + gz.flush())


# ---------------- scope ----------------
@functools.lru_cache(maxsize=1)
def opcode_classes():
    """byte -> (class letter, name) from arch/OPCODES.md."""
    out = {}
    for line in open(os.path.join(ROOT, 'arch', 'OPCODES.md'), encoding='utf-8'):
        m = re.match(r'\| ([0-9a-f]{2}) \| ([^|]*)\| ([^|]*)\| ([A-D]) ', line)
        if m:
            out[int(m.group(1), 16)] = (m.group(4), m.group(2).strip() if m.group(2).strip() != '-' else m.group(3).strip())
    return out


@functools.lru_cache(maxsize=1)
def form_engines():
    """byte -> set of engine names the byte has a compiled form on: FORMS.md (by API form) UNION FORMS_ROWS.md (every
    row of every 2.29 build, scaffolding included; LEDGER 2zr)."""
    out = {}
    for fn in ('FORMS.md', 'FORMS_ROWS.md'):
        path = os.path.join(ROOT, 'arch', fn)
        if not os.path.exists(path):
            continue
        for line in open(path, encoding='utf-8'):
            m = re.match(r'\| ([0-9a-f]{2}) [^|]*\| (\w+) \|', line)
            if m:
                out.setdefault(int(m.group(1), 16), set()).add(m.group(2))
    return out


OBSERVED = os.path.join(ROOT, 'tests', 'observed_sets.json')


@functools.lru_cache(maxsize=1)
def observed():
    """tests/observed_sets.json (gen_observed.py) or None. Gates G1 / G2 need it; without it field_check = 'pending'."""
    return json.load(open(OBSERVED)) if os.path.exists(OBSERVED) else None


def gate_row(r):
    """Field-level gates (LEDGER 2zr). Returns a list of reasons (empty = passes).
    G2: a non-zero byte among 12-63 where every observed 2.29 row of this opcode is zero (bytes 4-11 = semaphore
        header, not gated here).
    G1: an enum field whose raw code was never observed for this opcode.
    G3: an UNDECODED byte (12-63, no decode-table field covers it) holding a value outside its observed set (2o)."""
    from chip import decode as D
    obs = observed()
    o = obs['opcodes'].get(f'{r.opcode:02x}') if obs else None
    if o is None:
        return [f'opcode {r.opcode:02x} has no observed 2.29 row']
    why = [f'byte {i} = {r.raw[i]:#04x}, zero in all {o["rows"]} observed rows' for i in o['zero_bytes'] if r.raw[i]]
    for i, vals in o.get('open_byte_values', {}).items():
        if r.raw[int(i)] not in vals:
            why.append(f'undecoded byte {i} = {r.raw[int(i)]:#04x} outside its observed set {[hex(v) for v in vals[:8]]}')
    for f, vals in o['enum_values'].items():
        v = D.raw_value(D.fields(r.opcode)[f], r.raw)
        if (list(v) if isinstance(v, tuple) else v) not in vals:
            why.append(f'enum field {f} = {v!r} never observed (observed {vals[:8]})')
    return why

POOL_PSEUDO = set(range(0xc2, 0xdc)) | {0xf0}
# all-zero-payload rows with no variable field: fully known (LEDGER 2z-review, 2y5); admitted on every engine
# (2zr) the fully-known special case for 23 / b1 / d5 is replaced by gate G2 on bytes 12-63 (bytes 4-11 = semaphore header)


@dataclass
class Scope:
    status: str                   # 'in' or 'held_out'
    reasons: list                 # [(core, engine, index, opcode, reason)]
    field_check: str              # 'pending' (no observed sets), 'meaning' (meaning gates + G1/G2/G3 on unknown bytes, 2zs); 'verified' only when every mutant is killed or equivalent
    rows: int
    pool_pseudo_rows: int
    collectives: bool
    runtime: str = None           # runtime whose load-time translation was checked (LEDGER 2zs-T), None = not checked
    translation: object = None    # chip.translate.Translation (traced runtime) or chip.pinned.Pinned (runtime='pin')
    brackets: dict = None         # registry brackets the program touches (runtime='pin'): id -> working / alternatives / rows


def scope(neff, runtime=None):
    """runtime (e.g. '2.28', '2.30'): also apply the runtime's load-time translation (chip/translate.py, LEDGER 2zs-T):
    a pseudo-op with no derived rule for (runtime, engine), or a runtime wrapper that cannot be derived for this
    program, holds the kernel out with the reason. None = translation not checked (Scope.runtime None)."""
    cls = opcode_classes(); forms = form_engines(); reasons = []; pp = 0
    for (c, e), rows in sorted(neff.streams.items()):
        for r in rows:
            op = r.opcode
            k = cls.get(op)
            if k is None:
                reasons.append((c, e, r.index, op, 'opcode not in OPCODES.md')); continue
            if k[0] != 'A':
                reasons.append((c, e, r.index, op, f'class {k[0]} opcode ({k[1]})')); continue
            if FORMS_ENGINE[e] not in forms.get(op, ()):
                reasons.append((c, e, r.index, op, f'no FORMS.md form for {k[1]} on {FORMS_ENGINE[e]}')); continue
            if e == 'Pool' and op in POOL_PSEUDO:
                pp += 1
    # field level (LEDGER 2zs): meaning gates against physical bounds and the NEFF's own records (chip/meaning.py), with the
    # observed-value gates G1 / G2 / G3 only on bytes / enums without a sourced meaning; rows already held out above skip it
    if observed() is not None:
        from chip import meaning as M
        bad = {(c, e, i) for c, e, i, _, _ in reasons}
        reasons += [x for x in M.scope_reasons(neff) if (x[0], x[1], x[2]) not in bad]
    coll = any(q.get('queue', '').lower().startswith(('qcc', 'qcoll')) for v in neff.dma.values() for q in v)
    if coll:
        reasons.append(('-', '-', -1, -1, 'nki.collectives queue (held out until a task spans devices, 2p)'))
    tr = None; brk = None
    if runtime == 'pin':
        # reward runtime (chip/pinned.py, LEDGER 2zt-P): established semantics run their working choice; only rows whose
        # semantics are not established are listed (build status)
        from chip import pinned as P
        tr = P.translate_pinned(neff); brk = tr.brackets; runtime = P.PIN
        for c, e, i, op, why in tr.unmodeled:
            reasons.append((c, e, i, op, f'runtime {runtime} (pinned): {why}'))
    elif runtime is not None:
        from chip import translate as T
        try:
            tr = T.translate(neff, runtime)
            for (c, e), why in sorted(tr.wrap_refused.items()):
                reasons.append((c, e, -1, -1, f'runtime {runtime} wrapper not derivable: {why}'))
        except T.TranslationRefused as x:
            reasons.append(('-', '-', -1, -1, f'runtime {runtime} translation refused: {x}'))
    return Scope('held_out' if reasons else 'in', reasons, 'meaning' if observed() is not None else 'pending',
                 sum(len(v) for v in neff.streams.values()), pp, coll, runtime, tr, brk)
