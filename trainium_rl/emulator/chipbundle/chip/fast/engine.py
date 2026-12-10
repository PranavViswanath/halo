"""FAST PATH of the functional engine (chip/func.py = the reference; never modified).

run(neff_path, inputs, runtime='pin', orders=('eager',), proposed=False) has the reference's signature and result
structure; results are required to be IDENTICAL (tests/fast/test_identity.py): outputs byte for byte, status, events
(kind, attribution, message, order), not_modeled entries, notes, brackets, orders, and the executed trace
(Machine.trace, consumed by chip/timing.py; chip/fast/timing_bridge.py runs timing.predict through this engine).

Design (cells/fast/PROFILE.md has the profile that ranks these):
  * FastMachine subclasses chip.func.Machine: state layout, scheduling loop (run / can_issue / _issue_guard), semaphores,
    events and outputs() are the reference's own code. Opcode handlers are the reference's own functions except
    02 Matmul, d4 and c1 (copied line for line; only their memory / detector calls and the PE loop are replaced).
  * tread / twrite: same checks in the same order; the byte index arrays come from a pattern cache, contiguous patterns
    use slices instead of fancy indexing (same bytes); accesses go to the compact detector log (chip/fast/hb.py).
  * happens-before: chip/fast/hb.FastHB (same sync log, same fixpoint, compiled byte-precise check, same messages).
  * PE: chip/fast/kernels.matmul_pass (compiled fixed-order fp32, exact) when both operands are finite and
    chip.pe.ORDER is 'ascending'; otherwise chip.pe.matmul_pass itself (the reference function).
  * per-program cache keyed by the NEFF sha256 (members + rows): pinned translation outcome, prescan, decoded waits."""
import copy, hashlib
import numpy as np

from chip import func as FN, frontend as F, pe as PE
from chip.fast import drift
from chip.version import CHIP_HASH
try:                                    # the compiled loops need numba (0.61.2 verified); without it: the reference engine
    from chip.fast import kernels as K, kernels_mm as KM
    from chip.fast.hb import FastHB, FastLimit
    NUMBA = K.NUMBA_VERSION
except ImportError as _e:               # run() / timing_bridge.predict delegate to chip.func (correct, not fast) and warn
    K = None; FastHB = None; NUMBA = None; _NO_NUMBA = f'{type(_e).__name__}: {_e}'
    class FastLimit(Exception): pass

NotModeled, Fault = FN.NotModeled, FN.Fault
PARTS, PSUM_MARK, PSUM_BANK = FN.PARTS, FN.PSUM_MARK, FN.PSUM_BANK


# ------------------------------------------------------------------ decode memo + live re-binding of the reference code
# chip/func.py decodes every field of a row through _f(r, name) / _h(r, name) = decode_table lookups on r.raw, a pure
# function of (row bytes, field name). The fast engine runs the reference's OWN module-level functions (handlers and
# their helpers, current code, never a copy) re-bound to a namespace where _f / _h are memoised by (row bytes, name).
# A failing decode is not memoised (the reference call raises its own exception). Functions that read a module global
# the reference reassigns at run time (a 'global' statement: FP8_CFG) are NOT re-bound (they keep chip.func's globals).
_FC = {}


def _f(r, name):
    k = (r.raw, name)
    v = _FC.get(k, _FC)
    if v is _FC:
        v = FN._f(r, name)
        if len(_FC) > 2_000_000: _FC.clear()
        _FC[k] = v
    return v


_HC = {}


def _h(r, name):
    k = (r.raw, name)
    v = _HC.get(k, _HC)
    if v is _HC:
        v = FN._h(r, name)
        if len(_HC) > 2_000_000: _HC.clear()
        _HC[k] = v
    return v


def _rebind():
    import inspect, re, types
    src = inspect.getsource(FN)
    reassigned = {n.strip() for g in re.findall(r'^\s*global\s+([\w, ]+)', src, re.M) for n in g.split(',')}
    ns = dict(FN.__dict__); ns['_f'] = _f; ns['_h'] = _h
    for name, obj in list(FN.__dict__.items()):
        if (isinstance(obj, types.FunctionType) and obj.__module__ == FN.__name__ and name not in ('_f', '_h')
                and not (set(obj.__code__.co_names) & reassigned)):
            g = types.FunctionType(obj.__code__, ns, name, obj.__defaults__, obj.__closure__)
            g.__kwdefaults__ = obj.__kwdefaults__; g.__doc__ = obj.__doc__
            ns[name] = g
    return ns


RB = _rebind()


# ------------------------------------------------------------------ pattern cache
class Pat:
    __slots__ = ('idx', 'size', 'mn', 'mx', 'lo', 'hi', 'eo', '_banks')

    def __init__(self, off, es, steps, nums):
        eo = off + es * FN.ap_offsets(steps, nums)
        self.eo = eo; self.size = eo.size
        self.mn = int(eo.min()) if eo.size else 0; self.mx = int(eo.max()) if eo.size else 0
        idx = (eo[:, None] + np.arange(es)[None, :]).ravel()
        idx.flags.writeable = False
        self.idx = idx; self._banks = None
        L = idx.size
        if L and idx[-1] - idx[0] == L - 1 and (L == 1 or bool((np.diff(idx) == 1).all())):
            self.lo, self.hi = int(idx[0]), int(idx[0]) + L
        else:
            self.lo = self.hi = None

    def banks(self):
        if self._banks is None: self._banks = tuple(np.unique(self.eo // PSUM_BANK).tolist())
        return self._banks


def _norm(x):
    return tuple(int(v) for v in x) if isinstance(x, (tuple, list)) else (int(x),)


# ------------------------------------------------------------------ program cache (keyed by NEFF sha256)
_PROG = {}


def neff_sha(neff):
    h = hashlib.sha256()
    for k in sorted(neff.members): h.update(k.encode()); h.update(neff.members[k])
    for k in sorted(neff.streams):
        h.update(repr(k).encode())
        for r in neff.streams[k]: h.update(r.raw)
    return h.hexdigest()


def program(neff, proposed):
    """translate_pinned + prescan results (pure functions of the program), cached per sha256 (+ proposed flag)."""
    key = (neff_sha(neff), bool(proposed))
    p = _PROG.get(key)
    if p is None:
        from chip import pinned as P
        tr = P.translate_pinned(neff)
        p = _PROG[key] = dict(brackets=tr.brackets, faults=list(tr.faults), unmodeled=list(tr.unmodeled),
                              prescan=FN.prescan(neff, proposed), waits={})
        if len(_PROG) > 64: _PROG.pop(next(iter(_PROG)))
    return p


# ------------------------------------------------------------------ machine
class FastMachine(FN.Machine):
    TRACKS_UNKNOWN = False        # access-only (UNKNOWN-valued) execution runs on the reference engine (timing_bridge.executed)
    def __init__(self, neff, inputs, proposed=False, policy='eager', seed=0, prog=None):
        super().__init__(neff, inputs, proposed=proposed, policy=policy, seed=seed)
        self.hb = FastHB(self)
        for k in sorted(self.streams): self.hb.actor(k)
        self._pats = {}; self._geo = {}
        self._wcache = prog['waits'] if prog is not None else {}
        self._last = None

    @property
    def last(self):
        if self._last is None: raise AttributeError('last')
        c, e, i = self._last
        return dict(core=c, engine=e, index=i)

    def pat(self, off, es, steps, nums):
        key = (off, es) + (_norm(steps), _norm(nums))
        p = self._pats.get(key)
        if p is None:
            if len(self._pats) > 200_000: self._pats.clear()
            p = self._pats[key] = Pat(off, es, steps, nums)
        return p

    # ---- header (reference Machine.waits + the _patch_last bookkeeping), decoded once per row
    def waits(self, core, r):
        self._last = (core.name, r.engine, r.index)
        key = r.raw
        c = self._wcache.get(key)
        if c is None:
            try:
                c = (tuple(_orig_waits(self, core, r)), None)     # the reference's own decode (unwrapped Machine.waits)
            except NotModeled as x:
                c = (None, (x.opcode, x.field, x.reason))
            self._wcache[key] = c
        if c[1] is not None: raise NotModeled(*c[1])
        return list(c[0])

    def complete_dma(self, q):
        t = self.queues[q][0]
        self._last = (t['core'], t['eng'], t['idx'])
        return _orig_complete(self, q)

    def issue(self, k):
        r0 = self.streams[k][self.pc[k]]
        self._last = (k[0], k[1], r0.index)
        core = self.cores[k[0]]; rows = self.streams[k]; i = self.pc[k]; r = rows[i]
        op = f'{r.opcode:02x}'
        ctx = dict(core=core, eng=k[1], idx=r.index, op=op, row=r, key=k)
        a = self.hb.actor(k); self.cur = a; self.cur_where = ctx; self.hb.tick(a)
        for s_, v_ in self.waits(core, r): self.hb.wait(a, core.name, s_, v_)
        if r.opcode == 0xd5:
            self.hb.barrier(a, [self.hb.actor(k2) for k2 in self.streams if k2[0] == k[0]], (k[0], self.d5_count[k]))
        if r.opcode == 0xd8 and self.d8_phase.get((k, i)) == 1: self.hb.wait(a, core.name, _f(r, 'engine_id'), 1)
        if r.opcode == 0xbf and self.d8_phase.get((k, i)) == 1: self.hb.wait(a, core.name, FN.BF_SEM, 1)
        if self.trace is not None:
            self._rec = dict(key=k, pos=i, row=r, op=r.opcode, waits=self.waits(core, r), psum=[], dma=[],
                             d8_half=1 if (r.opcode in (0xd8, 0xbf) and self.d8_phase.get((k, i)) != 1) else 0)
        h = HANDLERS.get(r.opcode)
        if h is None:
            raise NotModeled(op, 'opcode', f'opcode {op} ({F.opcode_classes().get(r.opcode, ("?", "?"))[1]}) has no sourced functional semantics in chip/func.py')
        nxt = h(self, ctx)
        if self._rec is not None:
            self.trace.append(self._rec); self._rec = None
        if nxt == 'stay':
            return
        if r.opcode == 0xd5: self.d5_count[k] += 1
        self.retire(core, r)
        self.pc[k] = nxt if isinstance(nxt, int) else i + 1

    # ---- compute-engine memory (reference tread / twrite, same checks in the same order)
    def _frame(self, ctx, a, steps, nums, parts, dt, fld):
        core = ctx['core']; a = self.resolve_addr(ctx, a, fld)
        sp, p0, off = self.space(core, a, ctx['op'], fld)
        es = dt.itemsize
        if p0 + parts > PARTS: raise Fault('OOB', f'{fld}: partitions {p0}+{parts} > {PARTS}')
        ks = (_norm(steps), _norm(nums))
        g = self._geo.get(ks)
        if g is None:                    # the reference's ap_extent / ap_count (pure in steps, nums), once per pattern
            g = self._geo[ks] = (FN.ap_extent(steps, nums), FN.ap_count(nums))
        ext, cnt = g
        if ext is not None and (off + es * ext[0] < 0 or off + es * ext[1] + es > sp.n):
            raise Fault('OOB', f'{fld}: bytes [{off + es * ext[0]}, {off + es * ext[1] + es}) outside {sp.name} 0..{sp.n}')
        if cnt * es > FN.CAP_PART_BYTES:
            raise NotModeled(ctx['op'], fld, f'{cnt * es} B per partition > engine resource limit CAP_PART_BYTES {FN.CAP_PART_BYTES} (not a semantic)')
        P = self._pats.get((off, es) + ks)
        if P is None: P = self.pat(off, es, steps, nums)
        if P.size and (P.mn < 0 or P.mx + es > sp.n):
            raise Fault('OOB', f'{fld}: bytes [{P.mn}, {P.mx + es}) outside {sp.name} 0..{sp.n}')
        return core, sp, p0, es, P

    def tread(self, ctx, a, steps, nums, parts, dt, fld):
        core, sp, p0, es, P = self._frame(ctx, a, steps, nums, parts, dt, fld)
        if self._rec is not None and sp is core.psum and P.size:
            self._rec['psum'].append(('r', p0, parts, P.banks()))
        self.hb.access2d(sp, PARTS * (sp.n // 4), p0 * sp.n, sp.n, parts, P.idx, 'r')
        if P.lo is not None:
            blk = sp.b[p0:p0 + parts, P.lo:P.hi]; wr = sp.w[p0:p0 + parts, P.lo:P.hi]
        else:
            blk = sp.b[p0:p0 + parts][:, P.idx]; wr = sp.w[p0:p0 + parts][:, P.idx]
        if not wr.all():
            self.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], ctx['op'], f'{fld}: {sp.name} bytes never written')
        return np.ascontiguousarray(blk).view(dt).reshape(parts, -1)

    def twrite(self, ctx, a, steps, nums, parts, dt, val, fld, mm=False):
        core, sp, p0, es, P = self._frame(ctx, a, steps, nums, parts, dt, fld)
        val = np.asarray(val)
        if FN.is_fp8(dt) and val.dtype != np.dtype(dt): val = FN.from_f32(val.astype(np.float32), dt)
        v = np.ascontiguousarray(val.astype(dt)).reshape(parts, -1)
        if v.shape[1] != P.size:
            raise NotModeled(ctx['op'], fld, f'result has {v.shape[1]} elements per partition, destination pattern {P.size}')
        if self._rec is not None and sp is core.psum and P.size:
            self._rec['psum'].append(('w', p0, parts, P.banks()))
        nb = v.view(np.uint8).reshape(parts, -1)
        if P.lo is not None:
            sl = (slice(p0, p0 + parts), slice(P.lo, P.hi))
            chg = (sp.b[sl] != nb) | ~sp.w[sl]       # (numpy is faster here than a compiled packer: cells/fast/bench_chg.py)
            self.hb.access2d(sp, PARTS * (sp.n // 4), p0 * sp.n, sp.n, parts, P.idx, 'w', chg)
            sp.b[sl] = nb; sp.w[sl] = True
            if sp.mm is not None: sp.mm[sl] = mm; sp.z[sl] = False
        else:
            rows = np.arange(p0, p0 + parts)[:, None]; ix = P.idx[None, :]
            chg = (sp.b[rows, ix] != nb) | ~sp.w[rows, ix]
            self.hb.access2d(sp, PARTS * (sp.n // 4), p0 * sp.n, sp.n, parts, P.idx, 'w', chg)
            sp.b[rows, ix] = nb
            sp.w[rows, ix] = True
            if sp.mm is not None: sp.mm[rows, ix] = mm; sp.z[rows, ix] = False


_orig_waits = _orig_complete = None
# the reference Machine.waits is wrapped by chip/func._patch_last (sets self.last); the unwrapped original is in its
# closure. Read it from there (never re-implemented): the wrapper's closure cell 'orig_w'.
for _c in (FN.Machine.waits.__closure__ or ()):
    if callable(_c.cell_contents) and getattr(_c.cell_contents, '__name__', '') == 'waits':
        _orig_waits = _c.cell_contents
for _c in (FN.Machine.complete_dma.__closure__ or ()):
    if callable(_c.cell_contents) and getattr(_c.cell_contents, '__name__', '') == 'complete_dma':
        _orig_complete = _c.cell_contents
assert _orig_waits is not None and _orig_complete is not None


# ------------------------------------------------------------------ PE (reference h_02, PE loop replaced)
def _matmul(S, V):
    if PE.ORDER == 'ascending' and bool(np.isfinite(S).all()) and bool(np.isfinite(V).all()):
        return KM.matmul_pass(S, V)        # chip/fast/kernels_mm.py: cache-blocked, same per-element operations
    return PE.matmul_pass(S, V)


def h_02(m, ctx):
    r = ctx['row']; core = ctx['core']; opc = '02'
    key = (_f(r, 'row_grp'), _f(r, 'col_grp'))
    if key != (15, 15) and key not in core.weights:
        raise NotModeled(opc, 'row_grp/col_grp', f'tile {key}: no Ldweights with the same tile (tiling concurrency semantics not built)')
    w = core.weights.get(key)
    if w is None:
        m.ev('UNINIT_READ', core.name, ctx['eng'], ctx['idx'], opc, 'Matmul without a preceding Ldweights'); return
    tr = _f(r, 'transpose'); fp = _f(r, 'fp32_mode'); dt = _f(r, 'dtype'); Kk = _f(r, 'K'); M = _f(r, 'M')
    dr = RB['_double_row'](r, opc, FN.npdt(dt, opc, 'dtype'))
    if dr != bool(w.get('dr')): raise NotModeled(opc, 'perf_opt', f'Matmul double_row {dr} vs its Ldweights {w.get("dr")}: mixed-mode pair not sourced')
    if dr and (tr or fp or w['fp32']): raise NotModeled(opc, 'perf_opt', 'double_row with transpose / fp32 mode: not sourced')
    split = None
    if (fp or w['fp32']) and not tr:
        if fp != 3 or w['fp32'] not in (1, 2) or w['dt'] != 10:
            raise NotModeled(opc, 'fp32_mode', f'fp32 pass form Ldweights mode {w["fp32"]} / Matmul mode {fp} / dtype {w["dt"]}: only (Low|High, LowHigh, fp32) is read')
        split = FN.FP32_ASSIGN[w['fp32']]
    if Kk != w['K'] or M != w['M']:
        raise NotModeled(opc, 'K/M', f'Matmul K {Kk} M {M} vs Ldweights K {w["K"]} M {w["M"]}')
    d = FN.npdt(dt, opc, 'dtype')
    mov = m.tread(ctx, _f(r, 'src_addr'), _f(r, 'src_step'), _f(r, 'src_num'), Kk, d, 'src')
    if dr:
        if mov.shape[1] % 2: raise NotModeled(opc, 'src_num', f'double_row moving {mov.shape[1]} elements per partition: not 2 x N')
        mov = mov.reshape(Kk, 2, mov.shape[1] // 2).reshape(2 * Kk, mov.shape[1] // 2)     # [K, 2, N] -> [2K, N], row 2p + j
    acc = _f(r, 'acc_flags')
    if bool(w.get('tr')) != bool(tr):
        raise NotModeled(opc, 'transpose', f"Matmul transpose {tr} vs its Ldweights transpose {w.get('tr')}: mixed-mode pair not sourced")
    if tr:
        if w['dt'] != dt: raise NotModeled(opc, 'dtype', 'transpose with stationary / moving dtypes differing')
        mv = FN.to_f32(mov)
        if mv.shape != (Kk, Kk) or not np.array_equal(mv, np.eye(Kk, dtype=np.float32)):
            raise NotModeled(opc, 'transpose', f'transpose mode with a moving tile {mv.shape} that is not the {Kk} x {Kk} identity: result not sourced')
        res = w['vals'].T
        odt = d
    else:
        S = FN.to_f32(w['vals'])
        if split is not None:
            S, _ = FN.fp32_pass(S, None, split)        # = chip.func h_02 (full-precision composite)
        res = _matmul(S, FN.to_f32(mov))
        odt = np.dtype(np.float32)
    a = _f(r, 'dst_addr'); st = _f(r, 'dst_step'); nm = _f(r, 'dst_num')
    if int(np.prod(nm)) != res.shape[1]:
        raise NotModeled(opc, 'dst_num', f'dst {nm} elements vs result {res.shape[1]} columns')
    if a < PSUM_MARK: raise NotModeled(opc, 'dst_addr', 'Matmul destination outside PSUM')
    off = (a - PSUM_MARK) & 0x3ffff; es = odt.itemsize
    P = m.pat(off, es, st, nm); eo = P.eo
    if eo.size and (eo.min() // PSUM_BANK != (eo.max() + es - 1) // PSUM_BANK):
        m.ev('OOB', core.name, ctx['eng'], ctx['idx'], opc, 'matmul output crosses a 2 KiB PSUM bank (meaning M-PSUM; behaviour unsourced)')
    if not tr:                                     # = chip.func h_02 (bank accumulation groups)
        sp, p0, _ = m.space(core, a, opc, 'dst')
        if acc & 1: FN.psum_begin(sp, p0, M, eo, es)
        else: res = (FN.psum_accumulate_old(m, ctx, core, sp, p0, a, st, nm, M, odt, P.idx, opc) + res).astype(np.float32)
    m.twrite(ctx, a, st, nm, M, odt, res, 'dst', mm=not tr)


# ------------------------------------------------------------------ DMA (reference d4 / c1 and their side functions)
_ARANGE = {}


def _arange(R):
    x = _ARANGE.get(R)
    if x is None:
        x = np.arange(R, dtype=np.int64)
        if len(_ARANGE) < 4096: _ARANGE[R] = x
    return x


def _affine(off, steps, nums, el):
    """(R, S, N) when the DMA byte pattern of chip/func._bytes_index(off, steps, nums, el) is N runs of R consecutive
    bytes at off + p * S (p ascending, S >= R: no byte twice, ascending order); None otherwise (generic path)."""
    steps = list(steps) if isinstance(steps, (tuple, list)) else [steps]
    nums = list(nums) if isinstance(nums, (tuple, list)) else [nums]
    R = int(el); S = None; N = 1
    if R <= 0: return None
    for s_, n_ in zip(steps, nums):
        s_, n_ = int(s_), int(n_)
        if n_ == 0: return None
        if n_ == 1: continue
        if S is None and s_ == R: R *= n_; continue
        if S is None: S, N = s_, n_; continue
        return None
    if S is None: S = R
    if S < R or S <= 0: return None
    return R, S, N


def _view(arr, start, R, S, N):
    return np.lib.stride_tricks.as_strided(arr[start:], shape=(N, R), strides=(S * arr.strides[-1], arr.strides[-1]))


def _hbm_aff(desc):
    kind, tgt, off, st, nm, el = desc
    if FN.ap_count(nm) * el > FN.CAP_DMA_BYTES: return None        # the reference raises its NotModeled: generic path
    f = _affine(off, st, nm, el)
    if f is None: return None
    R, S, N = f
    if off < 0 or off + (N - 1) * S + R > tgt.b.size: return None   # the reference's OOB Fault: generic path
    return R, S, N


def _chip_aff(core, desc):
    kind, tgt, off, st, nm, el = desc
    if off < 0 or off >= PSUM_MARK or FN.ap_count(nm) * el > FN.CAP_DMA_BYTES: return None
    f = _affine(off, st, nm, el)
    if f is None: return None
    R, S, N = f
    sp = core.sbuf; p_lo = off >> 18; o_lo = off & 0x3ffff
    if o_lo + R > sp.n: return None
    if N > 1 and S != (1 << 18): return None
    if p_lo + N > PARTS: return None
    return sp, p_lo, o_lo, R, N


def _side_read(m, core, desc, fld):
    kind, tgt, off, st, nm, el = desc
    if kind == 'hbm':
        f = _hbm_aff(desc)
        if f is not None:
            R, S, N = f
            m.hb.access2d(tgt, tgt.b.size // 4 + 1, off, S, N, _arange(R), 'r')
            if not _view(tgt.w, off, R, S, N).all():
                m.ev('UNINIT_READ', core.name, '-', -1, 'dma', f'{fld}: HBM {tgt.name} bytes never written')
            return _view(tgt.b, off, R, S, N).copy().reshape(-1)       # always a copy (the reference's .copy())
        idx = FN._bytes_index(off, st, nm, el)
        if idx.size and (idx.min() < 0 or idx.max() >= tgt.b.size):
            raise Fault('OOB', f'{fld}: HBM bytes outside {tgt.name} ({tgt.b.size} B)')
        m.hb.access1d(tgt, tgt.b.size // 4 + 1, idx, 'r')
        if not tgt.w[idx].all():
            m.ev('UNINIT_READ', core.name, '-', -1, 'dma', f'{fld}: HBM {tgt.name} bytes never written')
        return tgt.b[idx].copy()
    f = _chip_aff(core, desc)
    if f is not None:
        sp, p_lo, o_lo, R, N = f
        m.hb.access2d(sp, PARTS * (sp.n // 4), p_lo * sp.n + o_lo, sp.n, N, _arange(R), 'r')
        if not sp.w[p_lo:p_lo + N, o_lo:o_lo + R].all():
            m.ev('UNINIT_READ', core.name, '-', -1, 'dma', f'{fld}: {sp.name} bytes never written')
        return sp.b[p_lo:p_lo + N, o_lo:o_lo + R].copy().reshape(-1)
    sp, part, o2, idx = FN._chip_index(core, off, st, nm, el, fld)
    m.hb.access1d(sp, PARTS * (sp.n // 4), part * sp.n + o2, 'r')
    if not sp.w[part, o2].all():
        m.ev('UNINIT_READ', core.name, '-', -1, 'dma', f'{fld}: {sp.name} bytes never written')
    return sp.b[part, o2].copy()


def _side_write(m, core, desc, data, fld):
    kind, tgt, off, st, nm, el = desc
    if kind == 'hbm':
        f = _hbm_aff(desc)
        if f is not None and np.asarray(data).size == f[0] * f[2]:
            R, S, N = f
            bv = _view(tgt.b, off, R, S, N); wv = _view(tgt.w, off, R, S, N); d2 = np.asarray(data).reshape(N, R)
            m.hb.access2d(tgt, tgt.b.size // 4 + 1, off, S, N, _arange(R), 'w', (bv != d2) | ~wv)
            bv[...] = d2; wv[...] = True; return
        idx = FN._bytes_index(off, st, nm, el)
        if idx.size and (idx.min() < 0 or idx.max() >= tgt.b.size):
            raise Fault('OOB', f'{fld}: HBM bytes outside {tgt.name} ({tgt.b.size} B)')
        m.hb.access1d(tgt, tgt.b.size // 4 + 1, idx, 'w', (tgt.b[idx] != data) | ~tgt.w[idx])
        tgt.b[idx] = data; tgt.w[idx] = True; return
    f = _chip_aff(core, desc)
    if f is not None and np.asarray(data).size == f[3] * f[4]:
        sp, p_lo, o_lo, R, N = f
        sl = (slice(p_lo, p_lo + N), slice(o_lo, o_lo + R)); d2 = np.asarray(data).reshape(N, R)
        m.hb.access2d(sp, PARTS * (sp.n // 4), p_lo * sp.n + o_lo, sp.n, N, _arange(R), 'w', (sp.b[sl] != d2) | ~sp.w[sl])
        sp.b[sl] = d2; sp.w[sl] = True
        if sp.mm is not None: sp.mm[sl] = False; sp.z[sl] = False
        return
    sp, part, o2, _ = FN._chip_index(core, off, st, nm, el, fld)
    wd = part * sp.n + o2
    m.hb.access1d(sp, PARTS * (sp.n // 4), wd, 'w', (sp.b[part, o2] != data) | ~sp.w[part, o2])
    sp.b[part, o2] = data; sp.w[part, o2] = True
    if sp.mm is not None: sp.mm[part, o2] = False; sp.z[part, o2] = False


def h_d4(m, ctx):
    return FN.d4_direct(m, ctx, RB['_dma_side'], _side_read, _side_write)      # = chip.func h_d4 (shared body)


def h_c1(m, ctx):
    r = ctx['row']; core = ctx['core']; q = bytes.fromhex(_f(r, 'queue_name')).split(b'\0')[0].decode('latin1')
    bid = _f(r, 'dbg_sem_index')
    blocks = [d for d in m.neff.dma.get((core.name, ctx['eng']), []) if d.get('id') == bid and (d.get('queue') or d.get('instance_name')) == q]
    if len(blocks) != 1:
        raise Fault('OOB', f'c1: queue {q!r} block {bid}: {len(blocks)} descriptor lists (load error, meaning M-LABEL)')
    blk = blocks[0]
    descs = blk.get('desc') or []
    plan = []
    for d in descs:
        if 'transpose_op' in d:
            ts = list(d.get('transpose_shape') or []); E = d.get('transpose_element_size')
            if d['transpose_op'] != 'WZXY' or len(ts) != 4 or ts[:2] != [1, 1] or E not in (1, 2, 4):
                raise NotModeled('c1', 'desc.transpose', f"transpose_op {d['transpose_op']!r} shape {ts} element {E}: only 'WZXY' on [1, 1, Y, Z] is read")
            if d.get('from_dtype') != d.get('to_dtype'): raise NotModeled('c1', 'desc.dtype', 'transpose with a dtype change')
            s = FN._static_side(m, core, d, 'from'); t = FN._static_side(m, core, d, 'to')
            nb = int(np.prod(s[4])); blk_b = ts[2] * ts[3] * E
            if nb != int(np.prod(t[4])) or nb % blk_b:
                raise NotModeled('c1', 'desc.sizes', f'transpose: {nb} B vs to {int(np.prod(t[4]))} B, block {blk_b} B')
            plan.append(('T', s, t, ts[2], ts[3], E)); continue
        if d.get('op') == 'fma':     # = chip.func.h_c1 (nki.isa.dma_compute static form: fp32 sum of the sources at scale 1)
            srcs = d.get('from_arr') or []
            if not (1 <= len(srcs) <= 16) or any(float(x.get('scale', 1)) != 1.0 for x in srcs):
                raise NotModeled('c1', 'desc.fma', f'fma with {len(srcs)} sources / scales {[x.get("scale") for x in srcs]}: the doc allows 1-16 sources at scale 1.0')
            sdt = {'float32': 10, 'bfloat16': 6, 'float16': 7, 'int32': 8, 'uint32': 9, 'int8': 2, 'uint8': 3, 'int16': 4, 'uint16': 5}
            if any(x.get('from_dtype') not in sdt for x in srcs) or d.get('to_dtype') not in sdt:
                raise NotModeled('c1', 'desc.dtype', f'fma dtypes {[x.get("from_dtype") for x in srcs]} -> {d.get("to_dtype")}')
            ss = [(FN._static_side(m, core, x, 'from'), sdt[x['from_dtype']]) for x in srcs]; t = FN._static_side(m, core, d, 'to')
            n_el = int(np.prod(t[4])) // FN.npdt(sdt[d['to_dtype']], 'c1', 'to_dtype').itemsize
            if any(int(np.prod(x[4])) // FN.npdt(a, 'c1', 'from_dtype').itemsize != n_el for x, a in ss):
                raise NotModeled('c1', 'desc.sizes', 'fma: element counts differ between sources and destination')
            plan.append(('F', ss, t, sdt[d['to_dtype']])); continue
        if d.get('op') not in ('copy', 'cast'):
            raise NotModeled('c1', 'desc.op', f'static descriptor op {d.get("op")!r}: only copy / cast / fma are sourced')
        s = FN._static_side(m, core, d, 'from'); t = FN._static_side(m, core, d, 'to')
        sdt = {'float32': 10, 'bfloat16': 6, 'int32': 8, 'uint32': 9, 'float16': 7, 'int8': 2, 'uint8': 3, 'int16': 4, 'uint16': 5}
        a, b = sdt.get(d.get('from_dtype')), sdt.get(d.get('to_dtype'))
        if d.get('from_dtype') and d.get('from_dtype') == d.get('to_dtype'):
            a = b = d['from_dtype']        # = chip.func.h_c1: same dtype both sides (fp8 included) moves bytes
        if a is None or b is None: raise NotModeled('c1', 'desc.dtype', f'{d.get("from_dtype")} -> {d.get("to_dtype")}')
        if a != b:
            ea, eb = FN.npdt(a, 'c1', 'from_dtype').itemsize, FN.npdt(b, 'c1', 'to_dtype').itemsize
            ok = all(len(x[4]) <= 2 and x[3][0] == 1 for x in (s, t)) and s[4][0] % ea == 0 and t[4][0] % eb == 0                 and s[4][0] // ea == t[4][0] // eb and tuple(s[4][1:]) == tuple(t[4][1:])
            if not ok: raise NotModeled('c1', 'desc.sizes', f'cast {s[4]} ({ea} B) -> {t[4]} ({eb} B): element pairing not fixed by the descriptor rule')
            plan.append(('X', s, t, a, b)); continue
        byte_runs = all(len(x[4]) <= 2 and x[3][0] == 1 for x in (s, t))
        if int(np.prod(s[4])) != int(np.prod(t[4])):
            raise NotModeled('c1', 'desc.sizes', f'byte counts differ {s[4]} vs {t[4]} (no sourced meaning)')
        if not (s[4] == t[4] or byte_runs):
            raise NotModeled('c1', 'desc.sizes', f'from {s[4]} / to {t[4]} differ in shape: traversal order not sourced')
        plan.append(('C', s, t))
    sem = blk.get('semaphore')
    if not isinstance(sem, int): raise NotModeled('c1', 'semaphore', 'descriptor list without a completion semaphore')

    def fn():
        for p_ in plan:
            if p_[0] == 'F':
                acc = None
                for (x, a) in p_[1]:
                    v = FN.to_f32(np.frombuffer(np.ascontiguousarray(_side_read(m, core, (x[0], x[1], x[2], x[3], x[4], 1), 'c1 fma from')).tobytes(), FN.npdt(a, 'c1', 'from_dtype')))
                    acc = v.astype(np.float32) if acc is None else (acc + v).astype(np.float32)
                t = p_[2]; dt = FN.npdt(p_[3], 'c1', 'to_dtype')
                _side_write(m, core, (t[0], t[1], t[2], t[3], t[4], 1), np.ascontiguousarray(FN.from_f32(acc, dt)).view(np.uint8), 'c1 fma to')
                continue
            s, t = p_[1], p_[2]
            data = _side_read(m, s[1] if s[0] == 'chip' and s[1] is not None else core, (s[0], s[1], s[2], s[3], s[4], 1), 'c1 from')
            if p_[0] == 'T':
                Y, Z, E = p_[3], p_[4], p_[5]
                data = data.reshape(-1, Y, Z, E).transpose(0, 2, 1, 3).ravel()
            if p_[0] == 'X':
                data = FN.dma_convert(np.ascontiguousarray(data).view(np.uint8), p_[3], p_[4], 'c1')
            _side_write(m, t[1] if t[0] == 'chip' and t[1] is not None else core, (t[0], t[1], t[2], t[3], t[4], 1), data, 'c1 to')
    FN.enqueue(m, ctx, (core.name, q), sem, 16, fn)


HANDLERS = {op: RB.get(h.__name__, h) for op, h in FN.HANDLERS.items()}     # the reference handlers, re-bound
HANDLERS.update({0x02: h_02, 0xd4: h_d4, 0xc1: h_c1})


# ------------------------------------------------------------------ entry point (reference run / _one)
def _one(neff, inputs, policy, proposed, prog, trace=False):
    m = FastMachine(neff, inputs, proposed=proposed, policy=policy, seed=int(policy[1:]) if policy.startswith('r') else 0, prog=prog)
    if trace: m.trace = []
    status = None; nm = None
    try:
        status = m.run()
    except NotModeled as x:
        nm = dict(getattr(m, 'last', {}), opcode=x.opcode, field=x.field, reason=x.reason)
        status = 'not_modeled'
    m.hb.analyze()
    return m, status, nm


DELEGATE_ON_DRIFT = True      # tests/fast sets False to exercise the fast path against the current reference


def run(neff_path, inputs, runtime='pin', orders=('eager',), proposed=False):
    """chip.func.run, fast path (see _run). A representation limit of the fast HB detector (chip.fast.hb.FastLimit)
    runs the reference engine instead, with a warning."""
    try:
        return _run(neff_path, inputs, runtime=runtime, orders=orders, proposed=proposed)
    except FastLimit as e:
        # a capacity limit, not drift: the reference engine is the chip; run it and label the result (never silent)
        res = FN.run(neff_path, inputs, runtime=runtime, orders=orders, proposed=proposed)
        res['engine'] = f'reference: fast HB detector limit ({e})'; res['chip_hash'] = CHIP_HASH
        return res


def _reference(why, neff_path, inputs, runtime, orders, proposed):
    tag = drift.fallback(why)                    # raises unless HALO_CHIP_REFERENCE_OK=1
    res = FN.run(neff_path, inputs, runtime=runtime, orders=orders, proposed=proposed)
    res['engine'] = tag; res['chip_hash'] = CHIP_HASH
    return res


def _run(neff_path, inputs, runtime='pin', orders=('eager',), proposed=False):
    """chip.func.run, fast path: same signature, same result contract. If a reproduced reference piece changed since
    the last verified identity run (chip/fast/drift.py), this delegates to chip.func.run."""
    if NUMBA is None:
        return _reference(f'numba unavailable ({_NO_NUMBA})', neff_path, inputs, runtime, orders, proposed)
    if DELEGATE_ON_DRIFT and drift.changed():
        return _reference(f'reference pieces changed since the last verified identity run ({", ".join(drift.changed())})',
                          neff_path, inputs, runtime, orders, proposed)
    neff = F.load(neff_path) if isinstance(neff_path, str) else neff_path
    res = dict(outputs={}, events=[], not_modeled=[], notes=[], brackets={}, orders={}, engine='fast', chip_hash=CHIP_HASH)
    if runtime != 'pin':
        raise ValueError("runtime must be 'pin' (chip/pinned.py: rt 2.36)")
    prog = program(neff, proposed)
    res['brackets'] = copy.deepcopy(prog['brackets'])
    for c, e, i, op, why in prog['faults']:
        res['events'].append(dict(kind='LOAD_ERROR', core=c, engine=e, index=i, opcode=f'{op:02x}', reason=why))
    for c, e, i, op, why in prog['unmodeled']:
        res['not_modeled'].append(dict(core=c, engine=e, index=i, opcode=f'{op:02x}' if op >= 0 else '-', field='translation', reason=why))
    res['notes'].append('runtime wrapper (pre / postamble ops of chip/pinned) not executed: no kernel-data semantics')
    if any(r.opcode == 0xb1 for rows in neff.streams.values() for r in rows):
        res['notes'].append('b1 SetOrderingMode executed with no effect: its execution effect is OPEN (ARCHITECTURE section 4)')
    res['notes'].append('Activate numerics = nki.simulate numpy functions (language_operators.py), not hardware pwp tables')
    pre = copy.deepcopy(prog['prescan'])
    res['not_modeled'] += pre
    if res['events'] or pre:
        res['status'] = 'refused'
        return res
    outs = {}
    for pol in orders:
        m, status, nm = _one(neff, inputs, pol, proposed, prog)
        res['orders'][pol] = dict(status=status, steps=m.steps)
        o_pol = m.outputs(check=nm is None)
        if pol == orders[0]:          # = chip.func.run
            res['unknowns'] = list(m.unknowns)[:50]
            res['outputs_unknown'] = sorted(n for n, v in m.hbm.items() if v.type == 'output' and v.u.any())
        for e in m.events:
            d = e.__dict__ if isinstance(e, FN.Event) else e
            d = dict(d, order=pol)
            if not any(all(x.get(k) == d[k] for k in ('kind', 'core', 'engine', 'index', 'reason')) for x in res['events']):
                res['events'].append(d)
        if nm:
            res['not_modeled'].append(nm); res['status'] = 'not_modeled'
            res['outputs'] = o_pol; return res
        outs[pol] = o_pol
        if not res['outputs']: res['outputs'] = outs[pol]
    base = orders[0]
    for pol in orders[1:]:
        for name, a in outs[pol].items():
            b = outs[base].get(name)
            if b is None or a.tobytes() != b.tobytes():
                res['events'].append(dict(kind='RACE', core='-', engine='-', index=-1, opcode='-',
                                          reason=f'output {name} differs between orders {base} and {pol}'))
    st = {v['status'] for v in res['orders'].values()}
    res['status'] = 'hang' if 'hang' in st else ('step_limit' if 'step_limit' in st else 'done')
    return res
