"""FastHB: the happens-before race detector of chip/func.py (class HB) with IDENTICAL reports, restructured for speed.

What is the same (by construction, code copied from chip/func.py HB with the access entries taken out of the log):
  * the synchronisation log (tick / wait / release / reset / barrier / enqueue / dequeue) in execution order;
  * the least-fixpoint semaphore-edge rule (_structure / _joins / analyze): positions of waits and increments are
    compared only with each other, so dropping the access entries from the log leaves every comparison unchanged;
  * the vector clock each access is checked under: the actor's row after every sync entry logged before the access;
  * the byte-precise last-writer / last-reader shadow with per-byte split records, checked access by access in log order
    (chip/fast/kernels.check reproduces HB._check, including duplicate words in one access and its update order);
  * the RACE messages, counts, first-actor attribution and their order (emitted through Machine.ev during analyze()).
What differs: accesses are stored compactly (pattern descriptor + packed changed-byte bits, or word runs) instead of
per-access word arrays in the log; the per-word work runs compiled.

Why not an online (incremental) detector: chip/func.py's guarantee rule for a wait S >= v counts every increment of the
same semaphore epoch that is not happens-after the waiter, INCLUDING increments executed later in the pass (other legal
orders may run them first). A wait's joins, and so the clock every later access is checked under, can depend on rows
not yet executed; a detector that decided races online would differ from the reference whenever such a later increment
exists. The fast engine keeps the reference's two-phase structure (log, fixpoint, check) and makes each phase cheap."""
import collections
import numpy as np

from chip import func as FN
from chip.fast import kernels as K
from chip.fast.kernels_joins import hb_joins_fast
from chip.fast import kernels_w16 as KW
from chip.fast import kernels_blk as KB


import os as _os
NOBLK = _os.environ.get('HALO_FAST_NOBLK') == '1'     # diagnostic A/B only: block layer off (per-word kernels)


class FastLimit(Exception):
    """a representation limit of the fast detector was reached (split slots >= 2**19 - 1 or a clock >= 2**31):
    chip.fast.engine.run then runs the reference engine instead."""


class Shadow(dict):
    """per memory object: the word state as ONE 16-byte record per word, S[w] = [meta, clk] (chip/fast/kernels_w16.py),
    under a block-summary layer (U / uf / WX, chip/fast/kernels_blk.py: 16-word blocks whose records agree are held
    once), plus the split-record pool. The reference's word arrays (keys wa / wc / ra / rc / wx / wm / rm) and split dict
    (key split), read by Machine.outputs, are unpacked on demand."""
    KEYS = ('wa', 'wc', 'ra', 'rc', 'wx', 'wm', 'rm', 'split')

    def __init__(self, obj, nwords):
        super().__init__(obj=obj)
        nblk = (nwords + KB.BW - 1) // KB.BW; self.nwords = nwords
        self.S = np.zeros((nblk * KB.BW, 2), np.int64)    # per-word records of materialized blocks (lazy pages)
        self.U = np.zeros((nblk, 2), np.int64); self.WX = np.zeros(nblk * KB.BW, np.uint8)
        self.uf = np.zeros(nblk, np.uint8) if NOBLK else np.ones(nblk, np.uint8)   # NOBLK: every block materialized
        self.pool = np.zeros((64, 4, 5), np.int64); self.free = np.zeros(64, np.int32)
        self.state = np.zeros(2, np.int64)          # [slots used, free-list length]

    def __getitem__(self, k):
        if k not in self.KEYS: return dict.__getitem__(self, k)
        KB.materialize_all(self.S, self.U, self.uf, self.WX)      # every block to per-word records (same state)
        m = self.S[:self.nwords, 0]
        if k == 'split':                 # {word: int64 [4, 5] per-byte record}
            return {int(w): self.pool[(int(m[w]) >> KW.SLOT_SHIFT) - 1].copy() for w in np.flatnonzero(m >> KW.SLOT_SHIFT)}
        if k == 'wa': return ((m & 0xFFFF) - 1).astype(np.int16)
        if k == 'ra': return (((m >> 16) & 0xFFFF) - 1).astype(np.int16)
        if k == 'wm': return ((m >> 32) & 15).astype(np.uint8)
        if k == 'wx': return ((m >> 36) & 15).astype(np.uint8)
        if k == 'rm': return ((m >> 40) & 15).astype(np.uint8)
        if k == 'wc': return self.S[:self.nwords, 1] & 0xFFFFFFFF
        return self.S[:self.nwords, 1] >> 32

    @property
    def spidx(self):
        return (self.S[:self.nwords, 0] >> KW.SLOT_SHIFT) - 1     # (uniform blocks hold no split word)

    def reserve(self, n):
        need = int(self.state[0]) + n
        if need > self.pool.shape[0]:
            cap = max(need, 2 * self.pool.shape[0])
            p = np.zeros((cap, 4, 5), np.int64); p[:self.pool.shape[0]] = self.pool; self.pool = p
            f = np.zeros(cap, np.int32); f[:self.free.shape[0]] = self.free; self.free = f


_NO_CHG = np.zeros(1, np.bool_)
_NO_PK = np.zeros(1, np.uint8)
_ONES = [np.ones(1 << 16, np.bool_)]


def _ones(n):
    if _ONES[0].size < n: _ONES[0] = np.ones(n, np.bool_)
    return _ONES[0]


class FastHB:
    MAXA = FN.HB.MAXA

    def __init__(self, m):
        import weakref
        self.m = weakref.proxy(m); self.ids = {}; self.names = []; self.log = []; self.acc = []; self.sh = {}; self.ntid = 0
        self.iterations = 0; self.end = None
        self._buf = None; self._res = np.zeros(5, np.int64); self.nwords_checked = 0; self._shapes = {}

    def actor(self, key):
        if key not in self.ids:
            if len(self.names) >= self.MAXA: raise FN.NotModeled('-', 'race', f'more than {self.MAXA} actors')
            self.ids[key] = len(self.names); self.names.append(key)
        return self.ids[key]

    # ---- logging (sync entries: identical tuples to chip/func.py HB)
    def tick(self, a): self.log.append(('t', a))

    def wait(self, a, core, s, v): self.log.append(('w', a, core, s, int(v)))

    def release(self, a, core, s, amount=1, split=False): self.log.append(('r', a, core, s, int(amount), bool(split)))

    def reset(self, core, s): self.log.append(('z', core, s))

    def barrier(self, a, members, jk): self.log.append(('b', a, tuple(members), jk))

    def enq(self, a):
        self.ntid += 1; self.log.append(('e', a, self.ntid)); return self.ntid

    def deq(self, a, tid): self.log.append(('q', a, tid))

    def _where(self):
        w = self.m.cur_where or {}
        core = w['core'].name if hasattr(w.get('core'), 'name') else w.get('core', '-')
        return (core, w.get('eng', '-'), w.get('idx', -1), w.get('op', '-'))

    # ---- accesses (compact): checked later, after the sync entries logged before them
    def access2d_packed(self, obj, nwords, base0, stride, parts, idx, pk):
        """a write whose changed-byte mask is already packed (np.packbits layout; None = every byte changed)."""
        a = self.m.cur
        if a is None or parts * idx.size == 0: return
        mono, span, contig = self._shape(idx)
        uniq = mono and (parts == 1 or (stride % 4 == 0 and span + 4 <= stride))
        self.acc.append((len(self.log), a, self._where(), obj, nwords, 'w', ('2', base0, stride, parts, idx, pk, uniq, contig)))

    def access2d(self, obj, nwords, base0, stride, parts, idx, kind, chg=None):
        """bytes (base0 + arange(parts)[:, None] * stride + idx[None, :]).ravel() (chip/func.py tread / twrite with
        base0 = p0 * n, stride = n; affine DMA sides).
        chg: bool [parts, len(idx)] (writes) -> stored packed (None when every byte changed)."""
        a = self.m.cur
        if a is None or parts * idx.size == 0: return
        if kind == 'w':
            c = np.ascontiguousarray(chg).ravel()
            pk = None if c.all() else np.packbits(c)
        else:
            pk = None
        mono, span, contig = self._shape(idx)
        uniq = mono and (parts == 1 or (stride % 4 == 0 and span + 4 <= stride))
        self.acc.append((len(self.log), a, self._where(), obj, nwords, kind, ('2', base0, stride, parts, idx, pk, uniq, contig)))

    def _shape(self, idx):
        """(strictly monotone, max - min, contiguous ascending) of a per-partition byte-offset array, cached by array
        identity (pattern-cache arrays are reused; the reference is kept so the id stays unique)."""
        c = self._shapes.get(id(idx))
        if c is None or c[0] is not idx:
            if idx.size <= 1: mono, contig = True, True
            else:
                d = np.diff(idx); mono = bool((d > 0).all() or (d < 0).all()); contig = bool((d == 1).all())
            c = (idx, mono, int(idx.max() - idx.min()) if idx.size else 0, contig)
            if len(self._shapes) > 100_000: self._shapes.clear()
            self._shapes[id(idx)] = c
        return c[1], c[2], c[3]

    def access1d(self, obj, nwords, bb, kind, chg_b=None):
        """explicit flat byte addresses (chip/func.py _side_read / _side_write): word runs computed now (small)."""
        a = self.m.cur
        bb = np.ascontiguousarray(np.asarray(bb).ravel(), np.int64)
        if a is None or bb.size == 0: return
        ow = np.empty(bb.size, np.int64); om = np.empty(bb.size, np.uint8); oc = np.empty(bb.size, np.uint8)
        if kind == 'w':
            c = np.ascontiguousarray(np.asarray(chg_b).ravel()).astype(np.bool_, copy=False)
            r, inc = K.runs_1d(bb, c, True, ow, om, oc)
        else:
            r, inc = K.runs_1d(bb, _NO_CHG, False, ow, om, oc)
        self.acc.append((len(self.log), a, self._where(), obj, nwords, kind, ('1', ow[:r].copy(), om[:r].copy(), oc[:r].copy(), inc)))

    def access(self, obj, nwords, bb, kind, chg_b=None):
        """the reference HB.access signature (used if a reference handler reaches the detector directly)."""
        self.access1d(obj, nwords, bb, kind, chg_b)

    # ---- analysis: chip/func.py HB._structure / _pass / _joins / analyze, on the sync log encoded as arrays
    def _encode(self):
        L = len(self.log)
        op = np.zeros(L, np.int8); A = np.zeros(L, np.int64); X = np.zeros(L, np.int64)
        ep = collections.defaultdict(int); waits = []; incs = []; bar = {}; bmem = []
        for i, e in enumerate(self.log):
            t = e[0]
            if t == 't': op[i] = 0; A[i] = e[1]
            elif t == 'w':
                op[i] = 1; A[i] = e[1]; X[i] = len(waits); waits.append((i, e[1], (e[2], e[3]), e[4], ep[(e[2], e[3])]))
            elif t == 'r':
                op[i] = 2; A[i] = e[1]; X[i] = len(incs); incs.append((i, (e[2], e[3]), e[4], ep[(e[2], e[3])], e[1], e[5] if len(e) > 5 else False))
            elif t == 'z': op[i] = 3; ep[(e[1], e[2])] += 1
            elif t == 'b':
                if e[3] not in bar: bar[e[3]] = len(bar); bmem.append(list(e[2]))     # J taken at the key's first barrier
                op[i] = 4; A[i] = e[1]; X[i] = bar[e[3]]
            elif t == 'e': op[i] = 5; A[i] = e[1]; X[i] = e[2]
            elif t == 'q': op[i] = 6; A[i] = e[1]; X[i] = e[2]
        by = collections.defaultdict(list)
        for j, (i, key, amt, epn, _act, _sp) in enumerate(incs): by[(key, epn)].append(j)
        self._waits, self._incs, self._by = waits, incs, by
        gid = {g: q for q, g in enumerate(by)}
        g_start = np.zeros(len(by) + 1, np.int64); g_mem = np.zeros(max(1, len(incs)), np.int64); o = 0
        for q, g in enumerate(by):
            for j in by[g]: g_mem[o] = j; o += 1
            g_start[q + 1] = o
        w = dict(pos=np.array([x[0] for x in waits], np.int64), act=np.array([x[1] for x in waits], np.int64),
                 grp=np.array([gid.get((x[2], x[4]), -1) for x in waits], np.int64), v=np.array([x[3] for x in waits], np.int64))
        inc = dict(pos=np.array([x[0] for x in incs], np.int64), amt=np.array([x[2] for x in incs], np.int64),
                   act=np.array([x[4] for x in incs], np.int64), slack=np.array([(x[2] - 1) if x[5] else 0 for x in incs], np.int64))
        bstart = np.zeros(len(bmem) + 1, np.int64); bm = []
        for q, mem in enumerate(bmem): bm += mem; bstart[q + 1] = len(bm)
        sizes = np.diff(g_start)
        bound = int(sizes[w['grp'][w['grp'] >= 0]].sum()) if len(waits) else 0
        return dict(op=op, A=A, X=X, w=w, inc=inc, g_start=g_start, g_mem=g_mem, bstart=bstart,
                    bmem=np.array(bm or [0], np.int64), nbar=len(bmem), bound=bound)

    def _run_pass(self, E, js, jl, snaps=None):
        n = max(1, len(self.names))
        ap = np.array([x[0] for x in self.acc], np.int64) if snaps is not None else np.zeros(0, np.int64)
        aa = np.array([x[1] for x in self.acc], np.int64) if snaps is not None else np.zeros(0, np.int64)
        return K.hb_pass(n, E['op'], E['A'], E['X'], js, jl, E['bstart'], E['bmem'], len(self._incs), len(self._waits),
                         E['nbar'], self.ntid, ap, aa, snaps if snaps is not None else np.zeros((1, 1), np.int64), snaps is not None)

    def _joins_c(self, E, rel, wep):
        nw = len(self._waits); out_s = np.zeros(nw + 1, np.int64)
        cap = min(E['bound'], 4 * nw + 4096); out_l = np.zeros(max(1, cap), np.int64)
        w, inc = E['w'], E['inc']
        o = hb_joins_fast(w['pos'], w['act'], w['grp'], w['v'], wep, E['g_start'], E['g_mem'], inc['pos'], inc['amt'], inc['act'],
                       inc['slack'], rel, out_s, out_l)
        if o > out_l.size:
            out_l = np.zeros(o, np.int64)
            o = hb_joins_fast(w['pos'], w['act'], w['grp'], w['v'], wep, E['g_start'], E['g_mem'], inc['pos'], inc['amt'], inc['act'],
                           inc['slack'], rel, out_s, out_l)
        return out_s, out_l[:o].copy()

    def analyze(self, max_iter=512):
        """least fixpoint exactly as chip/func.py HB.analyze: start with no semaphore edges, re-derive the guaranteed
        edges from each pass's clocks until no edge changes; then the checking pass (accesses in log order)."""
        E = self._encode(); nw = len(self._waits)
        js, jl = np.zeros(nw + 1, np.int64), np.zeros(0, np.int64); it = 0
        while True:
            it += 1
            _, rel, wep = self._run_pass(E, js, jl)
            njs, njl = self._joins_c(E, rel, wep)
            same = np.array_equal(njs, js) and np.array_equal(njl, jl)
            if same or it >= max_iter: break
            js, jl = njs, njl
        self.iterations = it; self.converged = same
        if not self.converged: raise FN.NotModeled('-', 'race', f'happens-before fixpoint did not converge in {max_iter} iterations')
        n = max(1, len(self.names))
        snaps = np.zeros((max(1, len(self.acc)), n), np.int64)
        vc, _, _ = self._run_pass(E, js, jl, snaps)
        for q, e in enumerate(self.acc):
            self._check(snaps[q], e)
        eng = [self.ids[k] for k in self.m.streams if k in self.ids]
        self.end = np.max(vc[eng], axis=0) if eng else np.zeros(len(self.names), np.int64)
        self.joins = [jl[js[k]:js[k + 1]].tolist() for k in range(nw)]
        self.nlog = len(self.log) + len(self.acc); self.log = []; self.acc = []

    def shadow(self, obj, nwords):
        s = self.sh.get(id(obj))
        if s is None:
            s = self.sh[id(obj)] = Shadow(obj, nwords)
        return s

    def _scratch(self, n):
        if self._buf is None or self._buf[0].size < n:
            n2 = max(n, 1 << 16)
            self._buf = (np.empty(n2, np.int64), np.empty(n2, np.uint8), np.empty(n2, np.uint8), np.empty(n2, np.int8),
                         np.empty(n2, np.int64), np.empty(n2, np.uint8), np.empty(n2, np.uint8))
        return self._buf

    def _check(self, va, e):
        try:
            self._check1(va, e)
        except OverflowError as x:
            if 'split slot field full' not in str(x): raise
            raise FastLimit(f'split records > {KW.SLOT_MAX + 1}') from None

    def _check1(self, va, e):
        """va = vc[a] at the access (the actor's clock row after every sync entry logged before it)."""
        _, a, where, obj, nwords, kind, d = e
        if int(va[a]) > KW.CLK_MAX: raise FastLimit(f'clock {int(va[a])} > {KW.CLK_MAX}')
        s = self.shadow(obj, nwords); S = s.S; isw = kind == 'w'
        if d[0] == '2':
            _, base0, stride, parts, idx, pk, uniq, contig = d
            nb = parts * idx.size
            ow, om, oc, fl, sl, sm, sc = self._scratch(nb)
            if uniq and contig:              # one fused pass on the packed changed bits (no run arrays)
                nw_ = parts * (idx.size // 4 + 2); s.reserve(nw_); res = self._res; self.nwords_checked += nb // 4
                if NOBLK:
                    KW.check_contig(base0, stride, parts, int(idx[0]), idx.size, _NO_PK if pk is None else pk, pk is None, isw, a, va,
                                    S, s.pool, s.free, s.state, sl, sm, sc, res)
                else:
                    KB.check_contig(base0, stride, parts, int(idx[0]), idx.size, _NO_PK if pk is None else pk, pk is None, isw, a, va,
                                    S, s.U, s.uf, s.WX, s.pool, s.free, s.state, sl, sm, sc, res)
                self._emit(res, kind, where, obj)
                return
            c = (_ones(nb) if pk is None else np.unpackbits(pk, count=nb).view(np.bool_)) if isw else _NO_CHG
            r, inc = K.runs_2d(base0, stride, parts, idx, c, isw, ow, om, oc)    # inc: runs strictly increasing
            inc = inc or uniq                # uniq: words proven distinct from the pattern
            words, msk, chg = ow, om, oc
        else:
            words, msk, chg, inc = d[1], d[2], d[3], d[4]; r = words.size
            _, _, _, fl, sl, sm, sc = self._scratch(r)
        s.reserve(r)
        KB.materialize_words(words, r, S, s.U, s.uf, s.WX)          # the per-word kernels below read S
        res = self._res
        self.nwords_checked += r
        if inc:
            KW.check_unique(words, msk, chg, r, isw, a, va, S, s.pool, s.free, s.state, sl, sm, sc, res)
        else:
            KW.check(words, msk, chg, r, isw, a, va, S, s.pool, s.free, s.state, fl, res)
        if res[4] >= 0: raise KeyError(int(res[4]))       # (unreachable since the 8 Dec reference fix; kept as a guard)
        self._emit(res, kind, where, obj)

    def _emit(self, res, kind, where, obj):
        for n_, f_, what in ((int(res[0]), int(res[1]), 'write'), (int(res[2]), int(res[3]), 'read')):
            if n_:
                self.m.ev('RACE', where[0], where[1], where[2], where[3],
                          f'{"write" if kind == "w" else "read"} of {getattr(obj, "name", "?")} races with an earlier '
                          f'{what} by {self.names[f_]} (no happens-before order; {n_} words)')
