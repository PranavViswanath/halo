"""chip.timing.Sim with its O(n) scans made incremental, same results (identity: tests/fast/test_sim.py).

FastSim is built from the LIVE reference source (inspect.getsource of chip.timing.Sim.eng_step / trigger / hbm_share):
each listed scan is replaced, as text, by a call to an exact incremental equivalent below; if any target text is not
found the patch is not applied and the reference Sim is used. The patched functions keep chip/timing.py's module
globals (RUNTIME and friends stay live). Every other method is inherited unchanged.

Equivalents (each reads the reference's own append-only lists, ingesting new entries lazily; a list that shrank is
re-read from scratch):
- count / sorted list of engine-k ends > x (act / dve in-flight): a sorted copy of the ends + bisect.
- max of engine-k ends (drain, sw-DGE init) and any(Pool end > x - 1000) (dma.start_sw): a running max
  (any(e > y) <=> max(e) > y; max returns the same float whatever the order).
- PSUM same-bank conflicts: max end2 over entries with x2 <= x (per bank, engine, write flag; x2 ascending per group,
  else a linear scan of that group) is > x  <=>  the reference's conf list is non-empty, and it then equals max(conf).
- outstanding transfers / unstarted transfers of a core: the reference comprehensions over lists from which entries
  that can no longer qualify (done / started: set once, never cleared) are dropped, order kept.
- live HBM packets: the list is rebuilt only when an entry expires (min expiry <= t + 1e-9), else the same content.

Use: chip.fast.timing_bridge.predict binds chip.timing.Sim to FastSim for the call when sim_ok() (the Sim source hash
equals the one recorded by `python tests/fast/test_sim.py --record` after an identity pass)."""
import bisect, hashlib, inspect, json, math, os, textwrap, warnings

from chip import timing as T

REF = T.Sim               # the reference class (timing_bridge rebinds chip.timing.Sim to FastSim during a call)
HERE = os.path.dirname(os.path.abspath(__file__))
VERIFIED = os.path.join(HERE, 'verified_sim.json')

PATCHES = {
    'eng_step': [
        ("prev = max((e for _, e in self.ends[k]), default=0.0)", "prev = self._fx_max(k, 0.0)"),
        ("if p['kind'] == 'drain' and self.ends[k]: xs.append(max(e for _, e in self.ends[k]))",
         "if p['kind'] == 'drain' and self.ends[k]: xs.append(self._fx_max(k, None))"),
        ("""        conf = []
        for key, wr in banks.items():
            for (e2, x2, end2, w2) in self.psum[key]:
                if e2 != eng and x2 <= x < end2 and (wr or w2): conf.append(end2)
        if conf:
            o = self.c.val('psum.same_bank_order', 'order')
            if o == 'ordered': x = max(x, max(conf))""",
         """        cmax = self._fx_conf(banks, eng, x)
        if cmax is not None:
            o = self.c.val('psum.same_bank_order', 'order')
            if o == 'ordered': x = max(x, cmax)"""),
        ("n = sum(1 for _, e in self.ends[k] if e > x) + 1", "n = self._fx_count_gt(k, x) + 1"),
        ("live = sorted(e for _, e in self.ends[k] if e > x)", "live = self._fx_sorted_gt(k, x)"),
    ],
    'trigger': [
        ("outq = [tr for tr in self.outstanding[(core, q)] if tr['done'] is None]", "outq = self._fx_outq((core, q))"),
        ("pool_prior = any(e > x - 1000 for _, e in self.ends.get((core, 'Pool'), []))",
         "pool_prior = self._fx_any_gt((core, 'Pool'), x - 1000)"),
        ("other = [o for o in self.xfers if o['core'] == core and o['path'] not in ('sw', 'static', path) and o['x'] < x and o['started'] is None]",
         "other = self._fx_other(core, path, x)"),
    ],
    'hbm_share': [
        ("live = self.hbm_live = [p for p in self.hbm_live if p[0] > t + 1e-9]", "live = self.hbm_live = self._fx_live(t)"),
    ],
}


def sim_source():
    from chip import costs as C
    return inspect.getsource(REF) + inspect.getsource(C.Costs.val)      # FastSim memoizes Costs.val (_memo_val)


def _memo_val(c):
    """c.val with the decision per (id, name) memoized; side effects replayed exactly as chip.costs.Costs.val does them:
    used.add(id); bracket end in this constant's ends -> touched[id] = end; else (WORKING) touched.setdefault(id,
    'working') and trace_ids.add(id) when the constant has more than one end. The first call of a key runs the original
    (so every Refuse is raised by it, never cached); the value returned is the same object the original returns."""
    from chip import costs as C
    orig = C.Costs.val; cache = {}

    def val(id_, name):
        e = cache.get((id_, name))
        if e is None:
            res = orig(c, id_, name)
            ends = C.SPEC[id_]['v'].get(name); end = c.brackets.get(id_)
            if end is not None and end in ends: e = ('end', end, res)                      # a selected bracket end
            elif 'working' not in ends and id_ in C.AVERAGED and C.AVERAGED[id_] == name:
                e = ('end', C.corner_ends(id_)[0], res)                                    # averaged, no working: first corner
            else: e = ('working', len(ends) > 1, res)
            cache[(id_, name)] = e
            return res
        c.used.add(id_)
        if e[0] == 'end':
            c.touched[id_] = e[1]
        elif e[1]:
            c.touched.setdefault(id_, 'working')
            if c.trace_ids is not None: c.trace_ids.add(id_)
        return e[2]
    val._fx_memo = True
    return val


def sim_hash():
    return hashlib.sha256(sim_source().encode()).hexdigest()


def _build():
    """the patched methods, or (None, reason)."""
    out = {}
    for name, subs in PATCHES.items():
        src = textwrap.dedent(inspect.getsource(getattr(REF, name)))
        for old, new in subs:
            old_d = textwrap.dedent(old) if old.startswith(' ') else old
            # the block patch is written at method-body indent (8 spaces); after dedent the body is at 4
            if old.startswith('        '):
                old_d = '\n'.join(l[4:] for l in old.split('\n')); new_d = '\n'.join(l[4:] for l in new.split('\n'))
            else:
                new_d = new
            if src.count(old_d) != 1:
                return None, f'{name}: patch target not found once: {old_d[:70]!r}'
            src = src.replace(old_d, new_d)
        ns = {}
        exec(compile(src, f'<chip.fast.sim {name}>', 'exec'), T.__dict__, ns)     # globals = the live timing module
        out[name] = ns[name]
    return out, None


# (hbm_share's in-flight sum D = sum(p[1] for p in live) + r stays the reference expression: CPython >= 3.12 sums floats
# with Neumaier compensation, so an exact incremental form must carry the (s, c) state; it was built and matched
# builtins.sum bit for bit, but ~44 % of packets rebuild the live list and the Python-level state recompute then costs
# ~15 us against ~3 us for the C sum: a net loss, removed.)


class _FX:
    """the incremental structures (mixin)."""

    def _fx_init(self):
        self._se = {}; self._sn = {}; self._em = {}            # ends: sorted copy, ingested count, running max
        self._pg = {}; self._pn = {}                            # psum: key -> {(eng, w): [x2s, prefix max, raw, sorted?]}
        self._oq = {}; self._on = {}                            # outstanding per (core, q): not-done list, ingested count
        self._ux = {}; self._xn = 0                             # unstarted transfers per core, ingested count of xfers
        self._lmin = None; self._ln = 0                         # live HBM: min expiry, entries covered

    # ends of engine k
    def _fx_ends(self, k):
        L = self.ends.get(k)
        if L is None: return None
        n = self._sn.get(k, 0)
        if len(L) < n: n = 0; self._se[k] = []; self._em.pop(k, None)
        if len(L) > n:
            se = self._se.setdefault(k, []); m = self._em.get(k)
            for _, e in L[n:]:
                bisect.insort(se, e)
                if m is None or e > m: m = e
            self._em[k] = m; self._sn[k] = len(L)
        return self._se.get(k, [])

    def _fx_count_gt(self, k, x):
        se = self._fx_ends(k)
        return len(se) - bisect.bisect_right(se, x)

    def _fx_sorted_gt(self, k, x):
        se = self._fx_ends(k)
        return se[bisect.bisect_right(se, x):]

    def _fx_max(self, k, default):
        se = self._fx_ends(k)
        if not se: return default
        return self._em[k]

    def _fx_any_gt(self, k, y):
        se = self._fx_ends(k)
        if not se: return False
        return self._em[k] > y

    # PSUM same-bank conflicts
    def _fx_conf(self, banks, eng, x):
        best = None
        for key, wr in banks.items():
            L = self.psum[key]; n = self._pn.get(key, 0); G = self._pg.get(key)
            if G is None or len(L) < n: G = self._pg[key] = {}; n = 0
            for ent in L[n:]:
                e2, x2, end2, w2 = ent
                g = G.get((e2, w2))
                if g is None: g = G[(e2, w2)] = [[], [], [], True]
                if g[0] and x2 < g[0][-1]: g[3] = False
                g[0].append(x2); g[1].append(end2 if not g[1] or end2 > g[1][-1] else g[1][-1]); g[2].append(ent)
            self._pn[key] = len(L)
            for (e2, w2), g in G.items():
                if e2 == eng or not (wr or w2): continue
                if g[3]:
                    i = bisect.bisect_right(g[0], x)
                    if i and g[1][i - 1] > x and (best is None or g[1][i - 1] > best): best = g[1][i - 1]
                else:
                    for (_, xx, ee, _) in g[2]:
                        if xx <= x < ee and (best is None or ee > best): best = ee
        return best

    # DMA transfer lists
    def _fx_outq(self, key):
        L = self.outstanding[key]; n = self._on.get(key, 0)
        if len(L) < n: n = 0; self._oq[key] = []
        q = self._oq.setdefault(key, [])
        q.extend(L[n:]); self._on[key] = len(L)
        q[:] = [tr for tr in q if tr['done'] is None]
        return list(q)

    def _fx_other(self, core, path, x):
        X = self.xfers
        if len(X) < self._xn: self._xn = 0; self._ux = {}
        for o in X[self._xn:]: self._ux.setdefault(o['core'], []).append(o)
        self._xn = len(X)
        u = self._ux.get(core)
        if not u: return []
        u[:] = [o for o in u if o['started'] is None]
        return [o for o in u if o['core'] == core and o['path'] not in ('sw', 'static', path) and o['x'] < x and o['started'] is None]

    # live HBM packets
    def _fx_live(self, t):
        L = self.hbm_live
        if self._ln > len(L): self._lmin = None; self._ln = 0
        for p in L[self._ln:]:
            if self._lmin is None or p[0] < self._lmin: self._lmin = p[0]
        self._ln = len(L)
        if self._lmin is not None and self._lmin > t + 1e-9:
            return L                                   # nothing expires: the reference's rebuild has the same content
        new = [p for p in L if p[0] > t + 1e-9]
        self._lmin = min((p[0] for p in new), default=None); self._ln = len(new)
        return new


# ------------------------------------------------------------------ phase re-runs in forked workers (Linux)
# chip.timing.predict(phases=N) runs Sim at phase 0, then (when the throttle is used: sim.L set, no 'throttle.phase'
# bracket) N - 1 more Sims of the same execution at phase + k * P / N, sequentially, keeping only _main_total of each.
# Those re-runs are independent replays (Sim reads m / plans, mutates only itself and the Costs accessor's used /
# touched / trace_ids). When chip.fast.timing_bridge.predict opens a context (CTX), the phase-0 FastSim forks the
# re-runs as soon as it finishes; predict's own loop then builds each phase-k Sim, whose run() takes the child's result:
# its main-core instance (core, start, end) records (all _main_total reads), and the child's Costs side effects merged
# in phase order (used: set union; touched: the child's keys not yet present, in the child's insertion order - the
# order a sequential run would have inserted them; values are a function of the key under fixed brackets). A child's
# Refuse is re-raised at that phase's run(), and later phases' effects are not applied (as sequentially).
import pickle

LAST_SAME = []                # the phases the last call took from phase 0
LAST_STATS = {}               # the last predict call's phase plan (phases, same, rerun)
CTX = {}                      # set by timing_bridge.predict: phases, brackets, workers; internal: built, pending


def _workers():
    w = os.environ.get('HALO_SIM_WORKERS')
    if w is not None: return max(0, int(w))
    return max(0, min(7, (os.cpu_count() or 1) - 1))


def _child_run(m, plans, c, phase, main):
    """runs in the forked child: one phase; returns the picklable result."""
    used0 = set(c.used)
    try:
        s = FastSim.__new__(FastSim); FastSim.__init__(s, m, plans, c, phase); s._fx_child = True; REF.run(s)
        out = [dict(core=o['core'], start=o['start'], end=o['end']) for o in s.out]       # both cores (timing._main_total)
        return dict(ok=True, out=out, used=sorted(c.used - used0), touched_all=list(c.touched.items()))
    except T.Refuse as x:
        return dict(ok=False, id=x.id, reason=x.reason, used=sorted(c.used - used0), touched_all=list(c.touched.items()))


def _consts(c):
    cc = copy_costs(c)                                        # read without touching the real accessor (no side effect)
    rt = cc.val('throttle.rethrottle', 'mode')
    return REF.period(_Probe(cc)), dict(rows=cc.val('throttle.counter', 'rows'), hi=cc.val('throttle.states', 'high'),
                                        low=cc.val('throttle.states', 'low'), theta=cc.val('throttle.threshold', 'theta'),
                                        rethrottle=lambda: rt, delay=cc.val('throttle.apply_delay', 'windows'))


def _same_as(sim0, phase, K):
    """True when the Sim at `phase` is event-for-event the phase-0 Sim. The phase enters Sim only through the throttle
    grid (start_grid / grid); grid events (priority 1) change nothing but L (and ham) and take no part in the order of
    the other events (heap ties: (t, prio, seq), seq monotone in push order). So the two runs are identical iff, at every
    Matmul / Ldweights L read of phase 0 (event time t), the L that phase's grid would have set equals the L read.
    The grid is replayed with chip.timing.Sim.grid's arithmetic: grid at g sees the busy entries appended by events with
    time < g (eng events at time g follow the grid: priority 3 > 1), pruned to end > g - P, in append order; a read at t
    sees every grid g <= t. The busy entries and reads are phase 0's: valid up to the first differing read (checked in
    time order, stop at the first difference)."""
    if getattr(sim0, '_fx_bad', None): return False
    P, KC = K
    if sim0._fx_firstx is None: return True                  # no grid ever started: the phase is never read
    import math
    x0 = sim0._fx_firstx
    k = math.floor((x0 - phase) / P) + 1
    g = phase + k * P
    # per core, as chip.timing.Sim.grid: a core's state exists from its first L read (its first busy entry follows that
    # read at the same event time), and every boundary steps it through chip.timing.throttle_step on its own utilization
    L = {}; pend = {}; B = sim0._fx_busy; nb = len(B); bi = 0; active = []
    for te, core, L0 in sim0._fx_reads:
        while g <= te:
            while bi < nb and B[bi][0] < g:
                active.append(B[bi][1]); L.setdefault(B[bi][1][3], sim0._fx_Linit); bi += 1
            lo = g - P
            active = [b for b in active if b[1] > lo]
            for cc in sorted(L):
                u = sum(max(0.0, min(e, g) - max(x, lo)) * Kk for x, e, Kk, c_ in active if c_ == cc) / (KC['rows'] * P)
                L[cc], pend[cc] = T.throttle_step(L[cc], pend.get(cc), u, KC)
            g = g + P
        if L.get(core, sim0._fx_Linit) != L0: return False
    return True


def _plan_phases(sim0):
    """after the phase-0 run: decide which re-runs are proven identical to phase 0, fork the others (Linux workers)."""
    N = CTX['phases']; K = _consts(sim0.c); P = K[0]
    phases = [sim0.phase + k * P / N for k in range(1, N)]
    CTX['sim0'] = sim0
    if _same_as(sim0, sim0.phase, K):                        # self-check: the replay reproduces phase 0's own reads
        CTX['same'] = {ph for ph in phases if _same_as(sim0, ph, K)}
    else:
        CTX['same'] = set(); CTX['selfcheck_failed'] = True
    rest = [ph for ph in phases if ph not in CTX['same']]
    CTX['stats'] = dict(phases=N, same=len(CTX['same']), rerun=len(rest))
    if rest and CTX['workers'] > 0 and hasattr(os, 'fork'):
        _fork_phases(sim0, rest)


def _fork_phases(sim0, phases):
    """start the given re-runs in forked children (at most CTX['workers'] at a time)."""
    c = sim0.c
    main = CTX['main']
    jobs = list(phases); running = {}

    def start(ph):
        r, w = os.pipe(); pid = os.fork()
        if pid == 0:                                         # child
            try:
                os.close(r)
                data = pickle.dumps(_child_run(sim0.m, sim0.plans, c, ph, main), protocol=pickle.HIGHEST_PROTOCOL)
                with os.fdopen(w, 'wb') as fh: fh.write(data)
            finally:
                os._exit(0)
        os.close(w); running[ph] = (pid, r)
    CTX['_start'] = start; CTX['_jobs'] = jobs; CTX['_running'] = running
    while jobs and len(running) < CTX['workers']: start(jobs.pop(0))


def _collect(ph):
    running = CTX['_running']
    if ph not in running:                                     # not started yet (workers busy): start it now
        if ph in CTX['_jobs']: CTX['_jobs'].remove(ph)
        CTX['_start'](ph)
    pid, r = running.pop(ph)
    with os.fdopen(r, 'rb') as fh: data = fh.read()
    os.waitpid(pid, 0)
    jobs = CTX['_jobs']
    while jobs and len(running) < CTX['workers']: CTX['_start'](jobs.pop(0))
    if not data: raise RuntimeError(f'chip.fast.sim: phase worker {ph} produced no result')
    return pickle.loads(data)


def _reap():
    """end of a predict call: workers whose result was not taken (predict stopped at a refusal) are killed."""
    import signal
    for ph, (pid, r) in list(CTX.get('_running', {}).items()):
        try: os.kill(pid, signal.SIGKILL)
        except OSError: pass
        try: os.close(r)
        except OSError: pass
        try: os.waitpid(pid, 0)
        except OSError: pass
    LAST_STATS.clear(); LAST_STATS.update(CTX.get('stats') or {}, selfcheck_failed=CTX.get('selfcheck_failed', False))
    LAST_SAME[:] = sorted(CTX.get('same') or ())
    CTX.clear()


class _Probe:
    def __init__(self, c): self.c = c


def copy_costs(c):
    import copy as _copy
    cc = _copy.copy(c); cc.used = set(c.used); cc.touched = dict(c.touched); cc.trace_ids = None
    cc.__dict__.pop('val', None)     # the memoized val is a closure over the ORIGINAL accessor: the copy reads through its own
    return cc


_M, WHY = _build()
if _M is not None:
    _ENG = _M.pop('eng_step')

    class FastSim(_FX, REF):
        def __init__(self, m, plans, c, phase):
            if not getattr(c.__dict__.get('val'), '_fx_memo', False): c.val = _memo_val(c)
            REF.__init__(self, m, plans, c, phase); self._fx_init()
            self._fx_slot = None; self._fx_t = None; self._fx_kind = None
            self._fx_busy = []; self._fx_reads = []; self._fx_Linit = None; self._fx_firstx = None
            if CTX.get('on') and not getattr(self, '_fx_child', False):
                n = CTX['built']; CTX['built'] = n + 1
                self._fx_slot = n

        # recording for the phase shortcut (see _same_as): busy appends with their event time, L reads of Matmul /
        # Ldweights with their event time, the first start_grid x, the initial L
        def eng_step(self, t, k):
            if self._fx_slot != 0: return _ENG(self, t, k)
            b = self.busy; n0 = len(b); self._fx_t = t
            i = self.ptr.get(k, 0); rows = self.inst.get(k, ())
            if i < len(rows):
                r = rows[i]['row']; self._fx_kind = self.plans[(k[0], k[1], r.index)]['kind']
            try:
                return _ENG(self, t, k)
            finally:
                self._fx_t = None; self._fx_kind = None
                if self.busy is b and len(b) > n0: self._fx_busy.extend((t, e) for e in b[n0:])
                elif self.busy is not b: self._fx_bad = 'busy list replaced inside eng_step'

        def Lnow(self, core):
            was = self.L is None or core not in self.L
            v = REF.Lnow(self, core)
            if self._fx_slot == 0:
                if was and self._fx_Linit is None: self._fx_Linit = v
                if self._fx_t is not None and self._fx_kind in ('mm', 'ldw'): self._fx_reads.append((self._fx_t, core, v))
            return v

        def start_grid(self, x):
            if self._fx_slot == 0 and not self.grid_on: self._fx_firstx = x
            return REF.start_grid(self, x)

        def run(self):
            if self._fx_slot is None or getattr(self, '_fx_child', False):
                return REF.run(self)
            if self._fx_slot == 0:
                REF.run(self)
                if CTX['phases'] and CTX['phases'] > 1 and self.L is not None and not CTX['phase_bracket']:
                    _plan_phases(self)
                return None
            if self.phase in CTX.get('same', ()):              # proven identical to phase 0 (_same_as): its records
                self.out = CTX['sim0'].out
                return None
            if '_running' not in CTX:                        # no workers: the reference run
                return REF.run(self)
            res = _collect(self.phase)
            c = self.c
            c.used.update(res['used'])
            # Costs.val writes touched[id] = <bracket end> or setdefault(id, 'working'): per key the value only ever
            # moves from 'working' to the (fixed) bracket end. Sequential effect of this phase: its new keys appended in
            # its order, and any key it holds at a bracket end set to that end.
            for k, v in res['touched_all']:
                if k not in c.touched or v != 'working': c.touched[k] = v
            if not res['ok']: raise T.Refuse(res['id'], res['reason'])
            self.out = res['out']
            return None
    for _n, _f in _M.items(): setattr(FastSim, _n, _f)
else:
    FastSim = None


_WARNED = set()


def sim_ok():
    """FastSim may replace chip.timing.Sim: built, and the reference Sim source is the verified one."""
    if FastSim is None:
        if 'build' not in _WARNED: _WARNED.add('build'); warnings.warn(f'chip.fast.sim: not built ({WHY}): reference Sim', RuntimeWarning)
        return False
    try:
        with open(VERIFIED) as fh: rec = json.load(fh)
    except Exception:
        rec = {}
    if rec.get('sim_sha256') != sim_hash():
        if 'drift' not in _WARNED:
            _WARNED.add('drift'); warnings.warn('chip.fast.sim: chip.timing.Sim changed since the last verified identity run: reference Sim', RuntimeWarning)
        return False
    return True


def record(note=''):
    with open(VERIFIED, 'w') as fh: json.dump(dict(sim_sha256=sim_hash(), note=note), fh, indent=1)
