"""Occupancy LAWS of compute instructions (REGISTRY issue.laws; WORKING, tier 3, labelled). Replaces issue.table (per-key
averages: a fit that reproduces the traces and fails on new shapes; participant round 7 Dec).

Mechanism: an in-order engine holds its pipeline for the instruction's OCCUPANCY; the next instruction issues when the
engine is free and its waits are satisfied; completion = issue + occupancy + latency tail (dependents see the end).
A measured back-to-back interval is attributed to the instruction that HELD the engine (the earlier one).
Law per (engine, opcode, in dtype, out dtype, form) [form = ALU op / function / perf mode]:
    occupancy(n) = a + b x n        n = elements per partition (the doc form: fixed cost + elements / element rate)
    tail         = c                 (median; tails do not scale with n in the data: reported per law)
Fit: weighted least squares over the per-(n, family) medians of SINGLE-QUANTITY samples only (cells/timing/measure.py:
neither row waits on a semaphore, the next row issued while this one ran), weights = sample counts. Every law carries its
data range [n_lo, n_hi]; a query outside it is labelled 'extrapolated'. One size, or a range too narrow to fix b (hi < 2 lo):
b = tier-1 width x clock (doc_slope), intercept measured, labelled 'slope from docs, intercept measured'; GpSimd has
no tier-1 width (labelled constant). No group for the opcode on the
engine: the nearest law on the engine with the same out dtype, labelled 'analogue <op>'.
exclude=<family>: laws rebuilt without that family (cross-family replay)."""
import json, os, functools, collections, statistics as st
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, '..', 'cells', 'timing', 'measure.json')
MIN_N = 3
NARROW_HI = 128
EXCLUDE = None


# tier 1 (trainium2_arch.md data-path width table): Vector 512 BF16/FP16 input/output, 256 other, 0.96 GHz; Scalar 128,
# 1.2 GHz; GpSimd: no width given. Per partition = width / 128 elements per cycle.
DT16 = {'6', '7'}                     # BE Dtype codes: 6 bf16, 7 fp16
# Vector realized mode: every multi-size Vector law runs at exactly HALF the tier-1 width (41 / 49: fp32 1.042 ns = 1 elem /
# cycle at 0.96 GHz, bf16 0.521 = 2 / cycle; 7 fitted laws, cells/timing/measure.json). A discrete mode reading, not a fit:
# WORKING = doc width x 1/2; bracket DOC_LITERAL = True (the literal width).
DVE_MODE = 0.5
DOC_LITERAL = False


def doc_slope(engine, in_dt, out_dt):
    """ns per element per partition from width x clock, or None (no tier-1 width)."""
    if engine == 'DVE':
        per = 4 if (str(in_dt) in DT16 and str(out_dt) in DT16) else 2
        return 1.0 / (per * 0.96 * (DVE_MODE if DOC_LITERAL is False else 1.0))
    if engine == 'Activation':
        return 1.0 / (1 * 1.2)
    return None


# the runtime of each trace family (sources/public_traces/MANIFEST.md:6-8: batu-el 2.28.23, ZhenyuC 2.27.23, allenkchau 2.30.51)
FAMILY_RUNTIME = {'batu-el_faster-mamba': '2.28', 'ZhenyuC-Dev_cs149_asst4': '2.27', 'allenkchau_trainium-kernel-fusion': '2.30'}
RT_ORDER = ('2.27', '2.28', '2.30')
CONFOUND_REL = 0.05
LAW_ENGINES = ('DVE', 'Activation', 'Pool')


def family_runtime(family):
    return FAMILY_RUNTIME.get(str(family).split('/')[0])


@functools.lru_cache(maxsize=64)
def laws(exclude=None, runtime=None):
    J = json.load(open(TABLE))
    pts = collections.defaultdict(list)          # law key -> [(n, iv_med, tail_med, count)]
    for g in J['groups']:
        if g.get('family') == exclude or not g.get('iv_n') or g['iv_n'] < MIN_N or g.get('iv_med') is None: continue
        if runtime is not None and family_runtime(g.get('family')) != runtime: continue
        k = (g['engine'], g['op'], str(g['in_dt']), str(g['out_dt']), g['form'])
        pts[k].append((int(g['n']), float(g['iv_med']), g.get('tail_med'), int(g['iv_n'])))
    out = {}
    for k, P in pts.items():
        ns = np.array([p[0] for p in P], float); y = np.array([p[1] for p in P]); w = np.array([p[3] for p in P], float)
        tails = [p[2] for p in P if p[2] is not None]
        tail = float(np.average([p[2] for p in P if p[2] is not None], weights=[p[3] for p in P if p[2] is not None])) if tails else None
        if len(set(ns)) >= 2:
            A = np.vstack([np.ones_like(ns), ns]).T * np.sqrt(w)[:, None]
            a, b = np.linalg.lstsq(A, y * np.sqrt(w), rcond=None)[0]
            res = float(np.average(np.abs(a + b * ns - y), weights=w))
            out[k] = dict(a=float(a), b=float(b), tail=tail, lo=int(ns.min()), hi=int(ns.max()), points=len(P), samples=int(w.sum()),
                          mean_abs_resid=res, kind='fit')
        else:
            out[k] = dict(a=None, b=None, y0=float(np.average(y, weights=w)), n0=int(ns[0]), tail=tail, lo=int(ns[0]), hi=int(ns[0]),
                          points=len(P), samples=int(w.sum()), kind='single')
    # slope where the data cannot determine it: tier-1 width x clock (participant round 7 Dec)
    for k, L in out.items():
        L['sizes'] = len({p[0] for p in pts[k]})
        # a slope needs a range that reaches past the fixed cost: hi >= 2 lo AND hi >= NARROW_HI elements (a 4..8-element
        # fit is overhead noise, not a per-element rate)
        narrow = L['kind'] == 'single' or L['hi'] < 2 * max(L['lo'], 1) or L['hi'] < NARROW_HI
        db = doc_slope(k[0], k[2], k[3])
        L['doc_b'] = db
        if L['kind'] == 'fit': L['fit_b'] = L['b']
        if narrow:
            ns = np.array([p[0] for p in pts[k]], float); y = np.array([p[1] for p in pts[k]]); w = np.array([p[3] for p in pts[k]], float)
            if db is not None and float(np.average(y - db * ns, weights=w)) < 0:
                # the measured point runs FASTER than the doc slope allows (a negative fixed cost is not physical): the
                # law is proportional to N through the measurement, so the cost still scales with N and never vanishes
                L['b'] = float(np.average(y / ns, weights=w)); L['a'] = 0.0
                L['kind'] = 'proportional through the measurement (doc slope would need a negative fixed cost)'
            elif db is not None:
                L['b'] = db; L['a'] = float(np.average(y - db * ns, weights=w)); L['kind'] = 'slope from docs (Vector at the measured 1/2-width mode), intercept measured' if k[0] == 'DVE' and not DOC_LITERAL else 'slope from docs, intercept measured'
            else:
                L['b'] = 0.0; L['a'] = float(np.average(y, weights=w)); L['kind'] = 'no tier-1 width: constant (slope 0), measured'
    return out


def _act_compose(Ls, in_dt, out_dt, form):
    """ACTIVATE form 'fn<f>|ss<s>|<space>' with no law of its own (2zw-FAM bit diff: occupancy depends on the scale operand
    and the source space, not on the function: trainium_inferentia2_arch Scalar cost N elements / cycle for every function).
    1) a law of another function with the same scale source and space (and dtypes); 2) composed: a law with the other
    parts + the measured deltas (tensor scale: ss1 - ss0 on SBUF; PSUM source: psum - sbuf at ss0), same dtypes."""
    fn, ss, sp = form.split('|')
    same = [(k, v) for k, v in Ls.items() if k[:2] == ('Activation', '21') and k[2:4] == (in_dt, out_dt) and '|' in k[4] and k[4].split('|')[1:] == [ss, sp]]
    if same:
        k, v = max(same, key=lambda kv: kv[1]['samples']); return v, [f'analogue 21 {k[4]} (same scale source / space)']
    def law(f):
        c = [(k, v) for k, v in Ls.items() if k[:2] == ('Activation', '21') and k[2:4] == (in_dt, out_dt) and '|' in k[4] and k[4].split('|')[1:] == f]
        return max(c, key=lambda kv: kv[1]['samples'])[1] if c else None
    s1, s0, p0 = law(['ss1', 'sbuf']), law(['ss0', 'sbuf']), law(['ss0', 'psum'])
    if not (s1 and s0 and p0): return None, []
    a = s0['a'] + (s1['a'] - s0['a']) * (ss == 'ss1') + (p0['a'] - s0['a']) * (sp == 'psum')
    v = dict(s0, a=a, kind=s0['kind'] + '; composed (scale / space deltas)')
    return v, [f'composed 21 {form} from ss0|sbuf + measured deltas']


def _at(L, n):
    return (L['a'] + L['b'] * n) if L.get('a') is not None else L['y0']


@functools.lru_cache(maxsize=1)
def runtime_explanations():
    """laws whose measured cost may be a RUNTIME effect rather than an instruction effect (participant review 9 Dec: average
    over the explanations; REGISTRY issue.runtime). Per (engine, opcode, in dtype, out dtype) base:
    {base: dict(lo=rt, hi=rt, rep={rt: law}, keys={law key: rt}, kind=...)} where
    (1) a key measured on two runtimes whose laws differ by > 5 % at its common size (runtime split), or
    (2) forms of one base each measured on ONE runtime only, the runtimes differing, the most-sampled form of each runtime
        (its representative) differing by > 5 % (confound; e.g. ACTIVATE fp32 512: tensor-scale SBUF 705 ns on rt 2.28
        only, immediate SBUF 612 ns on rt 2.30 only).
    Corner 'form': every key its own law. Corner 'old' / 'new': the runtime explains the gap, so every form of the base
    moves by rep[target](n) - rep[its runtime](n); differences measured WITHIN one runtime (PSUM vs SBUF source on 2.30)
    are instruction effects and stay."""
    J = json.load(open(TABLE)); rts = collections.defaultdict(set); ns = collections.defaultdict(list)
    for g in J['groups']:
        if not g.get('iv_n') or g['iv_n'] < MIN_N or g.get('iv_med') is None: continue
        if g['engine'] not in LAW_ENGINES: continue        # PE / DMA timing is not priced by these laws
        k = (g['engine'], g['op'], str(g['in_dt']), str(g['out_dt']), g['form']); rt = family_runtime(g.get('family'))
        if rt: rts[k].add(rt); ns[k].append(int(g['n']))
    pooled = laws(); out = {}
    common = lambda ks: max(set(x for k in ks for x in ns[k]), key=[x for k in ks for x in ns[k]].count)
    for k, rs in rts.items():                                    # (1) runtime split, same key
        if len(rs) < 2: continue
        lo, hi = min(rs, key=RT_ORDER.index), max(rs, key=RT_ORDER.index)
        La, Lb = laws(runtime=lo).get(k), laws(runtime=hi).get(k)
        if not (La and Lb): continue
        n = common([k]); va, vb = _at(La, n), _at(Lb, n)
        if abs(va - vb) > CONFOUND_REL * max(abs(va), abs(vb)):
            out[k[:4]] = dict(lo=lo, hi=hi, rep={lo: La, hi: Lb}, keys={k: None}, split=True, kind=f'runtime split {lo} / {hi} on {k[4] or "-"}')
    byb = collections.defaultdict(list)                          # (2) confound across forms
    for k, rs in rts.items():
        if len(rs) == 1 and k in pooled and k[:4] not in out: byb[k[:4]].append((k, next(iter(rs))))
    for b4, ks in byb.items():
        byrt = collections.defaultdict(list)
        for k, rt in ks: byrt[rt].append(k)
        if len(byrt) < 2: continue
        order = sorted(byrt, key=RT_ORDER.index); lo, hi = order[0], order[-1]
        rep = {rt: max(byrt[rt], key=lambda k: pooled[k]['samples']) for rt in (lo, hi)}
        n = common([rep[lo], rep[hi]]); va, vb = _at(pooled[rep[lo]], n), _at(pooled[rep[hi]], n)
        if abs(va - vb) <= CONFOUND_REL * max(abs(va), abs(vb)): continue
        out[b4] = dict(lo=lo, hi=hi, rep={lo: pooled[rep[lo]], hi: pooled[rep[hi]]}, keys={k: rt for k, rt in ks if rt in (lo, hi)},
                       split=False, kind=f'confound {rep[lo][4]} ({lo}) / {rep[hi][4]} ({hi})')
    return out


def affected(engine, op, in_dt, out_dt, form):
    return (engine, op, str(in_dt), str(out_dt)) in runtime_explanations()


def occupancy(engine, op, in_dt, out_dt, n, form, exclude=None, corner=None, runtime=None):
    """-> (occupancy_ns, tail_ns, label) or None (no law on this engine). corner 'old' / 'new' (issue.runtime, AVERAGED
    with 'form'): a runtime-explained key takes that runtime's law; runtime (a replay's trace runtime): that runtime's law of
    the key when measured there (like for like)."""
    Ls = laws(exclude if exclude is not None else EXCLUDE)
    k = (engine, op, str(in_dt), str(out_dt), form); L = Ls.get(k); lab = []
    X = runtime_explanations().get(k[:4]) if exclude is None and EXCLUDE is None else None
    shift = None                                  # (from rt, to rt): issue.runtime old / new moves the law by the runtime gap
    if runtime is not None and exclude is None and EXCLUDE is None and laws(runtime=runtime).get(k):
        L = laws(runtime=runtime)[k]; lab.append(f'rt {runtime} law')
    elif X is not None and corner in ('old', 'new'):
        to = X['lo'] if corner == 'old' else X['hi']
        if X['split'] and k in X['keys']:
            L = X['rep'][to]; lab.append(f'issue.runtime {corner}: {X["kind"]}')
        elif not X['split'] and k in X['keys']:
            shift = (X['keys'][k], to)
        elif not X['split'] and engine == 'Activation' and op == '21' and '|' in form:
            # a composed form: under a runtime explanation the tensor-scale surcharge (a cross-runtime difference) is the
            # runtime's, so the form composes from immediate-scale laws only, then moves to the target runtime
            fn_, ss_, sp_ = form.split('|')
            L, lab = _act_compose(Ls, str(in_dt), str(out_dt), f'{fn_}|ss0|{sp_}')
            if L is not None: shift = (X['keys'].get(next((kk for kk in X['keys'] if kk[4].endswith('|ss0|sbuf')), None)), to)
        if shift is not None: lab.append(f'issue.runtime {corner}: {X["kind"]}, moved {shift[0]} -> {shift[1]}')
    if L is None and engine == 'Activation' and op == '21' and '|' in form:
        L, lab = _act_compose(Ls, str(in_dt), str(out_dt), form)
    if L is None:
        cands = [(kk, v) for kk, v in Ls.items() if kk[0] == engine and kk[3] == str(out_dt)] or [(kk, v) for kk, v in Ls.items() if kk[0] == engine]
        if not cands: return None
        # nearest: same opcode, then same INPUT dtype (Vector's 2x / 4x modes need 16-bit inputs; an fp32 PSUM source runs
        # at the fp32 rate), then the most-sampled
        kk, L = min(cands, key=lambda kv: (kv[0][1] != op, kv[0][2] != str(in_dt), -kv[1]['samples'])); lab.append(f'analogue {kk[1]} {kk[2]}->{kk[3]} {kk[4]}')
    occ = L['a'] + L['b'] * n
    if shift is not None and shift[0] is not None and shift[0] != shift[1]:
        occ += _at(X['rep'][shift[1]], n) - _at(X['rep'][shift[0]], n)
    if not (L['lo'] <= n <= L['hi']): lab.append(f"extrapolated (data n {L['lo']}-{L['hi']})")
    lab.append(L['kind'])
    if occ <= 0: occ = max(L['b'] * n, 1.0); lab.append('a + b n <= 0: per-element part only')
    tail = L['tail'] if L['tail'] is not None else 0.0
    return float(occ), float(max(tail, 0.0)), '; '.join(lab)
