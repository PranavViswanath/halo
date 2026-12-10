"""Per-instruction issue interval + completion tail for compute rows (REGISTRY issue.table; WORKING, tier 3, labelled).

Source: cells/timing/measure.json (cells/timing/measure.py): medians of back-to-back issue intervals (next row on the same
engine starts while this one runs and does not wait on a semaphore) and of tails (end minus the next row's start), grouped
by (engine, opcode, in dtype, out dtype, elements per partition, form) over the 48 public traces.
Lookup, each labelled in the result:
  'exact'    the key was measured with >= MIN_N intervals;
  'law'      a + b x elements, from the group's own medians at >= 2 distinct element counts (same engine, opcode, dtypes,
             form); the doc form of every engine law is fixed cost + elements / element rate (ARCHITECTURE clocks row);
  'analogue' the closest measured key on the same engine with the same out dtype (nearest elements; the opcode differs:
             stated in the label);
  no measured key on the engine at all -> None (the caller refuses, naming issue.table).
The tail falls back the same way. Replay on the 48 traces is in-sample for these constants; tools/replay reports a
cross-family run (table rebuilt without the trace's own family) beside it."""
import json, os, functools, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, '..', 'cells', 'timing', 'measure.json')
MIN_N = 3
EXCLUDE = None          # a family name: groups are rebuilt from the other families only (cross-family replay)


@functools.lru_cache(maxsize=4)
def _load(exclude):
    J = json.load(open(TABLE))
    G = []
    for g in J['groups']:
        if exclude is not None:
            fam = dict(g.get('families') or {})
            if set(fam) <= {exclude}: continue          # measured only on the excluded family: drop the key
        G.append(g)
    by_key = {(g['engine'], g['op'], str(g['in_dt']), str(g['out_dt']), int(g['n']), g['form']): g for g in G}
    by_grp = collections.defaultdict(list)
    for g in G: by_grp[(g['engine'], g['op'], str(g['in_dt']), str(g['out_dt']), g['form'])].append(g)
    by_eng = collections.defaultdict(list)
    for g in G: by_eng[g['engine']].append(g)
    return by_key, by_grp, by_eng


def _law(gs, field, n):
    pts = sorted({(int(g['n']), g[field]) for g in gs if g.get(field) is not None and (g.get('iv_n') or 0) >= MIN_N})
    xs = sorted({p[0] for p in pts})
    if len(xs) < 2: return None
    # two-point law from the two measured sizes nearest n (no global regression: each segment is a measured pair)
    xs2 = sorted(xs, key=lambda x: abs(x - n))[:2]; a_, b_ = sorted(xs2)
    ya = [v for x, v in pts if x == a_][0]; yb = [v for x, v in pts if x == b_][0]
    slope = (yb - ya) / (b_ - a_)
    v = ya + slope * (n - a_)
    return v if v > 0 else None


def lookup(engine, op, in_dt, out_dt, n, form):
    """-> (interval_ns, tail_ns, label) or None."""
    by_key, by_grp, by_eng = _load(EXCLUDE)
    k = (engine, op, str(in_dt), str(out_dt), int(n), form)
    g = by_key.get(k)
    iv = tail = None; lab = []
    if g is not None and (g.get('iv_n') or 0) >= MIN_N and g.get('iv_med') is not None:
        iv = g['iv_med']; lab.append('iv exact')
    if g is not None and g.get('tail_med') is not None and (g.get('iv_n') or 0) >= MIN_N:
        tail = g['tail_med']; lab.append('tail exact')
    grp = by_grp.get(k[:4] + (form,), [])
    if iv is None:
        v = _law(grp, 'iv_med', n)
        if v is not None: iv = v; lab.append('iv law')
    if tail is None:
        v = _law(grp, 'tail_med', n)
        if v is not None: tail = v; lab.append('tail law')
    if iv is None or tail is None:
        cands = [x for x in by_eng.get(engine, []) if (x.get('iv_n') or 0) >= MIN_N and x.get('iv_med') is not None]
        same = [x for x in cands if str(x['out_dt']) == str(out_dt)] or cands
        if not same: return None
        best = min(same, key=lambda x: (x['op'] != op, abs(int(x['n']) - int(n))))
        if iv is None:
            iv = best['iv_med'] * (max(n, 1) / max(int(best['n']), 1) if best['op'] == op and int(best['n']) > 0 else 1.0)
            lab.append(f"iv analogue {best['op']} n{best['n']}")
        if tail is None:
            tail = best['tail_med'] if best.get('tail_med') is not None else 0.0; lab.append(f"tail analogue {best['op']} n{best['n']}")
    return float(iv), float(max(tail, 0.0)), ', '.join(lab)


def _p(t):
    t = t if isinstance(t, (tuple, list)) else (t,)
    return int(np.prod(t)) if len(t) else 1


def features(r):
    """(in dtype, out dtype, elements per partition, form) of a row from the decode table (the measurement's key)."""
    from chip import func as FN
    op = r.opcode; f = lambda n: FN._f(r, n)
    try:
        if op == 0x41: return (f('in0_dtype'), f('out_dtype'), _p(f('dst_num')), f'op{f("op")}|{f("in1_dtype")}')
        if op == 0xe5: return (f('in0_dtype_s'), f('out_dtype_s'), _p(f('dst_num')), f'op{f("op0")}/{f("op1")}')
        if op in (0x46, 0x47): return (f('in_dtype'), f('out_dtype'), _p(f('dst_num')), '')
        if op == 0x49: return (f('dtype'), f('dtype'), _p(f('dst_num')), '')
        if op == 0x42: return (f('in_dtype'), f('out_dtype'), _p(f('src_num')), f'op{f("op")}')
        if op == 0x43: return (f('in_dtype'), f('out_dtype'), _p(f('dst_num')), f'op{f("op0")}/{f("op1")}')
        if op == 0x48: return (f('in_dtype_s'), f('out_dtype'), _p(f('dst_num')), '')
        if op == 0x21:
            # 2zw-FAM ACTIVATE bit diff: the occupancy depends on the scale operand (scale_src 1 = per-partition tensor read
            # from SBUF, +93..109 ns at fp32 512) and the source space (PSUM source -42 ns vs SBUF), cells/timing/act_bits.txt
            return (f('in_dtype_s'), f('out_dtype'), _p(f('src_num')),
                    f'fn{f("function")}|ss{f("scale_src")}|{"psum" if f("src_addr") >= 0x2000000 else "sbuf"}')
        if op == 0x01: return (f('dtype'), f('fp32_mode'), f('M'), f'K{f("K")}')
        if op == 0x02: return (f('dtype'), f('fp32_mode'), _p(f('src_num')), f'K{f("K")}M{f("M")}')
        if op == 0xd4: return (f('src_dtype'), f('dst_dtype'), _p(f('src_num')), '')
        if op == 0x6c: return (f('in_dtype'), f('out_dtype'), _p(f('src_num')), 'max8')   # max8: one source pass, 8 outputs
        if op in (0x24, 0x9b): return ('10', f('dtype_s'), _p(f('dst_num')), 'read_acc')   # accumulator registers are fp32
    except Exception as e:
        return ('?', '?', -1, type(e).__name__)
    return ('-', '-', 0, '')
