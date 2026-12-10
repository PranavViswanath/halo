"""hb_joins with the 'hard' increments resolved by prefix sums (same integers as chip/fast/kernels.hb_joins and as
chip/func.py HB._joins): for a hard increment j of actor x, C = sum of amt over candidates that are not happens-after
the waiter (nw) with R[:, x] < own_j (not happens-after j); taken per actor from candidates sorted by R[:, x] and a
prefix sum, instead of one pass over all candidates per hard increment. The '- amt[j] unless after_j[j]' term of the
reference is always 0 (R[j, x] == own_j), kept for fidelity."""
import numpy as np
import numba as nb


@nb.njit(cache=True, nogil=True)
def hb_joins_fast(w_pos, w_act, w_grp, w_v, wep, g_start, g_mem, i_pos, i_amt, i_act, i_slack, rel, out_start, out_list):
    nwaits = w_pos.shape[0]
    n_act = rel.shape[1]
    o = 0
    out_start[0] = 0
    gmax = 1
    for g in range(g_start.shape[0] - 1):
        if g_start[g + 1] - g_start[g] > gmax: gmax = g_start[g + 1] - g_start[g]
    nwm = np.zeros(gmax, np.bool_)
    okm = np.zeros(gmax, np.bool_)
    hard = np.zeros(gmax, np.int64)
    vals = np.zeros(gmax, np.int64)
    amts = np.zeros(gmax, np.int64)
    pref = np.zeros(gmax + 1, np.int64)
    seen = np.zeros(n_act, np.bool_)
    for k in range(nwaits):
        g = w_grp[k]
        if g < 0:
            out_start[k + 1] = o
            continue
        s0 = g_start[g]; s1 = g_start[g + 1]; L = s1 - s0
        i = w_pos[k]; a = w_act[k]; v = w_v[k]; we = wep[k]
        T = 0
        for u in range(L):
            j = g_mem[s0 + u]
            nwm[u] = rel[j, a] < we
            if nwm[u]: T += i_amt[j]
        nh = 0
        for u in range(L):
            j = g_mem[s0 + u]
            pr = i_pos[j] < i
            okm[u] = pr and (T - i_amt[j] + i_slack[j] < v)
            if pr and (not okm[u]) and nwm[u]:
                hard[nh] = u; nh += 1
        if nh > 0:
            for x in range(n_act): seen[x] = False
            for h in range(nh):
                x = i_act[g_mem[s0 + hard[h]]]
                if seen[x]: continue
                seen[x] = True
                # candidates with nw, keyed by R[:, x], ascending; prefix sums of their amounts
                m = 0
                for u in range(L):
                    if nwm[u]:
                        j2 = g_mem[s0 + u]
                        vals[m] = rel[j2, x]; amts[m] = i_amt[j2]; m += 1
                order = np.argsort(vals[:m])
                pref[0] = 0
                sv = np.empty(m, np.int64)
                for q in range(m):
                    sv[q] = vals[order[q]]
                    pref[q + 1] = pref[q] + amts[order[q]]
                for h2 in range(h, nh):
                    u = hard[h2]
                    j = g_mem[s0 + u]
                    if i_act[j] != x: continue
                    own = rel[j, x]
                    cnt = np.searchsorted(sv, own)            # candidates with R[:, x] < own (side='left')
                    C = pref[cnt]
                    if not (rel[j, x] >= own): C -= i_amt[j]
                    if C + i_slack[j] < v: okm[u] = True
        for u in range(L):
            if okm[u]:
                if o < out_list.shape[0]: out_list[o] = g_mem[s0 + u]
                o += 1
        out_start[k + 1] = o
    return o
