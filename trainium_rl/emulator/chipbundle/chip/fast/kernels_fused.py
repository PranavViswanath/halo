"""runs_2d_contig + check_unique in one pass (no run arrays): for a 2-D access with contiguous per-partition bytes whose
words are all distinct (proved by the caller). Word runs, masks and changed bits are formed exactly as
kernels.runs_2d_contig forms them; each non-split word is checked and updated exactly as kernels.check_unique does
(no duplicate word, so read-then-update per word equals the reference's read-all-then-write-all); words split at access
start are deferred and processed after the pass, as phase B of chip/func.py HB._check. Scalar locals only."""
import numpy as np
import numba as nb
from chip.fast.kernels import _new_rec


@nb.njit(cache=True, nogil=True)
def check2d_contig(base0, stride, parts, i0, L, chg, has_chg, is_w, a, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free,
                   state, sw, sm, sc, res):
    va = v[a]
    nbw = 0; fw = -1; nbr = 0; fr = -1; ns = 0
    res[4] = -1
    for p in range(parts):
        b0 = base0 + p * stride + i0
        b1 = b0 + L
        w = b0 // 4
        wend = (b1 - 1) // 4
        while w <= wend:
            lo = w * 4
            hi = lo + 4
            if lo >= b0 and hi <= b1:
                m = 15
                c = 0
                if has_chg:
                    k = p * L + (lo - b0)
                    c = (1 if chg[k] else 0) | (2 if chg[k + 1] else 0) | (4 if chg[k + 2] else 0) | (8 if chg[k + 3] else 0)
            else:
                if lo < b0: lo = b0
                if hi > b1: hi = b1
                m = 0
                c = 0
                for b in range(lo, hi):
                    bit = 1 << (b - w * 4)
                    m |= bit
                    if has_chg:
                        if chg[p * L + (b - b0)]: c |= bit
            if spidx[w] >= 0:
                sw[ns] = w; sm[ns] = m; sc[ns] = c; ns += 1
                w += 1
                continue
            notm = 15 ^ m
            oa = wa[w]
            ra_ = ra[w]
            hbw = oa >= 0 and oa != a and v[oa] < wc[w]
            if is_w:
                if hbw and (c & wm[w]) != 0:
                    nbw += 1
                    if fw < 0: fw = oa
                if ra_ >= 0 and ra_ != a and v[ra_] < rc[w] and (c & rm[w]) != 0:
                    nbr += 1
                    if fr < 0: fr = ra_
                if (oa >= 0 and oa != a and (wm[w] & notm) != 0) or (ra_ >= 0 and (rm[w] & notm) != 0):
                    _new_rec(w, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state)
                    slot = spidx[w]
                    for b in range(4):
                        if (m >> b) & 1:
                            pool[slot, b, 0] = a; pool[slot, b, 1] = va; pool[slot, b, 2] = (c >> b) & 1
                            pool[slot, b, 3] = -1; pool[slot, b, 4] = 0
                else:
                    wa[w] = a; wc[w] = va; wm[w] = m; wx[w] = c; ra[w] = -1; rm[w] = 0
            else:
                if hbw and (m & wx[w]) != 0:
                    nbw += 1
                    if fw < 0: fw = oa
                if ra_ >= 0 and ra_ != a and (rm[w] & notm) != 0:
                    _new_rec(w, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state)
                    slot = spidx[w]
                    for b in range(4):
                        if (m >> b) & 1:
                            pool[slot, b, 3] = a; pool[slot, b, 4] = va
                else:
                    ra[w] = a; rc[w] = va; rm[w] = m
            w += 1
    for q in range(ns):
        w = sw[q]
        slot = spidx[w]
        mm = sm[q]
        cc = sc[q] if is_w else 0
        for b in range(4):
            if not ((mm >> b) & 1): continue
            wa_ = pool[slot, b, 0]; wc_ = pool[slot, b, 1]; wx_ = pool[slot, b, 2]; rb_ = pool[slot, b, 3]; rc_ = pool[slot, b, 4]
            if wa_ >= 0 and wa_ != a and v[wa_] < wc_ and ((is_w and (cc >> b) & 1) or ((not is_w) and wx_ != 0)):
                nbw += 1
                if fw < 0: fw = wa_
            if is_w and rb_ >= 0 and rb_ != a and v[rb_] < rc_ and (cc >> b) & 1:
                nbr += 1
                if fr < 0: fr = rb_
            if is_w:
                pool[slot, b, 0] = a; pool[slot, b, 1] = va; pool[slot, b, 2] = (cc >> b) & 1
                pool[slot, b, 3] = -1; pool[slot, b, 4] = 0
            else:
                pool[slot, b, 3] = a; pool[slot, b, 4] = va
        if is_w and mm == 15:
            free[state[1]] = slot
            state[1] += 1
            spidx[w] = -1
    res[0] = nbw; res[1] = fw; res[2] = nbr; res[3] = fr
    return ns
