"""Block-summary layer over the 16-byte word shadow of chip/fast/kernels_w16.py (same HB._check semantics).

Words are grouped in blocks of BW = 16 (64 bytes). A block is either
  UNIFORM (uf[b] = 1): every word's record equals the summary U[b] = [meta, clk] except its wx bits, which are in WX[w]
                       (meta of the summary has wx = 0 and slot = 0: no word of a uniform block is split); or
  MATERIALIZED (uf[b] = 0): S[w] is the record (kernels_w16 layout, wx in meta bits 36-39); U[b] / WX are unused.
All-zero U / uf = 1 / zero WX = the reference's initial state.

Why exact: on a uniform block fully covered by full-word accesses (m = 15 on all 16 words), HB._check's per-word rule
(kernels_w16._plain with m = 15) has the same inputs for every word except c (writes) and wx (reads), and with m = 15
no word can split (the split conditions test wm & ~m and rm & ~m, both 0). So the per-word race counts are the counts
of words with (c & wm) != 0 / (c & rm) != 0 (writes, when the summary's writer / reader is unordered) or wx != 0 (reads),
the first offender is the summary's actor, and every word gets the same update (writes: wa = a, wc = v[a], wm = 15,
wx = c, ra = -1, rm = 0; reads: ra = a, rc = v[a], rm = 15). Any other access first materializes the blocks it touches
and runs the per-word kernels unchanged. A fully covered materialized block returns to uniform when its 16 records
agree (meta without wx, wc; rc too unless ra = -1 - the reference's rc is dead while ra = -1: it is read only when
ra >= 0, and every assignment of ra >= 0 assigns rc with it)."""
import numpy as np
import numba as nb

from chip.fast.kernels_w16 import _plain, _phase_b, REV4, SLOT_SHIFT, LO32, M16, _rd_meta, _pack

BW = 16
WXMASK = np.int64(15) << 36


@nb.njit(cache=True, nogil=True, inline='always')
def materialize(b, S, U, uf, WX):
    m0 = U[b, 0]; c0 = U[b, 1]
    w0 = b * BW
    for j in range(BW):
        S[w0 + j, 0] = m0 | (np.int64(WX[w0 + j]) << 36)
        S[w0 + j, 1] = c0
    uf[b] = 0


@nb.njit(cache=True, nogil=True)
def materialize_words(words, n, S, U, uf, WX):
    for i in range(n):
        b = words[i] // BW
        if uf[b]: materialize(b, S, U, uf, WX)


@nb.njit(cache=True, nogil=True)
def materialize_all(S, U, uf, WX):
    for b in range(uf.shape[0]):
        if uf[b]: materialize(b, S, U, uf, WX)


@nb.njit(cache=True, nogil=True, inline='always')
def try_uniform(b, S, U, uf, WX):
    """a materialized block back to uniform when its 16 records agree (module docstring)."""
    w0 = b * BW
    m0 = S[w0, 0] & ~WXMASK
    if (m0 >> SLOT_SHIFT) != 0: return
    c0 = S[w0, 1]
    dead_rc = ((m0 >> 16) & 0xFFFF) == 0          # ra = -1
    for j in range(1, BW):
        if (S[w0 + j, 0] & ~WXMASK) != m0: return
        cj = S[w0 + j, 1]
        if dead_rc:
            if (cj & LO32) != (c0 & LO32): return
        elif cj != c0: return
    for j in range(BW):
        WX[w0 + j] = (S[w0 + j, 0] >> 36) & 15
    U[b, 0] = m0; U[b, 1] = c0; uf[b] = 1


@nb.njit(cache=True, nogil=True, inline='always')
def _cword(pk, allc, k):
    """changed-byte nibble (bit b = byte b of the word) of packed element k .. k + 3."""
    if allc: return 15
    r = k & 7
    if r == 0: return REV4[(pk[k >> 3] >> 4) & 15]
    if r == 4: return REV4[pk[k >> 3] & 15]
    c = 0
    for b in range(4):
        kk = k + b
        if (pk[kk >> 3] >> (7 - (kk & 7))) & 1: c |= 1 << b
    return c


@nb.njit(cache=True, nogil=True)
def check_contig(base0, stride, parts, i0, L, pk, allc, is_w, a, v, S, U, uf, WX, pool, free, state, sw, sm, sc, res):
    """kernels_w16.check_contig with uniform blocks handled whole. Same res / split ordering."""
    va = v[a]
    acc = np.empty(4, np.int64); acc[0] = 0; acc[1] = -1; acc[2] = 0; acc[3] = -1
    ns = 0
    res[4] = -1
    for p in range(parts):
        b0 = base0 + p * stride + i0
        b1 = b0 + L
        w = b0 // 4
        wend = (b1 - 1) // 4
        fw0 = (b0 + 3) // 4                       # first / last word fully inside the row
        fw1 = b1 // 4 - 1
        kbase = p * L - b0
        while w <= wend:
            blk = w // BW
            if w % BW == 0 and w >= fw0 and w + BW - 1 <= fw1:
                if uf[blk]:
                    meta = U[blk, 0]; clk = U[blk, 1]
                    oa = (meta & 0xFFFF) - 1
                    ra_ = ((meta >> 16) & 0xFFFF) - 1
                    hbw = oa >= 0 and oa != a and v[oa] < (clk & LO32)
                    if is_w:
                        wm_ = (meta >> 32) & 15
                        rm_ = (meta >> 40) & 15
                        hbr = ra_ >= 0 and ra_ != a and v[ra_] < (clk >> 32)
                        nw_ = 0; nr_ = 0
                        for j in range(BW):
                            c = _cword(pk, allc, kbase + (w + j) * 4)
                            WX[w + j] = c
                            if hbw and (c & wm_) != 0: nw_ += 1
                            if hbr and (c & rm_) != 0: nr_ += 1
                        if nw_:
                            acc[0] += nw_
                            if acc[1] < 0: acc[1] = oa
                        if nr_:
                            acc[2] += nr_
                            if acc[3] < 0: acc[3] = ra_
                        U[blk, 0] = _pack(a, -1, 15, 0, 0)
                        U[blk, 1] = (clk & ~LO32) | va
                    else:
                        if hbw:
                            nw_ = 0
                            for j in range(BW):
                                if WX[w + j] != 0: nw_ += 1
                            if nw_:
                                acc[0] += nw_
                                if acc[1] < 0: acc[1] = oa
                        U[blk, 0] = _rd_meta(meta, a) | (np.int64(15) << 40)
                        U[blk, 1] = (clk & LO32) | (va << 32)
                    w += BW
                    continue
                # materialized and fully covered: per word, then back to uniform if the records agree
                nsb = ns
                for j in range(BW):
                    ww = w + j
                    c = _cword(pk, allc, kbase + ww * 4) if is_w else 0
                    if (S[ww, 0] >> SLOT_SHIFT) != 0:
                        sw[ns] = ww; sm[ns] = 15; sc[ns] = c; ns += 1
                    else:
                        _plain(ww, 15, c, is_w, a, va, v, S, pool, free, state, acc)
                if ns == nsb: try_uniform(blk, S, U, uf, WX)
                w += BW
                continue
            if uf[blk]: materialize(blk, S, U, uf, WX)
            lo = w * 4
            hi = lo + 4
            if lo >= b0 and hi <= b1:
                m = 15
                c = _cword(pk, allc, kbase + lo) if is_w else 0
            else:
                if lo < b0: lo = b0
                if hi > b1: hi = b1
                m = 0
                c = 0
                for b in range(lo, hi):
                    bit = 1 << (b - w * 4)
                    m |= bit
                    if is_w:
                        kk = kbase + b
                        if allc or (pk[kk >> 3] >> (7 - (kk & 7))) & 1: c |= bit
            if (S[w, 0] >> SLOT_SHIFT) != 0:
                sw[ns] = w; sm[ns] = m; sc[ns] = c; ns += 1
            else:
                _plain(w, m, c, is_w, a, va, v, S, pool, free, state, acc)
            w += 1
    _phase_b(sw, sm, sc, ns, is_w, a, va, v, S, pool, free, state, acc)
    res[0] = acc[0]; res[1] = acc[1]; res[2] = acc[2]; res[3] = acc[3]
    return ns
