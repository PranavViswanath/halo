"""The byte-precise HB check (chip/func.py HB._check) on a 16-byte interleaved per-word shadow S[w] = [meta, clk]:
  meta bits 0-15 wa + 1, 16-31 ra + 1, 32-35 wm, 36-39 wx, 40-43 rm, 44-62 split slot + 1 (0 = plain word)
  clk  bits 0-31 wc, 32-63 rc                       (clock values; the caller guarantees < 2**31)
All-zero = the reference's initial state. Same algorithm, line for line, as chip/fast/kernels.check / check_unique and kernels_fused.check2d_contig (the separate word arrays);
only the storage width differs. While a word is split its plain fields are stale (as in the reference, whose word
arrays are not touched while the word is in HB split). Writes leave rc unchanged (the reference's plain write sets
ra = -1, rm = 0 and does not touch rc); reads leave wc unchanged.
chg for check_contig is the np.packbits layout of the access's changed-byte booleans (element k = bit 7 - k % 8 of byte
k // 8), or allc = True for every byte changed."""
import numpy as np
import numba as nb

M16 = np.int64(0xFFFF)
LO32 = np.int64(0xFFFFFFFF)
SLOT_SHIFT = 44
SLOT_MAX = (1 << 19) - 2          # largest slot index storable (slot + 1 < 2**19 keeps meta non-negative)
CLK_MAX = (1 << 31) - 1
# REV4[n]: the 4-bit nibble n read MSB-first (packbits order) as byte-of-word bits (bit b = byte b)
REV4 = np.array([int('{:04b}'.format(i)[::-1], 2) for i in range(16)], np.int64)


@nb.njit(cache=True, nogil=True, inline='always')
def _pack(wa, ra, wm, wx, rm):
    return (wa + 1) | ((ra + 1) << 16) | (np.int64(wm) << 32) | (np.int64(wx) << 36) | (np.int64(rm) << 40)


@nb.njit(cache=True, nogil=True, inline='always')
def _set_wc(S, w, va):
    S[w, 1] = (S[w, 1] & ~LO32) | va


@nb.njit(cache=True, nogil=True, inline='always')
def _set_rc(S, w, va):
    S[w, 1] = (S[w, 1] & LO32) | (va << 32)


@nb.njit(cache=True, nogil=True, inline='always')
def _rd_meta(meta, a):
    """meta after a plain read by a of byte mask m is (this | m << 40): ra = a, rm cleared."""
    return (meta & ~(M16 << 16) & ~(np.int64(15) << 40)) | ((a + 1) << 16)


@nb.njit(cache=True, nogil=True)
def new_rec(w, S, pool, free, state):
    """split record from the plain word (HB._check: rec[:, 0] = rec[:, 3] = -1; bytes of wm get (wa, wc, wx bit), bytes
    of rm get (ra, rc)); the slot is stored in meta bits 44-62."""
    if state[1] > 0:
        state[1] -= 1
        slot = free[state[1]]
    else:
        slot = state[0]
        state[0] += 1
    if slot > SLOT_MAX:        # the 19-bit slot field is full: chip.fast.hb turns this into FastLimit (reference runs)
        raise OverflowError('kernels_w16: split slot field full')
    m = S[w, 0]
    wa = (m & 0xFFFF) - 1; ra = ((m >> 16) & 0xFFFF) - 1
    wm = (m >> 32) & 15; wx = (m >> 36) & 15; rm = (m >> 40) & 15
    wc = S[w, 1] & LO32; rc = S[w, 1] >> 32
    for b in range(4):
        pool[slot, b, 0] = -1
        pool[slot, b, 1] = 0
        pool[slot, b, 2] = 0
        pool[slot, b, 3] = -1
        pool[slot, b, 4] = 0
        if (wm >> b) & 1:
            pool[slot, b, 0] = wa
            pool[slot, b, 1] = wc
            pool[slot, b, 2] = (wx >> b) & 1
        if (rm >> b) & 1:
            pool[slot, b, 3] = ra
            pool[slot, b, 4] = rc
    S[w, 0] = (m & ((np.int64(1) << SLOT_SHIFT) - 1)) | (np.int64(slot + 1) << SLOT_SHIFT)
    return slot


@nb.njit(cache=True, nogil=True)
def _byte_rec(slot, mm, cc, is_w, a, va, v, pool, acc):
    """the per-byte path of one split word (HB._check), acc = [nbw, fw, nbr, fr]."""
    for b in range(4):
        if not ((mm >> b) & 1): continue
        wa_ = pool[slot, b, 0]; wc_ = pool[slot, b, 1]; wx_ = pool[slot, b, 2]; rb_ = pool[slot, b, 3]; rc_ = pool[slot, b, 4]
        if wa_ >= 0 and wa_ != a and v[wa_] < wc_ and ((is_w and (cc >> b) & 1) or ((not is_w) and wx_ != 0)):
            acc[0] += 1
            if acc[1] < 0: acc[1] = wa_
        if is_w and rb_ >= 0 and rb_ != a and v[rb_] < rc_ and (cc >> b) & 1:
            acc[2] += 1
            if acc[3] < 0: acc[3] = rb_
        if is_w:
            pool[slot, b, 0] = a; pool[slot, b, 1] = va; pool[slot, b, 2] = (cc >> b) & 1
            pool[slot, b, 3] = -1; pool[slot, b, 4] = 0
        else:
            pool[slot, b, 3] = a; pool[slot, b, 4] = va


@nb.njit(cache=True, nogil=True, inline='always')
def _merge(S, w, slot, cc, a, va, free, state):
    """a full-word write of a split word: one writer owns it again (chip/func.py 8 Dec fix: wa = a, wc = v[a], wm = 15,
    wx = cc & 15, ra = -1, rm = 0; rc untouched)."""
    free[state[1]] = slot
    state[1] += 1
    S[w, 0] = _pack(a, -1, 15, cc & 15, 0)
    _set_wc(S, w, va)


@nb.njit(cache=True, nogil=True)
def _phase_b(sw, sm, sc, ns, is_w, a, va, v, S, pool, free, state, acc):
    """split words of an access with distinct words, in order, after every plain word."""
    for q in range(ns):
        w = sw[q]
        slot = (S[w, 0] >> SLOT_SHIFT) - 1
        mm = sm[q]
        cc = sc[q] if is_w else 0
        _byte_rec(slot, mm, cc, is_w, a, va, v, pool, acc)
        if is_w and mm == 15:
            _merge(S, w, slot, cc, a, va, free, state)


@nb.njit(cache=True, nogil=True, inline='always')
def _plain(w, m, c, is_w, a, va, v, S, pool, free, state, acc):
    """one plain word (HB._check's vector path for one word, its update included). acc = [nbw, fw, nbr, fr]."""
    meta = S[w, 0]
    clk = S[w, 1]
    notm = 15 ^ m
    oa = (meta & 0xFFFF) - 1
    ra_ = ((meta >> 16) & 0xFFFF) - 1
    wm_ = (meta >> 32) & 15
    rm_ = (meta >> 40) & 15
    hbw = oa >= 0 and oa != a and v[oa] < (clk & LO32)
    if is_w:
        if hbw and (c & wm_) != 0:
            acc[0] += 1
            if acc[1] < 0: acc[1] = oa
        if ra_ >= 0 and ra_ != a and v[ra_] < (clk >> 32) and (c & rm_) != 0:
            acc[2] += 1
            if acc[3] < 0: acc[3] = ra_
        if (oa >= 0 and oa != a and (wm_ & notm) != 0) or (ra_ >= 0 and (rm_ & notm) != 0):
            slot = new_rec(w, S, pool, free, state)
            for b in range(4):
                if (m >> b) & 1:
                    pool[slot, b, 0] = a; pool[slot, b, 1] = va; pool[slot, b, 2] = (c >> b) & 1
                    pool[slot, b, 3] = -1; pool[slot, b, 4] = 0
        else:
            S[w, 0] = _pack(a, -1, m, c, 0)
            S[w, 1] = (clk & ~LO32) | va
    else:
        wx_ = (meta >> 36) & 15
        if hbw and (m & wx_) != 0:
            acc[0] += 1
            if acc[1] < 0: acc[1] = oa
        if ra_ >= 0 and ra_ != a and (rm_ & notm) != 0:
            slot = new_rec(w, S, pool, free, state)
            for b in range(4):
                if (m >> b) & 1:
                    pool[slot, b, 3] = a; pool[slot, b, 4] = va
        else:
            S[w, 0] = _rd_meta(meta, a) | (np.int64(m) << 40)
            S[w, 1] = (clk & LO32) | (va << 32)


@nb.njit(cache=True, nogil=True)
def check_contig(base0, stride, parts, i0, L, pk, allc, is_w, a, v, S, pool, free, state, sw, sm, sc, res):
    """contiguous per-partition bytes [base0 + p * stride + i0, + L), all words distinct; chg = packed bits pk (writes)
    or every byte changed (allc). res = [nbw, fw, nbr, fr, -1]."""
    va = v[a]
    acc = np.empty(4, np.int64); acc[0] = 0; acc[1] = -1; acc[2] = 0; acc[3] = -1
    ns = 0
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
                if is_w:
                    if allc: c = 15
                    else:
                        k = p * L + (lo - b0)
                        r = k & 7
                        if r == 0: c = REV4[(pk[k >> 3] >> 4) & 15]
                        elif r == 4: c = REV4[pk[k >> 3] & 15]
                        else:
                            for b in range(4):
                                kk = k + b
                                if (pk[kk >> 3] >> (7 - (kk & 7))) & 1: c |= 1 << b
            else:
                if lo < b0: lo = b0
                if hi > b1: hi = b1
                m = 0
                c = 0
                for b in range(lo, hi):
                    bit = 1 << (b - w * 4)
                    m |= bit
                    if is_w:
                        kk = p * L + (b - b0)
                        if allc or (pk[kk >> 3] >> (7 - (kk & 7))) & 1: c |= bit
            if (S[w, 0] >> SLOT_SHIFT) != 0:
                sw[ns] = w; sm[ns] = m; sc[ns] = c; ns += 1
            else:
                _plain(w, m, c, is_w, a, va, v, S, pool, free, state, acc)
            w += 1
    _phase_b(sw, sm, sc, ns, is_w, a, va, v, S, pool, free, state, acc)
    res[0] = acc[0]; res[1] = acc[1]; res[2] = acc[2]; res[3] = acc[3]
    return ns


@nb.njit(cache=True, nogil=True)
def check_unique(words, msk, chg, n, is_w, a, v, S, pool, free, state, sw, sm, sc, res):
    """every word of the access distinct: one pass over plain words, then the split words in order."""
    va = v[a]
    acc = np.empty(4, np.int64); acc[0] = 0; acc[1] = -1; acc[2] = 0; acc[3] = -1
    ns = 0
    res[4] = -1
    for i in range(n):
        w = words[i]
        m = msk[i]
        c = chg[i] if is_w else 0
        if (S[w, 0] >> SLOT_SHIFT) != 0:
            sw[ns] = w; sm[ns] = m; sc[ns] = c; ns += 1
        else:
            _plain(w, m, c, is_w, a, va, v, S, pool, free, state, acc)
    _phase_b(sw, sm, sc, ns, is_w, a, va, v, S, pool, free, state, acc)
    res[0] = acc[0]; res[1] = acc[1]; res[2] = acc[2]; res[3] = acc[3]


@nb.njit(cache=True, nogil=True)
def check(words, msk, chg, n, is_w, a, v, S, pool, free, state, flag, res):
    """duplicates possible (HB._check exactly: the vector checks on the pre-access plain records, the per-byte path of
    split words in order, then the record updates)."""
    va = v[a]
    nbw = 0; fw = -1; nbr = 0; fr = -1
    res[4] = -1
    # phase A: words plain at access start, against the pre-access records
    for i in range(n):
        w = words[i]
        meta = S[w, 0]
        if (meta >> SLOT_SHIFT) != 0:
            flag[i] = 1
            continue
        flag[i] = 0
        clk = S[w, 1]
        oa = (meta & 0xFFFF) - 1
        hbw = oa >= 0 and oa != a and v[oa] < (clk & LO32)
        if is_w:
            if hbw and (chg[i] & ((meta >> 32) & 15)) != 0:
                nbw += 1
                if fw < 0: fw = oa
            ra_ = ((meta >> 16) & 0xFFFF) - 1
            if ra_ >= 0 and ra_ != a and v[ra_] < (clk >> 32) and (chg[i] & ((meta >> 40) & 15)) != 0:
                nbr += 1
                if fr < 0: fr = ra_
        else:
            if hbw and (msk[i] & ((meta >> 36) & 15)) != 0:
                nbw += 1
                if fw < 0: fw = oa
    # phase B: split words, per byte, in order
    acc = np.empty(4, np.int64); acc[0] = nbw; acc[1] = fw; acc[2] = nbr; acc[3] = fr
    for i in range(n):
        if flag[i] != 1: continue
        w = words[i]
        mm = msk[i]
        cc = chg[i] if is_w else 0
        meta = S[w, 0]
        if (meta >> SLOT_SHIFT) == 0:
            # met again in this access after a full write merged it back (chip/func.py 8 Dec fix): this actor owns it,
            # no race against itself; extend the plain record
            if is_w:
                S[w, 0] = meta | (np.int64(mm) << 32) | (np.int64(cc & mm) << 36)
            else:
                if ((meta >> 16) & 0xFFFF) - 1 != a: meta = meta & ~(np.int64(15) << 40)
                meta = (meta & ~(M16 << 16)) | ((a + 1) << 16)
                S[w, 0] = meta | (np.int64(mm) << 40)
                _set_rc(S, w, va)
            continue
        slot = (meta >> SLOT_SHIFT) - 1
        _byte_rec(slot, mm, cc, is_w, a, va, v, pool, acc)
        if is_w and mm == 15:
            _merge(S, w, slot, cc, a, va, free, state)
    res[0] = acc[0]; res[1] = acc[1]; res[2] = acc[2]; res[3] = acc[3]
    # phase C: which plain occurrences become split (pre-access records), then the records, then the plain updates
    for i in range(n):
        if flag[i] != 0: continue
        w = words[i]
        meta = S[w, 0]
        notm = 15 ^ msk[i]
        oa = (meta & 0xFFFF) - 1; ra_ = ((meta >> 16) & 0xFFFF) - 1
        if is_w:
            if (oa >= 0 and oa != a and (((meta >> 32) & 15) & notm) != 0) or (ra_ >= 0 and (((meta >> 40) & 15) & notm) != 0):
                flag[i] = 2
        else:
            if ra_ >= 0 and ra_ != a and (((meta >> 40) & 15) & notm) != 0:
                flag[i] = 2
    for i in range(n):
        if flag[i] == 2:
            w = words[i]
            if (S[w, 0] >> SLOT_SHIFT) == 0:
                new_rec(w, S, pool, free, state)
    for i in range(n):
        if flag[i] == 2:
            slot = (S[words[i], 0] >> SLOT_SHIFT) - 1; mm = msk[i]
            for b in range(4):
                if (mm >> b) & 1:
                    if is_w:
                        pool[slot, b, 0] = a; pool[slot, b, 1] = va; pool[slot, b, 2] = (chg[i] >> b) & 1
                        pool[slot, b, 3] = -1; pool[slot, b, 4] = 0
                    else:
                        pool[slot, b, 3] = a; pool[slot, b, 4] = va
    for i in range(n):
        if flag[i] == 0:
            w = words[i]
            if is_w:            # a duplicate occurrence may have split the word above: its slot bits stay
                S[w, 0] = _pack(a, -1, msk[i], chg[i], 0) | (S[w, 0] & ~((np.int64(1) << SLOT_SHIFT) - 1))
                _set_wc(S, w, va)
            else:
                meta = S[w, 0]
                S[w, 0] = _rd_meta(meta, a) | (np.int64(msk[i]) << 40)
                _set_rc(S, w, va)
