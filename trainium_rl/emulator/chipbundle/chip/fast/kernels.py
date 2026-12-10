"""Compiled hot loops of the fast engine (numba 0.61.2, nopython, NO fastmath: IEEE fp32 operations in source order, no
reassociation, no FMA contraction). Every kernel here reproduces one reference computation of chip/func.py exactly; the
reference expression is quoted in each docstring and tests/fast/test_kernels.py checks the pair on random + edge data."""
import numpy as np
import numba as nb

NUMBA_VERSION = nb.__version__


# ------------------------------------------------------------------ PE: chip/pe.py matmul_pass (order 'ascending')
@nb.njit(cache=True, nogil=True)
def _matmul_asc(S, V, acc):
    """reference: acc = zeros(M, N) fp32; for k in 0..K-1: acc += np.multiply.outer(S[k], V[k]).astype(np.float32).
    Per element: acc[m, n] = fp32(acc[m, n] + fp32(S[k, m] * V[k, n])), k ascending, starting from +0.0."""
    K, M = S.shape
    for k in range(K):
        v = V[k]
        for m in range(M):
            s = S[k, m]
            a = acc[m]
            for n in range(v.shape[0]):
                a[n] = a[n] + s * v[n]


def matmul_pass(S, V):
    """chip.pe.matmul_pass(S, V) (order ascending), exact, for FINITE fp32 inputs. With finite operands every NaN the
    loop can create is the default NaN (inf + -inf), so operand commutation cannot change a NaN payload; non-finite inputs
    (payload-carrying NaN, inf) are NOT handled here: the caller falls back to chip.pe.matmul_pass."""
    S = np.ascontiguousarray(S, np.float32); V = np.ascontiguousarray(V, np.float32)
    acc = np.zeros((S.shape[1], V.shape[1]), np.float32)
    _matmul_asc(S, V, acc)
    return acc


# ------------------------------------------------------------------ HB: access word runs (chip/func.py HB.access)
@nb.njit(cache=True, nogil=True)
def runs_2d(base0, stride, parts, idx, chg, has_chg, out_w, out_m, out_c):
    """bb = (base0 + arange(parts)[:, None] * stride + idx[None, :]).ravel() (tread / twrite: base0 = p0 * n,
    stride = n); wb = bb // 4; mk = 1 << (bb % 4);
    runs of equal consecutive wb (no sort); msk = OR of mk per run; chg = OR of (chg_b ? mk : 0) per run (writes).
    chg: flat bool array aligned with bb (only read when has_chg). Returns the number of runs."""
    L = idx.shape[0]
    r = -1
    last = -1
    inc = True
    for p in range(parts):
        base = base0 + p * stride
        for j in range(L):
            b = base + idx[j]
            w = b // 4
            mk = np.uint8(1) << np.uint8(b % 4)
            if r < 0 or w != last:
                if r >= 0 and w < last: inc = False
                r += 1
                out_w[r] = w
                out_m[r] = 0
                out_c[r] = 0
                last = w
            out_m[r] |= mk
            if has_chg and chg[p * L + j]:
                out_c[r] |= mk
    return r + 1, inc


@nb.njit(cache=True, nogil=True)
def runs_1d(bb, chg, has_chg, out_w, out_m, out_c):
    """same as runs_2d on an explicit flat byte-address array (DMA sides)."""
    r = -1
    last = -1
    inc = True
    for j in range(bb.shape[0]):
        b = bb[j]
        w = b // 4
        mk = np.uint8(1) << np.uint8(b % 4)
        if r < 0 or w != last:
            if r >= 0 and w < last: inc = False
            r += 1
            out_w[r] = w
            out_m[r] = 0
            out_c[r] = 0
            last = w
        out_m[r] |= mk
        if has_chg and chg[j]:
            out_c[r] |= mk
    return r + 1, inc


# ------------------------------------------------------------------ HB: the byte-precise check (chip/func.py HB._check)
@nb.njit(cache=True, nogil=True)
def _new_rec(w, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state):
    """sp[wd] = rec built from the word arrays (HB._check: rec[:, 0] = -1, rec[:, 3] = -1; bytes of wm get
    (wa, wc, wx bit), bytes of rm get (ra, rc)). state[0] = pool slots used, state[1] = free-list length."""
    if state[1] > 0:
        state[1] -= 1
        slot = free[state[1]]
    else:
        slot = state[0]
        state[0] += 1
    for b in range(4):
        pool[slot, b, 0] = -1
        pool[slot, b, 1] = 0
        pool[slot, b, 2] = 0
        pool[slot, b, 3] = -1
        pool[slot, b, 4] = 0
        if (wm[w] >> b) & 1:
            pool[slot, b, 0] = wa[w]
            pool[slot, b, 1] = wc[w]
            pool[slot, b, 2] = (wx[w] >> b) & 1
        if (rm[w] >> b) & 1:
            pool[slot, b, 3] = ra[w]
            pool[slot, b, 4] = rc[w]
    spidx[w] = slot


@nb.njit(cache=True, nogil=True)
def check(words, msk, chg, n, is_w, a, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state, flag, res):
    """HB._check on one access, exactly (word arrays = LAST writer / reader; split words = per-byte records).
    words / msk / chg: the access's word runs [0, n) in order (duplicates possible); v = vc[a].
    flag: scratch int8 per run. res out: [nbad_w, first_w, nbad_r, first_r, error_word] (first = -1 when none;
    error_word >= 0 = the reference's KeyError: a split word deleted earlier in the same access and met again)."""
    va = v[a]
    nbw = 0; fw = -1; nbr = 0; fr = -1
    res[4] = -1
    # phase A: words NOT split at access start, against the pre-access word arrays (vectorized in the reference)
    for i in range(n):
        w = words[i]
        if spidx[w] >= 0:
            flag[i] = 1          # split at access start (isp)
            continue
        flag[i] = 0
        oa = wa[w]
        hbw = oa >= 0 and oa != a and v[oa] < wc[w]
        if is_w:
            if hbw and (chg[i] & wm[w]) != 0:
                nbw += 1
                if fw < 0: fw = oa
            ra_ = ra[w]
            if ra_ >= 0 and ra_ != a and v[ra_] < rc[w] and (chg[i] & rm[w]) != 0:
                nbr += 1
                if fr < 0: fr = ra_
        else:
            if hbw and (msk[i] & wx[w]) != 0:
                nbw += 1
                if fw < 0: fw = oa
    # phase B: split words, per byte, in order (sequential updates of the records)
    for i in range(n):
        if flag[i] != 1: continue
        w = words[i]
        slot = spidx[w]
        if slot < 0:
            res[4] = w
            return
        mm = msk[i]
        cc = chg[i] if is_w else 0
        for b in range(4):
            if not ((mm >> b) & 1): continue
            wa_ = pool[slot, b, 0]; wc_ = pool[slot, b, 1]; wx_ = pool[slot, b, 2]; ra_ = pool[slot, b, 3]; rc_ = pool[slot, b, 4]
            if wa_ >= 0 and wa_ != a and v[wa_] < wc_ and ((is_w and (cc >> b) & 1) or ((not is_w) and wx_ != 0)):
                nbw += 1
                if fw < 0: fw = wa_
            if is_w and ra_ >= 0 and ra_ != a and v[ra_] < rc_ and (cc >> b) & 1:
                nbr += 1
                if fr < 0: fr = ra_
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
    # phase C: update the word records of the non-split occurrences (pre-access state decides which become split)
    if is_w:
        for i in range(n):
            if flag[i] != 0: continue
            w = words[i]
            m = msk[i]
            notm = 15 ^ m          # word masks are 4-bit: (x & ~m) != 0 == (x & (15 ^ m)) != 0
            keep = wa[w] >= 0 and wa[w] != a and (wm[w] & notm) != 0
            keepr = ra[w] >= 0 and (rm[w] & notm) != 0
            if keep or keepr: flag[i] = 2
        for i in range(n):                      # np.unique(...) of the new split words: records from the pre-state
            if flag[i] == 2:
                w = words[i]
                if spidx[w] < 0:
                    _new_rec(w, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state)
        for i in range(n):
            if flag[i] == 2:
                slot = spidx[words[i]]; mm = msk[i]; cc = chg[i]
                for b in range(4):
                    if (mm >> b) & 1:
                        pool[slot, b, 0] = a; pool[slot, b, 1] = va; pool[slot, b, 2] = (cc >> b) & 1
                        pool[slot, b, 3] = -1; pool[slot, b, 4] = 0
        for i in range(n):
            if flag[i] == 0:
                w = words[i]
                wa[w] = a; wc[w] = va; wm[w] = msk[i]; wx[w] = chg[i]; ra[w] = -1; rm[w] = 0
    else:
        for i in range(n):
            if flag[i] != 0: continue
            w = words[i]
            notm = 15 ^ msk[i]
            if ra[w] >= 0 and ra[w] != a and (rm[w] & notm) != 0: flag[i] = 2
        for i in range(n):
            if flag[i] == 2:
                w = words[i]
                if spidx[w] < 0:
                    _new_rec(w, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state)
        for i in range(n):
            if flag[i] == 2:
                slot = spidx[words[i]]; mm = msk[i]
                for b in range(4):
                    if (mm >> b) & 1:
                        pool[slot, b, 3] = a; pool[slot, b, 4] = va
        for i in range(n):
            if flag[i] == 0:
                w = words[i]
                ra[w] = a; rc[w] = va; rm[w] = msk[i]


@nb.njit(cache=True, nogil=True)
def check_unique(words, msk, chg, n, is_w, a, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state, sl, res):
    """check() for an access whose words are all DISTINCT (runs strictly increasing). With no duplicate word, reading
    a word's pre-access state and updating it immediately is the same as the reference's read-all-then-write-all; the
    split words (records) are still processed after all non-split words (phase B after phase A, as in HB._check), so
    counts and first-actor attribution are unchanged. One pass instead of four. sl: int64 scratch >= n."""
    va = v[a]
    nbw = 0; fw = -1; nbr = 0; fr = -1; ns = 0
    res[4] = -1
    for i in range(n):
        w = words[i]
        if spidx[w] >= 0:
            sl[ns] = i; ns += 1
            continue
        m = msk[i]
        notm = 15 ^ m
        oa = wa[w]
        ra_ = ra[w]
        hbw = oa >= 0 and oa != a and v[oa] < wc[w]
        if is_w:
            c = chg[i]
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
    for q in range(ns):
        i = sl[q]
        w = words[i]
        slot = spidx[w]
        mm = msk[i]
        cc = chg[i] if is_w else 0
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


# ------------------------------------------------------------------ HB: the vector-clock pass and the semaphore-edge rule
# (chip/func.py HB._pass / HB._joins over the sync log encoded as arrays; integer arithmetic only)
@nb.njit(cache=True, nogil=True)
def hb_pass(n, op, A, X, jstart, jlist, bstart, bmem, n_incs, n_waits, n_bar, n_tid, acc_pos, acc_act, snaps, want_snaps):
    """op: 0 tick, 1 wait (X = wait index), 2 release (X = increment index), 3 reset, 4 barrier (X = barrier-key id,
    members bmem[bstart[X]:bstart[X+1]]), 5 enqueue (X = tid), 6 dequeue (X = tid). joins CSR: wait k joins the release
    clocks of increments jlist[jstart[k]:jstart[k+1]]. Returns (vc, rel, wep); with want_snaps, snaps[q] = vc[acc_act[q]]
    at access q (accesses sit before sync entry acc_pos[q])."""
    vc = np.zeros((n, n), np.int64)
    for i in range(n): vc[i, i] = 1
    rel = np.zeros((max(n_incs, 1), n), np.int64)
    wep = np.zeros(max(n_waits, 1), np.int64)
    J = np.zeros((max(n_bar, 1), n), np.int64); Jset = np.zeros(max(n_bar, 1), np.bool_)
    tvc = np.zeros((n_tid + 1, n), np.int64)
    na = acc_pos.shape[0]; q = 0
    L = op.shape[0]
    for i in range(L):
        if want_snaps:
            while q < na and acc_pos[q] <= i:
                a = acc_act[q]
                for c in range(n): snaps[q, c] = vc[a, c]
                q += 1
        t = op[i]; a = A[i]; x = X[i]
        if t == 0:
            vc[a, a] += 1
        elif t == 1:
            wep[x] = vc[a, a]
            s0 = jstart[x]; s1 = jstart[x + 1]
            if s1 > s0:
                for c in range(n):
                    mx = rel[jlist[s0], c]
                    for u in range(s0 + 1, s1):
                        if rel[jlist[u], c] > mx: mx = rel[jlist[u], c]
                    if mx > vc[a, c]: vc[a, c] = mx
        elif t == 2:
            for c in range(n): rel[x, c] = vc[a, c]
        elif t == 4:
            if not Jset[x]:
                Jset[x] = True
                for c in range(n):
                    mx = vc[bmem[bstart[x]], c]
                    for u in range(bstart[x] + 1, bstart[x + 1]):
                        if vc[bmem[u], c] > mx: mx = vc[bmem[u], c]
                    J[x, c] = mx
            for c in range(n):
                if J[x, c] > vc[a, c]: vc[a, c] = J[x, c]
        elif t == 5:
            for c in range(n): tvc[x, c] = vc[a, c]
        elif t == 6:
            for c in range(n):
                if tvc[x, c] > vc[a, c]: vc[a, c] = tvc[x, c]
            vc[a, a] += 1
    if want_snaps:
        while q < na:
            a = acc_act[q]
            for c in range(n): snaps[q, c] = vc[a, c]
            q += 1
    return vc, rel, wep


@nb.njit(cache=True, nogil=True)
def hb_joins(w_pos, w_act, w_grp, w_v, wep, g_start, g_mem, i_pos, i_amt, i_act, rel, out_start, out_list):
    """chip/func.py HB._joins (non-base): for wait k of group g (its semaphore epoch) with candidates c = g_mem[...]:
    prior = pos < i; nw = R[:, a] < wep[k]; T = sum amt[nw]; ok = prior & (T - amt < v); for j in prior & ~ok & nw:
    after_j = R[:, act[j]] >= own[j]; C = sum amt[nw & ~after_j] - (0 if after_j[j] else amt[j]); C < v -> ok[j].
    Writes the CSR of joined increment indices (candidate order); returns its length (> out_list size = rerun larger)."""
    nwaits = w_pos.shape[0]
    o = 0
    out_start[0] = 0
    nwm = np.zeros(i_pos.shape[0] + 1, np.bool_)
    okm = np.zeros(i_pos.shape[0] + 1, np.bool_)
    for k in range(nwaits):
        g = w_grp[k]
        if g < 0:
            out_start[k + 1] = o
            continue
        s0 = g_start[g]; s1 = g_start[g + 1]
        i = w_pos[k]; a = w_act[k]; v = w_v[k]; we = wep[k]
        T = 0
        for u in range(s0, s1):
            j = g_mem[u]
            nwm[u - s0] = rel[j, a] < we
            if nwm[u - s0]: T += i_amt[j]
        for u in range(s0, s1):
            j = g_mem[u]
            okm[u - s0] = (i_pos[j] < i) and (T - i_amt[j] < v)
        for u in range(s0, s1):
            j = g_mem[u]
            if (i_pos[j] < i) and (not okm[u - s0]) and nwm[u - s0]:
                aj = i_act[j]; own = rel[j, aj]
                C = 0
                for u2 in range(s0, s1):
                    j2 = g_mem[u2]
                    if nwm[u2 - s0] and not (rel[j2, aj] >= own): C += i_amt[j2]
                if not (rel[j, aj] >= own): C -= i_amt[j]
                if C < v: okm[u - s0] = True
        for u in range(s0, s1):
            if okm[u - s0]:
                if o < out_list.shape[0]: out_list[o] = g_mem[u]
                o += 1
        out_start[k + 1] = o
    return o


@nb.njit(cache=True, nogil=True, inline='always')
def _one_word(w, m, c, is_w, a, va, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state, cnt):
    """one non-split word of an all-distinct-words access (check_unique's loop body); cnt = [nbw, fw, nbr, fr]."""
    notm = 15 ^ m
    oa = wa[w]
    ra_ = ra[w]
    hbw = oa >= 0 and oa != a and v[oa] < wc[w]
    if is_w:
        if hbw and (c & wm[w]) != 0:
            cnt[0] += 1
            if cnt[1] < 0: cnt[1] = oa
        if ra_ >= 0 and ra_ != a and v[ra_] < rc[w] and (c & rm[w]) != 0:
            cnt[2] += 1
            if cnt[3] < 0: cnt[3] = ra_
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
            cnt[0] += 1
            if cnt[1] < 0: cnt[1] = oa
        if ra_ >= 0 and ra_ != a and (rm[w] & notm) != 0:
            _new_rec(w, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state)
            slot = spidx[w]
            for b in range(4):
                if (m >> b) & 1:
                    pool[slot, b, 3] = a; pool[slot, b, 4] = va
        else:
            ra[w] = a; rc[w] = va; rm[w] = m


@nb.njit(cache=True, nogil=True)
def check2d_unique(base0, stride, parts, idx, contig, chg, has_chg, is_w, a, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool,
                   free, state, sw, sm, sc, res):
    """runs_2d + check_unique fused, for a 2-D access whose words are all distinct (the caller proves it from the
    pattern: idx strictly monotone, partitions disjoint). Word runs are formed exactly as runs_2d forms them and
    processed as check_unique processes them; split words are deferred to after the pass (sw / sm / sc scratch).
    contig: idx[j] == idx[0] + j (word-level stepping, same runs)."""
    va = v[a]
    cnt = np.zeros(4, np.int64); cnt[1] = -1; cnt[3] = -1
    ns = 0
    L = idx.shape[0]
    res[4] = -1
    for p in range(parts):
        base = base0 + p * stride
        if contig:
            b0 = base + idx[0]; b1 = b0 + L           # bytes [b0, b1)
            w = b0 // 4
            while w * 4 < b1:
                lo = max(b0, w * 4); hi = min(b1, w * 4 + 4)
                m = 0; c = 0
                for b in range(lo, hi):
                    bit = 1 << (b - w * 4)
                    m |= bit
                    if has_chg and chg[p * L + (b - b0)]: c |= bit
                if spidx[w] >= 0:
                    sw[ns] = w; sm[ns] = m; sc[ns] = c; ns += 1
                else:
                    _one_word(w, m, c, is_w, a, va, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state, cnt)
                w += 1
        else:
            cw = -1; m = 0; c = 0
            for j in range(L):
                b = base + idx[j]
                w = b // 4
                if w != cw:
                    if cw >= 0:
                        if spidx[cw] >= 0:
                            sw[ns] = cw; sm[ns] = m; sc[ns] = c; ns += 1
                        else:
                            _one_word(cw, m, c, is_w, a, va, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state, cnt)
                    cw = w; m = 0; c = 0
                bit = 1 << (b % 4)
                m |= bit
                if has_chg and chg[p * L + j]: c |= bit
            if cw >= 0:
                if spidx[cw] >= 0:
                    sw[ns] = cw; sm[ns] = m; sc[ns] = c; ns += 1
                else:
                    _one_word(cw, m, c, is_w, a, va, v, wa, wc, wx, wm, ra, rc, rm, spidx, pool, free, state, cnt)
    nbw = cnt[0]; fw = cnt[1]; nbr = cnt[2]; fr = cnt[3]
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


@nb.njit(cache=True, nogil=True)
def runs_2d_contig(base0, stride, parts, i0, L, chg, has_chg, out_w, out_m, out_c):
    """runs_2d for idx = i0 + arange(L) (contiguous): each partition's bytes [b0, b0 + L) give one run per word, the
    same runs runs_2d forms, computed per word. Returns the number of runs (words strictly increasing within a
    partition; the caller decides uniqueness across partitions)."""
    r = 0
    for p in range(parts):
        b0 = base0 + p * stride + i0
        b1 = b0 + L
        w = b0 // 4
        wend = (b1 - 1) // 4
        while w <= wend:
            lo = w * 4
            hi = lo + 4
            if lo >= b0 and hi <= b1:            # full word: bytes lo .. lo + 3
                out_w[r] = w
                out_m[r] = 15
                if has_chg:
                    k = p * L + (lo - b0)
                    out_c[r] = (1 if chg[k] else 0) | (2 if chg[k + 1] else 0) | (4 if chg[k + 2] else 0) | (8 if chg[k + 3] else 0)
                else:
                    out_c[r] = 0
                r += 1
                w += 1
                continue
            if lo < b0: lo = b0
            if hi > b1: hi = b1
            m = 0
            c = 0
            for b in range(lo, hi):
                bit = 1 << (b - w * 4)
                m |= bit
                if has_chg:
                    if chg[p * L + (b - b0)]: c |= bit
            out_w[r] = w
            out_m[r] = m
            out_c[r] = c
            r += 1
            w += 1
    return r
