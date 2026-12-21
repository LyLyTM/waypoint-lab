"""Exact finite analogue of Waypoint gap-affine DNA alignment certificates.

Paper: Ian D'Ambrosio, "Waypoint: Exact Gap-Affine DNA Alignment with a
10x Median Speedup over BiWFA on a Mixed Long-Read Benchmark"
(arXiv:2612.29843v1, submitted 18 Dec 2026).

Scoring is the paper's, verbatim (Section 1, eq. (1)): match 0, mismatch
x = 4, a gap of length L > 0 costs G_single(L) = 6 + 2L or
G_dual(L) = min(6 + 2L, 24 + L), G(0) = 0.

Everything here is exact integer / Fraction arithmetic on small inputs:
Gotoh DP checked against brute-force path enumeration, the certified
interior waypoint cut (Theorem 1, eqs. (2)-(5)), the open-gap-safe tile
envelope guards (Theorem 2, eqs. (6)-(7)) plus a sound band-frontier
certificate analogue, the displaced-run split (Theorem 3) via an exact
restricted-DP certificate analogue, the modulo-period contraction
(Theorem 4) as a residue DP with Pareto (cost, consumed) states, and
the portfolio lower bound (Theorem 5).  Where the paper's statement is
compressed (Theorem 4 transition charges), both a sound-relaxation
reading and a literal reading are implemented and compared.
"""

from fractions import Fraction
from functools import lru_cache
import heapq
import random

X = 4  # mismatch cost
INF = 10 ** 18


# ---------------------------------------------------------------- scoring

def gap_cost(length, mode="single"):
    """G(L) of eq. (1); G(0) = 0."""
    if length <= 0:
        return 0
    if mode == "single":
        return 6 + 2 * length
    if mode == "dual":
        return min(6 + 2 * length, 24 + length)
    raise ValueError(mode)


def gap_pieces(mode):
    """(open, extend) pieces; a run pays open + extend * L for one piece."""
    if mode == "single":
        return [(6, 2)]
    if mode == "dual":
        return [(6, 2), (24, 1)]
    raise ValueError(mode)


def e_rate(mode):
    """Extension rate e of Section 1 (2 single, 1 dual)."""
    return 2 if mode == "single" else 1


def big_o(mode):
    """O = max opening (6 single, 24 dual)."""
    return 6 if mode == "single" else 24


def crossover_length():
    """Smallest L where the dual second piece wins: 6+2L = 24+L -> L=18."""
    L = 1
    while 6 + 2 * L < 24 + L:
        L += 1
    return L


# ---------------------------------------------------------------- Gotoh DP

def gotoh(a, b, mode="single", forbidden_diag=frozenset(), band=None,
          return_h=False):
    """Exact global alignment cost + one optimal ops string (M/D/I).

    States: H (closed), E_p (deletion run, piece p: consume A), F_p
    (insertion run, piece p: consume B).  Pieces never cross inside a
    run, so a dual run pays exactly min_p(open_p + ext_p * L).
    forbidden_diag: set of (i, j) diagonal edges (i,j)->(i+1,j+1) banned.
    band: optional callable(i, j) -> bool; cells outside are not computed
    (cost may be INF if (n, m) is unreachable inside the band).
    Returns (cost, ops, cells_computed), plus the H table if return_h.
    """
    n, m = len(a), len(b)
    pieces = gap_pieces(mode)
    P = len(pieces)
    H = [[INF] * (m + 1) for _ in range(n + 1)]
    E = [[[INF] * (m + 1) for _ in range(n + 1)] for _ in range(P)]
    F = [[[INF] * (m + 1) for _ in range(n + 1)] for _ in range(P)]
    parent = {}  # (state, i, j) -> (prev_state, pi, pj, op); 0=H, 1+p=E_p, 1+P+p=F_p
    cells = 0
    for i in range(n + 1):
        Hi = H[i]
        for j in range(m + 1):
            if band is not None and not band(i, j):
                continue
            cells += 1
            for p, (o, e) in enumerate(pieces):
                if i > 0:
                    best, ps = INF, None
                    if H[i - 1][j] + o + e < best:
                        best, ps = H[i - 1][j] + o + e, 0
                    if E[p][i - 1][j] + e < best:
                        best, ps = E[p][i - 1][j] + e, 1 + p
                    if ps is not None and best < INF:
                        E[p][i][j] = best
                        parent[(1 + p, i, j)] = (ps, i - 1, j, "D")
                if j > 0:
                    best, ps = INF, None
                    if Hi[j - 1] + o + e < best:
                        best, ps = Hi[j - 1] + o + e, 0
                    if F[p][i][j - 1] + e < best:
                        best, ps = F[p][i][j - 1] + e, 1 + P + p
                    if ps is not None and best < INF:
                        F[p][i][j] = best
                        parent[(1 + P + p, i, j)] = (ps, i, j - 1, "I")
            best, how = INF, None
            if i == 0 and j == 0:
                best = 0
            if i > 0 and j > 0 and (i - 1, j - 1) not in forbidden_diag:
                val = H[i - 1][j - 1] + (0 if a[i - 1] == b[j - 1] else X)
                if val < best:
                    best, how = val, (0, i - 1, j - 1, "M")
            for p in range(P):
                if E[p][i][j] < best:
                    best, how = E[p][i][j], (1 + p, i, j, "")
                if F[p][i][j] < best:
                    best, how = F[p][i][j], (1 + P + p, i, j, "")
            Hi[j] = best
            if how is not None:
                parent[(0, i, j)] = how
    cost = H[n][m]
    if cost >= INF:
        return (cost, "", cells, H) if return_h else (cost, "", cells)
    ops = []
    state, i, j = 0, n, m
    while (state, i, j) != (0, 0, 0):
        ps, pi, pj, op = parent[(state, i, j)]
        if op:
            ops.append(op)
        state, i, j = ps, pi, pj
    ops = "".join(reversed(ops))
    return (cost, ops, cells, H) if return_h else (cost, ops, cells)


def ops_cost(ops, a, b, mode="single"):
    """Validate an ops string (M/D/I) and return its exact cost."""
    i = j = 0
    cost = 0
    run_dir = None
    run_len = 0

    def flush():
        nonlocal cost, run_dir, run_len
        if run_dir is not None:
            cost += gap_cost(run_len, mode)
        run_dir, run_len = None, 0

    for op in ops:
        if op == "M":
            flush()
            cost += 0 if a[i] == b[j] else X
            i += 1
            j += 1
        elif op in "DI":
            if run_dir == op:
                run_len += 1
            else:
                flush()
                run_dir, run_len = op, 1
            if op == "D":
                i += 1
            else:
                j += 1
        else:
            raise ValueError(op)
    flush()
    if (i, j) != (len(a), len(b)):
        raise ValueError("ops do not consume both sequences")
    return cost


def brute_cost(a, b, mode="single"):
    """Optimal cost by enumerating alignment paths (small inputs only).

    A gap run of length L is charged incrementally G(l+1)-G(l), which
    telescopes to G(L); this is independent of the Gotoh state machine.
    Returns (cost, number_of_paths)."""
    n, m = len(a), len(b)

    @lru_cache(maxsize=None)
    def rec(i, j, run_dir, run_len):
        if i == n and j == m:
            return (0, 1)
        best, paths = INF, 0
        moves = []
        if i < n and j < m:
            moves.append((0 if a[i] == b[j] else X, i + 1, j + 1, 0, 0))
        if i < n:
            add = gap_cost(run_len + 1, mode) - gap_cost(run_len, mode) \
                if run_dir == 1 else gap_cost(1, mode)
            moves.append((add, i + 1, j, 1, run_len + 1 if run_dir == 1 else 1))
        if j < m:
            add = gap_cost(run_len + 1, mode) - gap_cost(run_len, mode) \
                if run_dir == 2 else gap_cost(1, mode)
            moves.append((add, i, j + 1, 2, run_len + 1 if run_dir == 2 else 1))
        for add, ni, nj, rd, rl in moves:
            sub, cnt = rec(ni, nj, rd, rl)
            paths += cnt
            best = min(best, add + sub)
        return (best, paths)

    return rec(0, 0, 0, 0)


def pilot_cost(a, b, mode="single"):
    """A feasible (usually suboptimal) alignment cost: diagonal as far as
    possible, then one gap for the remainder.  Upper bound U of Thm 1."""
    k = min(len(a), len(b))
    mism = sum(1 for t in range(k) if a[t] != b[t])
    return X * mism + gap_cost(abs(len(a) - len(b)), mode)


# ------------------------------------------------- Theorem 1: waypoint cuts

def kmer_positions(s, K):
    pos = {}
    for i in range(len(s) - K + 1):
        pos.setdefault(s[i:i + K], []).append(i)
    return pos


def waypoint_anchors(a, b, K, select="greedy"):
    """Disjoint K-mers of A (positions 0, K, 2K, ...), classified absent /
    unique in B; a monotone subsequence of unique anchors is selected
    (greedy by A order, or longest via DP).  Returns dict with the anchor
    list [(a_pos, b_pos), ...] (interior only), absent start positions,
    and all unique (a_pos, b_pos) pairs."""
    pos_b = kmer_positions(b, K)
    absent, unique = [], []
    for s in range(0, len(a) - K + 1, K):
        occ = pos_b.get(a[s:s + K], [])
        if not occ:
            absent.append(s)
        elif len(occ) == 1:
            unique.append((s, occ[0]))
    if select == "greedy":
        anchors, last_b = [], -K
        for s, t in unique:
            if t >= last_b + K:
                anchors.append((s, t))
                last_b = t
    elif select == "lis":
        # longest subsequence with b strictly increasing by >= K
        best = [1] * len(unique)
        prev = [-1] * len(unique)
        for i in range(len(unique)):
            for j in range(i):
                if unique[j][1] + K <= unique[i][1] and best[j] + 1 > best[i]:
                    best[i] = best[j] + 1
                    prev[i] = j
        anchors = []
        if unique:
            i = max(range(len(unique)), key=lambda t: best[t])
            while i >= 0:
                anchors.append(unique[i])
                i = prev[i]
            anchors.reverse()
    else:
        raise ValueError(select)
    return {"absent": absent, "unique": unique, "anchors": anchors}


def waypoint_setup(a, b, K, mode="single", select="greedy",
                   directional=True, pilot="exact", pilot_inflate=0):
    """Vertices (i_z, j_z), credits C_z, pilot bounds U_z, potentials P_z
    of Theorem 1 (eq. (2)).  z = 0..r with interior anchors 1..r-1."""
    info = waypoint_anchors(a, b, K, select)
    anchors = info["anchors"]
    n, m = len(a), len(b)
    verts = [(0, 0)] + [(s + K // 2, t + K // 2) for s, t in anchors] + [(n, m)]
    r = len(verts) - 1
    absent = info["absent"]
    credits = [0] * (r + 1)
    for z in range(1, r):
        s = anchors[z - 1][0]
        credits[z] = 4 * (sum(1 for t in absent if t < s) + z)
    c_total = 4 * (len(absent) + len(anchors))
    credits[r] = c_total + 4
    bounds = []
    for z in range(1, r + 1):
        (i0, j0), (i1, j1) = verts[z - 1], verts[z]
        sub_a, sub_b = a[i0:i1], b[j0:j1]
        if pilot == "exact":
            u = gotoh(sub_a, sub_b, mode)[0]
        elif pilot == "diag":
            u = pilot_cost(sub_a, sub_b, mode)
        else:
            raise ValueError(pilot)
        bounds.append(u + pilot_inflate)
    e = e_rate(mode)
    potentials = []
    pi = 0
    for z in range(r + 1):
        if z > 0:
            pi += bounds[z - 1]
        i, j = verts[z]
        potentials.append(pi - credits[z] - (e * (j - i) if directional else 0))
    return {"info": info, "verts": verts, "credits": credits,
            "bounds": bounds, "potentials": potentials, "r": r}


def certified_anchors(setup, slack=4):
    """Interior anchors h satisfying eq. (3) with the given slack
    (paper: slack = 4)."""
    P, r = setup["potentials"], setup["r"]
    out = []
    for h in range(1, r):
        if min(P[:h]) >= max(P[h + 1:]) + slack:
            out.append(h)
    return out


def split_solve(a, b, verts, mode="single"):
    """Solve subproblems between consecutive vertices independently.
    Returns (total_cost, total_cells)."""
    total, cells = 0, 0
    for (i0, j0), (i1, j1) in zip(verts, verts[1:]):
        c, _, cc = gotoh(a[i0:i1], b[j0:j1], mode)
        total += c
        cells += cc
    return total, cells


def witness_bound_slack(a, b, K, mode="single", select="greedy"):
    """Minimum over anchor pairs za<zb of (restricted exact cost - bound),
    where restricted alignments may not match any interior unique anchor
    verbatim (absent witnesses cannot match anywhere in B) and bound is
    eq. (4): (C_zb - C_za - 4) + e*((j_zb-i_zb) - (j_za-i_za)).
    Theorem 1's charging argument needs this >= 0.  Note the bound does
    NOT apply to unrestricted subalignments, which may match the anchors."""
    setup = waypoint_setup(a, b, K, mode, select)
    verts, credits = setup["verts"], setup["credits"]
    anchors = setup["info"]["anchors"]
    e = e_rate(mode)
    worst = None
    for za in range(setup["r"] + 1):
        for zb in range(za + 1, setup["r"] + 1):
            (ia, ja), (ib, jb) = verts[za], verts[zb]
            forbidden = frozenset(
                (s + t - ia, tb + t - ja)
                for (s, tb) in anchors[za:zb - 1] for t in range(K))
            restricted = gotoh(a[ia:ib], b[ja:jb], mode,
                               forbidden_diag=forbidden)[0]
            bound = (credits[zb] - credits[za] - 4) + e * ((jb - ib) - (ja - ia))
            slack = restricted - bound
            worst = slack if worst is None else min(worst, slack)
    return worst


# ------------------------------------------- Theorem 2: gates / band cert

def gate_alpha(k, w, mode="single"):
    """Guards (6) and slope alpha (7) for witness length k, mass w.
    Returns alpha, or None if a guard fails."""
    e_min = min(e for _, e in gap_pieces(mode))
    if 2 * k * e_min < w * X:
        return None
    terms = [2 * k * e_min - w * X]
    for o, e in gap_pieces(mode):
        if 2 * k * (o + e) < w * X * (2 * k - 1):
            return None
        terms.append(2 * k * (o + e) - w * X * (2 * k - 1))
    return max(0, min(terms))


def guide_offset(i, j, n, m):
    """Diagonal offset i-j of the straight guide (0,0)->(n,m) at cell
    (i, j), rounded to the nearest integer (Fraction-exact)."""
    if n + m == 0:
        return 0
    exact = Fraction((n - m) * (i + j), n + m)
    return int(exact + Fraction(1, 2)) if exact >= 0 else -int(-exact + Fraction(1, 2))


def band_predicate(n, m, radius):
    def inside(i, j):
        return abs((i - j) - guide_offset(i, j, n, m)) <= radius
    return inside


def suffix_lower_bound(a, b, i, j, mode="single", K=3, witness_credit=2):
    """Sound lower bound on aligning a[i:] to b[j:]: max of the compulsory
    net-gap cost G(|remaining difference|) and disjoint absent-K-mer
    witness credit (each absent witness forces an edit touching it; a
    deletion touching d disjoint witnesses costs at least 2d under both
    modes for K >= 2, a mismatch/insertion touches at most one and pays
    >= 4).  Max, not sum: the two charges can overlap."""
    ra, rb = a[i:], b[j:]
    bound = gap_cost(abs(len(ra) - len(rb)), mode)
    for src, dst in ((ra, rb), (rb, ra)):
        dst_kmers = set(dst[t:t + K] for t in range(len(dst) - K + 1))
        absent = sum(1 for s in range(0, len(src) - K + 1, K)
                     if src[s:s + K] not in dst_kmers)
        bound = max(bound, witness_credit * absent)
    return bound


def band_certificate(a, b, radius, mode="single", K=3):
    """Banded DP around the straight guide + frontier certificate analogue
    of Theorem 2: the in-band optimum U is certified exact if every
    frontier cell p (in band, with a step leaving the band) satisfies
    H_band(p) + suffix_lower_bound(p) >= U.  Any path leaving the band
    first exits through such a p with an in-band prefix costing at least
    H_band(p), so the condition is sound.
    Returns dict(cost, cells, certified, min_frontier_slack)."""
    n, m = len(a), len(b)
    inside = band_predicate(n, m, radius)
    cost, ops, cells, Hlist = gotoh(a, b, mode, band=inside, return_h=True)
    if cost >= INF:
        return {"cost": cost, "cells": cells, "certified": False,
                "min_frontier_slack": None}
    H = {(i, j): Hlist[i][j] for i in range(n + 1) for j in range(m + 1)
         if inside(i, j) and Hlist[i][j] < INF}
    # Fast sound suffix bound: compulsory net gap, and disjoint K-mers of
    # the remaining sequence absent from the *whole* other sequence
    # (hence absent from its suffix), credit 2 each, precomputed per
    # residue class modulo K.  Weaker than suffix_lower_bound (which
    # recomputes absence against the suffix) but O(1) per frontier cell.
    def absent_suffix(src, dst):
        dst_kmers = set(dst[t:t + K] for t in range(len(dst) - K + 1))
        # cnt[i] = absent disjoint K-mers starting at i, i+K, i+2K, ...
        cnt = [0] * (len(src) + K + 1)
        for s in range(len(src) - K, -1, -1):
            cnt[s] = cnt[s + K] + (src[s:s + K] not in dst_kmers)
        return cnt
    abs_a = absent_suffix(a, b)
    abs_b = absent_suffix(b, a)

    def fast_lb(i, j):
        return max(gap_cost(abs((n - i) - (m - j)), mode),
                   2 * abs_a[i], 2 * abs_b[j])

    worst = None
    for (i, j), h in H.items():
        exits = ((i + 1 <= n and not inside(i + 1, j)) or
                 (j + 1 <= m and not inside(i, j + 1)) or
                 (i + 1 <= n and j + 1 <= m and not inside(i + 1, j + 1)))
        if exits and (i, j) != (n, m):
            slack = h + fast_lb(i, j) - cost
            worst = slack if worst is None else min(worst, slack)
    return {"cost": cost, "cells": cells,
            "certified": worst is None or worst >= 0,
            "min_frontier_slack": worst}


def tile_credit(a, b, tile, k, w):
    """Exterior tile credit analogue (Section 3.2): for each tile pair
    (row tile of A, column tile of B), sum w per exact k-mer match and
    (w=2) 1 per Hamming-1 match between k-mers starting in the tiles,
    capped at w*tile, times 2x.  Returns {(rt, ct): credit}."""
    def starts(s):
        return range(len(s) - k + 1)
    out = {}
    for rt in range((len(a) + tile - 1) // tile):
        for ct in range((len(b) + tile - 1) // tile):
            total = 0
            for i in starts(a):
                if i // tile != rt:
                    continue
                for j in starts(b):
                    if j // tile != ct:
                        continue
                    d = sum(1 for t in range(k) if a[i + t] != b[j + t])
                    if d == 0:
                        total += w
                    elif d == 1 and w == 2:
                        total += 1
            out[(rt, ct)] = 2 * X * min(total, w * tile)
    return out


# --------------------------------------------- Theorem 3: displaced runs

def displaced_runs(a, b, min_len=4):
    """Maximal exact runs A[start:end] == B[start-d:end-d], d != 0.
    Returns list of (d, start, end) sorted by length descending."""
    n, m = len(a), len(b)
    runs = []
    for d in range(-(m - 1), n):
        if d == 0:
            continue
        i = max(0, d)
        start = None
        while i <= n:
            match = i < n and 0 <= i - d < m and a[i] == b[i - d]
            if match and start is None:
                start = i
            if not match and start is not None:
                if i - start >= min_len:
                    runs.append((d, start, i))
                start = None
            i += 1
    return sorted(runs, key=lambda t: -(t[2] - t[1]))


def plateau_certificate(a, b, d, start, end, mode="single"):
    """Exact analogue of Theorem 3: cap = best split cost through a vertex
    (x, x-d) of the displaced run; restricted = optimal cost of alignments
    using no exact diagonal edge of the run.  If restricted >= cap, the
    split is globally optimal (the paper certifies the same conclusion
    with a bit-parallel potential instead of the restricted DP).
    Also returns the compulsory-gap displacement interval [lo, hi]."""
    n, m = len(a), len(b)
    delta = n - m
    # prefix costs H[i][j] and suffix costs via reversed strings
    # (reversing an alignment preserves gap-run lengths and mismatches)
    H = h_table(a, b, mode)
    Hrev = h_table(a[::-1], b[::-1], mode)
    best = None
    for x in range(start, end + 1):
        cand = (H[(x, x - d)] + Hrev[(n - x, m - (x - d))], x,
                (x + 1) * (x - d + 1) + (n - x + 1) * (m - (x - d) + 1))
        if best is None or cand[0] < best[0]:
            best = cand
    cap, x, split_cells = best
    forbidden = frozenset((r, r - d) for r in range(start, end))
    restricted, _, restricted_cells = gotoh(a, b, mode, forbidden_diag=forbidden)
    lo = hi = None
    for k in range(-m - 1, n + 2):
        compulsory = gap_cost(max(k, 0), mode) + gap_cost(max(k - delta, 0), mode) \
            if k >= 0 else gap_cost(max(-k, 0), mode) + gap_cost(max(delta - k, 0), mode)
        if compulsory < cap:
            lo = k if lo is None else lo
            hi = k
    return {"cap": cap, "x": x, "split_cells": split_cells,
            "restricted": restricted, "restricted_cells": restricted_cells,
            "certified": restricted >= cap, "lo": lo, "hi": hi}


# ------------------------------------------ Theorem 4: cycle contraction

def residue_run(a, b, p, mode="single", e=2, variant="literal"):
    """Modulo-period contraction DP of Theorem 4.

    A must be p-periodic (only a[:p] is read).  States (flag, i mod p)
    per column j of B, storing Pareto-optimal (tilde_c, ell) pairs where
    tilde_c = cost - e*(consumed_A - j) and ell = consumed_A letters.
    Transitions (adjusted costs): diagonal +4*[a_r != b_j], insertion
    +(min extension + e) per letter (opening relaxed away), deletion
    jump of d in 1..p letters.

    variant="literal" (default): every short jump pays 6+(2-e)d and long
    jumps (dual, e=1) pay 24 unless flag is set; any deletion jump sets
    flag=1.  This is still a valid lower bound: projecting an alignment,
    each deletion run can be shortened by multiples of p letters (same
    residue, same diagonal letters by periodicity) until it fits one
    jump, so no run is charged more than its true adjusted cost.
    variant="waiver": the first deletion jump pays its opening and later
    jumps pay only slope.  Also a valid lower bound, but strictly weaker
    in practice (free deletion cycles let ell drift far from n).

    Returns dict(lower, ell, extra, ops, pareto_size) for the best state
    (1, n mod p) at column m (lower = tilde_c + e*(n-m)), or None if
    unreachable.  ops is a reconstructed alignment when extra = n - ell
    >= 0 is divisible by p (marked deletion extended by extra letters);
    otherwise the certificate declines, as in the paper."""
    n, m = len(a), len(b)
    period = a[:p]
    assert all(a[i] == period[i % p] for i in range(n)), "A not p-periodic"
    min_ext = min(ext for _, ext in gap_pieces(mode))
    ins_charge = min_ext + e
    ell_cap = n + p  # ell saturates here; see add()/transitions
    nodes = [None]  # node id -> (parent_id, op, d, marked)

    def add(states, key, c, ell, parent, op, d, marked):
        # ell saturates at ell_cap (a further relaxation: residue still
        # advances), so a high-ell candidate can always mimic future
        # steps and Pareto dominance (<= cost, >= ell) is sound for the
        # lower bound.  Reconstruction is searched separately with exact
        # ell, since free deletion cycles would otherwise crowd out the
        # reconstructible candidate.
        ell = min(ell, ell_cap)
        lst = states.get(key)
        if lst:
            for c0, e0, _ in lst:
                if c0 <= c and e0 >= ell:
                    return False
            lst = [(c0, e0, nd) for c0, e0, nd in lst
                   if not (c <= c0 and ell >= e0)]
        else:
            lst = []
        nodes.append((parent, op, d, marked))
        lst.append((c, ell, len(nodes) - 1))
        states[key] = lst
        return True

    def deletion_jumps(flag):
        if variant == "waiver":
            opts = [(0 if flag else 6, 2 - e)]
            if mode == "dual" and e == 1:
                opts.append((0 if flag else 24, 0))
            return opts
        opts = [(6, 2 - e)]
        if mode == "dual" and e == 1:
            opts.append((0 if flag else 24, 0))
        return opts

    layer = {(0, 0): [(0, 0, 0)]}
    for j in range(m + 1):
        # deletion closure within column j
        queue = list(layer.items())
        while queue:
            (flag, r), lst = queue.pop()
            for c, ell, nd in list(lst):
                for opening, slope in deletion_jumps(flag):
                    for d in range(1, p + 1):
                        key = (1, (r + d) % p)
                        if add(layer, key, c + opening + slope * d, ell + d,
                               nd, "D", d, not flag):
                            queue.append((key, layer[key]))
        if j == m:
            break
        nxt = {}
        for (flag, r), lst in layer.items():
            for c, ell, nd in lst:
                add(nxt, (flag, (r + 1) % p),
                    c + (0 if period[r] == b[j] else X), ell + 1,
                    nd, "M", 1, False)
                add(nxt, (flag, r), c + ins_charge, ell, nd, "I", 1, False)
        layer = nxt
        if not layer:
            return None
    finals = layer.get((1, n % p), [])
    if not finals:
        return None

    def recon_ok(ell):
        extra = n - ell
        return extra >= 0 and extra % p == 0

    tilde, ell, nd = sorted(finals,
                            key=lambda t: (t[0], not recon_ok(t[1]), -t[1]))[0]
    lower = tilde + e * (n - m)
    recon = None
    if n <= 160:
        recon = _exact_ell_recon(a, b, p, mode, e, variant, tilde, lower)
    return {"lower": lower, "ell": ell, "extra": n - ell, "ops": recon,
            "pareto_size": len(finals)}


def _exact_ell_recon(a, b, p, mode, e, variant, target_tilde, lower):
    """Search a residue path consuming ell = n - k*p A-letters with
    adjusted cost target_tilde; extend its marked deletion by extra =
    n - ell and return validated ops, or None.  Exact-ell states
    (flag, r, ell) -> (tilde_c, node); no saturation, no Pareto
    crowding."""
    n, m = len(a), len(b)
    period = a[:p]
    min_ext = min(ext for _, ext in gap_pieces(mode))
    ins_charge = min_ext + e
    nodes = [None]

    def jumps(flag):
        if variant == "waiver":
            opts = [(0 if flag else 6, 2 - e)]
            if mode == "dual" and e == 1:
                opts.append((0 if flag else 24, 0))
            return opts
        opts = [(6, 2 - e)]
        if mode == "dual" and e == 1:
            opts.append((0 if flag else 24, 0))
        return opts

    layer = {(0, 0, 0): (0, 0)}
    for j in range(m + 1):
        queue = list(layer.items())
        while queue:
            (flag, r, ell), (c, nd) = queue.pop()
            if layer.get((flag, r, ell)) != (c, nd):
                continue
            for opening, slope in jumps(flag):
                for d in range(1, p + 1):
                    if ell + d > n:
                        continue
                    key = (1, (r + d) % p, ell + d)
                    val = c + opening + slope * d
                    if val < layer.get(key, (INF,))[0]:
                        nodes.append((nd, "D", d, not flag))
                        layer[key] = (val, len(nodes) - 1)
                        queue.append((key, layer[key]))
        if j == m:
            break
        nxt = {}
        for (flag, r, ell), (c, nd) in layer.items():
            if ell + 1 <= n:
                key = (flag, (r + 1) % p, ell + 1)
                val = c + (0 if period[r] == b[j] else X)
                if val < nxt.get(key, (INF,))[0]:
                    nodes.append((nd, "M", 1, False))
                    nxt[key] = (val, len(nodes) - 1)
            key = (flag, r, ell)
            val = c + ins_charge
            if val < nxt.get(key, (INF,))[0]:
                nodes.append((nd, "I", 1, False))
                nxt[key] = (val, len(nodes) - 1)
        layer = nxt
        if not layer:
            return None
    # ell may be n - k*p: extend the marked deletion by extra = n - ell
    for ell in range(n, -1, -p):
        hit = layer.get((1, n % p, ell))
        if hit is None or hit[0] != target_tilde:
            continue
        steps, nd = [], hit[1]
        while nd != 0:
            parent, op, d, marked = nodes[nd]
            steps.append((op, d, marked))
            nd = parent
        steps.reverse()
        extra = n - ell
        pieces, extended = [], False
        for op, d, marked in steps:
            if op == "D" and marked and not extended:
                pieces.append("D" * (d + extra))
                extended = True
            else:
                pieces.append(op * d)
        if not extended and extra:
            continue
        cand = "".join(pieces)
        try:
            if ops_cost(cand, a, b, mode) == lower:
                return cand
        except ValueError:
            continue
    return None


def cycle_align(a, b, p, mode="single", variant="literal"):
    """Theorem 4 combination: single -> run(2); dual -> run(1) for class L
    (some second-regime deletion) and run(2) for class S, skipping run(2)
    when lower(1) < 2(n-m)+6.  Returns dict(lower, ops, trials)."""
    n, m = len(a), len(b)
    if n <= m:
        # Theorem 4 assumes n > m: otherwise an optimal alignment may
        # contain no deletion at all and the flag=1 final state would
        # overcharge.  Decline, as the paper's kernel does.
        return {"lower": None, "ops": None, "trials": []}
    if mode == "single":
        res = residue_run(a, b, p, mode, e=2, variant=variant)
        return {"lower": res["lower"] if res else None,
                "ops": res["ops"] if res else None, "trials": ["run(2)"]}
    l = residue_run(a, b, p, mode, e=1, variant=variant)
    trials = ["run(1)"]
    if l is not None and l["lower"] < 2 * (n - m) + 6:
        return {"lower": l["lower"], "ops": l["ops"], "trials": trials}
    s = residue_run(a, b, p, mode, e=2, variant=variant)
    trials.append("run(2)")
    cands = [r for r in (l, s) if r is not None]
    if not cands:
        return {"lower": None, "ops": None, "trials": trials}
    best = min(cands, key=lambda r: r["lower"])
    return {"lower": best["lower"], "ops": best["ops"], "trials": trials}


# ------------------------------------------------ Theorem 5: portfolio

def fallback_needed(probe, b_cost, f_cost, eps):
    """Theorem 5(a): saving D needed for P + b - D <= (1+eps) f."""
    return probe + (b_cost - f_cost) - eps * f_cost


def round_robin_worst(k, b):
    """Theorem 5(b) adversary: after kb-1 steps of any deterministic
    scheduler some engine got <= b-1 steps; round-robin achieves ratio k.
    Simulates round-robin against costs (b, >kb, ..., >kb) with the fast
    engine placed last in the rotation.  Returns (total_work, ratio)."""
    costs = [k * b + 1] * (k - 1) + [b]
    done = [0] * k
    work = 0
    while True:
        for eng in range(k):
            work += 1
            done[eng] += 1
            if done[eng] >= costs[eng]:
                return work, Fraction(work, b)


# ------------------------------------------------------------ generators

BASES = "ACGT"


def random_seq(rng, n):
    return "".join(rng.choice(BASES) for _ in range(n))


def mutate(rng, a, divergence, indel_share=Fraction(1, 3)):
    """Copy of a with per-base edits: substitution or indel, total rate
    about `divergence` (Fraction)."""
    out = []
    for ch in a:
        u = rng.random()
        if u < float(divergence):
            if rng.random() < float(indel_share):
                if rng.random() < 0.5:
                    continue  # deletion
                out.append(rng.choice(BASES))  # insertion before ch
                out.append(ch)
            else:
                out.append(rng.choice([c for c in BASES if c != ch]))
        else:
            out.append(ch)
    return "".join(out)


def tandem_pair(rng, period_len, copies_a, copies_b, flank=30, mut=0.0):
    period = random_seq(rng, period_len)
    left, right = random_seq(rng, flank), random_seq(rng, flank)
    a = left + period * copies_a + right
    b = left + period * copies_b + right
    if mut:
        b = mutate(rng, b, Fraction(mut).limit_denominator(1000))
    return a, b


def opposing_indel_pair(rng, flank=40, run=40, ins=25, dele=25):
    """A and B share a displaced exact run: B has an insertion before the
    run and A a deletion-equivalent after it (structural-variant shape)."""
    left = random_seq(rng, flank)
    shared = random_seq(rng, run)
    right = random_seq(rng, flank)
    a = left + shared + random_seq(rng, dele) + right
    b = left + random_seq(rng, ins) + shared + right
    return a, b


# --------------------------------------------------------------- metrics

def h_table(a, b, mode="single"):
    """Full H table (closed-state costs) as {(i, j): cost}."""
    _, _, _, H = gotoh(a, b, mode, return_h=True)
    return {(i, j): H[i][j] for i in range(len(a) + 1)
            for j in range(len(b) + 1)}


def wfa_volume(a, b, mode="single"):
    """Cells with H <= s (optimal cost): a proxy for wavefront volume
    O(n s) vs the full (n+1)(m+1) grid."""
    H = h_table(a, b, mode)
    s = H[(len(a), len(b))]
    return sum(1 for v in H.values() if v <= s), s


def antidiagonal_spread(a, b, mode="single"):
    """Max over antidiagonals t=i+j of (max H - min H): the dynamic spread
    the paper's 8-bit residue sweep must keep below its wrap guard."""
    H = h_table(a, b, mode)
    by_t = {}
    for (i, j), v in H.items():
        by_t.setdefault(i + j, []).append(v)
    return max(max(v) - min(v) for v in by_t.values())


def antidiagonal_spread_band(a, b, radius=7, mode="single"):
    """Antidiagonal H spread restricted to lanes within `radius` of the
    straight guide: the quantity a moving-center sweep actually sees."""
    H = h_table(a, b, mode)
    n, m = len(a), len(b)
    by_t = {}
    for (i, j), v in H.items():
        if abs((i - j) - guide_offset(i, j, n, m)) <= radius:
            by_t.setdefault(i + j, []).append(v)
    return max(max(v) - min(v) for v in by_t.values())


def gap_runs(ops):
    """Lengths of maximal D/I runs in an ops string."""
    runs, cur = [], 0
    prev = None
    for op in ops:
        if op in "DI" and op == prev:
            cur += 1
        elif op in "DI":
            if cur:
                runs.append(cur)
            prev, cur = op, 1
        else:
            if cur:
                runs.append(cur)
            prev, cur = None, 0
    if cur:
        runs.append(cur)
    return runs
