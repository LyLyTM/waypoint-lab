"""Benchmarks for waypoint-lab: 15 tables, exact arithmetic, seeded."""

import itertools
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import random
import time
from fractions import Fraction

from waypoint_lab.core import (
    antidiagonal_spread, antidiagonal_spread_band, band_certificate, brute_cost, certified_anchors,
    crossover_length, cycle_align, displaced_runs, fallback_needed,
    gap_cost, gap_runs, gate_alpha, gotoh, mutate, opposing_indel_pair,
    pilot_cost, plateau_certificate, random_seq, round_robin_worst,
    split_solve, tandem_pair, tile_credit, waypoint_anchors,
    waypoint_setup, wfa_volume, witness_bound_slack,
)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def table(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()
    rng = random.Random(20261221)

    table("1. Scoring: crossover, subadditivity, half-scaling")
    print(f"dual crossover L = {crossover_length()} "
          f"(G_single=G_dual={gap_cost(18, 'dual')}); "
          f"L=30: single {gap_cost(30, 'single')} dual {gap_cost(30, 'dual')}; "
          f"L=60: single {gap_cost(60, 'single')} dual {gap_cost(60, 'dual')}")
    viol = sum(1 for mode in ("single", "dual") for l1 in range(60)
               for l2 in range(60)
               if gap_cost(l1 + l2, mode) > gap_cost(l1, mode) + gap_cost(l2, mode))
    print(f"subadditivity violations (l1,l2<60, both modes): {viol}")
    print(f"single penalties all even (half-scaling): "
          f"{all(gap_cost(L, 'single') % 2 == 0 for L in range(200))}")

    table("2. Gotoh vs brute-force path enumeration (binary alphabet)")
    seqs = ["".join(t) for n in range(6) for t in itertools.product("AC", repeat=n)]
    for mode in ("single", "dual"):
        bad = paths = 0
        for a in seqs:
            for b in seqs:
                bc, cnt = brute_cost(a, b, mode)
                paths += cnt
                bad += gotoh(a, b, mode)[0] != bc
        print(f"{mode}: {len(seqs)**2} pairs, mismatches {bad}, "
              f"paths enumerated {paths}")

    table("3. Theorem 1 waypoint cuts: K x divergence (n=120, 25 pairs)")
    for div in (Fraction(1, 100), Fraction(1, 20), Fraction(3, 20)):
        for K in (2, 3, 4, 6, 8):
            cert_pairs, certs, cell_frac, anchors = 0, [], [], []
            for _ in range(25):
                a = random_seq(rng, 120)
                b = mutate(rng, a, div)
                setup = waypoint_setup(a, b, K)
                cs = certified_anchors(setup)
                verts = [setup["verts"][0]] + [setup["verts"][h] for h in cs] \
                    + [setup["verts"][-1]]
                _, cells = split_solve(a, b, verts)
                cert_pairs += bool(cs)
                certs.append(len(cs))
                anchors.append(len(setup["info"]["anchors"]))
                cell_frac.append(Fraction(cells, (len(a) + 1) * (len(b) + 1)))
            print(f"div={float(div):.2f} K={K}: pairs with certified cut "
                  f"{cert_pairs}/25, mean anchors {mean(anchors):.1f}, "
                  f"mean certified {mean(certs):.1f}, "
                  f"mean split/full cells {float(mean(cell_frac)):.3f}")

    table("4. Theorem 1 ablations: slack, directional pricing, pilot quality")
    for label, kwargs, slack in [
            ("paper (slack 4, directional, exact pilot)", {}, 4),
            ("slack 0", {}, 0),
            ("slack -4", {}, -4),
            ("slack -20", {}, -20),
            ("no directional pricing", {"directional": False}, 4),
            ("diag pilot", {"pilot": "diag"}, 4),
            ("exact pilot +8/segment", {"pilot_inflate": 8}, 4)]:
        cert_pairs, subopt, certs = 0, 0, []
        for _ in range(40):
            a = random_seq(rng, 90)
            b = mutate(rng, a, Fraction(1, 10))
            setup = waypoint_setup(a, b, 4, **kwargs)
            cs = certified_anchors(setup, slack)
            if cs:
                cert_pairs += 1
                verts = [setup["verts"][0]] + [setup["verts"][h] for h in cs] \
                    + [setup["verts"][-1]]
                subopt += split_solve(a, b, verts)[0] != gotoh(a, b)[0]
            certs.append(len(cs))
        print(f"{label}: pairs with cut {cert_pairs}/40, mean certified "
              f"{mean(certs):.2f}, split suboptimal {subopt}")

    table("5. Anchor selection: greedy vs longest monotone subsequence")
    for K in (2, 3, 4):
        g, lis, cert_g, cert_l = [], [], [], []
        for _ in range(40):
            a = random_seq(rng, 120)
            b = mutate(rng, a, Fraction(1, 20))
            g.append(len(waypoint_anchors(a, b, K, "greedy")["anchors"]))
            lis.append(len(waypoint_anchors(a, b, K, "lis")["anchors"]))
            cert_g.append(len(certified_anchors(waypoint_setup(a, b, K))))
            cert_l.append(len(certified_anchors(
                waypoint_setup(a, b, K, select="lis"))))
        print(f"K={K}: anchors greedy {mean(g):.1f} vs LIS {mean(lis):.1f}; "
              f"certified greedy {mean(cert_g):.2f} vs LIS {mean(cert_l):.2f}")

    table("6. Witness charging bound eq. (4): slack distribution")
    for mode in ("single", "dual"):
        slacks = []
        for _ in range(40):
            a = random_seq(rng, 48)
            b = mutate(rng, a, Fraction(1, 5))
            slacks.append(witness_bound_slack(a, b, 3, mode))
        print(f"{mode}: min slack {min(slacks)}, mean {mean(slacks):.1f}, "
              f"tight (=0) {sum(1 for s in slacks if s == 0)}/40")

    table("7. Theorem 2 gate guards (6) and slope alpha (7)")
    for mode in ("single", "dual"):
        for w in (1, 2):
            row = []
            for k in range(1, 13):
                alpha = gate_alpha(k, w, mode)
                row.append(f"k{k}:{'--' if alpha is None else alpha}")
            print(f"{mode} w={w}: " + " ".join(row))

    table("8. Band frontier certificate vs band exactness (n=80, div=10%)")
    for radius in (2, 4, 7, 10, 16, 24):
        cert = exact = 0
        fracs = []
        for _ in range(25):
            a = random_seq(rng, 80)
            b = mutate(rng, a, Fraction(1, 10))
            res = band_certificate(a, b, radius)
            cert += res["certified"]
            exact += res["cost"] == gotoh(a, b)[0]
            fracs.append(Fraction(res["cells"], (len(a) + 1) * (len(b) + 1)))
        print(f"radius {radius}: certified {cert}/25, band already exact "
              f"{exact}/25, mean cells/full {float(mean(fracs)):.3f}")

    table("9. Tile credit cap: tandem repeat vs random")
    for label, (a, b) in [("tandem p=7", tandem_pair(rng, 7, 20, 19, flank=0)),
                          ("random", (random_seq(rng, 140), random_seq(rng, 140)))]:
        credits = tile_credit(a, b, tile=16, k=4, w=2)
        cap = 2 * 4 * 2 * 16
        capped = sum(1 for c in credits.values() if c == cap)
        print(f"{label}: tiles {len(credits)}, at cap {capped}, "
              f"mean credit {mean(list(credits.values())):.1f} (cap {cap})")

    table("10. Theorem 3 displaced-run split: opposing indels")
    for ins, dele in [(25, 25), (10, 40), (40, 10), (60, 60)]:
        cert, fracs, gaps = 0, [], []
        for _ in range(25):
            a, b = opposing_indel_pair(rng, 40, 40, ins, dele)
            d, s, e = displaced_runs(a, b, 10)[0]
            res = plateau_certificate(a, b, d, s, e)
            cert += res["certified"]
            fracs.append(Fraction(res["split_cells"],
                                  (len(a) + 1) * (len(b) + 1)))
            gaps.append(res["restricted"] - res["cap"])
        print(f"ins={ins} del={dele}: certified {cert}/25, "
              f"split/full cells {float(mean(fracs)):.3f}, "
              f"mean restricted-cap {mean(gaps):.1f}")

    table("11. Theorem 4 cycle contraction: literal vs waiver charges")
    for mode in ("single", "dual"):
        for variant in ("literal", "waiver"):
            gaps, recon, tot = [], 0, 0
            for _ in range(60):
                p = rng.randint(1, 6)
                period = random_seq(rng, p)
                n, m = rng.randint(35, 60), rng.randint(20, 34)
                a = (period * 30)[:n]
                b = mutate(rng, (period * 30)[:m], Fraction(1, 10))
                if len(b) >= len(a):
                    continue
                res = cycle_align(a, b, p, mode, variant)
                gaps.append(gotoh(a, b, mode)[0] - res["lower"])
                recon += res["ops"] is not None
                tot += 1
            print(f"{mode} {variant}: mean opt-lower {mean(gaps):.2f}, "
                  f"max {max(gaps)}, reconstructed {recon}/{tot}")

    table("12. Cycle: exact tandem, dual trial skipping")
    for p, copies in [(3, 20), (7, 10), (1, 50), (12, 8)]:
        period = random_seq(rng, p)
        a, b = period * copies, period * (copies - 2)
        for mode in ("single", "dual"):
            res = cycle_align(a, b, p, mode)
            print(f"p={p} copies {copies}->{copies-2} {mode}: lower "
                  f"{res['lower']} opt {gotoh(a, b, mode)[0]} "
                  f"trials {res['trials']} recon {res['ops'] is not None}")
    skip = 0
    for _ in range(60):
        p = rng.randint(1, 6)
        period = random_seq(rng, p)
        a = (period * 30)[:rng.randint(40, 60)]
        b = mutate(rng, (period * 30)[:rng.randint(20, 30)], Fraction(1, 10))
        if len(b) < len(a):
            skip += cycle_align(a, b, p, "dual")["trials"] == ["run(1)"]
    print(f"dual run(2) skipped by lower(1) < 2(n-m)+6: {skip}/60")

    table("13. Structured regimes (paper loss ledger): certificates decline")
    regimes = []
    for _ in range(10):
        regimes.append(("tandem island", tandem_pair(rng, 7, 30, 26, flank=40)))
    for _ in range(10):
        a = random_seq(rng, 240)
        b = mutate(rng, a[:120], Fraction(1, 50)) + \
            mutate(rng, a[120:], Fraction(1, 4))
        regimes.append(("mixed divergence", (a, b)))
    for _ in range(10):
        a = random_seq(rng, 240)
        b = a[:80] + random_seq(rng, 90) + a[80:160] + a[220:]
        regimes.append(("skewed indels", (a, b)))
    for _ in range(10):
        a = random_seq(rng, 240)
        regimes.append(("plain 5%", (a, mutate(rng, a, Fraction(1, 20)))))
    from collections import defaultdict
    agg = defaultdict(list)
    for label, (a, b) in regimes:
        setup = waypoint_setup(a, b, 6)
        cs = certified_anchors(setup)
        verts = [setup["verts"][0]] + [setup["verts"][h] for h in cs] \
            + [setup["verts"][-1]]
        _, cells = split_solve(a, b, verts)
        agg[label].append((bool(cs), Fraction(cells, (len(a) + 1) * (len(b) + 1)),
                           len(setup["info"]["unique"])))
    for label, rows in agg.items():
        print(f"{label}: pairs with certified cut "
              f"{sum(r[0] for r in rows)}/{len(rows)}, mean split/full cells "
              f"{float(mean([r[1] for r in rows])):.3f}, "
              f"mean unique anchors {mean([r[2] for r in rows]):.1f}")

    table("14. Wavefront volume O(ns) proxy and 8-bit residue spread")
    for n in (100, 200, 400):
        for div in (Fraction(1, 100), Fraction(1, 20), Fraction(3, 20)):
            fracs, spreads, scores = [], [], []
            for _ in range(5):
                a = random_seq(rng, n)
                b = mutate(rng, a, div)
                vol, s = wfa_volume(a, b)
                fracs.append(Fraction(vol, (n + 1) * (len(b) + 1)))
                spreads.append(antidiagonal_spread_band(a, b, 7))
                scores.append(s)
            print(f"n={n} div={float(div):.2f}: mean s {mean(scores):.0f}, "
                  f"volume/full {float(mean(fracs)):.3f}, "
                  f"max in-band (r=7) antidiagonal spread {max(spreads)} "
                  f"(8-bit guard 256: {'EXCEEDED' if max(spreads) >= 256 else 'ok'})")

    table("15. Theorem 5 portfolio + dual-affine gap-run savings")
    for k in (1, 2, 3, 5):
        work, ratio = round_robin_worst(k, 100)
        print(f"k={k} engines: round-robin worst work {work} vs fastest 100, "
              f"ratio {ratio}")
    print(f"fallback: probe P=50, b=f=1000, eps=0 -> saving needed "
          f"{fallback_needed(50, 1000, 1000, Fraction(0))} "
          f"(complete restart D=0 always loses)")
    for L in (5, 18, 30, 60, 120):
        savings = []
        for _ in range(10):
            a = random_seq(rng, 120)
            b = a[:60] + random_seq(rng, L) + a[60:]
            savings.append(gotoh(a, b, "single")[0] - gotoh(a, b, "dual")[0])
        print(f"insertion L={L}: mean single-dual saving {mean(savings):.1f}")
    runs = []
    for _ in range(30):
        a = random_seq(rng, 200)
        b = mutate(rng, a, Fraction(3, 20), indel_share=Fraction(2, 3))
        runs += gap_runs(gotoh(a, b, "dual")[1])
    long_runs = sum(1 for r in runs if r >= 18)
    print(f"dual optimal gap runs at 15% div: {len(runs)} runs, "
          f"mean length {mean(runs):.2f}, >=18 (second piece) {long_runs}")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
