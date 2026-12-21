import itertools
import random
import unittest
from fractions import Fraction

from waypoint_lab.core import (
    X, antidiagonal_spread, band_certificate, brute_cost, certified_anchors,
    crossover_length, cycle_align, displaced_runs, fallback_needed,
    gap_cost, gate_alpha, gotoh, mutate, ops_cost, pilot_cost,
    plateau_certificate, random_seq, round_robin_worst, split_solve,
    suffix_lower_bound, tandem_pair, tile_credit, waypoint_anchors,
    waypoint_setup, wfa_volume, witness_bound_slack,
)


class TestScoring(unittest.TestCase):
    def test_gap_costs(self):
        self.assertEqual(gap_cost(0), 0)
        self.assertEqual(gap_cost(1, "single"), 8)
        self.assertEqual(gap_cost(10, "single"), 26)
        self.assertEqual(gap_cost(10, "dual"), 26)
        self.assertEqual(gap_cost(30, "dual"), 54)

    def test_crossover(self):
        self.assertEqual(crossover_length(), 18)
        self.assertEqual(gap_cost(18, "dual"), 42)
        self.assertLess(gap_cost(19, "dual"), gap_cost(19, "single"))

    def test_subadditive(self):
        for mode in ("single", "dual"):
            for l1 in range(0, 40):
                for l2 in range(0, 40):
                    self.assertLessEqual(gap_cost(l1 + l2, mode),
                                         gap_cost(l1, mode) + gap_cost(l2, mode))

    def test_single_all_even(self):
        for L in range(0, 50):
            self.assertEqual(gap_cost(L, "single") % 2, 0)


class TestGotoh(unittest.TestCase):
    def test_vs_brute_exhaustive_binary(self):
        seqs = ["".join(t) for n in range(6)
                for t in itertools.product("AC", repeat=n)]
        for mode in ("single", "dual"):
            for a in seqs:
                for b in seqs:
                    cost, ops, _ = gotoh(a, b, mode)
                    self.assertEqual(cost, brute_cost(a, b, mode)[0], (a, b, mode))
                    if ops:
                        self.assertEqual(ops_cost(ops, a, b, mode), cost)

    def test_empty(self):
        self.assertEqual(gotoh("", "")[0], 0)
        self.assertEqual(gotoh("ACG", "")[0], gap_cost(3))
        self.assertEqual(gotoh("", "ACG", "dual")[0], gap_cost(3, "dual"))

    def test_identical_zero(self):
        rng = random.Random(7)
        for _ in range(20):
            a = random_seq(rng, 50)
            self.assertEqual(gotoh(a, a)[0], 0)
            self.assertEqual(gotoh(a, a, "dual")[0], 0)

    def test_dual_never_worse(self):
        rng = random.Random(8)
        for _ in range(60):
            a = random_seq(rng, 40)
            b = mutate(rng, a, Fraction(1, 5))
            self.assertLessEqual(gotoh(a, b, "dual")[0], gotoh(a, b, "single")[0])

    def test_pilot_is_upper_bound(self):
        rng = random.Random(9)
        for _ in range(60):
            a, b = random_seq(rng, 30), random_seq(rng, 27)
            for mode in ("single", "dual"):
                self.assertGreaterEqual(pilot_cost(a, b, mode),
                                        gotoh(a, b, mode)[0])


class TestWaypointCuts(unittest.TestCase):
    def test_certified_split_is_optimal(self):
        rng = random.Random(11)
        checked = 0
        for mode in ("single", "dual"):
            for _ in range(60):
                a = random_seq(rng, 70)
                b = mutate(rng, a, Fraction(1, 12))
                setup = waypoint_setup(a, b, 4, mode)
                certs = certified_anchors(setup)
                verts = [setup["verts"][0]] + [setup["verts"][h] for h in certs] \
                    + [setup["verts"][-1]]
                self.assertEqual(split_solve(a, b, verts, mode)[0],
                                 gotoh(a, b, mode)[0])
                checked += bool(certs)
        self.assertGreater(checked, 20)

    def test_witness_bound(self):
        rng = random.Random(12)
        for mode in ("single", "dual"):
            for _ in range(25):
                a = random_seq(rng, 36)
                b = mutate(rng, a, Fraction(1, 5))
                self.assertGreaterEqual(witness_bound_slack(a, b, 3, mode), 0)

    def test_credits_and_potentials_shape(self):
        rng = random.Random(13)
        a = random_seq(rng, 60)
        b = mutate(rng, a, Fraction(1, 20))
        setup = waypoint_setup(a, b, 4)
        self.assertEqual(setup["credits"][0], 0)
        self.assertEqual(len(setup["potentials"]), setup["r"] + 1)
        self.assertEqual(setup["verts"][0], (0, 0))
        self.assertEqual(setup["verts"][-1], (len(a), len(b)))

    def test_lis_at_least_greedy(self):
        rng = random.Random(14)
        for _ in range(40):
            a, b = random_seq(rng, 80), random_seq(rng, 80)
            g = waypoint_anchors(a, b, 3, "greedy")["anchors"]
            lis = waypoint_anchors(a, b, 3, "lis")["anchors"]
            self.assertGreaterEqual(len(lis), len(g))

    def test_tandem_kills_unique_anchors(self):
        rng = random.Random(15)
        a, b = tandem_pair(rng, 7, 30, 29, flank=30)
        info = waypoint_anchors(a, b, 4)
        # almost all disjoint 4-mers of the repeat island occur many times
        self.assertLess(len(info["unique"]), 20)
        self.assertEqual(gotoh(a, b)[0], gap_cost(7))


class TestGatesBand(unittest.TestCase):
    def test_gate_alpha_single(self):
        self.assertEqual(gate_alpha(1, 1, "single"), 0)
        self.assertIsNone(gate_alpha(1, 2, "single"))
        self.assertEqual(gate_alpha(2, 2, "single"), 0)
        self.assertEqual(gate_alpha(8, 2, "single"), 8)
        self.assertEqual(gate_alpha(8, 1, "single"), 28)

    def test_gate_alpha_dual(self):
        self.assertIsNone(gate_alpha(1, 1, "dual"))
        self.assertIsNone(gate_alpha(3, 2, "dual"))
        self.assertEqual(gate_alpha(4, 2, "dual"), 0)
        self.assertEqual(gate_alpha(12, 2, "dual"), 8)
        self.assertEqual(gate_alpha(12, 1, "dual"), 20)

    def test_suffix_lower_bound_sound(self):
        rng = random.Random(16)
        for mode in ("single", "dual"):
            for _ in range(40):
                a, b = random_seq(rng, 24), random_seq(rng, 22)
                i, j = rng.randint(0, 12), rng.randint(0, 12)
                self.assertLessEqual(suffix_lower_bound(a, b, i, j, mode),
                                     gotoh(a[i:], b[j:], mode)[0])

    def test_band_certificate_sound(self):
        rng = random.Random(17)
        certified = 0
        for radius in (2, 5, 10):
            for _ in range(30):
                a = random_seq(rng, 60)
                b = mutate(rng, a, Fraction(1, 10))
                res = band_certificate(a, b, radius)
                if res["certified"]:
                    certified += 1
                    self.assertEqual(res["cost"], gotoh(a, b)[0])
        self.assertGreater(certified, 0)

    def test_tile_credit_cap(self):
        a = "ACGT" * 10
        credits = tile_credit(a, a, tile=8, k=3, w=2)
        self.assertTrue(all(c <= 2 * X * 2 * 8 for c in credits.values()))
        self.assertTrue(any(c == 2 * X * 2 * 8 for c in credits.values()))


class TestPlateau(unittest.TestCase):
    def test_opposing_indel_split(self):
        from waypoint_lab.core import opposing_indel_pair
        rng = random.Random(18)
        for _ in range(15):
            a, b = opposing_indel_pair(rng, 40, 40, 25, 25)
            runs = displaced_runs(a, b, 10)
            self.assertTrue(runs)
            d, s, e = runs[0]
            res = plateau_certificate(a, b, d, s, e)
            self.assertTrue(res["certified"])
            self.assertEqual(res["cap"], gotoh(a, b)[0])
            self.assertLess(res["split_cells"], (len(a) + 1) * (len(b) + 1))

    def test_displaced_run_detection(self):
        a = "TTT" + "ACGTACGTAC" + "GGG"
        b = "TTT" + "AAAAA" + "ACGTACGTAC" + "GGG"
        runs = displaced_runs(a, b, 8)
        self.assertTrue(any(length >= 10 for _, s, e in runs
                            for length in [e - s]))


class TestCycle(unittest.TestCase):
    def test_lower_bound_exhaustive_small(self):
        for mode in ("single", "dual"):
            for variant in ("literal", "waiver"):
                for p, period in [(1, "A"), (2, "AC"), (3, "ACG")]:
                    for n in range(p + 2, 9):
                        a = (period * 10)[:n]
                        for m in range(1, n):
                            for bt in itertools.product("AC", repeat=m):
                                b = "".join(bt)
                                res = cycle_align(a, b, p, mode, variant)
                                opt = gotoh(a, b, mode)[0]
                                self.assertIsNotNone(res["lower"])
                                self.assertLessEqual(res["lower"], opt,
                                                     (a, b, mode, variant))
                                if res["ops"] is not None:
                                    self.assertEqual(
                                        ops_cost(res["ops"], a, b, mode), opt)

    def test_declines_when_not_longer(self):
        self.assertIsNone(cycle_align("AAAA", "AAAA", 1)["lower"])
        self.assertIsNone(cycle_align("ACAC", "ACACAC", 2)["lower"])

    def test_exact_tandem_reconstruction_single(self):
        rng = random.Random(19)
        for p, copies in [(3, 20), (7, 10), (1, 50)]:
            period = random_seq(rng, p)
            a, b = period * copies, period * (copies - 2)
            res = cycle_align(a, b, p, "single")
            self.assertEqual(res["lower"], gotoh(a, b)[0])
            self.assertIsNotNone(res["ops"])

    def test_literal_tighter_than_waiver(self):
        rng = random.Random(20)
        gaps = {"literal": 0, "waiver": 0}
        for _ in range(40):
            p = rng.randint(1, 6)
            period = random_seq(rng, p)
            n, m = rng.randint(30, 55), rng.randint(20, 29)
            a = (period * 30)[:n]
            b = mutate(rng, (period * 30)[:m], Fraction(1, 10))
            opt = gotoh(a, b)[0]
            for variant in gaps:
                gaps[variant] += opt - cycle_align(a, b, p, "single",
                                                    variant)["lower"]
        self.assertLess(gaps["literal"], gaps["waiver"])


class TestPortfolioAndMetrics(unittest.TestCase):
    def test_round_robin_ratio_k(self):
        for k in (1, 2, 3, 5, 8):
            work, ratio = round_robin_worst(k, 10)
            self.assertEqual(ratio, Fraction(k))
            self.assertEqual(work, k * 10)

    def test_fallback_accounting(self):
        # complete restart D=0 with probe P>0 loses to its own fallback
        self.assertGreater(fallback_needed(5, 100, 100, Fraction(0)), 0)
        self.assertEqual(fallback_needed(0, 100, 100, Fraction(0)), 0)

    def test_volume_and_spread(self):
        rng = random.Random(21)
        a = random_seq(rng, 100)
        vol, s = wfa_volume(a, a)
        self.assertEqual(s, 0)
        self.assertLess(vol, 101 * 101)
        b = mutate(rng, a, Fraction(3, 20))
        self.assertGreater(antidiagonal_spread(a, b), 0)


if __name__ == "__main__":
    unittest.main()
