#!/usr/bin/env python3
"""Unit tests for pile.py — run: python3 -m unittest test_pile -v"""

import math
import unittest

import pile


class TestSyntheticCurve(unittest.TestCase):
    def test_shape_and_max(self):
        pts = pile.synthetic_curve()
        self.assertEqual(len(pts), 13)
        self.assertEqual(pts[0], (0.0, 0.0))
        self.assertEqual(pts[-1][0], 3000.0)
        self.assertAlmostEqual(pts[-1][1], 36.00, places=2)

    def test_monotonic(self):
        pts = pile.synthetic_curve()
        self.assertTrue(all(b[1] > a[1] for a, b in zip(pts, pts[1:])))


class TestChin(unittest.TestCase):
    def test_recovers_known_ultimate_exact_hyperbola(self):
        # exact (unrounded) hyperbola with b = 1/3600 -> ultimate 3600 kN
        a, b = 0.002, 1.0 / 3600.0
        pts = [(q, a * q / (1 - b * q)) for q in range(250, 3001, 250)]
        chin = pile.chin_kondner(pts)
        self.assertAlmostEqual(chin["ultimate"], 3600.0, delta=1.0)
        self.assertAlmostEqual(chin["r2"], 1.0, places=9)

    def test_rounded_synthetic_near_3600(self):
        chin = pile.chin_kondner(pile.synthetic_curve())
        self.assertAlmostEqual(chin["ultimate"], 3600.4, delta=2.0)
        self.assertAlmostEqual(chin["extrapolation"], 1.20, delta=0.01)

    def test_too_few_points(self):
        self.assertIsNone(pile.chin_kondner([(0, 0), (100, 1.0)]))


class TestDavisson(unittest.TestCase):
    def test_offset_formula(self):
        # at Q=0 the offset is 3.8 + D/120 = 3.8 + 5.0 = 8.8 mm for D=600
        self.assertAlmostEqual(
            pile.davisson_offset_settlement(0, 600, 18, 25), 8.8, places=9)

    def test_intersection_default(self):
        q = pile.davisson(pile.synthetic_curve(), 600, 18, 25)
        self.assertAlmostEqual(q, 2419.8, delta=2.0)

    def test_no_intersection_when_stopped_early(self):
        sub = pile.truncate_curve(pile.synthetic_curve(), 0.65)
        self.assertIsNone(pile.davisson(sub, 600, 18, 25))

    def test_longer_pile_raises_davisson_load(self):
        pts = pile.synthetic_curve()
        self.assertGreater(pile.davisson(pts, 600, 24, 25),
                           pile.davisson(pts, 600, 12, 25))


class TestDeBeer(unittest.TestCase):
    def test_bilinear_loglog_yield_recovered(self):
        # two exact lines in log10(Q)-log10(s) meeting at Q=1000, s=5
        pts = []
        for q in [100, 200, 400, 700, 1000, 1400, 2000, 3000, 4000]:
            if q <= 1000:
                s = 5.0 * (q / 1000.0) ** 1.0
            else:
                s = 5.0 * (q / 1000.0) ** 3.0
            pts.append((float(q), s))
        db = pile.de_beer(pts)
        self.assertIsNotNone(db)
        self.assertAlmostEqual(db["yield_load"], 1000.0, delta=60.0)

    def test_default_curve_yield(self):
        db = pile.de_beer(pile.synthetic_curve())
        self.assertAlmostEqual(db["yield_load"], 1866.4, delta=5.0)

    def test_too_few_points(self):
        self.assertIsNone(pile.de_beer([(100, 1), (200, 2), (300, 3)]))


class TestSettlementCriteria(unittest.TestCase):
    def test_interpolation_exact_point(self):
        self.assertEqual(
            pile.load_at_settlement(pile.synthetic_curve(), 12.0), 2250.0)

    def test_interpolation_between_points(self):
        q = pile.load_at_settlement([(0, 0), (1000, 10), (2000, 30)], 20.0)
        self.assertEqual(q, 1500.0)

    def test_outside_record_returns_none(self):
        self.assertIsNone(
            pile.load_at_settlement(pile.synthetic_curve(), 99.0))

    def test_10pct_extrapolated_by_default(self):
        q, extra = pile.load_at_10pct_diameter(pile.synthetic_curve(), 600)
        self.assertTrue(extra)  # 60 mm not reached (max 36 mm)
        self.assertAlmostEqual(q, 3214.5, delta=5.0)

    def test_10pct_interpolated_when_reached(self):
        pts = pile.synthetic_curve(a=0.004)  # soft toe reaches 72 mm
        q, extra = pile.load_at_10pct_diameter(pts, 600)
        self.assertFalse(extra)
        self.assertAlmostEqual(q, 2881.9, delta=5.0)


class TestAllowableAndQuality(unittest.TestCase):
    def test_allowable_governed_by_de_beer(self):
        r = pile.analyse()
        self.assertEqual(r["governing"], "de_beer")
        self.assertAlmostEqual(r["allowable"], 933.2, delta=2.0)
        self.assertAlmostEqual(r["margin"], -266.8, delta=2.0)

    def test_quality_checks_flag_extrapolation(self):
        sub = pile.truncate_curve(pile.synthetic_curve(), 0.50)
        checks = pile.quality_checks(sub, 600, pile.chin_kondner(sub))
        self.assertFalse(checks[-1][1])  # ratio 2.41x > 1.5x warning

    def test_quality_checks_clean_full_test(self):
        pts = pile.synthetic_curve()
        checks = pile.quality_checks(pts, 600, pile.chin_kondner(pts))
        self.assertTrue(all(ok for _, ok in checks))


class TestEarlyStop(unittest.TestCase):
    def test_truncation_max_loads(self):
        pts = pile.synthetic_curve()
        self.assertEqual(max(q for q, _ in pile.truncate_curve(pts, 0.50)),
                         1500.0)
        self.assertEqual(max(q for q, _ in pile.truncate_curve(pts, 0.65)),
                         1750.0)
        self.assertEqual(max(q for q, _ in pile.truncate_curve(pts, 0.80)),
                         2250.0)

    def test_extrapolation_grows_as_test_shortens(self):
        rows = pile.analyse()["early"]
        ratios = [r["extrapolation"] for r in rows]
        self.assertTrue(ratios[0] > ratios[1] > ratios[2] > 1.2)

    def test_mc_band_widens_as_test_shortens(self):
        rows = pile.analyse()["early"]
        widths = [r["chin_p90"] - r["chin_p10"] for r in rows]
        self.assertTrue(widths[0] > widths[1] > widths[2])

    def test_davisson_absent_at_all_early_stops(self):
        for row in pile.analyse()["early"]:
            self.assertIsNone(row["davisson"])


class TestMonteCarlo(unittest.TestCase):
    def test_seed_reproducible(self):
        pts = pile.synthetic_curve()
        a = pile.monte_carlo(pts, 600, 18, 25, 2.0, 1200, 3.0)
        b = pile.monte_carlo(pts, 600, 18, 25, 2.0, 1200, 3.0)
        self.assertEqual(a["chin_mean"], b["chin_mean"])
        self.assertEqual(a["p_pass"], b["p_pass"])

    def test_parity_constants_default(self):
        # constants the JavaScript demo must reproduce (same seed/algorithm)
        mc = pile.analyse()["mc"]
        self.assertAlmostEqual(mc["chin_mean"], 3596.90, delta=1.0)
        self.assertAlmostEqual(mc["chin_p10"], 3533.34, delta=2.0)
        self.assertAlmostEqual(mc["chin_p90"], 3665.58, delta=2.0)
        self.assertAlmostEqual(mc["p_pass"], 0.0075, delta=0.0001)

    def test_zero_noise_recovers_deterministic(self):
        pts = pile.synthetic_curve()
        mc = pile.monte_carlo(pts, 600, 18, 25, 2.0, 1200, 0.0)
        # only the 0.1 mm gauge floor remains, so spread stays small
        self.assertLess(mc["chin_sd"], 60.0)
        self.assertAlmostEqual(mc["chin_mean"], 3600.0, delta=25.0)

    def test_rng_range_and_repeatability(self):
        r1, r2 = pile.Mulberry32(42), pile.Mulberry32(42)
        vals1 = [r1.next() for _ in range(100)]
        self.assertEqual(vals1, [r2.next() for _ in range(100)])
        self.assertTrue(all(0.0 <= v < 1.0 for v in vals1))


class TestSensitivityAndScenarios(unittest.TestCase):
    def test_fs_sensitivity_direction(self):
        rows = {r["key"]: r for r in pile.analyse()["sensitivity"]}
        self.assertGreater(rows["fs"]["low_allowable"],
                           rows["fs"]["high_allowable"])

    def test_soft_toe_lowers_davisson(self):
        soft = pile.analyse("soft")["methods"]["davisson"]
        stiff = pile.analyse("stiff")["methods"]["davisson"]
        self.assertLess(soft, stiff)

    def test_stopped_scenario_has_no_davisson(self):
        self.assertIsNone(pile.analyse("stopped")["methods"]["davisson"])


if __name__ == "__main__":
    unittest.main()
