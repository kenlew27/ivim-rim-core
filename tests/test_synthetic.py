"""Deterministic numerical controls using independent, invented inputs only."""
import unittest
import synthetic as s
import numpy as np
from itertools import product


class IndependentTests(unittest.TestCase):
    def test_noiseless_fit_and_region_boundary(self):
        for mask, width, gap in product(s.masks().values(), s.WIDTHS, s.GAPS):
            rim, truth, y = s.phantom(mask, width, gap)
            self.assertAlmostEqual(truth[rim].mean()-truth[~rim].mean(), gap/1000)
            np.testing.assert_allclose(s.fit(y), truth, rtol=0, atol=1e-14)
            control = s.smooth(truth[None], mask, rim, True)
            np.testing.assert_allclose(control[0], truth, atol=1e-14, rtol=0)
            ordinary = s.smooth(truth[None], mask, rim, False)
            self.assertGreater(s.errors(ordinary, truth, rim)["absolute"][0], 0)
            flat = np.full_like(ordinary, .023)
            np.testing.assert_allclose(s.smooth(flat, mask, rim, False), flat)

    def test_profile_vs_explicit_residual(self):
        # Independent direct minimization using the full vector of residuals.
        test = np.random.default_rng(913).uniform(.3, 1.1, (4, len(s.B)))
        for y, estimate in zip(test, s.fit(test)):
            scores = []
            for dt, ds in zip(s.DT.flat, s.DS.flat):
                slow, fast = np.exp(-s.B*dt), np.exp(-s.B*ds)
                diff = fast-slow
                f = np.clip(np.dot(diff, y-slow)/np.dot(diff, diff), .04, .40)
                scores.append((np.linalg.norm(y-(1-f)*slow-f*fast), ds))
            self.assertEqual(estimate, min(scores)[1])

    def test_fixed_draws_and_units(self):
        rows = s.experiment(draws=1)
        self.assertEqual(rows, s.experiment(draws=1))
        for row in rows:
            for when in ("before", "after"):
                self.assertAlmostEqual(row["percent_"+when], 100*row["absolute_"+when]/row["gap"])
            self.assertEqual(row["both"], int(row["voxel_after"] < row["voxel_before"]
                                              and row["percent_after"] > row["percent_before"]))
