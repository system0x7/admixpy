import unittest

import numpy as np
import pandas as pd

import admixpy as ap
from admixpy._resolution import source_resolution
from test_f2_model import allele_data, SOURCES, REFERENCES
from test_qpadm_regressions import fitting_cache


class ResolutionTests(unittest.TestCase):
    def test_exact_duplicates_preserve_combined_weight(self):
        profiles = np.array([[1., 1.], [1., 1.], [1., 21.]])
        table = source_resolution(list("ABC"), np.array([0., .7, .3]), profiles, np.eye(2), .1)
        pair = table.iloc[0]
        self.assertEqual(pair.status, "prefer sum")
        self.assertEqual(pair.combined_weight, .7)
        self.assertTrue(np.isinf(pair.split_noise))
        self.assertAlmostEqual(pair.sum_noise, .05)
        self.assertTrue(np.isinf(table.iloc[1].sum_noise))

    def test_covariance_and_reference_basis(self):
        profiles = np.array([[1., 0.], [-1., 0.], [0., 20.]])
        cov = np.diag([.16, 1.])
        for transform in (np.eye(2), np.array([[1., 2.], [0., 3.]])):
            row = source_resolution(list("ABC"), np.ones(3)/3, profiles @ transform,
                                    transform.T @ cov @ transform, .1).iloc[0]
            self.assertAlmostEqual(row.split_noise, .2)
            self.assertAlmostEqual(row.sum_noise, .05)
            self.assertEqual(row.status, "prefer sum")

    def test_singular_covariance(self):
        row = source_resolution(list("AB"), np.ones(2)/2, np.eye(2), np.zeros((2, 2)), .1).iloc[0]
        self.assertEqual(row.status, "unavailable")
        self.assertTrue(np.isnan(row.split_noise))

    def test_defaults_and_opt_out(self):
        for fn, data, sources in [(ap.qpadm, fitting_cache(), ["S1", "S2"]),
                                  (ap.f2_model, allele_data(), SOURCES)]:
            with self.subTest(fn=fn):
                def fit(**options):
                    return fn(data, "T", sources, REFERENCES, verbose=False, **options)
                result = fit()
                self.assertIn("Source resolution", repr(result))
                row = result.resolution.iloc[0]
                self.assertTrue(np.isnan(row.sum_noise))
                self.assertTrue(np.isfinite(row.split_noise))
                if fn is ap.f2_model:
                    self.assertAlmostEqual(row.split_noise, result.weights.se.iloc[0])
                else:
                    self.assertIs(result.to_dict()["resolution"], result.resolution)
                    self.assertAlmostEqual(row.split_noise, np.linalg.norm(result.weights.weight)/np.sqrt(1.25))
                off = fit(resolution_threshold=None)
                self.assertIsNone(off.resolution)
                pd.testing.assert_frame_equal(off.weights, result.weights)
                with self.assertRaises(ValueError):
                    fit(resolution_threshold=0)
