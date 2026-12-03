import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import admixpy as ap
from test_admixture_date import write_eigenstrat, write_binary


class SNPCountsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.g = np.array([
            [0, 2, 0, 2],
            [0, np.nan, 2, 0],
            [np.nan, 2, np.nan, 2],
            [0, 0, 0, np.nan],
            [np.nan, np.nan, 2, 0],
            [0, 0, np.nan, np.nan],
            [np.nan, np.nan, np.nan, np.nan],
        ])
        self.pref = write_eigenstrat(self.root, self.g, np.arange(7) * .06,
                                     np.ones(7, dtype=int), ['A', 'A', 'B', 'C'])

    def count(self, **kwargs):
        return ap.snp_counts(self.pref, verbose=False, **kwargs)

    def test_population_union_and_sample_counts(self):
        r = self.count()
        self.assertEqual(r.samples.n_called.tolist(), [4, 4, 4, 4])
        self.assertEqual(r.samples.n_missing.tolist(), [3, 3, 3, 3])
        self.assertEqual(r.populations.n_observed.tolist(), [5, 4, 4])
        self.assertEqual(r.populations.n_ge2_alleles.tolist(), [3, 0, 0])
        self.assertEqual(r.shared.iloc[0].to_dict(), dict(
            n_panel=7, n_shared_observed=2, n_shared_ge2_alleles=0))
        np.testing.assert_allclose(r.samples.call_rate, 4/7)

    def test_corrected_and_uncorrected_f2_preview(self):
        self.assertEqual(self.count(analysis='f2').shared.n_usable.iloc[0], 0)
        self.assertEqual(self.count(analysis='f2', apply_corr=False).shared.n_usable.iloc[0], 2)
        self.assertEqual(self.count(analysis='f2', adjust_pseudohaploid=False).shared.n_usable.iloc[0], 2)
        self.assertEqual(self.count(analysis='qpadm').shared.n_usable.iloc[0], 2)

    def test_leave_one_out_and_filter_recomputation(self):
        r = self.count(leave_one_out=True)
        self.assertEqual(r.leave_one_out.n_shared_without.tolist(), [3, 3, 3])
        self.assertEqual(r.leave_one_out.n_gained.tolist(), [1, 1, 1])
        # maxmiss=0 must be recomputed after exclusion to recover sites.
        r = self.count(analysis='f4', leave_one_out=True)
        self.assertEqual(r.leave_one_out.n_gained.tolist(), [1, 1, 1])
        r = self.count(pops='A', leave_one_out=True)
        self.assertTrue(r.leave_one_out.empty)

    def test_empty_panel_and_empty_shared_panel(self):
        self.assertEqual(self.count(keepsnps=[]).shared.n_panel.iloc[0], 0)
        r = self.count(keepsnps=['absent'])
        self.assertEqual(r.shared.n_panel.iloc[0], 0)
        self.assertTrue(r.samples.call_rate.isna().all())
        self.assertEqual(r.samples.n_called.sum(), 0)
        r = self.count(keepsnps=['s5'])
        self.assertEqual(r.shared.n_panel.iloc[0], 1)
        self.assertEqual(r.shared.n_shared_observed.iloc[0], 0)

    def test_selection_and_validation(self):
        r = self.count(pops=iter(['A', 'B']), iids=iter(['i0', 'i2', 'i3']))
        self.assertEqual(r.samples.iid.tolist(), ['i0', 'i2'])
        self.assertEqual(r.populations.population.tolist(), ['A', 'B'])
        for options in [dict(pops=['absent']), dict(iids=['absent']),
                        dict(pops=['A', 'B'], iids=['i0']), dict(allsnps=True),
                        dict(analysis='f3'), dict(chunk_size=0), dict(maxmiss=2),
                        dict(minmaf=.4, maxmaf=.2), dict(outpop='absent')]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.count(**options)

    def test_formats_and_chunk_invariance(self):
        expected = self.count(minac2=2, leave_one_out=True)
        for pref in [self.pref] + write_binary(self.root, self.pref, self.g):
            for size in [1, 3, 100]:
                r = ap.snp_counts(pref, chunk_size=size, minac2=2,
                                  leave_one_out=True, verbose=False)
                for name in ['samples', 'populations', 'shared', 'leave_one_out']:
                    pd.testing.assert_frame_equal(getattr(expected, name), getattr(r, name))

    def test_keepsnps_replaces_filters_but_not_estimator_eligibility(self):
        r = self.count(keepsnps=['s0', 's3'], transitions=False, maxmiss=0, minac2=True)
        self.assertEqual(r.shared.n_panel.iloc[0], 2)
        self.assertEqual(r.shared.n_shared_observed.iloc[0], 1)
        r = self.count(keepsnps=['s0'], analysis='f2')
        self.assertEqual(r.shared.n_usable.iloc[0], 0)
        r = self.count(keepsnps=['s0'], analysis='f4')
        self.assertEqual(r.shared.n_usable.iloc[0], 1)
        r = self.count(keepsnps=['s3'], analysis='f2', poly_only=True)
        self.assertEqual(r.shared.n_usable.iloc[0], 0)

    def test_transition_and_autosome_filters(self):
        self.assertEqual(self.count(transitions=False).shared.n_panel.iloc[0], 0)
        text = self.pref.with_suffix('.snp').read_text().replace('s0 1 ', 's0 23 ')
        self.pref.with_suffix('.snp').write_text(text)
        self.assertEqual(self.count().shared.n_panel.iloc[0], 6)
        self.assertEqual(self.count(auto_only=False).shared.n_panel.iloc[0], 7)

    def test_preview_matches_actual_f2_and_f4_counts(self):
        rng = np.random.default_rng(42)
        g = rng.binomial(2, .4, (100, 8)).astype(float)
        g[rng.random(g.shape) < .25] = np.nan
        folder = self.root / 'larger'
        folder.mkdir()
        pref = write_eigenstrat(folder, g, np.arange(100) * .01,
                                np.ones(100, dtype=int), ['A']*2 + ['B']*2 + ['C']*2 + ['D']*2)
        for corr in [False, True]:
            for poly in [False, True]:
                options = dict(adjust_pseudohaploid=False, poly_only=poly, apply_corr=corr,
                               minmaf=.05, verbose=False)
                coverage = ap.snp_counts(pref, analysis='f2', **options)
                blocks = ap.f2_from_geno(pref, **options)
                self.assertTrue(np.all(blocks.snp_counts.sum(axis=2) == coverage.shared.n_usable.iloc[0]))
        combos = pd.DataFrame([['A', 'B', 'C', 'D']], columns=['pop1', 'pop2', 'pop3', 'pop4'])
        for poly in [False, True]:
            options = dict(adjust_pseudohaploid=False, poly_only=poly, verbose=False)
            coverage = ap.snp_counts(pref, analysis='f4', **options)
            stats = ap.f4_stats_from_geno(pref, combos, allsnps=False, **options)
            self.assertEqual(int(stats.snp_counts.sum()), coverage.shared.n_usable.iloc[0])


if __name__ == '__main__':
    unittest.main()
