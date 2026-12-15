import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import admixpy as ap
from admixpy.genotypes import _AlleleFrequencyInput


SOURCES = ["A", "B"]
REFERENCES = ["R0", "R1", "R2"]
POPULATIONS = ["T", *SOURCES, *REFERENCES]


def snp_table(n_chromosomes=8, sites_per_chromosome=100):
    n = n_chromosomes * sites_per_chromosome
    return pd.DataFrame({
        "SNP": [f"s{i}" for i in range(n)],
        "CHR": np.repeat(np.arange(1, n_chromosomes + 1), sites_per_chromosome),
        "cm": np.tile(np.linspace(0, 0.02, sites_per_chromosome), n_chromosomes),
        "POS": np.tile(np.arange(1, sites_per_chromosome + 1) * 1000, n_chromosomes),
        "A1": "A",
        "A2": "C",
    })


def allele_data():
    rng = np.random.default_rng(42)
    snps = snp_table()
    values = rng.uniform(0.1, 0.9, (len(snps), len(POPULATIONS)))
    values[:, 3:5] = 0.7 * values[:, 1:3] + 0.3 * values[:, 3:5]
    values[:, 0] = 0.3 * values[:, 1] + 0.7 * values[:, 2] + rng.normal(0, 0.015, len(snps))
    afs = pd.DataFrame(values, columns=POPULATIONS, index=snps.SNP)
    return ap.AfData(afs, afs.notna().astype(int) * 20, snps)


class F2ModelTests(unittest.TestCase):
    def test_common_panel_recovers_noisy_mixture_and_reports_uncertainty(self):
        data = allele_data()
        result = ap.f2_model(data, "T", SOURCES, REFERENCES, chunk_size=67, verbose=False)

        self.assertIsInstance(result, ap.F2ModelResult)
        np.testing.assert_allclose(result.weights.weight, [0.3, 0.7], atol=0.01)
        self.assertAlmostEqual(result.weights.weight.sum(), 1)
        self.assertGreater(result.weights.se.iloc[0], 0)
        self.assertAlmostEqual(result.weights.se.iloc[0], result.weights.se.iloc[1])

        fit = result.summary.iloc[0]
        self.assertEqual(fit.dof, 2)
        self.assertEqual(fit.covariance_rank, 2)
        self.assertEqual(fit.n_snps, len(data.snpfile))
        self.assertEqual(fit.n_heldout_chromosomes, 8)
        self.assertTrue(np.isfinite(fit.heldout_rmse))
        self.assertTrue(0 <= fit.p <= 1)
        self.assertAlmostEqual(result.residuals.residual.mean(), 0)
        self.assertTrue((result.weights.chromosome_min < result.weights.chromosome_max).all())

    def test_per_contrast_panels_can_use_disjoint_genomic_blocks(self):
        data = allele_data()
        first_half = data.snpfile.CHR.to_numpy() <= 4
        data.afs.loc[first_half, "R2"] = np.nan
        data.afs.loc[~first_half, "R1"] = np.nan
        data.counts = data.afs.notna().astype(int) * 20

        with self.assertRaisesRegex(ValueError, "No matched SNPs"):
            ap.f2_model(data, "T", SOURCES, REFERENCES, verbose=False)

        result = ap.f2_model_multi(
            data, "T", {"mixture": SOURCES, "single": ["A"]}, REFERENCES,
            overlap="per-contrast", heldout=False, verbose=False,
        )

        self.assertIsInstance(result, ap.F2ModelMultiResult)
        self.assertEqual(result.settings["reference_baseline"], "R0")
        self.assertEqual(result.models.model.tolist(), ["mixture", "single"])
        fit = result["mixture"]
        self.assertEqual(fit.summary.n_snps.iloc[0], len(data.snpfile))
        self.assertEqual(fit.summary.covariance_rank.iloc[0], 2)
        self.assertTrue(np.isfinite(fit.summary.p.iloc[0]))
        self.assertTrue(fit.heldout.empty)
        for ref, row in fit.residuals.set_index("reference").iterrows():
            panel = data.afs.dropna(subset=[ref, "R0"])
            expected = (panel["T"] - panel[ref]) ** 2
            expected -= (panel["T"] - panel["R0"]) ** 2
            self.assertEqual(row.n_snps, len(panel))
            self.assertAlmostEqual(row.observed, expected.mean())
            self.assertAlmostEqual(row.residual, row.observed - row.fitted)

    def test_eigenstrat_prefix_matches_afdata_and_retains_fixed_sites_by_default(self):
        data = allele_data()
        geno = np.rint(data.afs.to_numpy() * 2).astype(int)
        fixed = (geno == 0).all(axis=1) | (geno == 2).all(axis=1)
        geno[fixed, 0] = 1
        geno[::100] = 0
        data.afs.loc[:, :] = geno / 2
        data.counts.loc[:, :] = 2
        options = dict(chunk_size=67, adjust_pseudohaploid=False, heldout=False, verbose=False)
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "panel"
            prefix.with_suffix(".ind").write_text("".join(
                f"i{i} U {pop}\n" for i, pop in enumerate(POPULATIONS)
            ))
            fields = ["SNP", "CHR", "cm", "POS", "A1", "A2"]
            prefix.with_suffix(".snp").write_text("".join(
                " ".join(map(str, row)) + "\n"
                for row in data.snpfile[fields].itertuples(index=False, name=None)
            ))
            prefix.with_suffix(".geno").write_text("".join(
                "".join(map(str, row)) + "\n" for row in geno
            ))
            observed = ap.f2_model(prefix, "T", SOURCES, REFERENCES, **options)
            polymorphic = ap.f2_model(prefix, "T", SOURCES, REFERENCES, poly_only=True, **options)
            with patch.object(_AlleleFrequencyInput, "_arrays", autospec=True,
                              side_effect=_AlleleFrequencyInput._arrays) as read:
                cached = ap.f2_model(prefix, "T", SOURCES, REFERENCES, overlap="per-contrast",
                                     poly_only=True, **options)
                self.assertEqual(read.call_count, 1)
                read.reset_mock()
                streamed = ap.f2_model(prefix, "T", SOURCES, REFERENCES, overlap="per-contrast",
                                       poly_only=True, stream=True, **options)
                self.assertGreater(read.call_count, 1)

        expected = ap.f2_model(data, "T", SOURCES, REFERENCES, **options)
        self.assertEqual(observed.summary.n_snps.iloc[0], len(data.snpfile))
        self.assertEqual(polymorphic.summary.n_snps.iloc[0], len(data.snpfile) - 8)
        pd.testing.assert_frame_equal(observed.weights, expected.weights, atol=1e-8)
        pd.testing.assert_frame_equal(observed.residuals, expected.residuals, atol=1e-8)
        self.assertEqual(cached.settings["reference_baseline"], streamed.settings["reference_baseline"])
        for field in ("summary", "weights", "residuals", "coverage"):
            pd.testing.assert_frame_equal(getattr(cached, field), getattr(streamed, field))


if __name__ == "__main__":
    unittest.main()
