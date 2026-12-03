import inspect
from itertools import product
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import mock_open, patch

import numpy as np
import pandas as pd

from admixpy.fstats import (
    BlockStats,
    F2Blocks,
    F4BlockCache,
    QpWaveStats,
    _qinv_from_cov,
    _hudson_fst,
    _hudson_fst_components,
    _singleton_warning_message,
    afs_to_f2_blocks,
    f2,
    f2_from_geno,
    f3_stats_from_geno,
    fst,
    f4_stats,
    f4_stats_from_geno,
    f4_model_cache,
    _f3_direct_blocks_from_afs,
    _influence_covariance,
    jackknife_cov,
    mats_to_f2arr,
    qp3pop,
    qpadm,
    qpadm_fit,
    qpadm_weights,
    qpdstat,
    qpwave,
    qpwave_f4stats,
    qpwave_multi,
    read_f2,
    stats_to_loo,
    write_f2,
)
from admixpy.genotypes import (
    AfData,
    _detect_pseudohaploid,
    _parse_geno_header_with_kind,
    discard_from_aftable,
    get_block_lengths,
    iter_geno_to_afs,
    is_polymorphic,
)


def _reference_influence_covariance(influence, contributes):
    influence = np.asarray(influence, float)
    contributes = np.asarray(contributes, bool)
    cov = np.full((len(influence), len(influence)), np.nan)
    for i in range(len(influence)):
        for j in range(i, len(influence)):
            keep = (
                contributes[i]
                & contributes[j]
                & np.isfinite(influence[i])
                & np.isfinite(influence[j])
            )
            if keep.sum() >= 2:
                cov[i, j] = cov[j, i] = np.mean(influence[i, keep] * influence[j, keep])
    return cov


def _reference_jackknife_covariance(loo, block_lengths, estimates, contributes):
    loo = np.asarray(loo, float)
    block_lengths = np.asarray(block_lengths, float)
    estimates = np.asarray(estimates, float)
    contributes = np.asarray(contributes, bool)
    cov = np.full((len(loo), len(loo)), np.nan)
    for i in range(len(loo)):
        for j in range(i, len(loo)):
            keep = (
                contributes[i]
                & contributes[j]
                & np.isfinite(loo[i])
                & np.isfinite(loo[j])
            )
            if keep.sum() >= 2:
                h = block_lengths[keep].sum() / block_lengths[keep]
                cov[i, j] = cov[j, i] = np.mean(
                    (estimates[i] - loo[i, keep])
                    * (estimates[j] - loo[j, keep])
                    * (h - 1)
                )
    return cov


class LowRiskOptimizationEquivalenceTests(unittest.TestCase):
    def test_vectorized_influence_covariance_matches_pairwise_reference(self):
        rng = np.random.default_rng(123)
        influence = rng.normal(size=(12, 17))
        contributes = rng.random(influence.shape) > 0.25
        influence[rng.random(influence.shape) < 0.1] = np.nan
        expected = _reference_influence_covariance(influence, contributes)
        actual = _influence_covariance(influence, contributes)
        np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-13, atol=1e-13)

    def test_vectorized_jackknife_covariance_matches_pairwise_reference(self):
        rng = np.random.default_rng(456)
        loo = rng.normal(size=(10, 19))
        contributes = rng.random(loo.shape) > 0.2
        loo[rng.random(loo.shape) < 0.1] = np.nan
        block_lengths = rng.integers(1, 20, size=loo.shape[1]).astype(float)
        estimates = rng.normal(size=loo.shape[0])
        expected = _reference_jackknife_covariance(
            loo,
            block_lengths,
            estimates,
            contributes,
        )
        actual, returned_estimates = jackknife_cov(
            loo,
            block_lengths,
            est=estimates,
            contributes=contributes,
        )
        np.testing.assert_array_equal(returned_estimates, estimates)
        np.testing.assert_allclose(actual, expected, equal_nan=True, rtol=1e-13, atol=1e-13)

    def test_vectorized_pseudohaploid_detection_preserves_rules(self):
        geno = np.array(
            [
                [0.0, 0.0, np.nan, 0.0],
                [2.0, 1.0, np.nan, 2.0],
                [np.nan, 2.0, np.nan, 0.0],
            ]
        )
        actual = _detect_pseudohaploid(geno, np.array([0, 0, 1, -1]), True)
        np.testing.assert_array_equal(actual, [1.0, 2.0, 2.0, 2.0])

    def test_numeric_and_prefixed_chromosomes_produce_same_blocks(self):
        base = pd.DataFrame(
            {
                "CHR": [1, 1, 1, 2, 2],
                "cm": [0.0, 0.01, 0.07, 0.0, 0.08],
                "POS": [1, 2, 3, 1, 2],
            }
        )
        prefixed = base.copy()
        prefixed["CHR"] = "chr" + prefixed["CHR"].astype(str)
        np.testing.assert_array_equal(
            get_block_lengths(base),
            get_block_lengths(prefixed),
        )

    def test_prefixed_autosomes_still_pass_filtering(self):
        snp_ids = ["s1", "s22", "sx"]
        afs = pd.DataFrame({"A": 0.25, "B": 0.75}, index=snp_ids)
        counts = pd.DataFrame(4.0, index=snp_ids, columns=afs.columns)
        snps = pd.DataFrame(
            {
                "SNP": snp_ids,
                "CHR": ["chr1", "chr22", "chrX"],
                "cm": [0.0, 0.0, 0.0],
                "POS": [1, 2, 3],
                "A1": "A",
                "A2": "G",
            }
        )
        with self.assertWarnsRegex(UserWarning, "non-numeric chromosomes"):
            filtered = discard_from_aftable(AfData(afs, counts, snps))
        self.assertEqual(filtered.snpfile["SNP"].tolist(), ["s1", "s22"])

    def test_vectorized_mutation_classification_handles_both_orientations(self):
        pairs = [("A", "G"), ("G", "A"), ("C", "T"), ("T", "C"), ("A", "C"), ("C", "A")]
        snp_ids = [f"s{i}" for i in range(len(pairs))]
        afs = pd.DataFrame({"A": 0.25, "B": 0.75}, index=snp_ids)
        counts = pd.DataFrame(4.0, index=snp_ids, columns=afs.columns)
        snps = pd.DataFrame(
            {
                "SNP": snp_ids,
                "CHR": 1,
                "cm": np.arange(len(pairs), dtype=float),
                "POS": np.arange(len(pairs)),
                "A1": [pair[0] for pair in pairs],
                "A2": [pair[1] for pair in pairs],
            }
        )
        filtered = discard_from_aftable(
            AfData(afs, counts, snps),
            transitions=False,
            transversions=True,
        )
        self.assertEqual(filtered.snpfile["SNP"].tolist(), ["s4", "s5"])


class DirectGenotypeDefaultsTests(unittest.TestCase):
    def test_binary_header_parser_reads_only_48_bytes(self):
        opened = mock_open(read_data=b"TGENO 2 4 abc def".ljust(48, b"\0"))
        with patch.object(Path, "open", opened):
            self.assertEqual(_parse_geno_header_with_kind("large.tgeno"), ("TGENO", 2, 4))
        opened.return_value.read.assert_called_once_with(48)

    def test_materialized_mode_is_default(self):
        self.assertFalse(inspect.signature(f3_stats_from_geno).parameters["stream"].default)
        self.assertFalse(inspect.signature(f4_stats_from_geno).parameters["stream"].default)

    def test_streaming_chunk_default_is_250000(self):
        for func in (f3_stats_from_geno, f4_stats_from_geno, iter_geno_to_afs):
            self.assertEqual(inspect.signature(func).parameters["chunk_size"].default, 250_000)

    def test_streaming_f3_minac2_uses_dataset_wide_counts(self):
        combos = pd.DataFrame([["A", "B", "C"]], columns=["pop1", "pop2", "pop3"])
        with tempfile.TemporaryDirectory() as tmp:
            pref = Path(tmp) / "toy"
            pref.with_suffix(".ind").write_text("a U A\nb U B\nc U C\nd U B\n")
            pref.with_suffix(".snp").write_text("".join(
                f"s{i} 1 {i / 10} {i + 1} A G\n" for i in range(4)
            ))
            pref.with_suffix(".geno").write_text("1029\n1209\n1022\n1200\n")
            for keepsnps, expected_count in [(None, 2), ({"s0", "s1", "s2", "s3"}, 4)]:
                kwargs = dict(minac2=2, keepsnps=keepsnps, verbose=False)
                expected = f3_stats_from_geno(pref, combos, **kwargs)
                self.assertEqual(expected.snp_counts.sum(), expected_count)
                for chunk_size in (1, 2, 3, 4):
                    with self.subTest(chunk_size=chunk_size, keepsnps=keepsnps):
                        actual = f3_stats_from_geno(
                            pref, combos, stream=True, chunk_size=chunk_size, **kwargs,
                        )
                        for field in ("est", "loo", "cov", "snp_counts", "ratio_num", "ratio_den"):
                            np.testing.assert_allclose(getattr(actual, field), getattr(expected, field))


class HudsonFstTests(unittest.TestCase):
    def test_singleton_warning_omits_affected_populations(self):
        message = _singleton_warning_message(
            "f4",
            True,
            affected_blocks=3,
            total_blocks=10,
        )
        self.assertEqual(
            message,
            "f4 bias correction requires at least two independent allele observations; "
            "excluding affected SNP values with count < 2 in 3 of 10 blocks",
        )

    def test_apply_corr_false_uses_raw_hudson_denominator(self):
        p1, p2 = np.array([[0.25]]), np.array([[0.75]])
        c1 = c2 = np.array([[4.0]])
        got = _hudson_fst(p1, p2, c1, c2, [1], apply_corr=False, verbose=False)[0, 0, 0]
        raw = (0.25 - 0.75) ** 2
        expected = raw / (raw + 0.25 * 0.75 + 0.75 * 0.25)
        self.assertAlmostEqual(got, expected)

    def test_corrected_hudson_formula_is_unchanged_for_valid_counts(self):
        p1, p2 = np.array([[0.25]]), np.array([[0.75]])
        c1 = c2 = np.array([[4.0]])
        got = _hudson_fst(p1, p2, c1, c2, [1], apply_corr=True, verbose=False)[0, 0, 0]
        raw = (0.25 - 0.75) ** 2
        correction = 2 * (0.25 * 0.75 / 3)
        expected = (raw - correction) / (raw + 0.25 * 0.75 + 0.75 * 0.25)
        self.assertAlmostEqual(got, expected)

    def test_singletons_are_excluded_when_correcting(self):
        p1, p2 = np.array([[0.0]]), np.array([[0.5]])
        c1, c2 = np.array([[1.0]]), np.array([[4.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fst, counts, _, _ = _hudson_fst_components(
                p1, p2, c1, c2, [1], apply_corr=True, verbose=False
            )
            f2arr = mats_to_f2arr(p1, p2, c1, c2, [1], apply_corr=True, verbose=False)
        self.assertTrue(np.isnan(fst[0, 0, 0]))
        self.assertEqual(counts[0, 0, 0], 0)
        self.assertTrue(np.isnan(f2arr[0, 0, 0]))
        self.assertTrue(any("at least two" in str(item.message) for item in caught))

    def test_singleton_warning_omits_affected_population(self):
        p1, p2 = np.array([[0.0]]), np.array([[0.5]])
        c1, c2 = np.array([[1.0]]), np.array([[4.0]])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mats_to_f2arr(
                p1,
                p2,
                c1,
                c2,
                [1],
                apply_corr=True,
                verbose=False,
                population_labels=(["A"], ["B"]),
            )
        self.assertEqual(len(caught), 1)
        self.assertNotIn("Affected populations", str(caught[0].message))
        self.assertNotIn("'A'", str(caught[0].message))

    def test_singletons_are_explicitly_biased_when_not_correcting(self):
        p1, p2 = np.array([[0.0]]), np.array([[0.5]])
        c1, c2 = np.array([[1.0]]), np.array([[4.0]])
        with self.assertWarnsRegex(RuntimeWarning, "sampling-biased"):
            got = _hudson_fst(p1, p2, c1, c2, [1], apply_corr=False, verbose=False)[0, 0, 0]
        self.assertAlmostEqual(got, 0.5)


class PairCountTests(unittest.TestCase):
    def test_f2_resampling_modes_are_explicit(self):
        blocks = F2Blocks(
            data=np.array([[[0.0, 1.0]]]),
            pops1=["A"],
            pops2=["B"],
            block_lengths=np.array([10, 10]),
            stat="f2",
            snp_counts=np.array([[[10.0, 1.0]]]),
        )
        pairwise = f2(blocks, pop1="A", pop2="B")
        nominal = f2(blocks, pop1="A", pop2="B", resampling="nominal_blocks")
        self.assertAlmostEqual(nominal.loc[0, "est"], 0.5)
        self.assertNotIn("n", nominal.columns)
        self.assertAlmostEqual(pairwise.loc[0, "est"], 1 / 11)
        self.assertEqual(pairwise.loc[0, "n"], 11)

    def test_fst_resampling_and_aggregation_are_separate(self):
        blocks = F2Blocks(
            data=np.array([[[0.1, 0.9]]]),
            pops1=["A"],
            pops2=["B"],
            block_lengths=np.array([10, 10]),
            stat="fst",
            snp_counts=np.array([[[10.0, 1.0]]]),
            fst_num=np.array([[[1.0, 9.0]]]),
            fst_den=np.array([[[10.0, 10.0]]]),
        )
        pairwise = fst(blocks, pop1="A", pop2="B")
        nominal = fst(blocks, pop1="A", pop2="B", resampling="nominal_blocks")
        pooled = fst(
            blocks,
            pop1="A",
            pop2="B",
            resampling="pairwise_counts",
            fst_aggregation="pooled_components",
        )
        self.assertAlmostEqual(nominal.loc[0, "est"], 0.5)
        self.assertAlmostEqual(pairwise.loc[0, "est"], 1.9 / 11)
        self.assertAlmostEqual(pooled.loc[0, "est"], 0.5)
        self.assertNotIn("n", nominal.columns)
        self.assertEqual(pairwise.loc[0, "n"], 11)

    def test_pooled_fst_zero_denominator_is_nan_not_an_exception(self):
        blocks = F2Blocks(
            data=np.array([[[np.nan, np.nan]]]),
            pops1=["A"],
            pops2=["B"],
            block_lengths=np.array([5, 5]),
            stat="fst",
            snp_counts=np.array([[[5.0, 5.0]]]),
            fst_num=np.zeros((1, 1, 2)),
            fst_den=np.zeros((1, 1, 2)),
        )
        out = fst(
            blocks,
            pop1="A",
            pop2="B",
            resampling="pairwise_counts",
            fst_aggregation="pooled_components",
        )
        self.assertTrue(np.isnan(out.loc[0, "est"]))
        self.assertTrue(np.isnan(out.loc[0, "se"]))

    def test_default_poly_filter_uses_different_f2_and_fst_snp_sets(self):
        afs = pd.DataFrame({"A": [0.0, 0.25], "B": [0.0, 0.75]}, index=["s1", "s2"])
        counts = pd.DataFrame(4.0, index=afs.index, columns=afs.columns)
        snps = pd.DataFrame(
            {
                "SNP": afs.index,
                "CHR": [1, 1],
                "cm": [0.0, 0.01],
                "POS": [1, 2],
                "A1": ["A", "A"],
                "A2": ["G", "G"],
            }
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="No usable map or base positions found")
            out = afs_to_f2_blocks(
                AfData(afs, counts, snps),
                pops1=["A"],
                pops2=["B"],
                stats=("f2", "fst"),
                poly_only=("f2",),
                verbose=False,
            )
            comparable = afs_to_f2_blocks(
                AfData(afs, counts, snps),
                pops1=["A"],
                pops2=["B"],
                stats=("f2", "fst"),
                poly_only=True,
                verbose=False,
            )
        self.assertEqual(out["f2_blocks"].snp_counts[0, 0, 0], 1)
        self.assertEqual(out["fst_blocks"].snp_counts[0, 0, 0], 2)
        np.testing.assert_array_equal(
            comparable["f2_blocks"].snp_counts,
            comparable["fst_blocks"].snp_counts,
        )


class PolymorphicFilterTests(unittest.TestCase):
    def test_equal_segregating_and_single_observed_population_are_polymorphic(self):
        afs = pd.DataFrame({
            "A": [0.5, 0.25, 0.0, 1.0, 0.0, 0.5, 0.0, np.nan],
            "B": [0.5, 0.25, 0.0, 1.0, 1.0, np.nan, np.nan, np.nan],
        })
        np.testing.assert_array_equal(
            is_polymorphic(afs),
            [True, True, False, False, True, True, False, False],
        )
        np.testing.assert_array_equal(
            is_polymorphic(pd.DataFrame({"A": [0.5, 0.0, 1.0]})),
            [True, False, False],
        )

    def test_default_f2_filter_preserves_zero_expectation_for_unequal_small_samples(self):
        # Enumerate all equally likely draws of six independent alleles with
        # p=0.5: four in population A, two in B. True population F2 is zero.
        # Equal intermediate frequencies have negative unbiased corrections;
        # dropping them creates an artificial positive population distance.
        draws = np.asarray(list(product([0.0, 1.0], repeat=6)))
        afs = pd.DataFrame({"A": draws[:, :4].mean(axis=1),
                            "B": draws[:, 4:].mean(axis=1)})
        counts = pd.DataFrame({"A": np.full(len(draws), 4.0),
                               "B": np.full(len(draws), 2.0)})
        snps = pd.DataFrame({
            "SNP": [f"s{i}" for i in range(len(draws))], "CHR": 1,
            "cm": np.arange(len(draws)) * 0.01, "POS": np.arange(len(draws)) + 1,
            "A1": "A", "A2": "G",
        })
        blocks = afs_to_f2_blocks(
            AfData(afs, counts, snps), pops1=["A"], pops2=["B"], verbose=False,
        )["f2_blocks"]
        result = f2(blocks, "A", "B")
        self.assertEqual(result.loc[0, "n"], 64)
        self.assertAlmostEqual(result.loc[0, "est"], 0.0, places=14)
        segregating = afs_to_f2_blocks(
            AfData(afs, counts, snps), pops1=["A"], pops2=["B"],
            poly_only=True, verbose=False,
        )["f2_blocks"]
        result_poly = f2(segregating, "A", "B")
        self.assertEqual(result_poly.loc[0, "n"], 62)
        self.assertAlmostEqual(result_poly.loc[0, "est"], 0.0, places=14)
        filtered = discard_from_aftable(AfData(afs, counts, snps), poly_only=True)
        self.assertEqual(len(filtered.afs), 62)


class F2PanelTests(unittest.TestCase):
    @staticmethod
    def allele_data():
        afs = pd.DataFrame({
            "A": [.25, 0, .5, 0, .5, 1, .5],
            "B": [.5, .5, np.nan, 0, .25, 1, .25],
            "C": [.75, .75, .5, 0, 1, 1, np.nan],
        })
        counts = pd.DataFrame({"A": [2, 1, 2, 2, 2, 2, 2],
                               "B": [2, 2, 0, 2, 2, 2, 2],
                               "C": [2, 2, 2, 2, 1, 2, 0]})
        snps = pd.DataFrame({"SNP": [f"s{i}" for i in range(7)], "CHR": 1,
            "cm": np.arange(7)*.03, "POS": np.arange(7)+1, "A1": "A", "A2": "G"})
        return AfData(afs, counts, snps)

    def run_f2(self, **kwargs):
        with patch("admixpy.fstats.anygeno_to_afs", return_value=self.allele_data()):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return f2("unused_prefix", ["A", "B", "C"], verbose=False, **kwargs)

    def test_poly_only_defaults_false_on_public_and_block_apis(self):
        for func in (f2, f2_from_geno, afs_to_f2_blocks):
            self.assertIs(inspect.signature(func).parameters["poly_only"].default, False)

    def test_common_panel_intersects_correction_eligibility_without_minac2(self):
        result = self.run_f2()
        self.assertEqual(set(result.n), {3})
        # The retained rows are s0 plus two fixed sites s3, s5.
        # For A/B at s0: (.25-.5)^2 - .25*.75 - .5*.5 = -.375.
        ab = result.loc[result.pop1.eq("A") & result.pop2.eq("B")].iloc[0]
        self.assertAlmostEqual(ab.est, -.375 / 3)
        pd.testing.assert_frame_equal(result, self.run_f2(minac2=True))

    def test_allsnps_uses_each_pairs_available_correctable_sites(self):
        result = self.run_f2(allsnps=True)
        n = result.set_index(["pop1", "pop2"]).n
        self.assertEqual(n["A", "B"], 5)
        self.assertEqual(n["A", "C"], 4)
        self.assertEqual(n["B", "C"], 4)
        ab = result.loc[result.pop1.eq("A") & result.pop2.eq("B")].iloc[0]
        # s0=-.375, s4=s6=-.375, s3=s5=0.
        self.assertAlmostEqual(ab.est, -1.125 / 5)

    def test_allsnps_honors_explicit_global_missingness_filter(self):
        available = self.run_f2(allsnps=True)
        strict = self.run_f2(allsnps=True, maxmiss=0)
        ab = lambda frame: frame.loc[frame.pop1.eq("A") & frame.pop2.eq("B"), "n"].iloc[0]
        self.assertEqual(ab(available), 5)
        self.assertEqual(ab(strict), 4)

    def test_uncorrected_common_panel_allows_one_observed_allele(self):
        self.assertEqual(set(self.run_f2(apply_corr=False).n), {5})

    def test_explicit_polymorphic_filter_drops_only_fixed_common_sites(self):
        result = self.run_f2(poly_only=True)
        self.assertEqual(set(result.n), {1})

    def test_pair_specific_polymorphic_filter_does_not_depend_on_other_populations(self):
        af = self.allele_data()
        # A/B are fixed together at s0, while C is segregating. This must
        # not make s0 eligible for the A/B polymorphic-only estimate.
        af.afs.loc[0, ["A", "B"]] = 0.0
        with patch("admixpy.fstats.anygeno_to_afs", return_value=af):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                result = f2("unused_prefix", ["A", "B", "C"], allsnps=True,
                            poly_only=True, verbose=False)
        ab = result.loc[result.pop1.eq("A") & result.pop2.eq("B")].iloc[0]
        self.assertEqual(ab.n, 2)
        self.assertAlmostEqual(ab.est, -.375)

    def test_keepsnps_cannot_bypass_common_estimator_eligibility(self):
        result = self.run_f2(keepsnps=["s0", "s1", "s2", "s3"])
        self.assertEqual(set(result.n), {2})

    def test_no_common_correctable_site_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "two observed allele copies"):
            self.run_f2(keepsnps=["s1", "s2", "s4", "s6"])

    def test_cache_cannot_reconstruct_allsnps_panel(self):
        blocks = afs_to_f2_blocks(self.allele_data(), verbose=False)["f2_blocks"]
        with self.assertRaisesRegex(ValueError, "directly from genotype files"):
            f2(blocks, allsnps=True)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "directly from genotype files"):
                f2(tmp, allsnps=True)

    def test_all_genotype_formats_share_panels_and_preserve_pair_specific_mode(self):
        from test_admixture_date import write_eigenstrat, write_binary
        geno = np.array([[0, 2, 0, 2, 0, 2], [0, np.nan, 0, 2, 0, 2],
                         [0, 2, np.nan, np.nan, 0, 2], [0, 0, 0, 0, 0, 0],
                         [0, 2, 0, 2, 2, np.nan], [2, 2, 2, 2, 2, 2],
                         [0, 2, 0, 2, np.nan, np.nan]], float)
        with tempfile.TemporaryDirectory() as tmp:
            eigen = write_eigenstrat(tmp, geno, np.arange(7)*.03, np.ones(7, int),
                                    populations=["A", "A", "B", "B", "C", "C"])
            for pref in [eigen, *write_binary(tmp, eigen, geno)]:
                with self.subTest(format=pref.name):
                    common = f2(pref, ["A", "B", "C"], verbose=False)
                    self.assertEqual(set(common.n), {3})
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        available = f2(pref, ["A", "B", "C"], allsnps=True, verbose=False)
                    n = available.set_index(["pop1", "pop2"]).n
                    self.assertEqual(n["A", "B"], 5)
                    self.assertEqual(n["A", "C"], 4)


class CacheTests(unittest.TestCase):
    def test_cache_round_trip_preserves_counts_and_fst_components(self):
        blocks = F2Blocks(
            data=np.array([[[0.1, 0.2]]]),
            pops1=["A"],
            pops2=["B"],
            block_lengths=np.array([10, 20]),
            stat="fst",
            snp_counts=np.array([[[7.0, 11.0]]]),
            fst_num=np.array([[[0.7, 2.2]]]),
            fst_den=np.array([[[7.0, 11.0]]]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            write_f2(blocks, tmp)
            got = read_f2(tmp, pops=["A"], pops2=["B"], type="fst")
        np.testing.assert_array_equal(got.data, blocks.data)
        np.testing.assert_array_equal(got.snp_counts, blocks.snp_counts)
        np.testing.assert_array_equal(got.fst_num, blocks.fst_num)
        np.testing.assert_array_equal(got.fst_den, blocks.fst_den)

    def test_cache_without_real_counts_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.save(root / "block_lengths_f2.npy", np.array([10, 20]))
            (root / "A").mkdir()
            np.savez_compressed(root / "A" / "B_f2.npz", est=np.array([0.1, 0.2]), counts=np.ones(2))
            with self.assertRaisesRegex(ValueError, "missing required per-pair SNP counts"):
                read_f2(root, pops=["A"], pops2=["B"], type="f2")

    def test_write_cache_without_real_counts_is_rejected(self):
        blocks = F2Blocks(
            data=np.array([[[0.1, 0.2]]]),
            pops1=["A"],
            pops2=["B"],
            block_lengths=np.array([10, 20]),
        )
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "requires real per-pair SNP counts"):
                write_f2(blocks, tmp)


class CompositePairCountTests(unittest.TestCase):
    @staticmethod
    def _square_blocks(counts_ab):
        pops = ["A", "B", "C"]
        data = np.zeros((3, 3, 3), dtype=float)
        counts = np.full_like(data, 4.0)

        def pair(a, b, values, pair_counts=(4, 4, 4)):
            i, j = pops.index(a), pops.index(b)
            data[i, j] = data[j, i] = values
            counts[i, j] = counts[j, i] = pair_counts

        pair("A", "B", [0.0, 1.0, 0.0], counts_ab)
        pair("A", "C", [1.0, 1.0, 1.0])
        pair("B", "C", [0.5, 0.5, 0.5])
        return F2Blocks(data, pops, pops, np.array([4, 4, 4]), "f2", counts)

    def test_cached_f3_pairwise_counts_changes_thin_pair_weighting(self):
        blocks = self._square_blocks((4, 1, 2))
        nominal = qp3pop(blocks, "A", "B", "C", resampling="nominal_blocks", verbose=False)
        pairwise = qp3pop(
            blocks,
            "A",
            "B",
            "C",
            verbose=False,
        )
        self.assertAlmostEqual(nominal.loc[0, "est"], 5 / 12)
        self.assertAlmostEqual(pairwise.loc[0, "est"], 9 / 28)
        self.assertTrue(np.isfinite(pairwise.loc[0, "se"]))

    def test_cached_f3_pairwise_counts_matches_nominal_when_complete(self):
        blocks = self._square_blocks((4, 4, 4))
        nominal = qp3pop(blocks, "A", "B", "C", resampling="nominal_blocks", verbose=False)
        pairwise = qp3pop(
            blocks,
            "A",
            "B",
            "C",
            verbose=False,
        )
        self.assertAlmostEqual(nominal.loc[0, "est"], pairwise.loc[0, "est"])
        self.assertAlmostEqual(nominal.loc[0, "se"], pairwise.loc[0, "se"])

    @staticmethod
    def _f4_blocks(counts_ad):
        pops1, pops2 = ["A", "B"], ["C", "D"]
        data = np.zeros((2, 2, 3), dtype=float)
        counts = np.full_like(data, 4.0)
        values = {
            ("A", "D"): ([0.0, 1.0, 0.0], counts_ad),
            ("B", "C"): ([1.0, 1.0, 1.0], (4, 4, 4)),
            ("A", "C"): ([0.2, 0.2, 0.2], (4, 4, 4)),
            ("B", "D"): ([0.4, 0.4, 0.4], (4, 4, 4)),
        }
        for (a, b), (pair_values, pair_counts) in values.items():
            i, j = pops1.index(a), pops2.index(b)
            data[i, j] = pair_values
            counts[i, j] = pair_counts
        return F2Blocks(data, pops1, pops2, np.array([4, 4, 4]), "f2", counts)

    def test_cached_f4_pairwise_counts_handles_thin_blocks(self):
        blocks = self._f4_blocks((4, 1, 2))
        nominal = qpdstat(
            blocks, "A", "B", "C", "D", resampling="nominal_blocks", verbose=False
        )
        pairwise = qpdstat(
            blocks,
            "A",
            "B",
            "C",
            "D",
            verbose=False,
        )
        self.assertAlmostEqual(nominal.loc[0, "est"], 11 / 30)
        self.assertAlmostEqual(pairwise.loc[0, "est"], 19 / 70)
        self.assertTrue(np.isfinite(pairwise.loc[0, "se"]))

    def test_cached_f4_pairwise_counts_handles_an_absent_pair_block(self):
        blocks = self._f4_blocks((4, 0, 2))
        blocks.data[0, 1, 1] = np.nan
        pairwise = qpdstat(
            blocks,
            "A",
            "B",
            "C",
            "D",
            verbose=False,
        )
        self.assertAlmostEqual(pairwise.loc[0, "est"], 0.2)
        self.assertTrue(np.isfinite(pairwise.loc[0, "se"]))

    def test_cached_f4_pairwise_counts_matches_nominal_when_complete(self):
        blocks = self._f4_blocks((4, 4, 4))
        nominal = qpdstat(
            blocks, "A", "B", "C", "D", resampling="nominal_blocks", verbose=False
        )
        pairwise = qpdstat(
            blocks,
            "A",
            "B",
            "C",
            "D",
            verbose=False,
        )
        self.assertAlmostEqual(nominal.loc[0, "est"], pairwise.loc[0, "est"])
        self.assertAlmostEqual(nominal.loc[0, "se"], pairwise.loc[0, "se"])


class RawF4Tests(unittest.TestCase):
    @staticmethod
    def _write_complete_eigenstrat(root: Path) -> Path:
        pref = root / "complete"
        pref.with_suffix(".ind").write_text(
            "A1 M A\nA2 F A\nB1 M B\nB2 F B\n"
            "C1 M C\nC2 F C\nD1 M D\nD2 F D\n"
        )
        positions = [0.00, 0.01, 0.02, 0.03, 0.05, 0.06, 0.07, 0.08, 0.10, 0.11, 0.12, 0.13]
        pref.with_suffix(".snp").write_text(
            "".join(f"s{i} 1 {cm:.2f} {i * 100} A G\n" for i, cm in enumerate(positions, 1))
        )
        pref.with_suffix(".geno").write_text(
            "00111122\n" * 4 + "00221100\n" * 4 + "11002200\n" * 4
        )
        return pref

    def test_raw_f4_matches_complete_pairwise_cache_and_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pref = self._write_complete_eigenstrat(root)
            raw = qpdstat(
                pref,
                "A",
                "B",
                "C",
                "D",
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            blocks = f2_from_geno(
                pref,
                pops=["A", "B"],
                pops2=["C", "D"],
                blgsize=0.04,
                maxmiss=0,
                remove_na=False,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            cached = qpdstat(
                blocks,
                "A",
                "B",
                "C",
                "D",
                resampling="pairwise_counts",
                verbose=False,
            )
            cache_dir = root / "f2cache"
            write_f2(blocks, cache_dir)
            round_trip = qpdstat(
                cache_dir,
                "A",
                "B",
                "C",
                "D",
                resampling="pairwise_counts",
                verbose=False,
            )
        self.assertAlmostEqual(raw.loc[0, "est"], cached.loc[0, "est"])
        self.assertAlmostEqual(raw.loc[0, "se"], cached.loc[0, "se"])
        self.assertAlmostEqual(cached.loc[0, "est"], round_trip.loc[0, "est"])
        self.assertAlmostEqual(cached.loc[0, "se"], round_trip.loc[0, "se"])

    def test_direct_f4_diagonal_variance_matches_full_covariance(self):
        combos = pd.DataFrame(
            [
                {"pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"},
                {"pop1": "A", "pop2": "C", "pop3": "B", "pop4": "D"},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            full = qpdstat(
                pref,
                combos,
                unique_only=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            diagonal = qpdstat(
                pref,
                combos,
                unique_only=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                covariance=False,
                verbose=False,
            )
            stats = f4_stats_from_geno(
                pref,
                combos,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                covariance=False,
                verbose=False,
            )
        pd.testing.assert_frame_equal(diagonal, full)
        self.assertIsNone(stats.cov)
        self.assertTrue(np.isfinite(stats.variances).all())
        np.testing.assert_allclose(stats.se, full["se"])

    def test_common_panel_direct_f4_diagonal_variance_matches_full_covariance(self):
        combos = pd.DataFrame(
            [
                {"pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"},
                {"pop1": "A", "pop2": "C", "pop3": "B", "pop4": "D"},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            full = qpdstat(
                pref,
                combos,
                unique_only=False,
                allsnps=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            diagonal = qpdstat(
                pref,
                combos,
                unique_only=False,
                allsnps=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                covariance=False,
                verbose=False,
            )
            stats = f4_stats(
                pref,
                combos,
                unique_only=False,
                allsnps=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                covariance=False,
                verbose=False,
            )
        pd.testing.assert_frame_equal(diagonal, full)
        self.assertIsNone(stats.cov)
        self.assertTrue(np.isfinite(stats.variances).all())
        self.assertTrue(np.isfinite(stats.influence).all())
        np.testing.assert_allclose(stats.se, full["se"])

    def test_raw_common_panel_f4_reports_count_and_matches_complete_f2(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            raw = qpdstat(
                pref,
                "A",
                "B",
                "C",
                "D",
                allsnps=False,
                poly_only=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            blocks = f2_from_geno(
                pref,
                pops=["A", "B"],
                pops2=["C", "D"],
                maxmiss=0,
                poly_only=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            cached = qpdstat(blocks, "A", "B", "C", "D", verbose=False)
        self.assertEqual(raw.loc[0, "n"], 12)
        self.assertNotIn("n", cached.columns)
        self.assertAlmostEqual(raw.loc[0, "est"], cached.loc[0, "est"])
        self.assertAlmostEqual(raw.loc[0, "se"], cached.loc[0, "se"])

    def test_raw_common_panel_f4_matches_outgroup_weighted_f2(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            raw = qpdstat(
                pref,
                "A",
                "B",
                "C",
                "D",
                allsnps=False,
                poly_only=False,
                outpop="C",
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            blocks = f2_from_geno(
                pref,
                pops=["A", "B"],
                pops2=["C", "D"],
                maxmiss=0,
                poly_only=False,
                outpop="C",
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            cached = qpdstat(blocks, "A", "B", "C", "D", verbose=False)
        self.assertEqual(raw.loc[0, "n"], 8)
        self.assertAlmostEqual(raw.loc[0, "est"], cached.loc[0, "est"])
        self.assertAlmostEqual(raw.loc[0, "se"], cached.loc[0, "se"])

    def test_raw_f4_rejects_cache_only_afprod(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            with self.assertRaisesRegex(ValueError, "afprod=True is only available for precomputed f2 data"):
                qpdstat(pref, "A", "B", "C", "D", afprod=True, verbose=False)

    @staticmethod
    def _write_model_missingness_eigenstrat(root: Path) -> Path:
        pref = root / "models"
        pref.with_suffix(".ind").write_text(
            "A1 U A\nB1 U B\nC1 U C\nD1 U D\nE1 U E\n"
        )
        positions = [0.00, 0.01, 0.06, 0.07, 0.12, 0.13, 0.18, 0.19]
        pref.with_suffix(".snp").write_text(
            "".join(f"s{i} 1 {cm:.2f} {i * 100} A G\n" for i, cm in enumerate(positions, 1))
        )
        pref.with_suffix(".geno").write_text("02029\n" * 4 + "20200\n" * 4)
        return pref

    def test_model_column_scopes_common_panel_and_direct_model_cache(self):
        combos = pd.DataFrame(
            [
                {"model": 1, "pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"},
                {"model": 2, "pop1": "A", "pop2": "B", "pop3": "C", "pop4": "E"},
            ]
        )
        models = pd.DataFrame(
            [
                {"left": ["A", "B"], "right": ["C", "D"]},
                {"left": ["A", "B"], "right": ["C", "D", "E"]},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_model_missingness_eigenstrat(Path(tmp))
            out = qpdstat(
                pref,
                combos,
                unique_only=False,
                allsnps=False,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            cache = f4_model_cache(
                pref,
                models,
                allsnps=False,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            cached_duplicates = qpdstat(
                cache,
                pd.DataFrame(
                    [
                        {"model": 1, "pop1": "B", "pop2": "A", "pop3": "D", "pop4": "C"},
                        {"model": 2, "pop1": "B", "pop2": "A", "pop3": "D", "pop4": "C"},
                    ]
                ),
                unique_only=False,
                verbose=False,
            )
            multi = qpwave_multi(
                pref,
                models,
                ranks=[0],
                allsnps=False,
                adjust_pseudohaploid=False,
                verbose=False,
            )
        self.assertEqual(out["model"].tolist(), [1, 2])
        self.assertEqual(out["n"].tolist(), [8, 4])
        self.assertIsInstance(cache, F4BlockCache)
        self.assertFalse(cache.allsnps)
        np.testing.assert_array_equal(cache.stats.snp_counts.sum(axis=1), [8, 4, 4])
        self.assertEqual(cached_duplicates["n"].tolist(), [8, 4])
        self.assertEqual(multi["model"].tolist(), [1, 2])

    def test_nominal_block_f4_diagonal_variance_matches_full_covariance(self):
        combos = pd.DataFrame(
            [
                {"pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"},
                {"pop1": "A", "pop2": "C", "pop3": "B", "pop4": "D"},
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            full = f4_stats(
                pref,
                combos,
                unique_only=False,
                allsnps=False,
                resampling="nominal_blocks",
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            diagonal = f4_stats(
                pref,
                combos,
                unique_only=False,
                allsnps=False,
                resampling="nominal_blocks",
                covariance=False,
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
        self.assertIsNone(diagonal.cov)
        self.assertTrue(np.isfinite(diagonal.variances).all())
        np.testing.assert_allclose(diagonal.est, full.est)
        np.testing.assert_allclose(diagonal.se, full.se)

    def test_f4_block_cache_preserves_diagonal_variances(self):
        combos = pd.DataFrame(
            [
                {"pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"},
                {"pop1": "A", "pop2": "C", "pop3": "B", "pop4": "D"},
            ]
        )
        cached_stats = BlockStats(
            rows=combos,
            blocks=np.zeros((2, 3)),
            block_lengths=np.ones(3),
            stat="f4",
            est=np.array([0.1, 0.2]),
            cov=np.array([[4.0, 1.0], [1.0, 9.0]]),
        )
        requested = combos.iloc[::-1].reset_index(drop=True)
        from_covariance = f4_stats(
            F4BlockCache(cached_stats),
            requested,
            unique_only=False,
            covariance=False,
            verbose=False,
        )
        self.assertIsNone(from_covariance.cov)
        np.testing.assert_allclose(from_covariance.variances, [9.0, 4.0])
        np.testing.assert_allclose(from_covariance.se, [3.0, 2.0])

        cached_stats.cov = None
        cached_stats.variances = np.array([16.0, 25.0])
        from_variances = f4_stats(
            F4BlockCache(cached_stats),
            requested,
            unique_only=False,
            covariance=False,
            verbose=False,
        )
        self.assertIsNone(from_variances.cov)
        np.testing.assert_allclose(from_variances.variances, [25.0, 16.0])
        np.testing.assert_allclose(from_variances.se, [5.0, 4.0])

    def test_f4_block_cache_limits_missing_contrasts(self):
        cached_combos = pd.DataFrame(
            [{"pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"}]
        )
        cached_stats = BlockStats(
            rows=cached_combos,
            blocks=np.zeros((1, 3)),
            block_lengths=np.ones(3),
            stat="f4",
            est=np.array([0.1]),
            cov=np.array([[1.0]]),
        )
        requested = pd.DataFrame(
            [
                {"pop1": f"S{i}", "pop2": "T", "pop3": "R", "pop4": "O"}
                for i in range(6)
            ]
        )
        with self.assertRaises(ValueError) as ctx:
            f4_stats(
                F4BlockCache(cached_stats),
                requested,
                unique_only=False,
                verbose=False,
            )
        message = str(ctx.exception)
        self.assertIn("F4 cache is missing 6 requested contrasts", message)
        self.assertIn("Missing contrasts (first 4 of 6)", message)
        self.assertIn("f4(S3, T; R, O)", message)
        self.assertNotIn("f4(S4, T; R, O)", message)
        self.assertIn("... and 2 more", message)

    def test_covariance_dependent_workflows_reject_diagonal_only_mode(self):
        combos = pd.DataFrame(
            [
                {"pop1": "A", "pop2": "B", "pop3": "C", "pop4": "D"},
            ]
        )
        diagonal_stats = BlockStats(
            rows=combos,
            blocks=np.zeros((1, 3)),
            block_lengths=np.ones(3),
            stat="f4",
            est=np.array([0.1]),
            variances=np.array([4.0]),
        )
        with self.assertRaisesRegex(ValueError, "does not contain a full covariance"):
            f4_stats(
                F4BlockCache(diagonal_stats),
                combos,
                unique_only=False,
                covariance=True,
                verbose=False,
            )
        with self.assertRaisesRegex(ValueError, "qpWave and qpAdm require covariance=True"):
            qpwave_f4stats(
                None,
                left=["A", "B"],
                right=["C", "D"],
                covariance=False,
                verbose=False,
            )
        with self.assertRaisesRegex(ValueError, "f4_model_cache requires covariance=True"):
            f4_model_cache(
                None,
                pd.DataFrame([{"left": ["A", "B"], "right": ["C", "D"]}]),
                covariance=False,
                verbose=False,
            )

    def test_raw_and_cached_pairwise_f4_are_finite_with_an_absent_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pref = self._write_complete_eigenstrat(root)
            pref.with_suffix(".geno").write_text(
                "00111122\n" * 4 + "00221199\n" * 4 + "11002200\n" * 4
            )
            raw = qpdstat(
                pref,
                "A",
                "B",
                "C",
                "D",
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            blocks = f2_from_geno(
                pref,
                pops=["A", "B"],
                pops2=["C", "D"],
                blgsize=0.04,
                maxmiss=1,
                remove_na=False,
                adjust_pseudohaploid=False,
                allsnps=True,
                verbose=False,
            )
            cached = qpdstat(
                blocks,
                "A",
                "B",
                "C",
                "D",
                resampling="pairwise_counts",
                verbose=False,
            )
        self.assertTrue(np.isfinite(raw.loc[0, "est"]))
        self.assertTrue(np.isfinite(raw.loc[0, "se"]))
        self.assertTrue(np.isfinite(cached.loc[0, "est"]))
        self.assertTrue(np.isfinite(cached.loc[0, "se"]))
        self.assertNotAlmostEqual(raw.loc[0, "est"], cached.loc[0, "est"])

    def test_streamed_and_materialized_direct_f4_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_complete_eigenstrat(Path(tmp))
            streamed = qpdstat(
                pref, "A", "B", "C", "D", blgsize=0.04, chunk_size=3,
                adjust_pseudohaploid=False, stream=True, verbose=False,
            )
            materialized = qpdstat(
                pref, "A", "B", "C", "D", blgsize=0.04, stream=False,
                adjust_pseudohaploid=False, verbose=False,
            )
        self.assertEqual(streamed.loc[0, "n"], 12)
        pd.testing.assert_frame_equal(streamed, materialized)


class DirectF3Tests(unittest.TestCase):
    @staticmethod
    def _write_singleton_source_eigenstrat(root: Path) -> Path:
        pref = root / "singleton_source"
        pref.with_suffix(".ind").write_text(
            "A1 M A\nA2 F A\nB1 M B\nB2 F B\nC1 U C\n"
        )
        positions = [
            0.00,
            0.01,
            0.02,
            0.03,
            0.06,
            0.07,
            0.08,
            0.09,
            0.12,
            0.13,
            0.14,
            0.15,
        ]
        pref.with_suffix(".snp").write_text(
            "".join(f"s{i} 1 {cm:.2f} {i * 100} A G\n" for i, cm in enumerate(positions, 1))
        )
        pref.with_suffix(".geno").write_text(
            "\n".join(
                [
                    "02002",
                    "02200",
                    "20020",
                    "20222",
                    "00222",
                    "22000",
                    "00002",
                    "22220",
                    "02009",
                    "20029",
                    "00209",
                    "22029",
                ]
            )
            + "\n"
        )
        return pref

    @staticmethod
    def _pack_high_bit_codes(codes, record_len):
        raw = bytearray(record_len)
        for i, code in enumerate(codes):
            raw[i // 4] |= int(code) << (6 - 2 * (i % 4))
        return bytes(raw)

    @staticmethod
    def _write_binary_equivalents(eigen_pref: Path, root: Path) -> list[Path]:
        lines = eigen_pref.with_suffix(".geno").read_text().splitlines()
        geno = np.array(
            [[np.nan if c == "9" else int(c) for c in row] for row in lines],
            dtype=float,
        )
        ind_lines = eigen_pref.with_suffix(".ind").read_text().splitlines()
        snp_rows = [line.split() for line in eigen_pref.with_suffix(".snp").read_text().splitlines()]
        nsnp, nind = geno.shape

        packed = root / "equiv_packed"
        packed.with_suffix(".ind").write_text(eigen_pref.with_suffix(".ind").read_text())
        packed.with_suffix(".snp").write_text(eigen_pref.with_suffix(".snp").read_text())
        record_len = max(48, (nind + 3) // 4)
        header = f"GENO {nind} {nsnp} 0 0".encode().ljust(record_len, b"\0")
        payload = [header]
        for row in geno:
            codes = [3 if np.isnan(g) else int(g) for g in row]
            payload.append(DirectF3Tests._pack_high_bit_codes(codes, record_len))
        packed.with_suffix(".geno").write_bytes(b"".join(payload))

        tgeno = root / "equiv_tgeno"
        tgeno.with_suffix(".ind").write_text(eigen_pref.with_suffix(".ind").read_text())
        tgeno.with_suffix(".snp").write_text(eigen_pref.with_suffix(".snp").read_text())
        record_len = max(48, (nsnp + 3) // 4)
        header = f"TGENO {nind} {nsnp} 0 0".encode().ljust(48, b"\0")
        payload = [header]
        for col in geno.T:
            codes = [3 if np.isnan(g) else int(g) for g in col]
            payload.append(DirectF3Tests._pack_high_bit_codes(codes, record_len))
        tgeno.with_suffix(".tgeno").write_bytes(b"".join(payload))

        plink = root / "equiv_plink"
        fam = []
        for line in ind_lines:
            iid, sex, pop = line.split()
            fam.append(f"{pop} {iid} 0 0 {1 if sex == 'M' else 2} -9\n")
        plink.with_suffix(".fam").write_text("".join(fam))
        plink.with_suffix(".bim").write_text(
            "".join(
                f"{chrom} {snp} {cm} {pos} {a1} {a2}\n"
                for snp, chrom, cm, pos, a1, a2 in snp_rows
            )
        )
        bed = bytearray(b"\x6c\x1b\x01")
        plink_code = {0: 3, 1: 2, 2: 0}
        bytes_per_snp = (nind + 3) // 4
        for row in geno:
            raw = bytearray(bytes_per_snp)
            for i, g in enumerate(row):
                code = 1 if np.isnan(g) else plink_code[int(g)]
                raw[i // 4] |= code << (2 * (i % 4))
            bed.extend(raw)
        plink.with_suffix(".bed").write_bytes(bytes(bed))
        return [packed, tgeno, plink]

    def test_singleton_source_is_finite_and_matches_corrected_repeated_f4(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            f3 = qp3pop(pref, "A", "B", "C", blgsize=0.05, outgroupmode=True, verbose=False)
            swapped = qp3pop(pref, "A", "C", "B", blgsize=0.05, outgroupmode=True, verbose=False)
            repeated_f4 = qpdstat(
                pref,
                "A",
                "B",
                "A",
                "C",
                blgsize=0.05,
                apply_corr=True,
                verbose=False,
            )
        self.assertTrue(np.isfinite(f3.loc[0, "est"]))
        self.assertTrue(np.isfinite(f3.loc[0, "se"]))
        self.assertEqual(f3.loc[0, "n"], 8)
        self.assertAlmostEqual(f3.loc[0, "est"], swapped.loc[0, "est"])
        self.assertAlmostEqual(f3.loc[0, "se"], swapped.loc[0, "se"])
        self.assertAlmostEqual(f3.loc[0, "est"], repeated_f4.loc[0, "est"])
        self.assertAlmostEqual(f3.loc[0, "se"], repeated_f4.loc[0, "se"])

    def test_direct_common_panel_f4_honors_minac2_modes_and_streaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            kwargs = {
                "pop1": "A",
                "pop2": "B",
                "pop3": "C",
                "pop4": "A",
                "allsnps": False,
                "minac2": 2,
                "blgsize": 0.05,
                "verbose": False,
            }
            materialized = qpdstat(pref, **kwargs)
            streamed = qpdstat(pref, stream=True, chunk_size=3, **kwargs)
            with self.assertRaisesRegex(ValueError, "No SNPs remain after filtering"):
                qpdstat(pref, minac2=True, **{k: v for k, v in kwargs.items() if k != "minac2"})
        self.assertGreater(materialized.loc[0, "n"], 0)
        pd.testing.assert_frame_equal(streamed, materialized)

    def test_repeated_source_matches_corrected_f2_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = RawF4Tests._write_complete_eigenstrat(Path(tmp))
            repeated_f3 = qp3pop(
                pref, "A", "B", "B", blgsize=0.04, outgroupmode=True,
                adjust_pseudohaploid=False, verbose=False,
            )
            repeated_f4 = qpdstat(
                pref, "A", "B", "A", "B", blgsize=0.04,
                adjust_pseudohaploid=False, verbose=False,
            )
        self.assertAlmostEqual(repeated_f3.loc[0, "est"], repeated_f4.loc[0, "est"])
        self.assertAlmostEqual(repeated_f3.loc[0, "se"], repeated_f4.loc[0, "se"])

    def test_target_equal_to_source_is_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = RawF4Tests._write_complete_eigenstrat(Path(tmp))
            out = qp3pop(
                pref, "A", "A", "C", blgsize=0.04, outgroupmode=True,
                adjust_pseudohaploid=False, verbose=False,
            )
        self.assertAlmostEqual(out.loc[0, "est"], 0.0)
        self.assertAlmostEqual(out.loc[0, "se"], 0.0)

    def test_default_normalizes_by_target_heterozygosity(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = RawF4Tests._write_complete_eigenstrat(Path(tmp))
            normalized = qp3pop(
                pref,
                "A",
                "B",
                "C",
                blgsize=0.04,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            raw = qp3pop(
                pref,
                "A",
                "B",
                "C",
                blgsize=0.04,
                outgroupmode=True,
                adjust_pseudohaploid=False,
                verbose=False,
            )
        # Frozen analytical values for this fixture. The normalized value is
        # the block-jackknife ratio used by ADMIXTOOLS 2; raw is its
        # outgroupmode=TRUE numerator scale.
        self.assertAlmostEqual(normalized.loc[0, "est"], 0.0625)
        self.assertAlmostEqual(raw.loc[0, "est"], 5 / 36)
        self.assertNotAlmostEqual(normalized.loc[0, "est"], raw.loc[0, "est"])

    def test_singleton_target_raises_clear_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            for stream in (False, True):
                with self.subTest(stream=stream):
                    with self.assertRaises(ValueError) as caught:
                        qp3pop(
                            pref,
                            "C",
                            "A",
                            "B",
                            blgsize=0.05,
                            stream=stream,
                            verbose=False,
                        )
                    message = str(caught.exception)
                    self.assertIn("f3 cannot estimate 1 target population", message)
                    self.assertIn("'C'", message)
                    self.assertIn("For a biased estimate", message)

    def test_singleton_target_allows_explicit_uncorrected_raw_f3(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            with self.assertWarnsRegex(RuntimeWarning, "apply_corr=False"):
                out = qp3pop(
                    pref,
                    "C",
                    "A",
                    "B",
                    blgsize=0.05,
                    apply_corr=False,
                    outgroupmode=True,
                    verbose=False,
                )
        self.assertTrue(np.isfinite(out.loc[0, "est"]))
        self.assertTrue(np.isfinite(out.loc[0, "se"]))
        self.assertGreater(out.loc[0, "n"], 0)

    def test_f2_remove_na_error_names_nonfinite_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with self.assertRaisesRegex(
                    ValueError,
                    r"No blocks remain after remove_na=True: non-finite f2 values affect 1 population pair",
                ):
                    f2_from_geno(
                        pref,
                        pops=["A", "C"],
                        maxmiss=1,
                        poly_only=False,
                        remove_na=True,
                        allsnps=True,
                        verbose=False,
                    )

    def test_streaming_f4_singleton_warning_is_summarized_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with self.assertRaisesRegex(ValueError, "f4 produced 1 non-finite estimate"):
                    qpdstat(
                        pref,
                        "C",
                        "A",
                        "C",
                        "B",
                        blgsize=0.05,
                        stream=True,
                        verbose=False,
                    )
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertIn("f4 bias correction requires at least two", str(caught[0].message))
        self.assertIn("count < 2 in 2 of 3 blocks", str(caught[0].message))
        self.assertNotIn("Affected populations", str(caught[0].message))

    def test_pairwise_f4_errors_instead_of_returning_nonfinite_estimate(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = self._write_singleton_source_eigenstrat(Path(tmp))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                with self.assertRaises(ValueError) as caught:
                    qpdstat(
                        pref,
                        "C",
                        "A",
                        "C",
                        "B",
                        allsnps=False,
                        blgsize=0.05,
                        verbose=False,
                    )
        message = str(caught.exception)
        self.assertIn("f4 produced 1 non-finite estimate", message)
        self.assertIn("f4(C, A; C, B)", message)
        self.assertIn("pseudohaploid singletons", message)
        self.assertIn("allsnps=True", message)
        self.assertIn("apply_corr=False", message)
        self.assertIn("four distinct populations", message)

    def test_complete_direct_f3_matches_f2_derived_f3(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = RawF4Tests._write_complete_eigenstrat(Path(tmp))
            direct = qp3pop(
                pref,
                "A",
                "B",
                "C",
                blgsize=0.04,
                allsnps=False,
                poly_only=False,
                maxmiss=0,
                outgroupmode=True,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            direct_nominal = qp3pop(
                pref,
                "A",
                "B",
                "C",
                blgsize=0.04,
                allsnps=False,
                poly_only=False,
                maxmiss=0,
                outgroupmode=True,
                adjust_pseudohaploid=False,
                resampling="nominal_blocks",
                verbose=False,
            )
            blocks = f2_from_geno(
                pref,
                pops=["A", "B", "C"],
                blgsize=0.04,
                poly_only=False,
                maxmiss=0,
                remove_na=False,
                adjust_pseudohaploid=False,
                verbose=False,
            )
            cached = qp3pop(blocks, "A", "B", "C", verbose=False)
            cached_nominal = qp3pop(
                blocks,
                "A",
                "B",
                "C",
                resampling="nominal_blocks",
                verbose=False,
            )
        self.assertAlmostEqual(direct.loc[0, "est"], cached.loc[0, "est"])
        self.assertAlmostEqual(direct.loc[0, "se"], cached.loc[0, "se"])
        self.assertAlmostEqual(direct_nominal.loc[0, "est"], cached_nominal.loc[0, "est"])
        self.assertAlmostEqual(direct_nominal.loc[0, "se"], cached_nominal.loc[0, "se"])
        self.assertNotIn("n", direct_nominal.columns)

    def test_poly_only_retains_equal_segregating_frequencies(self):
        snps = pd.DataFrame(
            {
                "SNP": ["s1", "s2", "s3", "s4"],
                "CHR": [1, 1, 1, 1],
                "cm": [0.00, 0.01, 0.06, 0.07],
                "POS": [1, 2, 3, 4],
                "A1": ["A"] * 4,
                "A2": ["G"] * 4,
            }
        )
        afs = pd.DataFrame(
            {
                "A": [0.5, 0.0, 1.0, 0.5],
                "B": [0.5, 0.0, 1.0, 0.5],
                "C": [0.5, 0.0, 1.0, 0.5],
            },
            index=snps["SNP"],
        )
        counts = pd.DataFrame(4.0, index=afs.index, columns=afs.columns)
        stats = _f3_direct_blocks_from_afs(
            AfData(afs, counts, snps),
            pd.DataFrame([{"pop1": "A", "pop2": "B", "pop3": "C"}]),
            blgsize=0.05,
            poly_only=True,
            outgroupmode=True,
            verbose=False,
        )
        self.assertEqual(int(stats.snp_counts.sum()), 2)
        self.assertTrue(np.isfinite(stats.est[0]))

    def test_normalized_f3_weights_numerator_and_denominator(self):
        snps = pd.DataFrame(
            {
                "SNP": ["s1", "s2"],
                "CHR": [1, 1],
                "cm": [0.00, 0.01],
                "POS": [1, 2],
                "A1": ["A", "A"],
                "A2": ["G", "G"],
            }
        )
        afs = pd.DataFrame(
            {"A": [0.25, 0.5], "B": [0.0, 0.25], "C": [1.0, 0.75]},
            index=snps["SNP"],
        )
        counts = pd.DataFrame(4.0, index=afs.index, columns=afs.columns)
        stats = _f3_direct_blocks_from_afs(
            AfData(afs, counts, snps),
            pd.DataFrame([{"pop1": "A", "pop2": "B", "pop3": "C"}]),
            blgsize=0.05,
            snpwt=[2.0, 3.0],
            verbose=False,
        )
        # Unbiased target heterozygosities are 1/2 and 2/3, so the
        # mean of their weighted components is (2*1/2 + 3*2/3) / 2.
        self.assertAlmostEqual(stats.ratio_den[0, 0], 1.5)

    def test_streamed_and_materialized_paths_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            pref = RawF4Tests._write_complete_eigenstrat(Path(tmp))
            streamed = qp3pop(
                pref, "A", "B", "C", blgsize=0.04, chunk_size=3,
                adjust_pseudohaploid=False, stream=True, verbose=False,
            )
            materialized = qp3pop(
                pref, "A", "B", "C", blgsize=0.04, stream=False,
                adjust_pseudohaploid=False, verbose=False,
            )
        pd.testing.assert_frame_equal(streamed, materialized)

    def test_all_supported_formats_give_same_direct_f3(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eigen = RawF4Tests._write_complete_eigenstrat(root)
            prefixes = [eigen] + self._write_binary_equivalents(eigen, root)
            results = [
                qp3pop(
                    pref, "A", "B", "C", blgsize=0.04, chunk_size=3,
                    adjust_pseudohaploid=False, stream=True, verbose=False,
                )
                for pref in prefixes
            ]
        for result in results[1:]:
            pd.testing.assert_frame_equal(result, results[0])


class NominalMissingBlockTests(unittest.TestCase):
    def test_absent_block_deletion_leaves_full_estimate(self):
        loo = stats_to_loo(np.array([[1.0, np.nan, 3.0]]), [1, 10, 1])
        np.testing.assert_allclose(loo, [[3.0, 2.0, 1.0]])

    def test_single_finite_block_has_no_deletable_estimate(self):
        loo = stats_to_loo(np.array([[np.nan, 2.0, np.nan]]), [1, 10, 1])
        self.assertEqual(loo[0, 0], 2.0)
        self.assertTrue(np.isnan(loo[0, 1]))
        self.assertEqual(loo[0, 2], 2.0)

    def test_covariance_excludes_noncontributing_nominal_blocks(self):
        blocks = np.array([[1.0, np.nan, 3.0]])
        lengths = np.array([1.0, 10.0, 1.0])
        loo = stats_to_loo(blocks, lengths)
        cov, est = jackknife_cov(
            loo,
            lengths,
            contributes=np.isfinite(blocks),
        )
        self.assertAlmostEqual(est[0], 2.0)
        self.assertAlmostEqual(cov[0, 0], 1.0)


class QpAdmValidationTests(unittest.TestCase):
    def test_extra_positional_population_fails_before_reading_data(self):
        with patch("admixpy.fstats.qpwave_f4stats") as compute:
            with self.assertRaisesRegex(
                ValueError,
                r"Specify only one of left or sources.*qpadm\(data, target, left, right\)",
            ):
                qpadm("unused", "Chimp", "I41584_preQC", ["S1", "S2"], ["R0", "R1"])
        compute.assert_not_called()

    def test_conflicting_source_aliases_fail_before_reading_data(self):
        with patch("admixpy.fstats.qpwave_f4stats") as compute:
            with self.assertRaisesRegex(ValueError, "sources is an alias for left"):
                qpadm("unused", "Target", left=["S1"], right=["R0", "R1"], sources=["S2"])
        compute.assert_not_called()

    def test_impossible_rank_has_explicit_error(self):
        for fit in (qpadm_weights, qpadm_fit):
            for shape, rank in (((12, 4), 11), ((2, 4), 3), ((2, 4), -1)):
                with self.subTest(fit=fit.__name__, shape=shape, rank=rank):
                    with self.assertRaisesRegex(ValueError, "qpAdm rank .* is incompatible with f4 matrix shape"):
                        fit(np.zeros(shape), np.eye(np.prod(shape)), rank)

    def test_valid_single_source_fit_is_unchanged(self):
        fit = qpadm_fit(np.array([[0.1, 0.2]]), np.eye(2), rank=0)
        np.testing.assert_array_equal(fit["weights"], [1.0])
        np.testing.assert_array_equal(fit["fitted"], [[0.0, 0.0]])
        self.assertAlmostEqual(fit["chisq"], 0.05)
        self.assertEqual(fit["dof"], 2)

    def test_covariance_inverse_rejects_nonfinite_values_explicitly(self):
        with self.assertRaisesRegex(
            ValueError,
            "Covariance matrix contains 1 non-finite entry; cannot compute its inverse",
        ):
            _qinv_from_cov(np.array([[np.nan]]), fudge=0.0001)

    def test_qpadm_error_names_contrasts_with_nonfinite_covariance(self):
        rows = pd.DataFrame(
            [
                {"pop1": "S1", "pop2": "Target", "pop3": "R1", "pop4": "R0"},
                {"pop1": "S2", "pop2": "Target", "pop3": "R1", "pop4": "R0"},
            ]
        )
        f4 = BlockStats(
            rows=rows,
            blocks=np.zeros((2, 2)),
            block_lengths=np.ones(2),
            stat="f4",
            loo=np.zeros((2, 2)),
            est=np.array([0.1, 0.2]),
            cov=np.array([[1.0, np.nan], [np.nan, 1.0]]),
        )
        qpw = QpWaveStats(
            f4=f4,
            left=["Target", "S1", "S2"],
            right=["R0", "R1"],
            left_base="Target",
            right_base="R0",
            row_pops=["S1", "S2"],
            col_pops=["R1"],
        )
        with patch("admixpy.fstats.qpwave_f4stats", return_value=qpw):
            with self.assertRaises(ValueError) as ctx:
                qpadm(
                    "unused",
                    "Target",
                    ["S1", "S2"],
                    ["R0", "R1"],
                    allsnps=False,
                    verbose=False,
                )
        message = str(ctx.exception)
        self.assertIn("qpAdm cannot fit the model", message)
        self.assertIn("2 non-finite covariance entries", message)
        self.assertIn("f4(S1, Target; R1, R0)", message)
        self.assertIn("f4(S2, Target; R1, R0)", message)
        self.assertIn("pseudohaploid singletons", message)
        self.assertIn("set apply_corr=False", message)

    def test_qpadm_error_does_not_recommend_disabled_correction(self):
        rows = pd.DataFrame(
            [{"pop1": "S1", "pop2": "Target", "pop3": "R1", "pop4": "R0"}]
        )
        f4 = BlockStats(
            rows=rows,
            blocks=np.zeros((1, 2)),
            block_lengths=np.ones(2),
            stat="f4",
            loo=np.zeros((1, 2)),
            est=np.array([np.nan]),
            cov=np.array([[np.nan]]),
        )
        qpw = QpWaveStats(
            f4=f4,
            left=["Target", "S1"],
            right=["R0", "R1"],
            left_base="Target",
            right_base="R0",
            row_pops=["S1"],
            col_pops=["R1"],
        )
        with patch("admixpy.fstats.qpwave_f4stats", return_value=qpw):
            with self.assertRaises(ValueError) as ctx:
                qpadm(
                    "unused",
                    "Target",
                    ["S1"],
                    ["R0", "R1"],
                    allsnps=False,
                    apply_corr=False,
                    verbose=False,
                )
        self.assertNotIn("set apply_corr=False", str(ctx.exception))

    def test_qpwave_error_names_contrasts_with_nonfinite_covariance(self):
        rows = pd.DataFrame(
            [
                {"pop1": "S1", "pop2": "Target", "pop3": "R1", "pop4": "R0"},
                {"pop1": "S2", "pop2": "Target", "pop3": "R1", "pop4": "R0"},
            ]
        )
        f4 = BlockStats(
            rows=rows,
            blocks=np.zeros((2, 2)),
            block_lengths=np.ones(2),
            stat="f4",
            loo=np.zeros((2, 2)),
            est=np.array([0.1, 0.2]),
            cov=np.array([[1.0, np.nan], [np.nan, 1.0]]),
        )
        qpw = QpWaveStats(
            f4=f4,
            left=["Target", "S1", "S2"],
            right=["R0", "R1"],
            left_base="Target",
            right_base="R0",
            row_pops=["S1", "S2"],
            col_pops=["R1"],
        )
        with patch("admixpy.fstats.qpwave_f4stats", return_value=qpw):
            with self.assertRaises(ValueError) as ctx:
                qpwave(
                    "unused",
                    ["Target", "S1", "S2"],
                    ["R0", "R1"],
                    allsnps=False,
                    verbose=False,
                )
        message = str(ctx.exception)
        self.assertIn("qpWave cannot test ranks", message)
        self.assertIn("f4(S1, Target; R1, R0)", message)
        self.assertIn("f4(S2, Target; R1, R0)", message)


if __name__ == "__main__":
    unittest.main()
