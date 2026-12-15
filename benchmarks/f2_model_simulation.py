"""Compare f2_model and qpAdm on paired synthetic population mixtures.

Run python benchmarks/f2_model_simulation.py --reference-panel both --out-dir results
from the admixpy checkout with admixpy installed. Fits use A and B. Simulated
targets include a valid mixture, a zero-weight source, an omitted contribution
from C, and a mixture outside the nonnegative weight range. The informative
panel uses relatives of A, B and C. The control preserves A/B contrasts and
removes the shared C drift from the references.
"""

import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

import admixpy as ap


TARGET = "Target"
SOURCES = ["Source_A", "Source_B"]
SOURCE_LOADINGS = np.array([(1, 0, 0), (0, 1, 0), (0.65, 0.35, 1)])
REFERENCE_PANELS = {
    "informative": {
        "R0_baseline": (0, 0, 0),
        "R1_A_relative": (0.9, 0.05, 0),
        "R2_B_relative": (0.05, 0.9, 0),
        "R3_C_relative": (0.3, 0.3, 1),
        "R4_AB_affinity": (0.45, 0.45, 0),
        "R5_AC_affinity": (0.65, 0.10, 0.6),
        "R6_BC_affinity": (0.10, 0.65, 0.6),
    },
    "c_blind": {
        "R0_baseline": (0, 0, 0),
        "R1_A_relative": (0.9, 0.05, 0),
        "R2_B_relative": (0.05, 0.9, 0),
        "R3_AB_balanced": (0.3, 0.3, 0),
        "R4_AB_affinity": (0.45, 0.45, 0),
        "R5_A_affinity": (0.65, 0.10, 0),
        "R6_B_affinity": (0.10, 0.65, 0),
    },
}
BLOCK_BP = 100_000
COVERAGE = ("complete", "pseudohaploid")
SCENARIOS = ("interior", "boundary", "missing_source", "outside_simplex")


def reference_design(panel_names):
    rows = []
    for name in panel_names:
        references = REFERENCE_PANELS[name]
        loadings = np.asarray(list(references.values()))
        contrast = loadings - loadings[0]
        ab = contrast @ (SOURCE_LOADINGS[0] - SOURCE_LOADINGS[1])
        omitted = contrast @ (SOURCE_LOADINGS[2] - np.array([0.65, 0.35]) @ SOURCE_LOADINGS[:2])
        rows.extend(dict(reference_panel=name, reference=reference, shared_A=a, shared_B=b,
                         shared_C=c, A_minus_B_vs_baseline=direction, C_specific_vs_baseline=signal)
                    for reference, (a, b, c), direction, signal in zip(references, loadings, ab, omitted))
    return pd.DataFrame(rows)


def synthetic_panel(rng, n_blocks, sites_per_block, scenario, coverage, missing_fraction, references):
    """Simulate shared allele-frequency drift and a target with known weights."""
    n = n_blocks * sites_per_block
    ancestral = rng.uniform(0.31, 0.69, (n, 1))
    # C has the same A/B affinities as the interior mixture plus its own drift.
    # A panel without C-related references cannot see that extra direction.
    loadings = np.vstack((SOURCE_LOADINGS, list(references.values())))
    block_scale = np.repeat(rng.uniform(0.6, 1.4, (n_blocks, 1)), sites_per_block, axis=0)
    shared = rng.uniform(-0.08, 0.08, (n, 3)) * block_scale
    private = rng.uniform(-0.035, 0.035, (n, len(loadings)))
    populations = ancestral + shared @ loadings.T + private
    true = {
        "interior": np.array([0.65, 0.35, 0]),
        "boundary": np.array([1., 0, 0]),
        "missing_source": np.array([0.65 * (1 - missing_fraction),
                                    0.35 * (1 - missing_fraction), missing_fraction]),
        "outside_simplex": np.array([1.12, -0.12, 0.]),
    }[scenario]
    target = populations[:, :3] @ true + rng.uniform(-0.04, 0.04, n) * block_scale[:, 0]
    freqs = np.column_stack((target, populations[:, :2], populations[:, 3:]))
    if np.any((freqs < 0) | (freqs > 1)):
        raise ValueError("Synthetic allele frequency fell outside [0, 1]")
    counts = np.full(freqs.shape, 24)
    if coverage == "pseudohaploid":
        counts[:, 0] = 2
        counts[:, 1] = 1
        counts[:, 3] = 1
        missing_probability = np.full(freqs.shape[1], 0.05)
        missing_probability[[0, 1, 3]] = [0.20, 0.30, 0.20]
        counts[rng.random(freqs.shape) < missing_probability] = 0
    # Keep the draws for unchanged populations identical across panel swaps.
    sampling_seeds = rng.integers(0, 2**32, size=freqs.shape[1])
    observed = np.column_stack([
        np.random.default_rng(seed).binomial(n_alleles, frequency)
        for seed, n_alleles, frequency in zip(sampling_seeds, counts.T, freqs.T, strict=True)
    ])
    complete = (counts > 0).all(axis=1)
    if not complete.any():
        raise ValueError("No complete synthetic SNPs")
    ids = np.arange(n)
    # Space simulated blocks so missing leading sites cannot merge blocks.
    snps = pd.DataFrame({
        "SNP": [f"s{i}" for i in ids[complete]], "CHR": 1,
        "POS": (ids // sites_per_block * 2 * BLOCK_BP + ids % sites_per_block + 1)[complete],
        "A1": "A", "A2": "C",
    })
    counts = counts[complete]
    populations = [TARGET, *SOURCES, *references]
    afs = pd.DataFrame(observed[complete] / counts, columns=populations)
    return ap.AfData(afs, pd.DataFrame(counts, columns=populations), snps), true


def estimate(data, method, weight_se, references):
    opts = {"verbose": False, "blgsize": BLOCK_BP, "poly_only": False}
    if method == "f2_model":
        fit = ap.f2_model(data, TARGET, SOURCES, references, heldout=False, **opts)
        row = fit.summary.iloc[0]
        if row.n_snps != len(data.afs):
            raise AssertionError("f2_model used a different SNP panel")
        return row.p, row.chisq, fit.weights.weight.to_numpy(), fit.weights.se.to_numpy()

    left = [TARGET, *SOURCES]
    # Haploid observations are intentional. The additive pairwise F2 bias terms
    # cancel in the disjoint-population f4 combinations on this shared panel.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"f2 used values with fewer than two.*",
                                category=RuntimeWarning)
        blocks = ap.afs_to_f2_blocks(data, pops1=left, pops2=references, apply_corr=False, **opts)["f2_blocks"]
    if not np.all(blocks.snp_counts.sum(axis=2) == len(data.afs)):
        raise AssertionError("qpAdm used a different SNP panel")
    fit = ap.qpadm(blocks, TARGET, SOURCES, references, getcov=weight_se, popdrop=False, verbose=False)
    row = fit.rankdrop.loc[fit.rankdrop.f4rank == len(SOURCES) - 1].iloc[0]
    return row.p, row.chisq, fit.weights.weight.to_numpy(), fit.weights.se.to_numpy()


def run(args, panel_names):
    rows = []
    coverage_types = COVERAGE if args.coverage == "both" else (args.coverage,)
    for panel, coverage, scenario in product(panel_names, coverage_types, SCENARIOS):
        references = REFERENCE_PANELS[panel]
        for replicate in range(args.replicates):
            # Share latent draws within each replicate so tests can be paired.
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, replicate]))
            data, truth = synthetic_panel(rng, args.blocks + args.test_blocks, args.sites_per_block,
                                          scenario, coverage, args.missing_fraction, references)
            training = data.snpfile.POS.to_numpy() < args.blocks * 2 * BLOCK_BP
            train = ap.AfData(data.afs.loc[training], data.counts.loc[training], data.snpfile.loc[training])
            test = data.afs.loc[~training].to_numpy()
            if not len(test):
                raise ValueError("No complete synthetic SNPs in the test blocks")
            test_f2 = np.square(test[:, :3, None] - test[:, None, 3:]).mean(axis=0)
            for method in ("f2_model", "qpAdm"):
                row = dict(reference_panel=panel, coverage=coverage, scenario=scenario, replicate=replicate,
                           method=method, n_snps=len(train.afs), n_test_snps=len(test),
                           true_a=truth[0], true_b=truth[1], omitted_weight=truth[2], error="")
                start = perf_counter()
                try:
                    p, score, weights, se = estimate(train, method, args.weight_se, list(references))
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                    row.update(error=str(error))
                else:
                    residual = test_f2[0] - weights @ test_f2[1:]
                    test_rmse = np.sqrt(np.mean(np.square(residual - residual.mean())))
                    row.update(p=p, chisq=score, weight_a=weights[0], weight_b=weights[1],
                               se_a=se[0], se_b=se[1], test_rmse=test_rmse,
                               feasible=bool(np.all((weights >= -1e-8) & (weights <= 1 + 1e-8))))
                row.update(seconds=perf_counter() - start)
                rows.append(row)
    result = pd.DataFrame(rows)
    columns = ["p", "chisq", "weight_a", "weight_b", "se_a", "se_b", "feasible", "test_rmse"]
    return result.reindex(columns=[*result.columns, *(c for c in columns if c not in result)])


def summarize(results, alpha):
    rows = []
    keys = ["reference_panel", "coverage", "scenario", "method"]
    for (panel, coverage, scenario, method), group in results.groupby(keys, sort=False):
        valid = group.loc[np.isfinite(group.p)]
        rejected = int((valid.p < alpha).sum())
        interval = (binomtest(rejected, len(valid)).proportion_ci(method="wilson")
                    if len(valid) else None)
        null = scenario in {"interior", "boundary"}
        estimates = group[["weight_a", "weight_b"]].to_numpy()
        truth = group[["true_a", "true_b"]].to_numpy()
        se = group[["se_a", "se_b"]].to_numpy()
        error = estimates - truth
        finite_se = np.isfinite(se)
        coverage_95 = (np.abs(error) <= 1.96 * se)[finite_se]
        rows.append(dict(
            reference_panel=panel, coverage=coverage, scenario=scenario, method=method,
            n=len(group), n_valid=len(valid),
            rank_or_fit_rejection=rejected / len(valid) if len(valid) else np.nan,
            rejection_95_low=interval.low if interval else np.nan,
            rejection_95_high=interval.high if interval else np.nan,
            reject_or_infeasible=((valid.p < alpha) | valid.feasible.eq(False)).mean(),
            infeasible=valid.feasible.eq(False).mean(),
            weight_rmse=np.sqrt(np.mean(error[np.isfinite(error)] ** 2))
            if null and np.isfinite(error).any() else np.nan,
            n_weight_se=int(finite_se.sum()),
            weight_95_coverage=coverage_95.mean() if null and len(coverage_95) else np.nan,
            median_test_rmse=group.test_rmse.median(),
            median_seconds=group.seconds.median(),
        ))
    return pd.DataFrame(rows)


def matched_size_power(results, alpha):
    """Calibrate each test on even interior replicates, evaluate on odd ones."""
    rows = []
    for (panel, coverage, method), group in results.groupby(["reference_panel", "coverage", "method"], sort=False):
        valid = group.loc[np.isfinite(group.chisq) & np.isfinite(group.p)]
        null = valid.loc[valid.scenario == "interior"]
        calibration = np.sort(null.loc[null.replicate % 2 == 0, "chisq"])
        test = valid.loc[valid.replicate % 2 != 0].copy()
        resolution = 1 / (len(calibration) + 1)
        if resolution <= alpha:
            upper = len(calibration) - np.searchsorted(calibration, test.chisq, side="left")
            test["reject"] = (1 + upper) / (len(calibration) + 1) <= alpha
        else:
            test["reject"] = np.nan
        null_scores = test.loc[test.scenario == "interior", "chisq"]
        for scenario in ("missing_source", "outside_simplex"):
            alternative = test.loc[test.scenario == scenario]
            auc = (mannwhitneyu(alternative.chisq, null_scores).statistic /
                   (len(alternative) * len(null_scores))
                   if len(alternative) and len(null_scores) else np.nan)
            rows.append(dict(reference_panel=panel, coverage=coverage, method=method, scenario=scenario,
                             n_calibration=len(calibration), n_null_test=len(null_scores),
                             n_alternative_test=len(alternative), min_empirical_p=resolution,
                             heldout_false_rejection=test.loc[test.scenario == "interior", "reject"].mean(),
                             calibrated_power=alternative.reject.mean(), auc=auc))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=100, help="Replicates per scenario and coverage condition")
    parser.add_argument("--blocks", type=int, default=60)
    parser.add_argument("--test-blocks", type=int, default=10)
    parser.add_argument("--sites-per-block", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--missing-fraction", type=float, default=0.05)
    parser.add_argument("--coverage", choices=(*COVERAGE, "both"), default="both")
    parser.add_argument("--reference-panel", choices=(*REFERENCE_PANELS, "both"), default="informative")
    parser.add_argument("--weight-se", action="store_true", help="Also compute qpAdm jackknife weight SEs")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    if (args.replicates < 2 or args.blocks < 16 or args.test_blocks < 1
            or not 1 <= args.sites_per_block <= BLOCK_BP or args.seed < 0):
        parser.error("Require at least 2 replicates, 16 training blocks, one test block, "
                     "1–100,000 sites per block and a nonnegative seed")
    if not 0 < args.alpha < 1 or not 0 < args.missing_fraction < 1:
        parser.error("Require 0 < alpha < 1 and 0 < missing-fraction < 1")

    panel_names = tuple(REFERENCE_PANELS) if args.reference_panel == "both" else (args.reference_panel,)
    design = reference_design(panel_names)
    results = run(args, panel_names)
    summary = summarize(results, args.alpha)
    power = matched_size_power(results, args.alpha)
    print(design.round(4).to_string(index=False))
    print()
    print(summary.round(4).to_string(index=False))
    print("\nPower calibrated against the interior null within each panel and coverage condition")
    print(power.round(4).to_string(index=False))
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        reports = {"replicates": results, "summary": summary, "power": power, "reference_design": design}
        for name, frame in reports.items():
            frame.to_csv(args.out_dir / f"{name}.csv", index=False)
        settings = vars(args) | {"out_dir": str(args.out_dir), "admixpy_version": ap.__version__}
        (args.out_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
