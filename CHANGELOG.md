# Changelog

All notable changes to AdmixPy are documented in this file.

## 1.4.1 - 2026-12-17

- Improve qpAdm weight accuracy for small f4 contrasts by solving the weight
  equations directly. Lower-rank fits now use minimum-norm weights.

## 1.4.0 - 2026-12-15

- Add `f2_model` and `f2_model_multi` for constrained F2 mixture fits,
  matched SNP panels, fit and coverage diagnostics, and held-out chromosome checks.
- Add qpAdm mixture residuals, weight-system diagnostics, and local source-pair
  resolution diagnostics shared with F2 models.
- Add a paired synthetic benchmark comparing F2 models with qpAdm.

## 1.3.0 - 2026-12-01

- Add streaming `snp_counts` and `SNPCountsResult` for individual and population
  SNP coverage, shared observed/two-allele panels, `allsnps=False` analysis
  previews, and optional leave-one-population-out diagnostics. Support all
  four genotype formats, existing SNP filters, pseudohaploid adjustment,
  individual selection, and zero-count results for empty panels.

- Default F2 and F2 block construction to `poly_only=False`. Correct the
  segregating-site filter to retain equal intermediate allele frequencies,
  preserving the negative finite-sample terms needed for unbiased F2.
- Add direct-genotype F2 `allsnps` modes: False intersects actual estimator
  eligibility across requested populations, including two observed allele
  copies for corrected F2; True retains sites per population pair. No extra
  `minac2=True` is needed for a shared corrected F2 panel. Existing cache
  objects preserve their original panels; `allsnps=True` requires genotypes.

## 1.2.0 - 2026-11-19

- Add `pca` for reference genotype PCA, optional projection in the same call,
  and projection onto a supplied `PCAModel`. Select fitting and projected
  individuals by population labels and/or IIDs without relabeling them.
- Add reference-only SNP QC, `keepsnps` panels, reproducible `max_snps` caps,
  observed-SNP least-squares projection, allele-order harmonization, and
  optional autoshrink-style correction of reference scores.
- Add `PCAResult` with pandas score/eigenvalue/diagnostic tables and portable
  PCA model persistence through `write_pca` and `read_pca`.
- Share genotype-prefix opening between PCA and streaming allele-frequency
  conversion. Preserve numeric-looking IDs and labels such as `NA` as strings.

## 1.1.2 - 2026-10-30

- Add `screening` for fast exploratory source-mixture fits using a reusable
  f4 basis and full joint target/source covariance. Return descriptive scores
  without model-fit p-values, numeric result tables, and a compact source-key
  display. When no outgroup is supplied, use the first reference.
- Allow `screening(allsnps=True)` to use available SNPs per contrast with
  genotype input; retain the common-panel `allsnps=False` default.
- Use qpAdm's exact source-target/reference-outgroup contrast basis in
  `screening`, retaining every reference contrast and its joint covariance.

## 1.1.1 - 2026-10-30

- Skip target individuals below `min_snps` in `admixture_date`, with warnings
  and recorded exclusions; raise an error if no usable targets remain.

## 1.1.0 - 2026-10-29

- Add `REFERENCE.md` for the public API, result objects, options, and method
  details; shorten the README to installation and common examples.
- Add `admixture_date` and `AdmixtureDateResult` for single-pulse
  admixture dating from individual genotypes, with FFT and direct covariance,
  chromosome-jackknife uncertainty, explicit genetic-map units, and fit diagnostics.
- Report both the fitted decay rate and the date
- Select individual target IDs with `target_iids`, matching the `iid` metadata
  column; omit it to use all individuals in the target population.
- Support finite negative genetic-map coordinates, including AADR chromosome
  starts, by normalizing each chromosome's origin without changing distances.

## 1.0.13 - 2026-10-19

- Require an explicit `outgroup` for `f4_proximity` instead of selecting the
  first reference automatically.

## 1.0.12 - 2026-10-19

- Accept lists for all five `f4_ratio` population arguments, with Cartesian
  combinations by default and positional pairing via `comb=False`.
- Default `f4_proximity` to the first reference as the outgroup when omitted.

## 1.0.10 - 2026-10-11

- Adjust `qpadm_rotate` argument order to `(data, target, leftright, rightfix=None)`.

## 1.0.9 - 2026-10-11

- Add `f4_proximity` to rank candidates by RMS f4 across a reference panel,
  with descriptive RMS Z-scores and minimum SNP counts.
- Validate proximity inputs, preserve undefined Z-scores, and compute only
  individual contrast variances by default.

## 1.0.8 - 2026-09-25

- Add qpAdm rotation and move qpAdm/qpWave code into dedicated modules.

## 1.0.7 - 2026-09-20

### Added

- Add `f4_ratio` with batch support, block-jackknife uncertainty, and
  denominator diagnostics.

## 1.0.6 - 2026-09-05

This release includes the qpAdm validation, covariance, population-drop, and
f-statistics performance improvements described below.

### Fixed

- Reject conflicting qpAdm source aliases, duplicate reference populations,
  invalid source/reference counts, and a left base different from the target
  before reading genotype data.
- Reject indefinite qpAdm/qpWave covariance matrices before testing model fit.
- Record f4 cache resampling methods and reject mismatched requests.
- Handle `minac2=2` when every population has at most one allele observation.
- Preserve explicit contrast bases in cached batch calculations.
- Fit population-drop models by inverting each subset covariance, with
  subset-specific regularization matching independent fits on the stored SNPs.
- Compare genuine parent/child models for population-drop nested tests, using
  one shared covariance treatment. Expose `nested_parent` and `nested_chisq`;
  suppress p-values for materially negative chi-square differences.

### Changed

- Batch suitable direct f4 contrasts using matrix products, preserving the
  general calculation for bias corrections and other unsupported cases.
- Compute pair counts without SNP-by-population-by-population arrays and decode
  packed TGENO bytes together, including unaligned SNP ranges.
- Compute genotype-batch covariance only for requested contrasts. The full
  batch cache initially has `stats.cov=None`.
- Add `qpadm(..., popdrop=False)` to skip source-subset fits. Summary-only
  `qpadm_multi` calls skip subset fits and weight covariance automatically.

## 1.0.4 - 2026-08-26

### Changed

- Simplified singleton-observation warnings by omitting affected population names.

## 1.0.3 - 2026-08-26

### Changed

- Improved diagnostics and added manual PyPI publishing.

## 1.0.2 - 2026-08-26

### Changed

- Preserve f2 cache blocks with missing pair estimates by default and retain
  pairwise SNP counts for missing-data-aware resampling.
- Report affected populations and contrasts when finite-sample correction or
  non-finite f4 inputs prevent f2, qpAdm, or qpWave calculations.

## 1.0.1 - 2026-08-21

### Changed

- Improved direct f3/f4, covariance, chromosome parsing, mutation filtering,
  and pseudohaploid-detection performance.
- Raise a clear error when a pseudohaploid singleton is used as an f3 target
  requiring bias correction or target-heterozygosity normalization.

## 1.0.0 - 2026-08-10

First stable release.

### Features

- Fast whole-dataset f-statistics, qpAdm, and qpWave analysis.
- f2, Hudson FST, f3, and f4 statistics with block-jackknife uncertainty.
- qpAdm and qpWave model fitting, rank tests, and qpAdm population-drop models.
- Direct EIGENSTRAT, PACKEDANCESTRYMAP, TGENO, and SNP-major PLINK input.
- Precomputed f2 block caches with per-pair SNP counts and FST components.
- Bounded-memory streaming for direct f3 and f4 workflows.
- Explicit missing-data, SNP-selection, and pseudohaploid correction options.

### Requirements

- Python 3.10 or newer is required.
