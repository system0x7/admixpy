"""Fit prespecified convex mixtures to matched-SNP F2 contrasts."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import helmert
from scipy.optimize import minimize

from ._resolution import resolution_lines, source_resolution, validate_threshold
from .fstats import (
    _as_pop_list, _chi2_sf, _count_jackknife, _format_pvalue,
    _format_significant, _log, _require_unique_pops,
    _retained_stream_blocks,
)
from .genotypes import AfData, _aftable_keep_mask, _prepare_allele_frequencies, get_block_lengths


_AUTO_AF_TABLE_BYTES = 256 * 1024**2


def _display(frame):
    formatters = {
        col: _format_pvalue if col == "p" else _format_significant
        for col in frame.select_dtypes(include="floating")
    }
    return frame.to_string(index=False, formatters=formatters, na_rep="—")


def _fit_display(summary, *, batch=False):
    key = ["model"] if batch else []
    fit = ["status", "chisq", "dof", "p", "heldout_rmse", "n_heldout_chromosomes", "offset"]
    coverage = ["n_snps", "min_snps_per_contrast", "max_snps_per_contrast",
                "n_blocks", "min_blocks_per_contrast", "covariance_rank"]
    resolution = ["source_singular_values", "weight_se_status", "test_limit"]
    frames = [summary[key + columns].copy() for columns in (fit, coverage, resolution)]
    frames[-1]["source_singular_values"] = frames[-1]["source_singular_values"].map(
        lambda values: ", ".join(_format_significant(value, 3) for value in values) or "—"
    )
    return "\n\n".join(_display(frame) for frame in frames)


@dataclass
class F2ModelResult:
    target: str
    sources: list[str]
    references: list[str]
    summary: pd.DataFrame
    weights: pd.DataFrame
    residuals: pd.DataFrame
    heldout: pd.DataFrame
    coverage: pd.DataFrame
    settings: dict
    resolution: pd.DataFrame | None = None

    def __repr__(self):
        baseline = self.settings["reference_baseline"]
        panel = self.settings["overlap"]
        if baseline is not None:
            panel += f", baseline={baseline!r}"
        return "\n".join([
            f"F2ModelResult(target={self.target!r}, panel={panel})",
            f"Fit at alpha={self.settings['alpha']:g} (asymptotically conservative p)",
            _fit_display(self.summary),
            "",
            "Weights (chromosome range from leave-one-chromosome-out refits)",
            _display(self.weights.drop(columns="model")),
            *resolution_lines(self.resolution),
            "",
            "F2 residuals by reference" if baseline is None else "F2 contrast residuals by reference",
            _display(self.residuals),
        ])


@dataclass
class F2ModelMultiResult:
    target: str
    models: pd.DataFrame
    weights: pd.DataFrame
    coverage: pd.DataFrame
    settings: dict
    results: dict[str, F2ModelResult]

    def __getitem__(self, model: str) -> F2ModelResult:
        return self.results[model]

    def __repr__(self):
        baseline = self.settings["reference_baseline"]
        panel = self.settings["overlap"]
        if baseline is not None:
            panel += f", baseline={baseline!r}"
        return "\n".join([
            f"F2ModelMultiResult(target={self.target!r}, panel={panel})",
            f"Fit at alpha={self.settings['alpha']:g} (asymptotically conservative p)",
            _fit_display(self.models, batch=True),
            "",
            "Weights (chromosome range from leave-one-chromosome-out refits)",
            _display(self.weights),
        ])


@dataclass
class _MatchedBlocks:
    sums: np.ndarray
    counts: np.ndarray
    coverage: pd.DataFrame
    references: list[str]
    baseline: str | None


def _population_list(values, name):
    pops = _as_pop_list(values)
    if not pops or any(not isinstance(pop, str) or not pop.strip() for pop in pops):
        raise ValueError(f"{name} must contain nonempty population names")
    _require_unique_pops(pops, name)
    return pops


def _af_chunks(data, populations, format, adjust_pseudohaploid, chunk_size, verbose, *, stream):
    if not isinstance(data, AfData):
        if not isinstance(data, (str, Path)):
            raise TypeError("data must be a genotype prefix or AfData")
        prepared = _prepare_allele_frequencies(
            data, None, populations, format, adjust_pseudohaploid, verbose,
        )
        table_bytes = 2 * np.dtype(float).itemsize * len(prepared.dataset.snp) * len(populations)
        if stream is None:
            stream = table_bytes > _AUTO_AF_TABLE_BYTES
        if stream:
            return partial(prepared.iter_chunks, chunk_size, False)
        _log("Reading selected allele frequencies into memory", verbose)
        data = prepared.materialize(chunk_size, False)

    _require_unique_pops(list(data.afs.columns), "AfData columns")
    missing = [pop for pop in populations if pop not in data.afs]
    if missing:
        raise ValueError(f"Populations missing from AfData: {missing}")
    if len(data.afs) != len(data.snpfile) or not data.afs.index.equals(data.counts.index):
        raise ValueError("AfData allele frequencies, counts and SNP metadata must have aligned rows")

    def chunks():
        for start in range(0, len(data.afs), chunk_size):
            rows = slice(start, start + chunk_size)
            yield AfData(
                data.afs.iloc[rows][populations],
                data.counts.iloc[rows][populations],
                data.snpfile.iloc[rows].reset_index(drop=True),
            )

    return chunks


def _matched_blocks(chunks, n_left, references, *, overlap, baseline, blgsize,
                    poly_only, transitions, transversions, auto_only, keepsnps, verbose):
    # The first pass collects the SNP layout and, when needed, joint reference coverage.
    candidate_masks, layouts = [], []
    automatic = overlap == "per-contrast" and baseline is None
    joint = np.zeros((len(references), len(references)))
    keepsnps = None if keepsnps is None else set(keepsnps)
    _log("Selecting matched SNP panels for F2 models", verbose)
    for chunk in chunks():
        keep = _aftable_keep_mask(
            chunk, maxmiss=1, transitions=transitions, transversions=transversions,
            auto_only=auto_only,
        )
        if {"A1", "A2"} <= set(chunk.snpfile.columns):
            a1 = chunk.snpfile.A1.astype(str).str.upper()
            a2 = chunk.snpfile.A2.astype(str).str.upper()
            keep &= (a1.isin(list("ACGT")) & a2.isin(list("ACGT")) & a1.ne(a2)).to_numpy()
        if keepsnps is not None:
            keep &= chunk.snpfile["SNP"].isin(keepsnps).to_numpy()
        afs = chunk.afs.to_numpy(float)
        keep &= np.isfinite(afs[:, :n_left]).all(axis=1)
        ref_observed = np.isfinite(afs[:, n_left:])
        if overlap == "common":
            keep &= ref_observed.all(axis=1)
        if automatic:
            observed = ref_observed[keep].astype(float)
            joint += observed.T @ observed
            if poly_only:
                complete = afs[keep]
                for allele in (0, 1):
                    left_fixed = (complete[:, :n_left] == allele).all(axis=1)
                    fixed = (complete[left_fixed, n_left:] == allele).astype(float)
                    joint -= fixed.T @ fixed
        candidate_masks.append(keep)
        if keep.any():
            snps = chunk.snpfile.reindex(columns=["CHR", "POS", "cm"]).loc[keep]
            layouts.append((snps, ref_observed[keep]))
    if not layouts:
        raise ValueError("No matched SNPs remain for the target, sources and references")

    if automatic:
        valid = (joint > 0).all(axis=1)
        if not valid.any():
            raise ValueError("No baseline reference shares SNPs with every other reference and all target/sources")
        scores = joint.sum(axis=1) - joint.diagonal()
        baseline = references[int(np.argmax(np.where(valid, scores, -1)))]
    base = None if baseline is None else references.index(baseline)
    other = [i for i in range(len(references)) if i != base]
    keep_chunks = []
    snp_parts = []
    retained_layouts = iter(layouts)
    # Scope the polymorphism test to the same populations as the SNP panel.
    panel_chunks = chunks() if poly_only else (None for _ in candidate_masks)
    for chunk, candidate in zip(panel_chunks, candidate_masks, strict=True):
        if not candidate.any():
            keep_chunks.append(candidate)
            continue
        snps, ref_observed = next(retained_layouts)
        if poly_only:
            afs = chunk.afs.to_numpy(float)[candidate]
            use = _panel_mask(afs, n_left, base, other, True, ref_observed).any(axis=1)
        elif base is None:
            use = np.ones(len(snps), dtype=bool)
        else:
            use = ref_observed[:, base] & ref_observed[:, other].any(axis=1)
        keep = candidate.copy()
        keep[candidate] = use
        keep_chunks.append(keep)
        snp_parts.append(snps.iloc[use])
    snps = pd.concat(snp_parts, ignore_index=True)
    if snps.empty:
        raise ValueError("No matched SNPs remain after applying the reference panels")
    lengths = get_block_lengths(snps, blgsize)
    starts = np.r_[0, np.cumsum(lengths)[:-1]]
    coverage = snps.iloc[starts][["CHR", "POS"]].reset_index(drop=True)
    coverage.columns = ["chromosome", "start_bp"]
    coverage["n_snps"] = lengths

    _log("Accumulating matched F2 blocks", verbose)
    block_sums, block_counts = [], []
    for afs, _ in _retained_stream_blocks(chunks(), keep_chunks, lengths):
        left, ref = afs[:, :n_left], afs[:, n_left:]
        mask = _panel_mask(afs, n_left, base, other, poly_only, np.isfinite(ref))
        if base is None:
            # Sum squared distances over the common panel without a SNP-by-pair cube.
            sums = (np.square(left).sum(axis=0)[:, None] + np.square(ref).sum(axis=0)
                    - 2 * left.T @ ref)
        else:
            # (p-r)^2 - (p-b)^2 = (r-b)(r+b-2p), on each pair's matched panel.
            differences = np.where(mask, ref[:, other] - ref[:, [base]], 0)
            reference_sums = np.where(mask, ref[:, other] + ref[:, [base]], 0)
            sums = (differences * reference_sums).sum(axis=0) - 2 * left.T @ differences
        block_counts.append(mask.sum(axis=0))
        block_sums.append(sums)

    counts = np.asarray(block_counts)
    labels = [references[i] for i in other]
    if base is not None:
        coverage = coverage.join(pd.DataFrame(counts, columns=labels).add_prefix("n_snps:"))
    if np.any(np.count_nonzero(counts, axis=0) < 2):
        missing = np.asarray(labels if base is not None else ["common panel"])[
            np.count_nonzero(counts, axis=0) < 2
        ]
        raise ValueError(f"Fewer than two observed genomic blocks for {', '.join(missing)}")
    return _MatchedBlocks(np.asarray(block_sums), counts, coverage, labels, baseline)


def _panel_mask(afs, n_left, base, other, poly_only, ref_observed):
    if base is None:
        if not poly_only:
            return np.ones((len(afs), 1), dtype=bool)
        return ((afs.min(axis=1) < 1) & (afs.max(axis=1) > 0))[:, None]
    mask = ref_observed[:, [base]] & ref_observed[:, other]
    if poly_only:
        left_and_base = afs[:, [*range(n_left), n_left + base]]
        ref = afs[:, n_left:][:, other]
        mask &= ((left_and_base.min(axis=1)[:, None] < 1) | (ref < 1))
        mask &= ((left_and_base.max(axis=1)[:, None] > 0) | (ref > 0))
    return mask


def _block_estimates(sums, counts):
    shape = sums.shape[1:]
    counts = np.broadcast_to(counts[:, None, :], sums.shape).reshape(len(sums), -1).T
    sums = sums.reshape(len(sums), -1).T
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    jacks = [_count_jackknife(row, n) for row, n in zip(means, counts)]
    estimates = np.asarray([jack.total for jack in jacks]).reshape(shape)
    # Normalize each statistic by its own number of contributing blocks.
    # A shared Gram matrix stays PSD even when panels have disjoint blocks.
    influence = np.asarray([jack.influence for jack in jacks])
    n_blocks = np.count_nonzero(counts, axis=1)
    influence /= np.sqrt(n_blocks[:, None])
    covariance = influence @ influence.T
    return estimates, covariance.reshape(shape + shape)


def _fit_weights(mean, covariance):
    """Minimize the covariance-weighted residual over nonnegative source weights."""
    n_sources = len(mean) - 1
    covariance_scale = np.max(np.abs(covariance))
    eps = np.finfo(float).eps
    floor_min = covariance_scale * eps if covariance_scale else max(np.max(np.square(mean)), eps)

    def evaluate(weights, *, details=False):
        coefficients = np.r_[1., -weights]
        residual = coefficients @ mean
        cov = np.einsum('i,iajb,j->ab', coefficients, covariance, coefficients, optimize=True)
        values, vectors = np.linalg.eigh(cov)
        floor = max(values[-1] * 1e-10, floor_min)
        # A clipped covariance can guide optimization. It never certifies a fit.
        inverse_residual = vectors @ ((vectors.T @ residual) / np.maximum(values, floor))
        score = float(residual @ inverse_residual)
        if details:
            return score, residual, cov, int((values > floor).sum())
        gradient = 2 * (-mean[1:] @ inverse_residual + np.einsum(
            'a,iajb,j,b->i', inverse_residual, covariance[1:], coefficients,
            inverse_residual, optimize=True))
        return score, gradient

    if n_sources == 1:
        weights = np.ones(1)
    else:
        constraint = {'type': 'eq', 'fun': lambda w: w.sum() - 1,
                      'jac': lambda w: np.ones_like(w)}
        starts = np.vstack((np.full(n_sources, 1 / n_sources), np.eye(n_sources)))
        fits = [minimize(evaluate, start, jac=True, method='SLSQP',
                         bounds=[(0., 1.)] * n_sources, constraints=constraint,
                         options={'ftol': 1e-9, 'maxiter': 250}) for start in starts]
        feasible = [fit for fit in fits if fit.success and np.isfinite(fit.fun)
                    and np.isclose(fit.x.sum(), 1, atol=1e-8, rtol=0)]
        if not feasible:
            raise RuntimeError('No source-weight optimization converged')
        weights = min(feasible, key=lambda fit: fit.fun).x
        weights /= weights.sum()
    score, residual, cov, rank = evaluate(weights, details=True)
    return weights, score, residual, cov, rank


def _weight_uncertainty(weights, source_means, residual_covariance, covariance_rank):
    """Local linear SEs for the sum-to-one fit and its whitened source directions."""
    if len(weights) == 1:
        return np.zeros(1), [], 'fixed by model'
    if covariance_rank < residual_covariance.shape[0]:
        return np.full_like(weights, np.nan), [], 'singular residual covariance'

    eigenvalues, eigenvectors = np.linalg.eigh(residual_covariance)
    basis = helmert(len(weights))
    directions = basis @ source_means @ eigenvectors / np.sqrt(eigenvalues)
    rotation, singular, _ = np.linalg.svd(directions, full_matrices=False)
    tolerance = np.finfo(float).eps * max(directions.shape) * singular[0]
    if len(singular) < len(basis) or singular[-1] <= tolerance:
        return np.full_like(weights, np.nan), singular.tolist(), 'unresolved source directions'
    if np.any(weights <= 1e-8):
        return np.full_like(weights, np.nan), singular.tolist(), 'boundary fit'

    # Invert the information in the sum-zero basis and map back to source weights.
    standard_errors = np.linalg.norm((basis.T @ rotation) / singular, axis=1)
    distance_to_boundary = np.minimum(weights, 1 - weights)
    status = ('near boundary' if np.any(distance_to_boundary <= 1.96 * standard_errors)
              else 'interior fit')
    return standard_errors, singular.tolist(), status


def _heldout_chromosomes(sums, counts, coverage, sources):
    """Refit on the remaining chromosomes and score the omitted chromosome."""
    chromosomes = coverage.chromosome.to_numpy()
    rows = []
    for chromosome in pd.unique(chromosomes):
        test = chromosomes == chromosome
        train = ~test
        if (np.count_nonzero(counts[train], axis=0) < 2).any():
            continue
        mean, covariance = _block_estimates(sums[train], counts[train])
        try:
            weights, _, _, _, _ = _fit_weights(mean, covariance)
        except RuntimeError:
            continue
        n = np.broadcast_to(counts[test].sum(axis=0), (sums.shape[2],))
        observed = n > 0
        test_mean = sums[test].sum(axis=0)[:, observed] / n[observed]
        residual = test_mean[0] - weights @ test_mean[1:]
        rows.append({
            "chromosome": chromosome, "n_snps": int(coverage.n_snps.to_numpy()[test].sum()),
            "n_contrast_observations": int(n.sum()),
            "weighted_contrast_sse": float(np.square(residual) @ n[observed]),
            "weights": dict(zip(sources, weights.tolist())),
        })
    return pd.DataFrame(rows, columns=[
        "chromosome", "n_snps", "n_contrast_observations", "weighted_contrast_sse", "weights",
    ])


def _fit_model(target, name, sources, left, references, blocks, settings, heldout):
    indices = [0, *(left.index(source) for source in sources)]
    raw_sums = blocks.sums[:, indices]
    common = blocks.baseline is None
    sums = raw_sums @ helmert(len(references)).T if common else raw_sums
    counts = blocks.counts
    n_contrasts = sums.shape[2]
    mean, covariance = _block_estimates(sums, counts)
    weights, statistic, residual, residual_cov, rank = _fit_weights(mean, covariance)
    se, singular, se_status = _weight_uncertainty(weights, mean[1:], residual_cov, rank)
    blocks_per_contrast = np.broadcast_to(np.count_nonzero(counts, axis=0), (n_contrasts,))
    enough_blocks = bool(np.all(blocks_per_contrast > n_contrasts))
    limits = []
    if rank < n_contrasts:
        limits.append("singular residual covariance")
    if not enough_blocks:
        limits.append("too few blocks per contrast")
        if len(sources) > 1:
            se[:] = np.nan
            se_status = "too few blocks"
    if n_contrasts <= len(sources) - 1:
        limits.append("too few contrasts for the number of sources")
    p = _chi2_sf(statistic, n_contrasts) if not limits else np.nan
    status = ("undetermined" if not np.isfinite(p) else
              "compatible" if p >= settings["alpha"] else "rejected")

    n = counts.sum(axis=0)
    offset = np.nan
    if common:
        raw = raw_sums.sum(axis=0) / n
        observed = raw[0]
        fitted = weights @ raw[1:]
        offset = float(np.mean(observed - fitted))
        fitted += offset
        residual = observed - fitted
    else:
        observed = mean[0]
        fitted = observed - residual
    residuals = pd.DataFrame({
        "reference": blocks.references, "n_snps": np.broadcast_to(n, (len(observed),)),
        "observed": observed, "fitted": fitted, "residual": residual,
    })

    fold_coverage = blocks.coverage if heldout else blocks.coverage.iloc[:0]
    folds = _heldout_chromosomes(sums, counts, fold_coverage, sources)
    fold_min = fold_max = np.full(len(sources), np.nan)
    heldout_rmse = np.nan
    if len(folds):
        fold_weights = pd.DataFrame(folds.weights.tolist(), columns=sources).to_numpy()
        fold_min, fold_max = fold_weights.min(axis=0), fold_weights.max(axis=0)
        heldout_rmse = np.sqrt(folds.weighted_contrast_sse.sum() / folds.n_contrast_observations.sum())

    summary = pd.DataFrame([{
        "model": name, "n_sources": len(sources), "status": status, "chisq": statistic,
        "dof": n_contrasts, "p": p, "test_limit": "; ".join(limits) or "—",
        "n_snps": int(blocks.coverage.n_snps.sum()), "min_snps_per_contrast": int(n.min()),
        "max_snps_per_contrast": int(n.max()), "n_blocks": len(counts),
        "min_blocks_per_contrast": int(blocks_per_contrast.min()),
        "covariance_rank": rank, "source_singular_values": tuple(singular),
        "weight_se_status": se_status, "heldout_rmse": heldout_rmse,
        "n_heldout_chromosomes": len(folds), "offset": offset,
    }])
    weight_table = pd.DataFrame({
        "model": name, "source": sources, "weight": weights, "se": se,
        "chromosome_min": fold_min, "chromosome_max": fold_max,
    })
    return F2ModelResult(
        target, sources, references, summary, weight_table, residuals, folds,
        blocks.coverage, settings,
        source_resolution(sources, weights, mean[1:], residual_cov,
                          settings["resolution_threshold"], available=enough_blocks and rank == n_contrasts),
    )


def f2_model(
    data,
    target: str,
    sources: Sequence[str],
    references: Sequence[str],
    *,
    overlap: str = "common",
    reference_baseline: str | None = None,
    blgsize: float = 0.05,
    poly_only: bool = False,
    alpha: float = 0.05,
    heldout: bool = True,
    resolution_threshold: float | None = 0.10,
    transitions: bool = True,
    transversions: bool = True,
    auto_only: bool = True,
    keepsnps=None,
    format: str | None = None,
    adjust_pseudohaploid: bool | int = True,
    chunk_size: int = 250_000,
    stream: bool | None = None,
    verbose: bool = True,
) -> F2ModelResult:
    """Fit a nonnegative, sum-to-one mixture to matched-SNP F2 contrasts.

    See :func:`f2_model_multi` for genotype reading options.
    """
    return f2_model_multi(
        data, target, {"model": sources}, references, overlap=overlap,
        reference_baseline=reference_baseline, blgsize=blgsize, poly_only=poly_only,
        alpha=alpha, heldout=heldout, resolution_threshold=resolution_threshold, transitions=transitions, transversions=transversions,
        auto_only=auto_only, keepsnps=keepsnps, format=format,
        adjust_pseudohaploid=adjust_pseudohaploid, chunk_size=chunk_size, stream=stream, verbose=verbose,
    )["model"]


def f2_model_multi(
    data,
    target: str,
    models: Mapping[str, Sequence[str]],
    references: Sequence[str],
    *,
    overlap: str = "common",
    reference_baseline: str | None = None,
    blgsize: float = 0.05,
    poly_only: bool = False,
    alpha: float = 0.05,
    heldout: bool = True,
    resolution_threshold: float | None = 0.10,
    transitions: bool = True,
    transversions: bool = True,
    auto_only: bool = True,
    keepsnps=None,
    format: str | None = None,
    adjust_pseudohaploid: bool | int = True,
    chunk_size: int = 250_000,
    stream: bool | None = None,
    verbose: bool = True,
) -> F2ModelMultiResult:
    """Compare named mixtures using SNPs matched across all candidate sources.

    For genotype prefixes, ``stream=None`` caches allele frequencies and
    counts when their estimated combined size is at most 256 MiB.
    Set ``stream=True`` to reread genotype chunks on each pass or
    ``stream=False`` to cache the selected populations regardless of size.
    """
    validate_threshold(resolution_threshold)
    if not isinstance(target, str) or not target.strip():
        raise ValueError("target must be a nonempty population name")
    if not isinstance(models, Mapping) or not models:
        raise ValueError("models must map one or more names to source populations")
    if any(not isinstance(name, str) or not name.strip() for name in models):
        raise ValueError("Model names must be nonempty strings")
    sources_by_model = {name: _population_list(sources, f"Sources for {name!r}")
                        for name, sources in models.items()}
    references = _population_list(references, "references")
    if len(references) < 3:
        raise ValueError("Supply at least three reference populations")
    all_sources = list(dict.fromkeys(source for sources in sources_by_model.values() for source in sources))
    left = [target, *all_sources]
    populations = [*left, *references]
    _require_unique_pops(populations, "Target, sources and references")
    if overlap not in {"common", "per-contrast"}:
        raise ValueError("overlap must be 'common' or 'per-contrast'")
    if reference_baseline is not None and (overlap != "per-contrast" or reference_baseline not in references):
        raise ValueError("reference_baseline must be a listed reference in per-contrast mode")
    if not 0 < alpha < 1 or not np.isfinite(blgsize) or blgsize <= 0:
        raise ValueError("Require 0 < alpha < 1 and a positive blgsize")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if stream is not None and not isinstance(stream, (bool, np.bool_)):
        raise ValueError("stream must be True, False or None")

    chunks = _af_chunks(data, populations, format, adjust_pseudohaploid, chunk_size, verbose, stream=stream)
    blocks = _matched_blocks(
        chunks, len(left), references, overlap=overlap, baseline=reference_baseline,
        blgsize=blgsize, poly_only=poly_only, transitions=transitions,
        transversions=transversions, auto_only=auto_only, keepsnps=keepsnps, verbose=verbose,
    )
    settings = {
        "overlap": overlap, "reference_baseline": blocks.baseline, "blgsize": blgsize,
        "poly_only": poly_only, "alpha": alpha, "heldout": heldout,
        "transitions": transitions, "transversions": transversions, "auto_only": auto_only,
        "resolution_threshold": resolution_threshold,
        "p_method": "asymptotically conservative fixed-weight chi-square",
    }
    results = {}
    for name, sources in sources_by_model.items():
        _log(f"Fitting F2 model {name!r}", verbose)
        results[name] = _fit_model(target, name, sources, left, references, blocks, settings, heldout)
    return F2ModelMultiResult(
        target, pd.concat([result.summary for result in results.values()], ignore_index=True),
        pd.concat([result.weights for result in results.values()], ignore_index=True),
        blocks.coverage, settings, results,
    )
