"""Streaming individual coverage and population SNP-intersection diagnostics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import genotypes as _geno
from .pca import _names, _positive_int, _select


@dataclass
class SNPCountsResult:
    samples: pd.DataFrame
    populations: pd.DataFrame
    shared: pd.DataFrame
    leave_one_out: pd.DataFrame
    settings: dict

    def __repr__(self):
        return (f"SNPCountsResult(n_samples={len(self.samples)}, "
                f"n_populations={len(self.populations)})\n\n"
                + self.shared.to_string(index=False))


def snp_counts(
    data, pops=None, *, iids=None, analysis=None, apply_corr=True,
    allsnps=False, leave_one_out=False, format=None,
    adjust_pseudohaploid=True, chunk_size=10_000, verbose=True,
    maxmiss=None, minmaf=0, maxmaf=0.5, minac2=False, outpop=None, outpop_scale=True,
    auto_only=True, poly_only=False, transitions=True, transversions=True,
    keepsnps=None,
) -> SNPCountsResult:
    """Count called sites and shared SNP panels without estimating statistics.

    ``analysis`` may be None, 'f2', 'f4', 'qpadm', 'qpwave', or 'screening'.
    Analysis previews support allsnps=False only. For f4, supply distinct
    populations (ordinary contrasts); repeated-population corrections are not
    modeled. All populations required by a model must be supplied in ``pops``.
    ``iids`` restricts individuals without changing population labels.

    Coverage tables use sites surviving the requested filters. By default,
    maxmiss=1 for coverage and 0 for analysis previews. Rates divide by n_panel.
    Leave-one-out counts rerun population-dependent filters after exclusion;
    an outpop is mandatory for filtering and is not excluded. Empty panels
    produce zero counts and NaN rates. Individual genotypes are required.
    """
    analyses = {None, 'f2', 'f4', 'qpadm', 'qpwave', 'screening'}
    if analysis not in analyses:
        raise ValueError(f"analysis must be one of {sorted(analyses - {None})} or None")
    if allsnps:
        raise ValueError("snp_counts previews only allsnps=False common panels")
    _positive_int(chunk_size, 'chunk_size')
    if maxmiss is None:
        maxmiss = 1 if analysis is None else 0
    if not 0 <= maxmiss <= 1:
        raise ValueError("maxmiss must be between 0 and 1")
    if not 0 <= minmaf <= maxmaf <= 0.5:
        raise ValueError("Require 0 <= minmaf <= maxmaf <= 0.5")
    if minac2 not in (False, True, 2):
        raise ValueError("minac2 must be False, True, or 2")
    if keepsnps is not None:
        keepsnps = [keepsnps] if isinstance(keepsnps, str) else list(keepsnps)
        if keepsnps:
            keepsnps = _names(keepsnps, 'keepsnps')
    pops, iids = _names(pops, 'pops'), _names(iids, 'iids')
    dataset = _geno._open_genotypes(data, format)
    selected = _select(dataset.ind, pops, iids)
    ind = dataset.ind.iloc[selected].reset_index(drop=True)
    popnames = pops if pops is not None else list(dict.fromkeys(ind.population))
    empty = set(popnames) - set(ind.population)
    if empty:
        raise ValueError(f"No selected individuals in populations: {sorted(empty)}")
    if outpop is not None and outpop not in popnames:
        raise ValueError("outpop must be among the selected populations")
    pop_indices = {p: i for i, p in enumerate(popnames)}
    groups = np.array([pop_indices[p] for p in ind.population])
    ntest = _geno._ntest(adjust_pseudohaploid, len(dataset.snp))
    ploidy = np.full(len(ind), 2.0)
    if adjust_pseudohaploid and ntest:
        ploidy = _geno._detect_pseudohaploid(
            dataset.read(1, ntest, selected), groups, adjust_pseudohaploid)

    def chunks():
        for start, g in dataset.iter_chunks(selected, chunk_size):
            afs, counts = _geno._geno_to_af_arrays(g, groups, popnames, ploidy)
            snp = dataset.snp.iloc[start:start + len(g)].reset_index(drop=True)
            yield g, _geno.AfData(pd.DataFrame(afs, columns=popnames),
                                 pd.DataFrame(counts, columns=popnames), snp)

    # Mode 2 exempts globally singleton populations, never chunk-local ones.
    maxima = np.zeros(len(popnames))
    if minac2 == 2 and keepsnps is None:
        for _, afdat in chunks():
            maxima = np.maximum(maxima, afdat.counts.max(axis=0).to_numpy())
    options = dict(maxmiss=maxmiss, minmaf=minmaf, maxmaf=maxmaf,
                   minac2=False if minac2 == 2 else minac2, outpop=outpop,
                   auto_only=auto_only, poly_only=poly_only,
                   transitions=transitions, transversions=transversions,
                   keepsnps=keepsnps)

    def mask(afdat, columns):
        sub = _geno.AfData(afdat.afs[columns], afdat.counts[columns], afdat.snpfile)
        filter_options = dict(options)
        if analysis is not None:
            filter_options["poly_only"] = False
        keep = _geno._aftable_keep_mask(sub, **filter_options)
        if minac2 == 2 and keepsnps is None:
            required = [p for p in columns if maxima[pop_indices[p]] > 1]
            if required:
                keep &= (sub.counts[required].to_numpy() > 1).all(axis=1)
        return keep

    def shared_counts(afdat, columns, keep):
        observed = np.isfinite(afdat.afs[columns].to_numpy()).all(axis=1)
        ge2 = (afdat.counts[columns].to_numpy() > 1).all(axis=1)
        usable = observed & (ge2 if analysis == 'f2' and apply_corr else True)
        if analysis is not None and outpop is not None and outpop_scale:
            p = afdat.afs[outpop].to_numpy()
            usable &= np.isfinite(p) & (p > 0) & (p < 1)
        # Analysis constructors apply polymorphism even with keepsnps.
        if analysis is not None and poly_only:
            usable &= _geno.is_polymorphic(afdat.afs[columns])
        return np.array([keep.sum(), (keep & observed).sum(),
                         (keep & ge2).sum(), (keep & usable).sum()], dtype=np.int64)

    called = np.zeros(len(ind), dtype=np.int64)
    observed = np.zeros(len(popnames), dtype=np.int64)
    ge2 = observed.copy()
    totals = np.zeros(4, dtype=np.int64)
    excluded = [p for p in popnames if p != outpop] if leave_one_out and len(popnames) > 1 else []
    loo = {p: np.zeros(4, dtype=np.int64) for p in excluded}
    _geno._log(f"Counting SNPs in {len(ind)} samples and {len(popnames)} populations", verbose)
    for g, afdat in chunks():
        keep = mask(afdat, popnames)
        called += np.isfinite(g[keep]).sum(axis=0)
        observed += (afdat.counts.to_numpy()[keep] > 0).sum(axis=0)
        ge2 += (afdat.counts.to_numpy()[keep] > 1).sum(axis=0)
        totals += shared_counts(afdat, popnames, keep)
        for p in excluded:
            columns = [q for q in popnames if q != p]
            loo[p] += shared_counts(afdat, columns, mask(afdat, columns))
    n_panel = int(totals[0])
    samples = ind[['iid', 'population']].copy()
    samples['n_called'] = called
    samples['n_missing'] = n_panel - called
    samples['call_rate'] = called / n_panel if n_panel else np.nan
    populations = pd.DataFrame(dict(
        population=popnames, n_samples=[int((groups == i).sum()) for i in range(len(popnames))],
        n_observed=observed, n_ge2_alleles=ge2))
    populations['call_rate'] = observed / n_panel if n_panel else np.nan
    columns = ['n_panel', 'n_shared_observed', 'n_shared_ge2_alleles', 'n_usable']
    shared = pd.DataFrame([totals], columns=columns)
    loo_rows = []
    metric = 3 if analysis is not None else 1
    for p, values in loo.items():
        loo_rows.append(dict(population=p, n_panel=int(values[0]),
                             n_shared_without=int(values[metric]),
                             n_gained=int(values[metric] - totals[metric])))
    if analysis is None:
        shared = shared.drop(columns='n_usable')
    from . import __version__
    settings = dict(version=__version__, pops=popnames, iids=ind.iid.tolist(),
                    analysis=analysis, apply_corr=apply_corr, allsnps=False,
                    adjust_pseudohaploid=adjust_pseudohaploid, format=dataset.format,
                    chunk_size=chunk_size, leave_one_out=leave_one_out,
                    outpop_scale=outpop_scale, **{**options, 'minac2': minac2})
    return SNPCountsResult(samples, populations, shared,
                           pd.DataFrame(loo_rows, columns=['population', 'n_panel',
                                                          'n_shared_without', 'n_gained']), settings)
