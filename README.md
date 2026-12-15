# AdmixPy

Fast population-genetic f-statistics, qpAdm, qpWave, reference PCA with projection,
and single-pulse admixture dating in Python. Requires Python 3.10 or newer.

For function signatures, options, result objects, and method details, see the
[API reference](REFERENCE.md). See the [changelog](CHANGELOG.md) for changes.

## Installation

Using a virtual environment is recommended:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install admixpy
```

Upgrade an existing installation with `python -m pip install --upgrade admixpy`.
To install a source checkout, run `python -m pip install -e .` from its root.
Check the installed version with:

```bash
python -c "import admixpy; print(admixpy.__version__)"
```

## Input data

Use a dataset prefix without a file extension. Supported layouts are
EIGENSTRAT text, packed AncestryMap, TGENO, and SNP-major PLINK binary files.
Population names must match the `.ind` population column or PLINK `.fam` FID.
Genotype layout detection is automatic.

Most f-statistic and ancestry-model functions also accept precomputed f2 blocks.
Admixture dating requires individual genotypes and a genetic map. See
[input conventions](REFERENCE.md#input-conventions) and
[missingness and resampling](REFERENCE.md#missingness-and-resampling) before
comparing analyses with different input types.

## Quick start

The population names below are placeholders, replace them with labels in your data.

```python
import admixpy as ap

prefix = "/path/to/dataset_prefix"

# f4 statistic
stats = ap.f4(prefix, "Outgroup", "Reference", "Source", "Target")
print(stats)

# qpAdm: sources on the left, reference populations on the right
model = ap.qpadm(
    prefix,
    target="Target",
    sources=["SourceA", "SourceB"],
    right=["Outgroup", "ReferenceA", "ReferenceB", "ReferenceC"],
)
print(model)
model.weights.to_csv("ancestry_weights.csv", index=False)
```

qpAdm tests a proposed ancestry model relative to the selected references.
A model that is not rejected is not uniquely established as the historical model.
See [qpAdm and qpWave](REFERENCE.md#qpadm-and-qpwave) for rank tests, source
subsets, rotating models, batching, and result fields.

## F2 mixture models

```python
fit = ap.f2_model(prefix, "Target", ["SourceA", "SourceB"],
                  ["Outgroup", "ReferenceA", "ReferenceB", "ReferenceC"])
print(fit)
print(fit.weights)
```

`f2_model` fits nonnegative weights that sum to one to matched-SNP F2
contrasts. Its fit p-value is asymptotically conservative, so check source
resolution and held-out diagnostics alongside the fit. `f2_model_multi`
compares named source sets on a shared panel. See the [F2 model reference](REFERENCE.md#f2-models)
and [synthetic comparison with qpAdm](REFERENCE.md#synthetic-comparison-with-qpadm).

## SNP coverage and shared panels

```python
coverage = ap.snp_counts(prefix, pops=["Target", "SourceA", "SourceB", "Outgroup"])
print(coverage.samples)      # Called/missing SNPs per individual
print(coverage.populations)  # Population union coverage and >=2-allele sites
print(coverage.shared)       # Intersection across the selected populations

# Preview the common panel for an ordinary qpAdm model.
preview = ap.snp_counts(
    prefix,
    pops=["Target", "SourceA", "SourceB", "Outgroup"],
    analysis="qpadm",
    allsnps=False,
    leave_one_out=True,
)
print(preview.shared)         # Includes n_usable
print(preview.leave_one_out)  # Sites recovered by excluding each population
```

Use the complete population list and matching filters from your analysis.
`analysis="f2"` additionally applies the corrected F2 allele-count requirement.
See [SNP counts](REFERENCE.md#snp-counts) for denominators and filtering details.

## PCA and projection

You can fit PCA on modern references or higher-coverage ancient samples, then
project other samples onto the fitted axes.

```python
pca = ap.pca(
    prefix,
    pops=["ReferenceA", "ReferenceB", "ReferenceC"],
    project_pops=["AncientPopulation"],
    # iids=[...],          # Optional restriction of fitting individuals
    # project_iids=[...],  # Optional restriction of projected individuals
    n_components=10,
    # keepsnps=pruned_snp_ids,
    # max_snps=100_000,    # Optional reproducible cap, not LD pruning
)
pca.scores.to_csv("pca_scores.csv", index=False)

# Reuse the fixed PCA with another genotype dataset.
ap.write_pca("reference_pca", pca.model)
model = ap.read_pca("reference_pca")
projected = ap.pca(other_prefix, model=model, project_pops=["AncientPopulationB"])
```

Population selectors retain individual observations. Within either role,
supplying both population labels and IIDs takes their intersection. Projection
uses observed-SNP least squares with the fitted SNP panel and normalization.
Results include reference/projected roles and per-individual diagnostics.
See [PCA and projection](REFERENCE.md#pca-and-projection) for filtering,
model reuse, coordinate conventions, and memory requirements.

## Admixture dating

```python
date = ap.admixture_date(
    prefix,
    target="Target",
    sources=["SourceA", "SourceB"],
    # target_iids=["sample_id"],  # Optional individual selection
)
print(date)
date.curve.to_csv("admixture_covariance.csv", index=False)
```

This DATES-inspired estimator fits a single exponential to within-individual
ancestry covariance. It supports a single target individual or a group.
Use one representation per person and group individuals with similar sampling
ages and ancestry histories. Dates are in generations before sampling.
A `resolved` result summarizes numerical checks, it does not test whether the
chosen references describe a valid demographic model.

See [admixture dating](REFERENCE.md#admixture-dating) for every option, map units,
generation conventions, uncertainty, result tables, and diagnostic flags.

## Exploratory source screening

```python
screen = ap.screening(
    prefix,
    target="Target",
    candidates=["SourceA", "SourceB", "SourceC"],
    refs=["Outgroup", "ReferenceA", "ReferenceB", "ReferenceC", "ReferenceD"],
    # outgroup="Outgroup",  # Defaults to the first entry of refs
    source_sizes=[2, 3],
    # allsnps=True,  # Optional: use available SNPs per contrast with genotype input
)
print(screen)  # Five closest models per source count, with a source key
screen.models.to_csv("screen_models.csv", index=False)
screen.weights.to_csv("screen_weights.csv", index=False)
```

Screening loads one joint f4 basis and fits constrained source mixtures. Lower covariance-aware scores indicate closer fits relative to estimated uncertainty, these are descriptive scores, with no model-fit p-values.
Compare models within source count and check selected models with qpAdm.
Screening uses qpAdm's `f4(source, target; reference, outgroup)` contrast basis.
See [screening](REFERENCE.md#exploratory-source-screening) for scoring and output.

## Available analyses

| Analysis | Functions | Reference |
|---|---|---|
| f-statistics and differentiation | `f2`, `fst`, `f3`, `f4` | [Statistics](REFERENCE.md#statistics) |
| Relative affinity and ancestry ratios | `f4_proximity`, `f4_ratio` | [Statistics](REFERENCE.md#statistics) |
| Exploratory source mixtures | `screening` | [Screening](REFERENCE.md#exploratory-source-screening) |
| Constrained F2 mixtures | `f2_model`, `f2_model_multi` | [F2 models](REFERENCE.md#f2-models) |
| Ancestry models and rank tests | `qpadm`, `qpwave`, batch and rotation helpers | [Models](REFERENCE.md#qpadm-and-qpwave) |
| Reference PCA and projection | `pca`, `read_pca`, `write_pca` | [PCA](REFERENCE.md#pca-and-projection) |
| Single-pulse dating | `admixture_date` | [Dating](REFERENCE.md#admixture-dating) |
| Genotype conversion and filtering | Readers, allele-frequency conversion, SNP selection | [Genotypes](REFERENCE.md#genotype-utilities) |
| Reusable statistics | f2 IO, f4 caches, block and jackknife helpers | [Caches and blocks](REFERENCE.md#caches-and-blocks) |

## License

[MIT License](LICENSE).
