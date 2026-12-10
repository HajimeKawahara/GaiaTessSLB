# Gaia–TESS self-lensing binaries

Code and retained inputs for reproducing the SLB6/SLB5 analyses in
[doc_SLB6](https://github.com/HajimeKawahara/doc_SLB6).
SLB6 is TIC 382044802; SLB5 is TIC 272090787.
Analysis decisions, dated results, validation receipts and limitations belong
in [MCEG](mceg/README.md).

Manuscript-specific renderers, saved figure inputs, numerical table exports,
and provenance records are in [paper_materials](paper_materials/README.md).
That directory supplies the adopted Figures 3--5 and Table 1 noise rows;
the Overleaf checkout keeps the submission sources and included figure PDFs.

## Primary analyses

| Analysis | Adopted calculation | Manuscript product |
| --- | --- | --- |
| SLB6 pixels | Individual PRF centroids, 35 events and 2345 injections | Figure 1 |
| SLB5 pixels | 10 primary and 7 secondary PRF events, 1139 injections | Contamination discussion and saved diagnostics |
| SLB6 WD+MS | 40 primary + 36 secondary PDCSAP events, epoch RV + epoch AL, DA WD | Figure 2 (upper); Table 1; Figure 4 |
| SLB5 WD+MS | `full_DA`: 11 primary + 6 secondary windows, epoch RV + epoch AL | Figure 2 (lower); Table 1; Figure 4 |
| WD mass–period comparison | Adopted SLB6 WD and SLB5 DA posteriors, frozen comparison sample | Figure 4 |

The pixel and fitting selections serve different purposes and have different
event counts. Figure 2, Table 1 and the SLB6 point in Figure 4 use the
secondary-inclusive DA posterior. The SLB6 mass remains conditional on the WD
model. The original primary-only WD and NS posteriors and the earlier SLB5
catalogue-summary fit remain historical comparisons.

## Reproduce the saved figures and table

Use Python 3.12 on Linux. From the repository root:

```bash
python3.12 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r requirements-figures.txt
SLB_PYTHON=.venv-figures/bin/python bash run_results.sh all
```

This generates Figure 1, both blocks of Figure 2, Figure 4, the joint-parameter
table products (including the historical NS column), and the SLB5 pixel figures
under `results/reproduced/`, using the CPU and saved inputs. It does not start
sampling or download data. Each task records its generated-file hashes.
Choose a new output directory for another run:

```bash
SLB_PYTHON=.venv-figures/bin/python bash run_results.sh figure4 --outdir results/figure4_check
```

Tasks are `figure1`, `figure2`, `figure3`, `figure4`, `table1`, `pixels-slb5`,
and `all`. The tasks `figure2` and `figure3` produce the upper and lower blocks
of the combined Figure 2; `figure4` produces the period–mass plot. Existing
output directories are rejected. Figure 2 retains the correlated-noise
realization and includes the adopted sky-orbit insets.
The generators do not require a sibling manuscript checkout or edit its text.

Figure 2 uses pointwise model-prediction medians from 512 saved posterior draws
(128 per chain) for the curves, AL marks, sky coordinates, and residuals.
To recompute its display arrays from the frozen posteriors, rather than render
the saved arrays, use new output directories:

```bash
JAX_PLATFORMS=cpu .venv-figures/bin/python -m scripts.figures.pointwise_medians slb6 --outdir results/median_check/slb6
JAX_PLATFORMS=cpu .venv-figures/bin/python -m scripts.figures.pointwise_medians slb5 --outdir results/median_check/slb5
```

The code and retained reproducibility products are planned for public release
at manuscript submission. [MCEG](mceg/README.md) records the model assumptions,
evidence, analysis decisions, and their limitations using schema version 0.6.

## Refit or recompute pixels

Use the separate [fitting guide](scripts/fitting/README.md) for GPU sampling,
continuation and posterior analysis, including the dedicated
`run_slb6_secondary` entry point for the Figure 2 fit. The three older case names are `slb6-wd`,
`slb6-ns`, and `slb5-wd`. A typical new run is:

```bash
JAX_PLATFORMS=cuda .venv-nuts/bin/python -m scripts.fitting.run slb5-wd \
  --outdir results/runs/slb5_wd_new
```

The [pixel guide](README_pixels.md) covers both targets, PRF environments and
retrieval of omitted TESS images. Numerical pixel refits and MCMC runs are
separate from saved-result figure reproduction.

## Layout and retained inputs

- `scripts/pixels/`: image preparation, PRF fits, injections and diagnostics.
- `scripts/fitting/`: fit entry points, posterior analysis and epoch retrieval.
- `scripts/figures/`: manuscript renderers, Table 1 and Figure 5.
- `scripts/search/`: survey selection, search and candidate review.
- `scripts/followup/`: supplemental SED, radio, secondary and beaming checks.
- `scripts/common/`: archive clients and shared pulse-search utilities.
- `paper_materials/`: manuscript renderers, saved inputs and table/provenance records.
- `joint_slb/`, `slc6/`, `slb5_epochs/`: retained model implementations.
- `mceg/`: current evidence index, contracts and historical records.
- `data/`, `results/`: retained inputs, posterior samples and scientific products.
- `zenodo/`: the supplied comparison archive and its original licences.

The former root fit modules now use `slc6/ns.py`, `slc6/parallel_ou.py`,
`scripts/fitting/run_slb6_ns.py`, and `scripts/fitting/extend_slc6.py`.
Verification checks the archived original bytes and the pinned current files;
the fitting guide provides the supported entry points.
Historical `candidate_272090787` and `compact_pilot_20261207` result paths are
retained to preserve evidence references.

The saved-figure inputs and the adopted fits' selected photometry, epoch data,
cooling/atmosphere grids and posterior products are retained in Git. Large
TESS pixel cubes and survey-wide caches are omitted; full pixel or survey
reprocessing requires retrieval or the original cache. `data/reference/`
contains the manuscript baseline used to check the reproduced table.

New `data/` and `results/` files remain ignored by default. Retain selected new
scientific artifacts explicitly; do not add an entire cache. Reproduction
outputs are disposable and distinct from the adopted results.

## Validation and history

```bash
.venv-figures/bin/python -m scripts.validate_reproduction --products results/reproduced
.venv-figures/bin/python -m pip install pytest
JAX_PLATFORMS=cpu .venv-figures/bin/python -m pytest joint_slb -q
```

The [reorganization receipt](mceg/evidence/20261208/reorganization.json)
records the source mapping, preserved artifacts and actual checks.
[Historical search notes](mceg/history/pre_reorganization_20261208/README_search.md)
and the original source-layout snapshot remain in MCEG. Its index explains
how to evaluate older contracts against their recorded source layout.
