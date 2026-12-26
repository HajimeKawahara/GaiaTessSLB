# Gaia DR4 – TESS self-lensing binaries 
[![arXiv](https://img.shields.io/badge/arXiv-2612.16695-b31b1b.svg?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.16695)
[![Zenodo DOI for all versions](https://zenodo.org/badge/DOI/10.5281/zenodo.25073658.svg)](https://doi.org/10.5281/zenodo.25073658)

<img width="1738" height="450" alt="slb6_sap" src="https://github.com/user-attachments/assets/56cdad94-719f-42ae-a857-f1d82510fe4c" />

## [Gaia DR4–TESS pulse catalog](https://secondearths.sakura.ne.jp/GaiaTessSLB/)

GaiaTessSLB [v1.1.2](https://github.com/HajimeKawahara/GaiaTessSLB/releases/tag/v1.1.2)
includes the [verified offline catalog v0.5.3](docs/README.md), a
[guide to Selections 1–6](docs/selection.rst) and the
[TIC 274625582 joint fit](catalogs/tic274625582/joint/README.md) with [pulse positions and TESS photometry](catalogs/tic274625582/pulse/README.md).
The [v1.1.1 archive](https://doi.org/10.5281/zenodo.25629275) preserves
the earlier v0.5.1 site sources and its full OpenOrbit listing.
The table and CSV list 1,994 distinct Gaia DR4 sources. Selection 6 lists
three candidates and 95 targets with false-positive signals.
The three provisional self-lensing candidates are TIC 52869343, TIC 63082902
and TIC 274625582. SLB5 and SLB6 remain the two adopted systems.

The [Selection 6 review](mceg/evidence/20261223/selection6/README.md) covers
74,620 OpenOrbit v2.4 sources, including 570 in the illustrated catalog for
Selections 1–5. The [v1.1.0 archive](https://doi.org/10.5281/zenodo.25619780)
preserves the input tables and original assessments.

## Manuscript

Code and retained inputs for reproducing the WD-MS self-lensing binaries SLB6/SLB5 analyses in [Kawahara et al. arXiv:2612.16695](https://arxiv.org/abs/2612.16695).
SLB6 is TIC 382044802; SLB5 is TIC 272090787.
Analysis decisions, dated results, validation receipts and limitations belong
in [MCEG](mceg/README.md).

Manuscript-specific renderers, saved figure inputs, numerical table exports,
and provenance records are in [paper_materials](paper_materials/README.md).
That directory supplies the adopted Figures 3--5 and Table 1 noise rows;
the Overleaf checkout keeps the submission sources and six included figure PDFs
at its root. Table 1 lists SLB5 then SLB6, including cooling ages and noise terms.

## Primary analyses

| Analysis | Adopted calculation | Manuscript product |
| --- | --- | --- |
| SLB6 pixels | Individual PRF centroids, 35 events and 2345 injections | Figure 1 |
| SLB5 pixels | 10 primary and 7 secondary PRF events, 1139 injections | Contamination discussion and saved diagnostics |
| SLB6 WD+MS | 40 primary + 36 secondary PDCSAP events, epoch RV + epoch AL, DA WD | Figure 2 (lower); Table 1; Figure 5 |
| SLB5 WD+MS | `full_DA`: 11 primary + 6 secondary windows, epoch RV + epoch AL | Figure 2 (upper); Table 1; Figure 5 |
| WD mass–period comparison | Adopted SLB6 WD and SLB5 DA posteriors, including five Yamaguchi et al. (2024) systems | Figure 5 |

The pixel and fitting selections serve different purposes and have different
event counts. Figure 2, Table 1 and the SLB6 point in Figure 5 use the
secondary-inclusive DA posterior. The SLB6 mass remains conditional on the WD
model. The original primary-only WD and NS posteriors and the
earlier SLB5 catalogue-summary fit remain historical comparisons.

The supplemental [SLB6 orbital-phase check](scripts/followup/slb6_phasecheck/README.md)
uses the same secondary-inclusive posterior and 100,536 SAP points outside
the fitted windows. Current Figure 3 uses the full-phase 122,346-point display,
including the events, rendered by `paper_materials/plot_phasecurve_results.py`.
Both retain the fixed joint posterior. The completed survey census and selection
counts are in [MCEG](mceg/README.md#current-survey-census-and-selection-counts-2026-12-10).

## SLB candidates (SLC)

The two Selection 5 candidates and the Selection 6 candidate have separate
[MCEG records](mceg/README.md#slb-candidates-slc).

| Candidate | English analysis note | Open question |
| --- | --- | --- |
| [TIC 52869343](mceg/evidence/20261220/tic52869343/README.md) | [PDF · 3 pages](mceg/evidence/20261220/tic52869343/tic52869343_en.pdf) | Is the lens a white dwarf? |
| [TIC 63082902](mceg/evidence/20261220/tic63082902/README.md) | [PDF · 4 pages](mceg/evidence/20261220/tic63082902/tic63082902_en.pdf) | Is the white dwarf inflated? |
| [TIC 274625582](catalogs/tic274625582/joint/README.md) | [Joint fit · 2 pages](catalogs/tic274625582/joint/tic274625582_joint.pdf) · [Positions · 3 pages](catalogs/tic274625582/pulse/tic274625582_en.pdf) | Does the 40.75-day pulse come from the target? |

## Reproduce the saved figures and table

Use Python 3.12 on Linux. From the repository root:

```bash
python3.12 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r requirements/figures.txt
SLB_PYTHON=.venv-figures/bin/python bash scripts/figures/run_results.sh all
```

This generates Figure 1, both blocks of Figure 2, the earlier period–mass plot,
joint-parameter table products (including the historical NS column), and the
SLB5 pixel figures under `results/reproduced/`, using the CPU and saved inputs.
For current Figures 3–5 and Table 1 noise rows, use
[paper_materials](paper_materials/README.md#regenerate-saved-figures-and-noise-rows).
No sampling or downloads are started. Each task records generated-file hashes.
Choose a new output directory for another run:

```bash
SLB_PYTHON=.venv-figures/bin/python bash scripts/figures/run_results.sh figure4 --outdir results/figure4_check
```

Tasks are `figure1`, `figure2`, `figure3`, `figure4`, `table1`, `pixels-slb5`,
and `all`. Tasks `figure2` and `figure3` produce SLB6 (lower) and SLB5 (upper)
in the combined Figure 2; `figure4` retains the earlier period–mass plot. Existing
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

[MCEG](mceg/README.md) records the model assumptions,
evidence, analysis decisions, and their limitations using schema version 0.6.
The [SLB5 and SLB6 model guide](mceg/adoptions/README.md) connects the
adopted physical and statistical equations to the saved fits. It includes
SymPy checks and a CPU replay of selected posterior draws.
The [tracking record](mceg/tracking.yaml) lists the current and superseded
fits. The [CI workflow](.github/workflows/model-records.yml) checks model
coverage and the selected manuscript inputs.

## WD cooling ages

Map the adopted joint WD mass--temperature draws onto the Bédard et al. (2020)
CO-core, thick-H cooling tracks without rerunning the fits:

```bash
.venv-figures/bin/python -m scripts.followup.wd_cooling_age --outdir results/wd_cooling_age_new
```

The output contains posterior cooling ages, median-mass curves, input hashes,
and validation results. Existing output directories are rejected.
`paper_materials/plot_age_comparison.py` reproduces Figure 4 using the adopted
isochrone ages from Kento Masuda: SLB5 3.67 [1.01, 8.19] Gyr and SLB6
2.40 [1.99, 2.78] Gyr (median and 16–84% interval). The Montreal cooling ages
are 0.98 [0.78, 1.23] and 1.09 [0.57, 1.71] Gyr, respectively; Figure 4 also
shows the BaSTI comparison. Inputs are retained in `paper_materials/old_figures/`.
`paper_materials/plot_wd_cooling_age.py` renders the archived temperature–age
panel. Cooling ages exclude progenitor lifetimes and depend on the cooling model.

## Refit or recompute pixels

Use the separate [fitting guide](scripts/fitting/README.md) for GPU sampling,
continuation and posterior analysis, including the dedicated
`run_slb6_secondary` entry point for the Figure 2 fit. The three older case names are `slb6-wd`,
`slb6-ns`, and `slb5-wd`. A typical new run is:

```bash
JAX_PLATFORMS=cuda .venv-nuts/bin/python -m scripts.fitting.run slb5-wd \
  --outdir results/runs/slb5_wd_new
```

The [pixel guide](scripts/pixels/README.md) covers both targets, PRF environments and
retrieval of omitted TESS images. Numerical pixel refits and MCMC runs are
separate from saved-result figure reproduction.

## Layout and retained inputs

- `scripts/pixels/`: image preparation, PRF fits, injections and diagnostics.
- `scripts/fitting/`: fit entry points, posterior analysis and epoch retrieval.
- `scripts/figures/`: Figure 1/2 renderers and retained comparison/table generators.
- `scripts/search/`: survey selection, search and candidate review.
- `scripts/followup/`: supplemental SED, radio, secondary, beaming and WD cooling-age calculations.
- `scripts/common/`: archive clients and shared pulse-search utilities.
- `paper_materials/`: manuscript renderers, saved inputs and table/provenance records.
- `human/`: optional interactive displays for inspecting the retained light curves.
- `joint_slb/`, `slc6/`, `slb5_epochs/`: retained model implementations.
- `requirements/`: pinned environments for figures, fitting, pixels and the original search.
- `mceg/`: current evidence index, contracts and historical records.
- `data/`, `results/`: retained inputs, posterior samples and scientific products.

The external [Zenodo comparison archive](https://doi.org/10.5281/zenodo.24505735)
is a local download under `zenodo/tic272090787-self-lensing-binary/` and is
excluded from Git. Historical archive comparisons and the associated sensitivity
analyses require this download, including its original manifests and licences.

The SLB6 NS model and parallel OU filter are in `slc6/ns.py` and
`slc6/parallel_ou.py`; their runners and continuation entry points are under
`scripts/fitting/`. Recorded source hashes are checked against both the
preserved original bytes and the pinned current files through
`scripts/common/source_layout.json`. New runs record their current sources.
The fitting guide provides the current entry points.
Historical `candidate_272090787` and `compact_pilot_20261207` result paths are
retained to preserve evidence references.

The saved-figure inputs and the adopted fits' selected photometry, epoch data,
cooling/atmosphere grids and posterior products are retained in Git. Large
TESS pixel cubes and survey-wide caches are omitted; full pixel or survey
reprocessing requires retrieval or the original cache. `data/reference/`
contains the historical manuscript baseline used to check the retained table products.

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
The subsequent [top-level cleanup](mceg/evidence/20261208/top_level_cleanup.json)
records the remaining file moves, verified source-hash mapping and numerical
equivalence checks for all three adopted models.
[Historical search notes](mceg/history/pre_reorganization_20261208/README_search.md)
and the original source-layout snapshot remain in MCEG. Its index explains
how to evaluate older contracts against their recorded source layout.

The [publication consolidation check](mceg/evidence/20261210/publication_cleanup.json)
records the integrated inputs, numerical tests, and figure/table reproduction
from a checkout containing only tracked files.
