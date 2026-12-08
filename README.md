# Gaia–TESS self-lensing binaries

Code and retained inputs for reproducing the SLB6/SLB5 analyses in
[doc_SLB6](https://github.com/HajimeKawahara/doc_SLB6).
SLB6 is TIC 382044802; SLB5 is TIC 272090787.
Analysis decisions, dated results, validation receipts and limitations belong
in [MCEG](mceg/README.md).

## Primary analyses

| Analysis | Adopted calculation | Manuscript product |
| --- | --- | --- |
| SLB6 pixels | Individual PRF centroids, 35 events and 2345 injections | Figure 1 |
| SLB5 pixels | 10 primary and 7 secondary PRF events, 1139 injections | Contamination discussion and saved diagnostics |
| SLB6 WD+MS | Primary TESS + epoch RV + epoch AL, blackbody WD | Figure 2; Table 1 |
| SLB6 NS+MS | Same data, dark pointlike companion | Table 1 |
| SLB5 WD+MS | `full_DA`: 11 primary + 6 secondary windows, epoch RV + epoch AL | Figure 3; Table 1 |
| Compact mass–period comparison | Adopted SLB6 WD and SLB5 DA posteriors, frozen comparison sample | Figure 4 |

The pixel and fitting selections serve different purposes and have different
event counts. The mass plotted for SLB6 in Figure 4 is conditional on its WD
model. The earlier SLB5 catalogue-summary fit is a historical comparison.

## Reproduce the saved figures and table

Use Python 3.12 on Linux. From the repository root:

```bash
python3.12 -m venv .venv-figures
.venv-figures/bin/python -m pip install -r requirements-figures.txt
SLB_PYTHON=.venv-figures/bin/python bash run_results.sh all
```

This generates Figures 1–4, Table 1 (CSV/JSON/TeX), and the SLB5 pixel figures
under `results/reproduced/`, using the CPU and saved inputs. It does not start
sampling or download data. Each task records its generated-file hashes.
Choose a new output directory for another run:

```bash
SLB_PYTHON=.venv-figures/bin/python bash run_results.sh figure4 --outdir results/figure4_check
```

Tasks are `figure1`, `figure2`, `figure3`, `figure4`, `table1`, `pixels-slb5`,
and `all`. Existing output directories are rejected. Figure 3 retains the
correlated-noise realization and includes the adopted sky-orbit inset.
The generators do not require a sibling manuscript checkout or edit its text.

## Refit or recompute pixels

Use the separate [fitting guide](scripts/fitting/README.md) for GPU sampling,
continuation and posterior analysis. The three case names are `slb6-wd`,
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
- `scripts/figures/`: manuscript renderers, Table 1 and Figure 4.
- `scripts/search/`: survey selection, search and candidate review.
- `scripts/followup/`: supplemental SED, radio, secondary and beaming checks.
- `scripts/common/`: archive clients and shared pulse-search utilities.
- `joint_slb/`, `slc6/`, `slb5_epochs/`: retained model implementations.
- `mceg/`: current evidence index, contracts and historical records.
- `data/`, `results/`: retained inputs, posterior samples and scientific products.
- `zenodo/`: the supplied comparison archive and its original licences.

Four source files remain at the root because the completed fits check their
exact paths and hashes: `slb6_ns.py`, `slc6_parallel_ou.py`, `run_slb6_ns.py`,
and `extend_slc6.py`. The fitting guide provides the current entry points.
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
