# Gaia DR4 – TESS pulse search

This is a local Sphinx site in English. The catalog uses the dated MCEG record and the compact observation arrays. No network, search cache, sibling manuscript, GPU or refit is needed to build it.

## Build from a snapshot

Run from the project root with Python 3.12. The standalone source archive preserves this directory structure.

```sh
python3.12 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r docs/requirements.txt
.venv-docs/bin/python docs/charts.py
.venv-docs/bin/python -m sphinx -W -E -b html docs docs/_build/html
.venv-docs/bin/python docs/verify.py
```

Open `docs/_build/html/index.html` in a web browser. Sphinx generates the target sources under `docs/objects/`. The catalog, FP event, centroid and Sector 105 CSV files are in `docs/_build/html/_static/`. Identifiers are decimal strings. The index filters and sorts locally. Do not edit generated pages or CSV files by hand.

## Inputs

- The home page links to [SLB5 & SLB6](slb56.rst), the Kepler binaries and the Sector 105 event separately. The SLB5 & SLB6 page brings together the arXiv paper, observations and NUTS model trees generated with [MCEG](https://github.com/HajimeKawahara/mceg) for the fits in Figure 2 and Table 1. The [English originals](_static/model-trees/en/) and [Japanese translations](_static/model-trees/ja/) each include a one-page PDF and two standalone viewers. Sphinx copies all six files unchanged. The viewers retain the original English definitions and equations.
- `kepler.rst` lists the five Kepler systems separately from the Gaia–TESS catalog. The table uses the orbital updates cited in Figure 5 of [Kawahara et al. (2026)](https://arxiv.org/pdf/2612.16695#page=9). The bundled `figures/period-mass.png` is a copy of `paper_materials/old_figures/period_mass_with_ultramassive.png`.
- `mceg/evidence/20261213/pulse_catalog.json` records the measurements, counts, orbit and temperature labels, trigger evidence, product paths and hashes. All plotted arrays are in `catalogs/pulse_catalog/`. The complete archive of raw input files is only needed to refresh the snapshot.
- Per-TIC NPZ arrays contain a stretched 2MASS J image, control offsets in arcseconds, and the phase means and counts. The SLB files retain baseline-corrected TESS samples and bins, along-scan displacements and epoch velocities. The other files retain target photometry, event stamps and moving-source sequences where applicable. The additional Sector 105 NPZ has synchronized measurements for the 31 targets.
- The Sphinx sources and templates describe the sample, caveats and column meanings. The dated MCEG build receipt records their hashes. A standalone rebuild validates the snapshot arrays, CSV output and HTML links. Comparing PNG digests across different font libraries or backends is optional.

## Refresh from the original search workspace

Use the full GaiaTessSLB checkout and its existing science environment. These optional commands require the archived search ledgers, photometry, epoch fits, cutouts and PRF package. The first two commands retrieve missing public sky fields and TESS calibration data. They cache results in `results/pulse_catalog_20261213/`. The third regenerates this dated snapshot and its numerical arrays. Preserve the original snapshot when changing the inputs or selection.

```sh
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python docs/fields.py
.venv/bin/python docs/localize.py
.venv/bin/python docs/freeze.py
```

The catalog displays four examples of orbital variability. It makes no census claim. For non-SLB objects the epoch panels remain unavailable in this snapshot. The 31 Sector 105 targets describe a shared disturbance. Do not use those rows as independent events to estimate contamination.
