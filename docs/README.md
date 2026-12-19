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

Open `docs/_build/html/index.html` in a web browser. Sphinx generates the target sources under `docs/objects/`. The catalog, illustrated FP events, moving sources, full Selection 4 review, centroid and Sector 105 CSV files are in `docs/_build/html/_static/`. Identifiers are decimal strings. The index filters and sorts locally. Do not edit generated pages or CSV files by hand.

## Inputs

- The home page links to [SLB5 & SLB6](slb56.rst), the Kepler binaries, the Sector 105 event, [Selection 4](selection4.rst) and [moving sources](motion.rst). The Selection 4 tables link back to the catalog with filters such as `index.html?selection=4&type=MOVE`. The SLB5 & SLB6 page brings together the arXiv paper, observations and NUTS model trees generated with [MCEG](https://github.com/HajimeKawahara/mceg) for the fits in Figure 2 and Table 1. The [English originals](_static/model-trees/en/) and [Japanese translations](_static/model-trees/ja/) each include a one-page PDF and two standalone viewers. Sphinx copies all six files unchanged. The viewers retain the original English definitions and equations.
- `kepler.rst` lists the five Kepler systems separately from the Gaia–TESS catalog. The table uses the orbital updates cited in Figure 5 of [Kawahara et al. (2026)](https://arxiv.org/pdf/2612.16695#page=9). The bundled `figures/period-mass.png` is a copy of `paper_materials/old_figures/period_mass_with_ultramassive.png`.
- `mceg/evidence/20261213/pulse_catalog.json` records the measurements, counts, orbit and temperature labels, trigger evidence, product paths and hashes. `mceg/evidence/20261215/pulse_catalog.json` adds Selection 4, pins both the search and review records in the same folder and checks the [v0.2.0 event ledger](../catalogs/selection4/false_positives_v0.2.0.csv). `mceg/evidence/20261215/moving_sources.json` extends both snapshots with the [motion review](../catalogs/moving_sources/README.md) and pins the current Selection 4 ledger. The arrays in `catalogs/pulse_catalog/motion/` include previous events for any existing TIC. All plotted arrays are in `catalogs/pulse_catalog/`. The complete archive of raw input files is only needed to refresh the snapshot.
- Per-TIC NPZ arrays contain a stretched 2MASS J image, control offsets in arcseconds, and the phase means and counts. The SLB files retain baseline-corrected TESS samples and bins, along-scan displacements and epoch velocities. The other files retain target photometry, event stamps and moving-source sequences where applicable. The two Sector 105 files contain synchronized measurements for the original 31 targets and ten more from Selection 4. Treat these 41 coincident detections as a shared disturbance.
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

To refresh Selection 4 separately, use the frozen review decisions and the original survey products under `results/selection4_search_20261213/`. These commands cache fields and PRF checks under `results/pulse_catalog_20261215/` and regenerate the extension, its arrays and the archived v0.2.0 FP ledger. They leave the original catalog intact.

```sh
export PYTHONPATH=. GAIA_TESS_BATCH=selection4_search_20261213
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python docs/selection4.py fields
.venv/bin/python docs/selection4.py localize
.venv/bin/python docs/selection4.py freeze
```

The stellar variables are selected examples. Selection 4 includes Gaia velocities for ten provisional heartbeat candidates and TIC 165313195. The four windows tested for this last star do not establish a repeating pulse. It remains on hold.

### Moving sources in all four selections

The offline build above uses the saved review. To repeat the image measurements in the original survey workspace, start with the existing search products and the previous image caches. The fetch step uses public MAST cutouts. Check any retrieval errors before assessing image quality. The edge step uses a shifted field for TIC 49456151 near the bottom of the CCD. Photometry uses the original position.

```sh
export PYTHONPATH=. GAIA_TESS_BATCH=selection4_search_20261213
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m unittest scripts.search.test_moving_source_tracks
.venv/bin/python -m scripts.search.moving_source_review screen
.venv/bin/python -m scripts.search.moving_source_review drift
.venv/bin/python -m scripts.search.moving_source_review stamps
.venv/bin/python -m scripts.search.moving_source_review fetch
.venv/bin/python -m scripts.search.moving_source_review edge
.venv/bin/python -m scripts.search.moving_source_review flags
.venv/bin/python -m scripts.search.moving_source_tracks
.venv/bin/python docs/moving.py prepare
.venv/bin/python docs/moving.py freeze
```

The intermediate files are under `results/moving_sources_20261215/`. The last step checks the measured tracks against the visual decisions in [review.csv](../catalogs/moving_sources/review.csv) and updates the merged Selection 4 ledger. A changed list of nominations needs a new visual review.
