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

## Selections 1–6 and TIC 274625582

The [v0.5.3 catalog](selection.rst) lists 1,994 distinct Gaia DR4 IDs.
The [v1.1.2 build record](../mceg/evidence/20261226/pulse_catalog_site_v0.5.3.json)
includes the 26 December follow-up, page checksums and verification results.
The original `catalog.csv` still contains all 1,901 illustrated targets in
Selections 1–5. Selection 6 lists 3 SLCs and 95 FP targets. Five overlap
with the earlier entries. The combined `catalog-all.csv` keeps the earlier
measurements on shared rows. The Selection 6 filter displays that search's
own measurements. The two Selection 6 downloads are `selection6/listed.csv`
for 98 targets and `selection6/fp.csv` for 114 triggers.

The [TIC 274625582 page](../catalogs/tic274625582/joint/README.md) opens
with the 26 December joint fit, a [two-page English note](../catalogs/tic274625582/joint/tic274625582_joint.pdf)
and a timing distribution. Its 11 primary windows exclude Sector 20.
The original twelve pulse positions, eclipse checks, SAP folds and
[earlier note](../catalogs/tic274625582/pulse/README.md) remain available. See the
[position record](../mceg/evidence/20261225/tic274625582_pulse.json)
and the separate [earlier timing tests](../mceg/evidence/20261225/tic274625582_eclipses.json).

## Selection 6

The [OpenOrbit snapshot](../mceg/evidence/20261225/pulse_catalog.json) uses the
[v1.1.0 input archive](https://doi.org/10.5281/zenodo.25619780). Full survey
coverage remains available separately in the downloads. The
[v0.5.1 build](../mceg/evidence/20261225/pulse_catalog_site_v0.5.1.json)
in GaiaTessSLB v1.1.1 records the earlier, full-cohort presentation.

TIC 274625582 is a provisional SLC in this site edition. The combined and Selection 6 tables use joint medians. The survey panels retain the TESS-selected central crossing at 40.755636 d and +318 ± 58 ppm. The catalog version dates the underlying survey snapshot. The candidate page and its provenance record date the follow-up separately. The archived priority decision and the four historical controls are preserved in the input release.

Sphinx checks archived hashes before generating English downloads. The site uses the English event captions from the original tables and additional English notes keyed by the first 16 hexadecimal digits of each source text's SHA-256 digest. The report translator replaces the text on 48 PDF pages and retains the measurements and page order. English model trees also occupy the old alternate-language URLs so an in-place upload serves English to existing bookmarks.

Publish the contents of `docs/_build/html/`, including `_static/`, `_images/` and `objects/`. Sphinx's hidden build cache is unnecessary. The repository holds the generators, versioned records and original inputs. Rebuild the HTML and search index locally.

## Inputs

- The [v0.4.2 candidate pages](../mceg/evidence/20261220/selection5_slc_notes.json) use [TIC 63082902](../mceg/evidence/20261220/tic63082902/tic63082902_en.pdf) and [TIC 52869343](../mceg/evidence/20261220/tic52869343/tic52869343_en.pdf). Each page includes the original SkyDex identification, an English note, its figures and a downloadable Table 1. Include the [rendered plots](_static/slc/) in offline builds. The current record identifies the exact older README and PDF digests replaced by the new citations.

- The [periodic extension](../mceg/evidence/20261220/selection5_periodic_review.json) for v0.4.1 pins the v0.4.0 snapshot below and the [complete periodic review](../catalogs/selection5/periodic_review/README.md). Keep the three CSV files and atlas in that subdirectory for offline builds. The Selection 5 page links to all 684 primary decisions and five alternate orbit checks. The single-event decisions have not changed.

- [Selection 5](selection5.rst) adds two SLCs, six variables, a hold and five illustrated FP cases. The [snapshot](../mceg/evidence/20261220/pulse_catalog.json) pins the [review](../mceg/evidence/20261220/selection5_review.json), two joint analyses and their PDF reports. Include the dated parent files, the [review ledgers and atlas](../catalogs/selection5/), and `catalogs/pulse_catalog/selection5/` in an offline build. The catalog filters accept `index.html?selection=5&type=SLC`.

- The home page links to [SLB5 & SLB6](slb56.rst), the Kepler binaries, the Sector 105 event, [Selection 4](selection4.rst) and [moving sources](motion.rst). The Selection 4 tables link back to the catalog with filters such as `index.html?selection=4&type=MOVE`. The SLB5 & SLB6 page brings together the arXiv paper, observations and NUTS model trees generated with [MCEG](https://github.com/HajimeKawahara/mceg) for the fits in Figure 2 and Table 1. The [English model trees](_static/model-trees/en/) include a one-page PDF and two standalone viewers. The site fixes their interface language to English.
- `kepler.rst` lists the five Kepler systems separately from the Gaia–TESS catalog. The table uses the orbital updates cited in Figure 5 of [Kawahara et al. (2026)](https://arxiv.org/pdf/2612.16695#page=9). The bundled `figures/period-mass.png` is a copy of `paper_materials/old_figures/period_mass_with_ultramassive.png`.
- `mceg/evidence/20261213/pulse_catalog.json` records the measurements, counts, orbit and temperature labels, trigger evidence, product paths and hashes. `mceg/evidence/20261215/pulse_catalog.json` adds Selection 4, pins both the search and review records in the same folder and checks the [v0.2.0 event ledger](../catalogs/selection4/false_positives_v0.2.0.csv). `mceg/evidence/20261215/moving_sources.json` extends both snapshots with the [motion review](../catalogs/moving_sources/README.md) and pins the current Selection 4 ledger. The arrays in `catalogs/pulse_catalog/motion/` include previous events for any existing TIC. All plotted arrays are in `catalogs/pulse_catalog/`. The complete archive of raw input files is only needed to refresh the snapshot.
- Per-TIC NPZ arrays contain a stretched 2MASS J image, control offsets in arcseconds, and the phase means and counts. The SLB files retain baseline-corrected TESS samples and bins, along-scan displacements and epoch velocities. The other files retain target photometry, event stamps and moving-source sequences where applicable. The two Sector 105 files contain synchronized measurements for the original 31 targets and ten more from Selection 4. Treat these 41 coincident detections as a shared disturbance.
- The Sphinx sources and templates describe the sample, caveats and column meanings. The dated MCEG build receipt records their hashes. A standalone rebuild validates the snapshot arrays, CSV output and HTML links. Comparing PNG digests across different font libraries or backends is optional.

## Refresh from the original search workspace

### Candidate pages only

From the root, run `.venv-docs/bin/python docs/slc_notes.py` with Poppler's `pdfinfo`, `pdftotext` and `pdftocairo` installed. This reads Table 1 on page 3 of each English note, compares key intervals with the catalog, checks the citation links and renders the ten original figure PDFs referenced by the TeX sources. Check the text of [the candidate template](_templates/slc.html) against the notes when they change. Then build Sphinx and run `docs/verify.py` as above. The regular offline build reads the saved snapshot and plots. The v0.4.0 and v0.4.1 steps below cover the earlier search products and are unnecessary for a page refresh.

### Selection 5

Use the original search environment with the completed primary diagnostics, supplement, orbit checks and local caches. The review reads the final coverage and summary from `scripts.search.selection5_summary`, the late responses and aperture rechecks, the two faint injection bins and the Sector 102 test from `scripts.search.selection5_single`. Review the image sequence and fold of each new trigger before updating the [visual decisions](../scripts/search/selection5_visual.csv). Export checks the actual event IDs against the reviewed sets. It writes the ledgers, atlas and MCEG review. The final two steps prepare fields and PRF tests and freeze the display data.

```sh
export PYTHONPATH=.:docs OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.search.selection5_review measure
.venv/bin/python -m scripts.search.selection5_review retry
.venv/bin/python -m scripts.search.selection5_review export
.venv/bin/python docs/selection5.py prepare
.venv/bin/python docs/selection5.py freeze
```

### Periodic extension

For the periodic review alone, start from the saved v0.4.0 files and the search workspace. Keep the original snapshot unchanged. The first two stages read the survey photometry and orbit draws. Compare the sheets with the [fold labels](../scripts/search/selection5_periodic_visual.csv) before exporting decisions. The two velocity stages use the cached Gaia DR4 epoch RV tables when their digests match. They request missing tables from the archive. The restart stage fits the spectroscopic orbits from multiple starting points.

```sh
export PYTHONPATH=.:docs OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for stage in measure robustness sheets velocity velocity_extra restarts atlas export
do
    .venv/bin/python -m scripts.search.selection5_periodic "$stage" || break
done
.venv/bin/python -m unittest -v scripts.search.test_selection5_periodic
```

### Earlier selections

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
