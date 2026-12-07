# Pixel analysis and Figure 1 reproduction

The Python sources for both TIC 382044802 and TIC 272090787 are included in this
repository. The preferred new-candidate result is the **individual-pulse PRF
analysis**: 35 usable pulses in 31 sectors, with 67 injections per event. The
sector-stack/common-position analysis is supplemental. Scientific results and
limitations are in [README.md](README.md) and the [MCEG record](mceg/README.md).

## Environment

Use Python 3.12 or newer on Linux, with `curl` on the path. The pinned analysis
packages are separated from the JAX/NUTS dependencies:

```bash
python3 -m venv .venv-pixels
.venv-pixels/bin/python -m pip install -r requirements-pixels.txt
```

The local verification runtime is recorded in
[mceg/evidence/20261207/tic382044802/pixel_bundle_validation.json](mceg/evidence/20261207/tic382044802/pixel_bundle_validation.json).

## Recreate Figure 1 without downloading TESS images

Run from the repository root:

```bash
.venv-pixels/bin/python plot_382044802_pixel_field.py
```

This uses the included 35 per-event JSON records, two small observed 2MASS J
cutouts, and Gaia catalogue row. It writes `centroid_offsets_with_field.pdf`,
`centroid_offsets_with_field.png` and `sky_context.json` under
`results/compact_pilot_20261207/tic382044802/prf_centroids_per_event/`.
The numerical fits are not rerun. The PDF creation timestamp may differ.

The bundle check copies only recorded Git-tracked files to a temporary directory
and regenerates this figure with archive downloads disabled:

```bash
.venv-pixels/bin/python validate_pixel_bundle.py --output /tmp/pixel_bundle_validation.json
```

The original sector-1 ZIP can additionally exercise recovery when cached metadata
exists but the raw FITS or reduced NPZ is absent:

```bash
.venv-pixels/bin/python validate_pixel_bundle.py \
  --image-archive data/raw/tesscut/vet_tic382044802_s0001_9x9.zip \
  --output /tmp/pixel_bundle_validation.json
```

This optional check uses a local transport fixture, not a live archive request.
It does not change the saved scientific products.

## Retrieve images and rerun the new-candidate fits

The 34 original TESS 9-by-9-pixel cubes total **369.35 MiB** and remain local;
neither those FITS files nor their ZIP containers are added to Git. The
[pixel bundle manifest](mceg/evidence/20261207/tic382044802/pixel_bundle_manifest.json)
records their sector, request URL, destination, size, SHA-256 and associated
events. `prf_centroids/image_retrieval.json` retains the original 38-event
retrieval record. Small PRF calibration FITS, 2MASS FITS, event JSON/NPZ products
and figures are included. An unfinished `joint_partial.json` is not a final
scientific product and is excluded.

For a fresh numerical analysis, use a **separate clone** and preserve the archived
fit directories before running these commands. This prevents the existing
sector-fit cache from being reused and keeps the original evidence available:

```bash
PIXEL_BASE=results/compact_pilot_20261207/tic382044802
mv "$PIXEL_BASE/prf_centroids" "$PIXEL_BASE/prf_centroids.saved"
mv "$PIXEL_BASE/prf_centroids_per_event" "$PIXEL_BASE/prf_centroids_per_event.saved"
.venv-pixels/bin/python prepare_382044802_pixels.py
.venv-pixels/bin/python inspect_382044802_pixels.py
.venv-pixels/bin/python inspect_382044802_event_centroids.py --workers 2
.venv-pixels/bin/python plot_382044802_pixel_field.py
```

Preparation retrieves all 38 coverage-selected epochs and the Gaia neighbor
field. Missing TESS images are fetched even when their metadata was cloned.
Inspect `image_retrieval.json` (38 retrieved, zero failures) and `run_summary.json`
before using the outputs. Three epochs fail the stricter PRF window-coverage
requirements; they are retained in the exclusion record. Newly generated archive
FITS can differ from the original bytes, so retain their new hashes and rerun
both fit stages together. This is a new analysis, not byte-identical recovery of
the historical inputs. A complete fresh 2345-injection refit was not part of the
packaging verification.

## Code entry points

| Purpose | Source |
| --- | --- |
| Download/reduce event cutouts | `prepare_382044802_pixels.py`, shared `pixel_vet.py` |
| Sector reference images and PRF calibration | `inspect_382044802_pixels.py` |
| Preferred individual-pulse fits and injections | `inspect_382044802_event_centroids.py` |
| Three-panel Figure 1 with observed 2MASS image | `plot_382044802_pixel_field.py` |
| Supplemental common-position and aperture checks | `summarize_382044802_pixels.py`, `check_382044802_pixel_robustness.py` |
| Earlier TIC 272090787 cutout preparation | `candidate_pixels.py`, `inspect_secondary_pixels.py` |
| Shared PRF fitter / earlier TIC 272090787 analysis | `inspect_prf_centroids.py`, `finish_centroid_checks.py` |

The manifest also pins the local imports of these scripts. The bundle check
validates the new-candidate figure and shared download cache; it does not repeat
the earlier TIC 272090787 science analysis or change either target's physical
interpretation.
