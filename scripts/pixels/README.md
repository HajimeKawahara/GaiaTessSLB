# Pixel analysis for SLB6 and SLB5

Use the repository root as the working directory. Saved-result reproduction
uses `requirements/figures.txt`; PRF refitting has a separate pinned environment:

```bash
python3.12 -m venv .venv-pixels
.venv-pixels/bin/python -m pip install -r requirements/pixels.txt
```

## Saved figures

```bash
SLB_PYTHON=.venv-pixels/bin/python bash scripts/figures/run_results.sh figure1 --outdir results/slb6_pixels_display
SLB_PYTHON=.venv-pixels/bin/python bash scripts/figures/run_results.sh pixels-slb5 --outdir results/slb5_pixels_display
```

These commands use saved event fits and small image/display inputs. Figure 1
adds the observed 2MASS J image to the SLB6 centroids. The SLB5 command redraws
the centroid comparison, catalogue field and difference-image montage; it
uses the retained field-star table and does not repeat optimizer polishing.

## Fresh PRF and injection calculations

```bash
.venv-pixels/bin/python -m scripts.pixels.run slb6 --outdir results/runs/slb6_pixels_new
.venv-pixels/bin/python -m scripts.pixels.run slb5 --outdir results/runs/slb5_pixels_new
```

Each command requires a new output directory, retains the original event
selection, retrieves missing TESS cutouts and evaluates new PRF fits and
injections. The SLB6 stages are image preparation, sector reference fits,
and individual-pulse fits. The SLB5 stages use the retained primary/secondary
selection and the original optimizer-polishing procedure. Common raw-image
and PRF caches stay under `data/raw/`. New archive FITS bytes can differ from
the historical input; the new run is a new numerical analysis.

The adopted SLB6 sample contains 35 pulses in 31 sectors, with 67 injections
per event. The adopted SLB5 sample has 10 primary and 7 secondary events.
Boundary solutions and discrepant events remain in the records. These
localization diagnostics do not calibrate PRF errors or unresolved blending.

The [SLB6 image manifest](../../mceg/evidence/20261207/tic382044802/pixel_bundle_manifest.json)
records the original URLs and hashes of 34 omitted TESS FITS files (369.35 MiB).
SLB5 event records retain the original image paths; the runner retrieves missing
cutouts using the retained event coordinates and sectors. Small PRF calibration
files, 2MASS images and event JSON/NPZ products are retained.

Scientific interpretations and checks are indexed in [MCEG](../../mceg/README.md).
The historical bundle validator and its original source closure are preserved
in the pre-reorganization snapshot; use `scripts.validate_reproduction` for
the current saved-product checks. Full injection fits are not part of a
repository-layout validation.
