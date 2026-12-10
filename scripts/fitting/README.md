# Joint fits

Run commands from the repository root. The retained likelihood implementations
are `slc6` (SLB6 WD), `slc6.ns` (SLB6 NS limit), and `slb5_epochs` (SLB5 DA WD).
They share parts of `joint_slb`; its catalogue-summary runner is historical.
The [MCEG index](../../mceg/README.md) identifies the adopted completed runs.

## Environment and new runs

Use Python 3.12 and a compatible NVIDIA CUDA 12 GPU runtime:

```bash
python3.12 -m venv .venv-nuts
.venv-nuts/bin/python -m pip install -r requirements/cuda12.txt
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/slb-fitting-mpl

.venv-nuts/bin/python -m scripts.fitting.run slb6-wd --outdir results/runs/slb6_wd_new
.venv-nuts/bin/python -m scripts.fitting.run slb6-ns --outdir results/runs/slb6_ns_new
.venv-nuts/bin/python -m scripts.fitting.run slb5-wd --outdir results/runs/slb5_wd_new
```

Run only the desired case. Each requires an unused directory under
`results/runs/`; the completed scientific products remain unchanged. The
entry point redirects output paths in memory and records the requested case.
It uses the retained input selection, atmosphere grid and model sources.
All runners require a GPU and execute their existing numerical preflight.
Extra sampler options, such as `--seed` or `--warmup`, are passed to the
underlying runner. The SLB6 WD defaults retain the parallel OU filter and
fixed Hessian metric, with four chains and 3750 draws per chain.

SLB6 NS and SLB5 stop after two consecutive passing diagnostic checkpoints.
SLB6 WD's fixed-length runner requires checking the subsequent posterior
analysis; reaching the requested draw count alone does not establish convergence.
Saved-state resume additionally verifies the original source/input hashes.
The [layout mapping](../common/source_layout.json) permits only the documented
file moves and import/provenance edits: both the original snapshot and the
current file must match their recorded hashes. New runs record current paths.
The existing saved-state potential and gradient checks remain in place.

```bash
.venv-nuts/bin/python -m scripts.fitting.run slb5-wd \
  --outdir results/runs/slb5_wd_new --resume --max-samples 8000
.venv-nuts/bin/python -m scripts.fitting.run slb6-ns \
  --outdir results/runs/slb6_ns_new --resume --max-samples 8000
```

For SLB6 WD, `python -m scripts.fitting.extend_slc6` preserves the historical continuation procedure;
its CLI operates on prefixes in the original SLB6 result directory. Use the
`--samples` option when planning a new isolated WD run.

## Posterior analysis

```bash
.venv-nuts/bin/python -m scripts.fitting.analyze results/runs/slb5_wd_new
```

The same command accepts either SLB6 run directory and selects its analyzer
from `run_request.json`. It writes diagnostic summaries and fit plots within
that run. Assess convergence and model assumptions before adopting new results.
These plots describe the new run; `scripts/figures/run_results.sh` reproduces the manuscript's
explicitly adopted saved results.

Both older SLB6 cases use primary photometry, epoch RV and epoch AL, excluding
secondary and SED data. SLB5 `full_DA` includes primary/secondary photometry,
additional QLP events, epoch RV and epoch AL. Epoch astrometry replaces the
catalogue orbital/parallax likelihood. The SLB5 `old_BB` and posterior-transport
comparisons remain documented in the preserved refit record and source README.

## SLB6 with secondary eclipses

The separate secondary-inclusive fit retains the 40 SLB6 primary PDCSAP windows
and adds 36 secondary windows selected by time coverage. It uses the SLB5 DA
atmosphere grid, occultation model and convergence thresholds, with the SLB6
stellar priors and extended WD cooling-radius grid. The same Gaia epoch RV/AL
data enter the joint likelihood. No QLP or SED data are added.

```bash
.venv-nuts/bin/python -m scripts.fitting.run_slb6_secondary \
  --outdir results/runs/slb6_secondary_DA_new
.venv-nuts/bin/python -m scripts.fitting.analyze_slb6_secondary \
  results/runs/slb6_secondary_DA_new
```

Use the GPU environment above. `--prepare` runs numerical checks and initialization
only; `--initialized` then starts sampling from that saved initialization.
`--resume --max-samples 8000` extends an existing checkpoint after source/input
verification. The default is four chains, 1000 warmup steps with dense mass-matrix adaptation,
and 250-draw checkpoints with two consecutive passes required for completion. `--atmosphere BB`
selects the blackbody comparison in another unused output directory.

Analysis writes posterior summaries, primary/secondary fit plots and conditional
depths by observing season inside the run directory. Season errors hold geometry
and noise fixed; they do not constitute a separate posterior or a calibrated
eclipse-detection significance. The MCEG index records this fit's adoption in
Figure 2, Table 1, Figure 5 and the corresponding WD numerical results.

Prepare the four-column Figure 2 display from a completed, validated run:

```bash
.venv-nuts/bin/python -m scripts.figures.slb6_secondary \
  --run results/runs/slb6_secondary_DA_new \
  --outdir results/runs/slb6_secondary_DA_new/figure2
JAX_PLATFORMS=cpu .venv-nuts/bin/python -m scripts.figures.slb6_secondary \
  --outdir results/runs/slb6_secondary_DA_new/figure2 --plot-only
```

The second command uses the cached display arrays without loading the likelihood.
The same posterior supplies Table 1 and the SLB6 point in Figure 5. Prepare
its additional manuscript quantities (including the 10-minute primary peak):

```bash
JAX_PLATFORMS=cpu .venv-nuts/bin/python -m scripts.fitting.summarize_slb6_manuscript \
  results/runs/slb6_secondary_DA_new
```

Saved-product reproduction uses the retained `manuscript_numbers.json`; no
new sampling is required. The updated [SAP prediction check](../followup/slb6_phasecheck/README.md)
uses this same posterior with all fitted primary and secondary windows excluded.
