# SLB5 epoch-data refit (2026-12-08)

This independent analysis of TIC 272090787 replaces the former catalogue
orbital/parallax likelihood with Gaia epoch along-scan astrometry. It preserves
the original stellar priors, WD cooling relation, RV data and old TESS windows.
The existing `joint_slb`, `slc6`, old results and Zenodo products are inputs;
their source files are not edited.

## Inputs and cases

* `old_BB`: the original 8 primary and 4 secondary windows, 40 epoch RVs and
  660 AF CCD measurements in 74 transits. Both component spectra are blackbodies.
* `full_DA`: 11 primary and 6 secondary windows with the same RV and astrometry.
  The WD has a hydrogen-atmosphere DA spectrum; the primary retains its original
  blackbody spectrum. New QLP events are primary S88/S94/S97 and secondary
  S90/S93. S87 and S63/64 have no usable central secondary coverage.
* `full_BB_transport`: the full-data DA posterior mapped to the BB model at
  fixed TESS WD luminosity and reweighted by the complete likelihood, prior
  and Jacobian. Its importance-sampling diagnostics must pass before comparison.
  This is a posterior transport calculation, not another HMC run.

The two inclination signs are marginalized exactly with equal prior weight.
Position, proper motion, colour and parallax zero-point nuisance terms are
Gaussian-marginalized. Formal astrometric errors, extra CCD white noise and
same-transit correlated noise enter the epoch likelihood. No catalogue orbital
or parallax likelihood is added to it.

Photometry uses exposure-integrated lensing, WD shadow and secondary eclipse;
quadratic baselines and OU correlated noise are marginalized. QLP uses
`SYS_RM_FLUX` with quality flags, a separate noise process, and uncertain error
and signal scales. The 10% log signal-scale prior is an explicit calibration
assumption. It is varied in the sensitivity analysis.

The WD radius follows the original thick-H CO cooling model. The reported
radius uncertainty is conditional on that relation, not a free-radius
measurement. Pure-He spectral sensitivity keeps this radius relation fixed and
therefore is not a self-consistent He/thin-H evolutionary model. No new primary
SED or FEROS likelihood is introduced.

## Run and resume

Use the existing `.venv-nuts` environment. The data and atmosphere preparation
read the local raw files and archive retrieval receipts; they do not perform
new downloads. All outputs go under
`results/full_sample/candidate_272090787/epoch_refit_20261208/`.

```bash
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR=/tmp/slb5-jax-cache
export MPLCONFIGDIR=/tmp/slb5-mpl
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
.venv-nuts/bin/python -m slb5_epochs.data
.venv-nuts/bin/python -m slb5_epochs.atmosphere
.venv-nuts/bin/python -m slb5_epochs.run --case full_DA
.venv-nuts/bin/python -m slb5_epochs.run --case old_BB --seed 272090789
```

The runner requires a GPU and checks gradients, exposure integration, orbital
symmetry, covariance calculations, data counts and absence of a duplicated
catalogue likelihood. Four vectorized chains use 1,000 warmup steps and save
state every 250 retained draws per chain. Stopping requires two consecutive
checkpoints with rank R-hat < 1.01, minimum bulk/tail ESS > 400, BFMI > 0.3,
zero divergences and zero tree-depth-limit hits, after at least 1,000 draws.
The default limit is 5,000 retained draws per chain. Reaching that limit does
not itself mark the run complete.

An interrupted or insufficient run can continue from its saved state:

```bash
.venv-nuts/bin/python -m slb5_epochs.run --case full_DA --resume --max-samples 8000
```

Resume verifies source/input hashes and the restored potential and gradient.
Do not modify the frozen physics source or rebuild input grids during a run.
`--prepare` creates a checked initialization without sampling; `--initialized`
uses that initialization. Saved sampling states are local pickle files and
should only be loaded from a trusted run.

## Final products and interpretation

After both runs satisfy the convergence criteria:

```bash
.venv-nuts/bin/python -m slb5_epochs.analyze --case full_DA
.venv-nuts/bin/python -m slb5_epochs.analyze --case old_BB --no-figure
.venv-nuts/bin/python -m slb5_epochs.sensitivity
.venv-nuts/bin/python -m slb5_epochs.primary_spectrum_check
.venv-nuts/bin/python -m slb5_epochs.spectral_checks
.venv-nuts/bin/python -m slb5_epochs.compare
.venv-nuts/bin/python -m slb5_epochs.finalize
```

`refit_report.txt`, `refit_comparison.csv/json`, and the title-free
`full_DA/joint_fit_pulsedip_epochs.png/pdf` contain the main results. The figure
subtracts conditional baseline and OU means; large phase-bin error bars show
white measurement errors only, while model bands use the full noise posterior.
AL points are transit means and predictions are unconnected marks at the actual
scan angles. `posterior_summary.csv` includes the derived radius and global
inclination mixture.

Sensitivity results distinguish spectral transport, imported stellar priors,
QLP calibration, and longer OU time scales. The latter changes tau to 5 tau and
amplitude to sqrt(5) amplitude, including their priors and support, preserving
the prior on short-lag A^2/tau. This is not an upper-bound-only extension.
Failed importance diagnostics are recorded as limitations; they do not provide
a precise alternative fit. Imported stellar priors illustrate information
differences and do not reproduce the Zenodo SED/RV analysis.

`validation.json` and `mceg/evidence/20261208/tic272090787/epoch_refit.json`
record the checks, input/product/source hashes and numerical results. They are
independent evidence records; they do not silently update the historical MCEG
contract or establish physical model adequacy or atmospheric composition.
