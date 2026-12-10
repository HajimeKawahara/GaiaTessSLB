# SLB6 orbital-phase prediction check

This supplemental calculation checks fixed SLB6 beaming and ellipsoidal
predictions against SAP photometry outside fitted event windows. The default
commands below retain the historical primary-only posterior; the
[secondary-inclusive check](#secondary-inclusive-posterior) uses the adopted
primary/secondary posterior and 100,536 masked SAP points. Current manuscript
Figure 3 uses 122,346 points over the full orbit, including the events; reproduce
it with [paper_materials](../../../paper_materials/README.md). These calculations
retain the joint posterior and do not edit the manuscript.

The prototype was developed in `/tmp/slb6-phasecheck-20261208` using physical,
hashed input copies while the repository was being reorganized. The default
entry point uses the 60 primary-only inputs pinned by `input_sources.json`.
Missing or changed inputs stop the run. No large input copies are needed in
the repository.

## Run and validate

Use the existing NumPy/SciPy/Astropy/Matplotlib environment; no JAX, GPU,
network access, or posterior sampling is required. From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/slb6-phasecheck-mpl \
  .venv-nuts/bin/python -m scripts.followup.slb6_phasecheck.run \
  --outdir results/compact_pilot_20261207/tic382044802/phasecheck_20261208

OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python \
  -m scripts.followup.slb6_phasecheck.validate \
  --products results/compact_pilot_20261207/tic382044802/phasecheck_20261208
```

The output directory must be new. Use `--draws N` to choose the number of
joint posterior draws (default 256); the random seed is fixed. For the original
physical snapshot, `run --snapshot /tmp/slb6-phasecheck-20261208/inputs` uses
the same numerical implementation. Product validation defaults to the pinned
repository manifest, so use the repository mode for retained products.

Numerical tests alone:

```bash
OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python \
  -m unittest scripts.followup.slb6_phasecheck.test_phasecheck -v
```

## Prediction and data selection

The physical prediction is created before reading any SAP fluxes. The default
uses joint draws from `nuts_gpu_primary_epochs_final`, preserving parameter
correlations and the period/phase uncertainty across the observing baseline.

Beaming uses the full eccentric RV waveform and the existing retarded-time
convention, with the opposite-sign WD contribution. The primary coefficient
comes from photon-weighted CK04 spectra integrated through the cached TESS
response; metallicity, log gravity, and extinction are fixed to -0.0445,
4.1398, and Av=0.03970846. The very small WD contribution uses a blackbody.
The cached CK04 grid covers 6000--7250 K. Its supported 14,979 of the 15,000
posterior draws are eligible; the unsupported 0.14% tail is excluded rather
than extrapolated.

Ellipsoidal variation uses the leading near-circular equilibrium-tide term
`-A cos(4 pi phase)`, with
`A = alpha (M2/M1) (R1/a)^3 sin(i)^2 / (1 + F2/F1)` and `alpha=1.3`.
This alpha is a representative assumption, not a coefficient interpolated
from a measured TESS limb/gravity-darkening table. Separate sensitivity curves
use alpha=1.2 and 1.6. Eccentricity is retained in beaming; corrections to the
leading ellipsoidal harmonic are not evaluated.

The selected 40 SPOC/TESS-SPOC sectors use common finite, positive SAP/PDCSAP
fluxes and errors, finite background/centroid columns, and `QUALITY=0`.
There is no flux clipping. Before any binning, selection excludes:

- Every actual fiducial event's original +/-1-day window, with exposure overlap
  guarded using the native cadence.
- A uniform +/-1-day window around every primary conjunction, including
  conjunctions absent from the fiducial event list.
- +/-0.4 day around secondary conjunction.

Remaining exposures are binned to 10 minutes without bridging internal
cadence gaps. Native 10-minute measurements remain individual exposures.
`mask_audit.csv` records exclusion counts and the zero fiducial overlap.

For SAP, the prediction is diluted by each sector's `CROWDSAP` once. The
PDCSAP control receives no additional crowding correction. The fiducial
model's residual `third_light` is not silently applied a second time: an
additional factor `1/(1+third_light)` is saved as a separate sensitivity case.
The uncertainty in the aperture crowding calibration is not measured here.

## Reading the figures

`fixed_prediction_overlay` shows the intrinsic physical prediction, the
comparison in the observed sampling, and its residual. For the comparison,
the same weighted per-sector linear-trend projection is applied to both SAP
and every predicted curve. No fitted orbital component is subtracted from
the plotted data or restored to it. This projection can attenuate and distort
the sinusoid, so the projected curve should not be read as the intrinsic
semi-amplitude.

The orange band is the conditional 16--84% posterior interval at fixed
spectral assumptions and alpha. It is not a total systematic-error band.
Each phase bin averages sector contributions equally; point errors are the
standard error of the sector residual means. Masked phase bins are absent.

`season_checks` repeats the fixed prediction comparison for S1--13,
S27--39, S61--69, and S87--96. `diagnostic_amplitudes` separately fits beaming,
negative-cosine second harmonic, cosine fundamental, and sine second harmonic.
These fitted coefficients never set the physical prediction or its display.
Their errors come from a sector bootstrap, under the assumption of independent
sectors. Covariance estimates and leave-one-season-out checks are also saved.

Constant, linear, and quadratic sector baselines are compared. Auxiliary
cases also use the measured background and centroids. These are sensitivity
cases, not a selection of whichever correction best agrees with the theory.
No CBV retrieval or pixel-level extraction is included in this prototype.

Each fold CSV also contains blackbody, alpha-low/high, and residual-third-light
prediction alternatives. The descriptive white chi-square improvement over
zero orbital modulation is **not** a calibrated detection significance;
long-term correlated systematics violate that white-noise assumption.

## Validation scope

Tests compare the RV calculation against the original hashed implementation,
check the approaching-star sign, bandpass integration, exposure approximation,
data-independent prediction construction, weighted trend projection against
a full joint linear fit, mask boundaries, and cadence handling. Real data are
checked for zero overlap with fiducial windows.

Four additional tests inject known SAP count increments before selection,
binning, and projection, using the original normalization and unchanged quality
flags/instrumental columns. They test B alone, E alone, B+E, and negative B+E.
Recovery is checked against the expected coefficients to 0.5 ppm. The small
tolerance includes the difference between the representative injected orbit
and the posterior-averaged diagnostic templates. This verifies downstream
processing; it does not calibrate pixel extraction, PDC attenuation, crowding,
or coherent stellar/systematic variability.

SAP and PDCSAP originate from the same observations. The result is a check of
previously unused phases and signal components, not independent observations.
No formal MCEG physical assessment or companion-identity claim is assigned.

Formula references: [Doppler beaming](https://arxiv.org/html/2408.01033v1),
[ellipsoidal approximation](https://doi.org/10.1088/0004-637X/761/1/53).

## Secondary-inclusive posterior

To update the check to the completed DA primary/secondary fit, prepare a new
pinned input manifest and pass it to both execution and validation:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python \
  -m scripts.followup.slb6_phasecheck.prepare_secondary \
  --run results/runs/slb6_secondary_DA_v4_20261208 \
  --outdir results/compact_pilot_20261207/tic382044802/phasecheck_secondary_inputs_20261209
OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python \
  -m scripts.followup.slb6_phasecheck.run \
  --input-manifest results/compact_pilot_20261207/tic382044802/phasecheck_secondary_inputs_20261209/input_sources.json \
  --outdir results/compact_pilot_20261207/tic382044802/phasecheck_secondary_20261209
OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python \
  -m scripts.followup.slb6_phasecheck.validate \
  --input-manifest results/compact_pilot_20261207/tic382044802/phasecheck_secondary_inputs_20261209/input_sources.json \
  --products results/compact_pilot_20261207/tic382044802/phasecheck_secondary_20261209
```

This uses the DA band flux ratio and the new posterior's correlated orbital
and stellar draws. The mask excludes all 76 fitted windows, including the 36
secondary windows, leaving 100,536 SAP points. The original primary-only
products remain unchanged.
The CK04 atmosphere assumptions, alpha=1.3, projection and bootstrap method
are retained; the tiny WD beaming coefficient still uses a blackbody.
This masked comparison provides a supplemental consistency check of beaming;
the expected ellipsoidal signal is below its precision. The detailed correction
and amplitude diagnostics remain in the saved products. The current full-phase
Figure 3 display is retained separately in `paper_materials/old_figures/`.

To also export the intrinsic curve before crowding dilution and trend removal:

```bash
OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python \
  -m scripts.followup.slb6_phasecheck.export_intrinsic \
  --input-manifest results/compact_pilot_20261207/tic382044802/phasecheck_secondary_inputs_20261209/input_sources.json \
  --products results/compact_pilot_20261207/tic382044802/phasecheck_secondary_20261209 \
  --outdir results/compact_pilot_20261207/tic382044802/phasecheck_components_20261209
```

`intrinsic_curve.csv` gives the smooth total, beaming and ellipsoidal predictions
on a dense phase grid. These intrinsic predictions also supply Figure 3; its
full-phase data and residuals are rendered by `paper_materials/plot_phasecurve_results.py`.
`intrinsic_fold.csv` averages the same prediction over the actual observing
times and phase-bin weights for residuals against the existing detrended SAP
data. Its errors are standard errors of the corresponding sector residual
means. The exporter verifies that the original data and projected prediction
are reproduced; it does not refit the orbit or amplitudes.
