# TIC 274625582 · Pulse positions and TESS light curves

[English analysis note](tic274625582_en.pdf) · [Individual positions](positions.csv) · [MCEG evidence](../../../mceg/evidence/20261225/tic274625582_pulse.json)

TIC 274625582 is a **provisional self-lensing candidate** from Selection 6.
The TESS-selected central crossing gives a 40.755636 d period and a fitted
peak of +318 ± 58 ppm. All 12 windows have positive fitted amplitudes at
this timing. The Gaia-only prediction gives five positive fits in ten.
The data used to choose the timing also enter these tests.

## Where do the pulses come from?

![2MASS J field, measured positions and 804 injected pulses](274625582-field.png)

North is up and east is right. The outlined symbols are measured pulse
positions. Dots show 67 artificial pulses per sector. Ten of the 12
offsets are within the 95th percentile of the corresponding injected
offsets. Sectors 26 and 57 fall outside, and the Sector 57 position lies
on the fit boundary. The injection percentiles describe positional scatter.

![Individual detector stamps, with the reference star and excess marked](stamps.png)

The cross is the out-of-pulse reference. The circle marks the fitted
excess. Each 9 × 9 stamp shows the pulse minus the mean of the adjacent
windows, in detector coordinates with a separate color scale. Red pixels
brighten and blue pixels dim. A bright star about 137″ away can dominate
the reference in Sectors 23, 57 and 84. The reference fit uses only
pixels within 2.5 pixels of the target in every sector. The observed
and injected excess fits search the full stamp. The field comes from
[2MASS J via CDS](sources.json).

Omitting those three sectors at fixed timing gives +282 ± 65 ppm using
inverse-variance weighting of the [archived pulse fits](../../selection6/lead_orbit_visits.csv).
Nearby stars at 8.33″ and 11.15″ remain unresolved. This check cannot
identify the source uniquely.

## Light curves at both conjunctions

![Pulse and predicted eclipse in the PRF and both SAP reductions](conjunctions.png)

The opposite conjunction falls 20.39 days after the pulse. The pixel
fit gives −9 ± 62 ppm there. The [hourly profiles](profiles.csv)
retain local flux residuals after fitting the baseline jointly with
the event windows. For the PRF fit the baseline also includes four
field components. Dark points give equal-sector means with standard
errors. Faint points are means for each sector. Coverage requirements
differ from the original 12-visit peak fit.

![QLP and TESS-SPOC SAP flux over the orbit](sap_phase.png)

The [220-bin phase curves](sap_phase.csv) use half-hour samples from
17 sectors. Both pipelines contribute SAP_FLUX, with a linear trend
removed per sector after masking outliers. The products share exposures.

## Reproduction

Use Python 3.12 and [the pixel environment](../../../requirements/pixels.txt).
Run these commands at the repository root to reproduce the plots and
English note from the [position arrays](positions.npz) and the
[archived series](../series.npz).

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:docs
d=scripts/followup/tic274625582
python "$d/pulse_figures.py"
python "$d/pulse_note.py"
```

To remeasure the native stamps in the original survey checkout, run
`python "$d/pulse_positions.py"` before the two commands above.
The [input manifest](sources.json) records the cutouts, detector
calibration and 2MASS field. Each injected pulse has the 317.65 ppm
fitted peak and a 6.87 h template. Five visits have gaps in a window.
Their simulations reproduce the available cadence pattern. Controls
can overlap. The [earlier eclipse tests](../README.md) remain archived
separately.
