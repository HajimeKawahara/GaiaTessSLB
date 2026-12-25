# TIC 274625582 · TESS and Gaia joint fit

[Two-page English note](tic274625582_joint.pdf) · [34 estimates](parameters.csv) · [Timing distribution](timing.csv) · [Diagnostics](diagnostics.json) · [Pulse positions](../pulse/README.md) · [Eclipse tests](../README.md)

**Provisional self-lensing candidate.** A hydrogen-atmosphere white dwarf crossing the star would produce a median 10-minute brightening of 341 ppm (16th–84th percentiles 211–484 ppm). The joint period is 40.75136 d (40.74731–40.75325 d) and the conditional mass is 0.613 solar masses (0.564–0.660). The model ties the radius to the Montréal thick-H cooling tracks. The temperature and predicted eclipse depth depend on the atmosphere and prior. TESS has no secure secondary eclipse.

![Pulse, eclipse, along-scan motion and radial velocities with residuals](fit.png)

The TESS points use one PRF extraction per exposure. Gray points retain correlated noise after removing the conditional quadratic baselines. Black points average 20 minutes. The sampled vector nearest the marginal medians in standard-deviation units sets the fold and residuals. The model aligns each draw on its own apparent conjunction. Blue shading covers 68% and 95% of the 768 display draws. Orange and red show the lensing and transit terms. Gaia points average CCDs within each transit after subtracting the fitted linear terms and parallax. The plot uses the more probable inclination sign for the display orbit. Both signs contribute to the inference.

![Posterior time offsets at cycle 47](timing.png)

The epoch at cycle 47 is relative to the original TESS schedule at BTJD 2751.18957. About 76% of draws fall within 3.6 hours of it. The earlier group reaches the boundary. The fractions depend on the local time range. This fit assumes a crossing and a DA white dwarf. It cannot establish the identity of the lens, the source of the signal or the probability of a detection. The earlier +318 ± 58 ppm pulse fit and −9 ± 62 ppm signed eclipse test use different windows and fixed survey timings. They share exposures with the joint fit.

## Observation model

- [Inputs and exclusions](inputs.json) identify all 17 TESS sectors, the Gaia source and the checksums of the local files. Use the 9 × 9 quality-zero TESScut frames with valid pixel errors. Use the matching TESS-SPOC barycentric time, the frozen target PRF and an independent background plane in each frame. Scale the propagated uncertainties by sector first differences. Keep 30- and 10-minute exposures and group shorter cadences up to 10 minutes without crossing gaps.
- Place ±1 day windows at the survey pulse and half a period later. Require at least 60% coverage within ±0.14 d, gaps no larger than the greater of 0.04 d and 2.5 cadences in the core, and ten observations on each side beyond ±0.25 d. Sector 20 lacks sufficient baseline. The fit uses 11 primary and six secondary windows. Timing and coverage determine inclusion. No field-component or SAP light curves enter as additional observations.
- The [compact observations](observations.npz) contain TESS time in BTJD, fractional residual flux, error, exposure and local time in days (`phot`), window offsets and flags (`ix`, `sec`), 29 valid Gaia velocities in km/s (`rv`, with instrument index zero), and 645 AGIS-used AF CCDs in 73 transits (`ast`, `ax`). The astrometric columns give time, AL in mas relative to the numerical origin, error, scan cosine and sine, parallax factor and six scaled nuisance columns. The file retains RV and CCD identifiers. Include the Gaia astrometric barycentric correction once, then convert TCB to TDB. Gaia RV times are already barycentric. No catalog-orbit likelihood enters.
- The [implementation](../../../scripts/followup/tic274625582/joint/model.py) uses the TIC 63082902 apparent-orbit, exposure integration, DA grid and AL/RV routines. One eccentric orbit includes light time, a finite-disc inverted-transit approximation for lensing, WD transit, occultation and the luminous photocentre. The G response uses the DR3 proxy. The baseline prior has width 0.02 on each coefficient. Each window has an exponential covariance with common amplitude and time scale. AL errors include white and shared transit noise. Integrate out position, proper motion, colour and a 0.02 mas zero-point uncertainty. Marginalize equal prior weights for the two inclination signs.
- The period is local (40.65–40.85 d). The geometric foreground time is restricted to ±0.6 d at cycle 47. The prior is flat in mean longitude, period, eccentricity components, node, absolute inclination cosine and masses before applying bounds, the crossing requirement and stellar priors. The projected separation at true longitude π/2 must be smaller than the stellar radius. Transform the RV amplitude and impact parameter jointly, including the inclination dependence in the mass derivative. The longitude factor is 2π/P.
- The primary mass and radius have 15% Gaussian widths around the survey FLAME estimates. The temperature prior is 6027.82 ± 200 K from the matched TIC. WD temperature and correlation time have log-uniform priors. Third light has a half-normal prior of scale 0.03. Half-normal scales for RV, photometric white, red, AL white and shared transit noise are 1 km/s, 0.001, 0.002, 0.1 mas and 0.1 mas. See [bounds in sampled coordinates](diagnostics.json).

## Replay

Use Python 3.12 from the repository root. The diagnostics list the library versions. NumPy, SciPy, Astropy, Numba and Matplotlib support the compact replay. The independent comparison needs JAX and jaxoplanet. The full summary also uses ArviZ. Use a fresh Numba cache when changing imported routines. Run in a disposable checkout to regenerate the figures.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
export NUMBA_CACHE_DIR="$work/numba"
m=scripts.followup.tic274625582.joint
d=catalogs/tic274625582/joint
python -m "$m.validate" "$d/figure_draws.npz" "$work/check.json"
python -m "$m.figures"
python -m "$m.note"
```

To refit from the compact observations, run the commands below before regenerating the figures. Rebuilding the compact observations themselves requires the local survey archive and `python -m "$m.prepare" /path/to/archive`. All later commands use the public compact data.

```bash
python -m "$m.sample" "$work/pilot.npz" --steps 34000
python -m "$m.mixture" "$work/fit.npz" --steps 65000
python -m "$m.validate" "$work/fit.npz" "$work/check.json"
python -m "$m.summarize" "$work/fit.npz" "$work/check.json"
```

Pilot draws informed proposals only. Fixed mixtures of random walks and independence proposals allow moves between timing regions. Each block uses the marginal mixture density in both directions. The final 24 independent Metropolis chains each discard 5,000 steps, then retain every fifth state for 13,000 draws. All 312,000 draws enter the table. Check rank R̂ below 1.01 and bulk and tail effective sizes above 400, including the timing region indicator. The [display subset](figure_draws.npz) contains 32 draws per chain, the reference orbit and one midpoint per chain for the independent numerical comparison. Full chains and raw frames stay local.

[Model contract](../../../mceg/evidence/20261226/tic274625582/joint.yaml) · [Tracking](../../../mceg/evidence/20261226/tic274625582/tracking.yaml) · [Web files](../../../mceg/evidence/20261226/tic274625582/site.json)
