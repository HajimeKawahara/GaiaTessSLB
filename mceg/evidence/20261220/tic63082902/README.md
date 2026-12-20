# TIC 63082902 · SLB candidate (SLC)

Selection 5 · TOI-6936 · 2MASS J07515777+1807352 · Gaia DR4 668547707285277440 · 20 December 2026

**[English analysis note · 4 pages](tic63082902_en.pdf)** · [TeX source](tic63082902_en.tex) · [Reproduction guide](reproduction.md)

[SkyDex Candidate A](https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates) (same TESS exposures) · Jiménez Alba (2026), Zenodo, [DOI: 10.5281/zenodo.25403884](https://doi.org/10.5281/zenodo.25403884)

[Archived report · 3 pages](tic63082902_report.pdf) · [Figures with independent light fractions · 2 pages](report/tic63082902_figures_1-3.pdf) · [Technical note in Japanese](report/tic63082902.pdf) · [Matched exposures](paired/paired.pdf) · [Ephemeris through 2027](forecast/events.csv)

**TESS shows eight brightenings at foreground conjunction and eleven secondary eclipses.** Fitting the occulting radius and the white dwarf (WD) light independently gives a one-sided 95% upper limit of 0.938 Earth radii with PRF photometry. A DA model that ties occultation, eclipse light and far-UV emission to one WD gives 1.045 Earth radii. The tension depends on the photometric extraction.

[Motherway et al. (2026), Table 2](https://arxiv.org/html/2601.14378v2) report 1.54 ± 0.07 Earth radii from the spectral energy distribution (SED) and 1.30 (−0.25, +0.31) from PHOEBE. Their reported discrepancy of about 12σ compares the SED radius with theory. The SED analysis also uses eclipse information, so the two estimates share constraints. **The published SED radius is difficult to reconcile with the pulse and eclipse. Whether the WD is inflated remains open.**

## Figures and joint fit

The [three-page report](tic63082902_report.pdf) follows the layout of `tic52869343_report.pdf` and [Kawahara et al. (2026), Figures 1–3](https://arxiv.org/html/2612.16695v1). All measurements are for TIC 63082902. Figure 2, the predictions in Figure 3 and Table 1 use the [shared-radius DA fit](common/summary.csv), `common`. The WD mass–radius relation is a reference for comparison. The radius is free in this fit.

| Page | Figure or table | Data and checks |
| --- | --- | --- |
| 1 | [Figure 1 · 2MASS and pulse positions](comparison/tic63082902_centroid_offsets.pdf) | [Offsets and 95% injection radii](comparison/positions.csv) |
| 1 | [Figure 2 · Pulses, eclipses, Gaia astrometry, sky orbit and three RV series](comparison/tic63082902_joint_fit_orbit_inset.pdf) | [20-minute bins](comparison/joint_bins.csv) · [Predictions from 512 draws and residuals](comparison/joint_da.npz) · [Settings](comparison/orbit.json) |
| 2 | [Figure 3 · TESS phase curve and fixed prediction](comparison/tic63082902_phasecurve_prediction.pdf) | [220 bins](comparison/sap_220.csv) · [Predicted curves](comparison/intrinsic.npz) · [Sector tests](comparison/beaming.json) |
| 2 | [Aperture comparison · 44 bins and 11 amplitude estimates](comparison/tic63082902_phasecurve_checks.pdf) | [Sample counts](comparison/selection.csv) · [All 16 tests](comparison/amplitudes.csv) |
| 3 | [Table 1 · Orbit, stars, conjunctions, flux, noise and dilution](tic63082902_en.pdf#page=3) | [Posterior intervals for 39 quantities](comparison/posterior.csv) · [Independent checks](comparison_review.json) |
| 4 | [Figures 4–5 · WD radius constraints](tic63082902_en.pdf#page=4) | [Pulse likelihoods](radius/ratios.json) · [Sensitivity to the primary prior](closure/priors.csv) |

**Orbit and WD.** The period is 10.2985673 d. The WD mass is 1.119 (−0.052, +0.050) solar masses, its radius is 1.045 (−0.038, +0.039) Earth radii and its temperature is 11,329 (−99, +97) K. Table 1 gives the theoretical radius and the radius ratio. The fit leaves the primary temperature fixed and assigns no WD cooling age.

**Peak and depth.** Evaluating each draw at its own pulse center for a 600 s exposure gives a net peak of 1,235 ppm. The median eclipse depth during totality is 3,891 ppm. The median curve in Figure 2 uses a common time grid, giving extrema of 1,226 and 3,883 ppm.

**Phase curve.** We grouped 26,449 SAP exposures from TESS-SPOC sectors 44–46 and QLP sectors 71–72 into 15,075 samples of at most ten minutes. The 220 bins include both conjunctions, center phase zero on the pulse and weight contributing sectors equally. The predicted beaming and ellipsoidal semiamplitudes are 1,024 and 33 ppm. The primary beaming coefficient is 4.224 at 4,400 K. The narrow prediction band omits its variation from 4.351 to 4.120 over 4,300–4,500 K.

| Beaming estimate | Semiamplitude (ppm) | Uncertainty |
| --- | ---: | --- |
| Full orbit, 220 equally weighted bins | +1,001 ± 1,296 | Leave-one-sector-out jackknife |
| Full time series, 15,075 samples | +321 ± 1,274 | 20,000 sector bootstraps |
| Mask ±1 d around both conjunctions, 9,424 samples | +231 ± 1,283 | Sector bootstrap |
| Pipeline SAP, 9,353 matched samples | +266 ± 1,260 | Sector bootstrap |
| 1.6-pixel aperture, same samples and weights | +974 ± 1,594 | Sector bootstrap |

The time-series fit uses separate sector baselines and four shared terms for beaming, ellipsoidal variation and their quadratures. Four of five masked sector estimates are positive. Under independent symmetric errors and zero signal, 14 of 32 sign flips score at least as high as observed. **Beaming remains undetected.** The phase curve serves only as a diagnostic.

## Figures with independent light fractions

The [two-page figures](report/tic63082902_figures_1-3.pdf) and [Japanese note](report/tic63082902.pdf) use the `geometry` fit, which separates the occulting radius from the companion's light. Figure 3 places phase zero at a bin edge and masks ±0.12 d at conjunction for the sector tests. Both reports use the same exposures, so their estimates are correlated.

### Figure 1 · Pulse and eclipse positions

[![2MASS J field and TESS pulse centroids](pixels/fig1.png)](pixels/fig1.pdf)

Four 2MASS J images from 5 December 1997 show the position corrected for proper motion. We fitted the pixel response function (PRF) to each sector's reference image and injected 67 signals per event into pixels from the same sector.

| Event | Retained | Injections | Stacked offset | 68% and 95% radii of simulated stacks |
| --- | ---: | ---: | ---: | ---: |
| Pulse | 8 | 536 | 1.29″ | 5.67″, 14.49″ |
| [Secondary eclipse](pixels/secondary_positions.pdf) | 11 | 737 | 0.52″ | 1.49″, 3.18″ |

Both positions are consistent with the target. An unresolved blend remains possible. We excluded one sector 46 window when [asteroid (71543)](pixels/asteroid.json) passed within 0.50 pixel. We retained another sector 46 pulse with a 90.9″ offset. See the [centroids](pixels/centroids.csv) and [injections](pixels/pixels.json).

### Figure 2 · Joint photometric, astrometric and radial velocity fit

[![TESS pulses and eclipses, Gaia along-scan positions and three RV series](joint/fig2.png)](joint/fig2.pdf)

We binned 5,596 TESS exposures in sectors 44–46 and 71–72 into 2,927 samples without crossing gaps. Gaia DR4 supplies 684 CCD measurements in 77 transits and 33 radial velocities. We treated the rounded dates for the [3 APOGEE and 15 NEID velocities](measurements/rv_literature.csv) in [Motherway et al. (2026), Table 1](https://arxiv.org/html/2601.14378v2) as BJD(TDB). [Omitting ground-based RVs](gaia/summary.csv) gives an upper limit of 0.969 Earth radii.

| [Geometry fit](geometry/summary.csv) | Median and 16th–84th percentiles |
| --- | ---: |
| Period | 10.2985674 (−0.0000149, +0.0000146) d |
| Eccentricity | 0.01601 ± 0.00047 |
| Primary RV semiamplitude | 73.016 ± 0.052 km/s |
| Primary mass | 0.699 (−0.076, +0.077) solar masses |
| Primary radius | 0.617 (−0.022, +0.027) solar radii |
| WD mass | 1.106 (−0.054, +0.052) solar masses |
| Einstein radius | 1.653 (−0.060, +0.058) Earth radii |
| Net peak in 600 s | +1,399 (−177, +199) ppm |
| Secondary depth | 3,924 (−197, +194) ppm |

We used independent priors for primary mass and radius and fitted the occulting radius, eclipse depth and Gaia G light fraction separately. The model includes light travel time for both stars, exposure integration, multiplicative quadratic baselines per window and exponentially correlated noise. We marginalized over both inclination branches and used Gaia epoch data without adding the catalog orbit or parallax as constraints. The along-scan residual RMS is 0.0366 mas. See the [windows](geometry/windows.csv), [display bins](joint/bins.csv), [residuals](joint/residuals.json) and [predictions](joint/predictions.npz).

### Figure 3 · Full-orbit phase curve

[![SAP photometry and fixed beaming and ellipsoidal predictions](phase/fig3.png)](phase/fig3.pdf)

The 220-bin SAP fold retains both conjunctions, removes linear trends and weights sectors equally. Predicted beaming and ellipsoidal semiamplitudes are 1,024 and 34 ppm. Outside conjunction the sector estimates are 953 ± 1,284 and 148 ± 547 ppm. Neither signal is secure. The [dominant activity periods](phase/periods.pdf) are 12.19 d in sectors 44–46 and 5.97 d in sectors 71–72. The [phase bins](phase/phase_bins.csv) and [amplitudes](phase/phase.json) do not enter the orbital likelihood.

## What constrains the WD radius?

[![Primary priors and the WD mass–radius relation](closure/mass_radius.png)](closure/mass_radius.pdf)

**Occultation.** In the small-lens limit the net pulse scales approximately as $(2R_E^2-R_{\rm occ}^2)/R_1^2$. Sensitivity falls at small radii and the [posterior](radius/radius.pdf) reaches the lower prior bound. The median of 0.374 Earth radii is therefore poorly constrained. Across 384 comparisons with [independent integration of both images](finite/finite.json), the largest differences were 4.24 ppm at pulse center and 32.42 ppm over all samples. The absolute change in log likelihood was below 0.086.

| Photometry | 95% limit, uniform radius | 95% limit, uniform area | $L(1.05)/L(0.75)$ | $L(1.54)/L(0.75)$ |
| --- | ---: | ---: | ---: | ---: |
| PRF | 0.938 | 1.096 | 0.282 | 0.00480 |
| PDCSAP + QLP SAP | 1.218 | 1.388 | 0.563 | 0.0684 |

Radii are in Earth radii over a prior range of 0.05–2.8. The [fixed-radius likelihood ratios](radius/ratios.json) marginalize over the other parameters using the same priors within each extraction. They share exposures and cannot be multiplied or interpreted as rejection probabilities for the published SED analysis. See the [window and prior tests](radius/prior_checks.csv) and [sector omissions](leverage/omit.csv).

**Eclipse and UV light.** [Gaia XP and GALEX](external/checks.json) give 139 ± 9 μJy of eclipsed TESS flux and 19.62 ± 1.25 μJy of total far-UV flux in the unflagged MIS observation. Assigning both to the same DA WD gives [1.052 Earth radii](thermal/colors.pdf). The observations span different epochs. A check with [45 Koester spectra](koester/koester.csv) gives 1.070 Earth radii. At the published SED values of 1.54 Earth radii and 10,900 K the predicted undiluted eclipse is 7,892 ppm. Matching the measured depth would require third light comparable to the binary flux. [SPOC CROWDSAP](koester/koester.json) ranges from 0.980 to 0.989.

**Shared radius.** The [joint DA fit](common/summary.csv) uses the XP flux scale, assigns all far-UV light to the WD and assumes $A_V=0.09$. Its radius is 1.43 (−0.13, +0.15) times the [Montréal thick-H, CO-core prediction](https://www.astro.umontreal.ca/~bergeron/CoolingModels/). [Replacing the primary radius prior with a spectroscopic gravity constraint](closure/priors.csv) lowers the median ratio to 1.25. [Imposing the theoretical WD radius](common_track/summary.csv) lowers the primary mass to 0.458 solar masses.

**Open discrepancies.** About 103 μJy of near-UV flux remains unexplained. At epochs predicted with the pulse signal disabled, the signed PRF estimate is 1,838 ± 278 ppm against 1,205 ppm from the shared-radius model with the same estimator. This measures a template amplitude, distinct from the central exposure in Figure 2. See the [pulse comparison](report/pulse_comparison.pdf), [shifted controls](signal/controls.pdf) and [ZTF eclipse](external/ztf.pdf). The likelihood excludes near-UV and ZTF data. [SkyDex Candidate A](https://github.com/Belzedar94/tess-gaia-dr4-double-self-lensing-candidates/blob/v1.0.0/REPORT.md) also has eight positive pulses in the same TESS exposures.

## Matched exposures and weights

[![PRF and pipeline differences under common weights and matched radius posteriors](paired/paired.png)](paired/paired.pdf)

After preparing the figures and technical note, we matched all 5,107 pipeline exposures to PRF exposures before binning. The largest timing difference was 0.0073 s. The [window matches](paired/matched_windows.csv) exclude 3 pulse and 486 eclipse exposures from the original 5,596 PRF measurements, including 468 from one sector 71 eclipse.

- At [identical times, widths and weights](paired/estimates.csv), PRF and pipeline pulses measure 1,773 and 1,497 ppm. Their difference before rounding is 277 ppm with a sector jackknife error of 249 ppm. In [138 paired controls](paired/checks.json) the correlation is 0.77 and the standard deviation of the weight-corrected difference is 178 ppm. Overlap and only 5–7 usable windows per control preclude a false-alarm estimate.
- The [matched 95% limits](paired/sensitivity.csv) are 0.899 and 1.218 Earth radii. **Missing exposures alone cannot explain the difference.** Extraction and noise calibration may contribute. The corresponding shared-radius medians are 1.035 and 1.010 Earth radii.
- We reweighted each original PRF draw by the likelihood ratio after marginalizing the baseline of each window, retaining the flux and error calibration. Effective sample sizes for matched PRF photometry exceed 12,000 for both models. This is an exploratory sensitivity test.

## Follow-up and evidence

The [ephemeris](forecast/events.csv) lists 73 conjunctions through 2027. The first predicted secondary eclipse after this analysis is centered near 03:37 UTC on 25 December 2026, geocentric, with a statistical uncertainty of about 3.2 minutes. [Totality](forecast/ephemeris.json) lasts about 114 minutes. Simultaneous far-UV, near-UV and optical measurements through eclipse would isolate residual UV light. An independent mass ratio would also help. The WD velocity semiamplitude is 46.8 km/s for a shared free radius and 36.1 km/s on the theoretical track. Visibility depends on the observing site.

[MCEG contract](../../../contracts/tic63082902_followup.yaml) · [Graph](graph.json) · [Tracking](tracking.yaml) · [30 trials](trials.csv) · [179 archived files](artifacts.csv) · [Reproduction and audit](reproduction.md)

The numerical checks are complete. Physical inflation remains unresolved. The SLB5 and SLB6 adoptions and the survey counts are unchanged.
