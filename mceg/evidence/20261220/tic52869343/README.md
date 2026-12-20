# TIC 52869343 · SLB candidate (SLC)

Selection 5 · Gaia DR4 5583084926455785728 · G = 13.0802 · T = 12.606 · 20 December 2026

**[English analysis note · 3 pages](tic52869343_en.pdf)** · [TeX source](tic52869343_en.tex) · [Reproduction guide](reproduction.md)

[SkyDex Candidate B](https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates) (same TESS exposures) · Jiménez Alba (2026), Zenodo, [DOI: 10.5281/zenodo.25403884](https://doi.org/10.5281/zenodo.25403884)

[Archived report · 3 pages](tic52869343_report.pdf) · [Figures 1–3 and the aperture comparison · 2 pages](phase/tic52869343_figures_1-3.pdf)

[Figure 1 PDF](pixels/tic52869343_centroid_offsets.pdf) · [PNG](pixels/tic52869343_centroid_offsets.png)

[Figure 2 PDF](joint/tic52869343_joint_fit_orbit_inset.pdf) · [PNG](joint/tic52869343_joint_fit_orbit_inset.png)

[Figure 3 PDF](phase/tic52869343_phasecurve_prediction.pdf) · [PNG](phase/tic52869343_phasecurve_prediction.png) · [Extraction checks](phase/tic52869343_phasecurve_checks.pdf)

**Retain as a candidate.** The brightening is consistent with a faint, massive companion. Blends, the high-mass grid limit and the absence of a secure secondary eclipse keep its identity open. The QLP signal has the expected beaming sign in the aggregate. Its size varies across sectors and apertures, so TESS SAP alone gives no secure detection.

These products adapt [Kawahara et al. (2026), Figures 1–3](https://arxiv.org/html/2612.16695v1) to the brightening recovered in the G = 13–14 search. The [earlier report](../../20261219/tic52869343/README.md) records the selection, competing lens models and photometric controls. The [multiwavelength review](../../20261219/tic52869343/multiwavelength.md) documents the lack of a direct UV constraint and the shared TESS frames in the SkyDex comparison.

## Figure 1 · Where is the pulse?

[![2MASS J and individual TESS pulse positions](pixels/tic52869343_centroid_offsets.png)](pixels/tic52869343_centroid_offsets.pdf)

**Left.** Three [2MASS J Atlas images](https://www.ipac.caltech.edu/doi/10.26131/IRSA121) from 24 January 1999 cover the full 310 arcsec field. North is up and east is right. The center uses Gaia proper motion propagated from 2017.5 to the observation epoch. The brightest pixel within 5 arcsec lies 0.71 arcsec from that prediction. The dashed 70 arcsec square marks the zoom.

**Middle and right.** Outlined markers show 12 difference-image PRF fits in eight sectors relative to the pulse-masked sector means. Each has 67 artificial pulses of the same color injected into real pixels from its own sector. The purple cross is the unweighted mean, 4.42 arcsec east and 10.22 arcsec north. Its 11.13 arcsec radius is typical of means from the injection trials. The S110 pulse at cycle 174 reached the fitting boundary. It remains plotted and included in the mean.

The largest offset is 102.92 arcsec. Of 804 injections, 30 reach that radius. All 12 observations are inside the corresponding 95th percentile radii about the injection medians. The probability of at least one offset this large, if event pools were independent, is 0.370. Removing exact repeat centers gives 30 of 758 and a probability of 0.379. Using disjoint windows gives 0.250–0.309 across 21 starting phases. The controls share pixels. These frequencies describe localization scatter and cannot determine the detection false alarm rate or exclude an unresolved blend.

The eight-sector search fixed the period at 16.618751833 d, center at BTJD 1469.346464, window width at 0.224752 d and injection peak at 1,101.92 ppm. The central 9 × 9 pixels of each 15 × 15 TESScut frame entered the test. Only the S87 cycle 132 window failed the image coverage requirement. No amplitude, signal-to-noise or position cut was applied. The earlier [stacked estimate](../../20261219/tic52869343/README.md#image-localization) used a 0.15 d window and different controls. The unweighted mean here answers a different question.

[Event table](pixels/centroid_summary.csv) · [Injections](pixels/events.json) · [Selection and fits](pixels/summary.json) · [Tail checks](pixels/tails.json) · [Difference images](pixels/images.npz) · [Field and coverage](pixels/field.npz) · [Image provenance](pixels/field.json)

## Figure 2 · Local DA orbit

[![TESS, Gaia along-scan displacements, velocities and residuals](joint/tic52869343_joint_fit_orbit_inset.png)](joint/tic52869343_joint_fit_orbit_inset.pdf)

**Observations.** The local fit uses 2,723 primary and 2,702 secondary measurements in 11 windows each, along with 886 Gaia CCD measurements in 101 transits and 52 epoch RVs. The photometry comes from a profile-weighted [TESScut](https://mast.stsci.edu/tesscut/) extraction. Each local window spans ±1 day. After the sector quality, positive-error and eight-robust-sigma cuts, the central ±0.14 d must have at least 60% coverage. Gaps there must be at most the larger of 0.04 d and 2.5 cadences. Each side needs ten samples beyond 0.25 d. S7 cycle 2 has just nine samples on the trailing side. Its centroid remains in Figure 1.

**Display.** Gray points have their conditional quadratic baselines removed. They retain the correlated noise. Native 30-minute data remain at that cadence. Shorter exposures are binned up to 10 minutes, with black 20-minute display bins. The model grid uses 10-minute exposures. The blue curves and cyan bands show pointwise medians and 68% and 95% intervals from 128 draws per chain. The orange lensing and magenta WD transit curves each have their own median. Residuals use the median total at each actual observation time and exposure. The displayed limits crop some individual flux points, while all 5,425 enter the fit and the display arrays. All black points in the displayed time range fit the vertical axes.

**Gaia.** Horizontal ticks are predictions in the actual scan directions. Linear position, proper motion, color and parallax terms are handled in a fixed reference frame with conditional nuisance draws. The inset has equal angular scales with east left and north up. Each short black segment is perpendicular to the scan. The sky position across the scan is supplied by the model. The sign of the inclination is sampled using each draw's astrometric probabilities.

| Quantity | 16th | Median | 84th |
| --- | ---: | ---: | ---: |
| Period (d) | 16.618605 | 16.618772 | 16.619012 |
| Primary center at cycle 0 (BTJD) | 1,469.30664 | 1,469.34325 | 1,469.36560 |
| Secondary phase | 0.49516 | 0.50129 | 0.50764 |
| Eccentricity | 0.0088 | 0.0170 | 0.0295 |
| Primary mass (solar) | 0.835 | 0.926 | 0.996 |
| Primary radius (solar) | 0.888 | 0.970 | 1.057 |
| Companion mass (solar) | 1.196 | 1.253 | 1.286 |
| WD radius (solar) | 0.00444 | 0.00496 | 0.00571 |
| WD temperature (K) | 3,939 | 6,908 | 13,469 |
| WD cooling time (Gyr) | 1.66 | 4.17 | 6.82 |
| RV semi-amplitude (km/s) | 61.18 | 62.04 | 62.97 |
| Photocentre semimajor axis (mas) | 0.2208 | 0.2244 | 0.2280 |
| Impact parameter | 0.056 | 0.180 | 0.362 |
| Approximate crossing time (h) | 3.08 | 3.41 | 3.74 |
| Primary peak at own center (ppm) | 803 | 978 | 1,177 |
| Secondary depth at own center (ppm) | 7.8 | 44.5 | 182.6 |

**Primary brightening.** At one representative posterior geometry, 11 of 11 signed fits favor a brightening. Letting the template amplitude vary gives +1,328 ± 223 ppm overall and +1,204 to +1,473 ppm when omitting one sector at a time. The physical DA peak in the table is constrained by the masses, radii and dilution. These signed fits use the same observations to select the geometry. Their formal errors hold that geometry and the noise model fixed, with no allowance for the original search.

**Secondary eclipse.** The same signed fit gives -157 ± 184 ppm for dimming. The DA model imposes nonnegative occultation depth and a log-uniform temperature prior from about 3,000 to 40,000 K. The median at each draw's own center can therefore be positive even when the data allow zero. The 16th to 84th percentiles of the secondary time shift from half a period span -1.93 to +3.05 h. At most 53.1% of the display draws predict a dip larger than a millionth of a ppm at any one grid time. The deepest pointwise median is 3.5 ppm.

**Numerical scope.** The SLB6 DA atmosphere, thick-H CO radius grid and OU noise model were applied locally with the candidate priors and window cuts. Epoch and temperature coordinates, their Jacobians and the mass transformation were checked before fitting. Four NumPyro NUTS chains used 1,000 warmup steps each and retained 2,000 draws each. The sampled parameters have maximum rank Rhat 1.00264, minimum bulk and tail ESS 2837 and 1225, minimum E-BFMI 0.830, zero divergences and zero depth hits. Including derived quantities gives maximum Rhat 1.00264 and minimum bulk and tail ESS 2837 and 1225. The largest change from 51 to 121 exposure nodes is 0.953 ppm across 57 checked draws. This includes the highest eclipse depths. The 30-minute samples motivated the increased quadrature.

The WD distribution puts 22.7% of draws above 1.28 solar masses, close to the grid ceiling of 1.30. The sampler diagnostics apply within the selected mode. The 95th percentile of eclipse depth at each draw's own center is 296 ppm. Both the temperature and the cooling time depend strongly on the adopted prior. The [UV coverage review](../../20261219/tic52869343/multiwavelength.md#ultraviolet-evidence) provides no direct FUV or NUV bound. See the earlier [mass sensitivity tests](../../20261219/tic52869343/boundary.json) for the effect of changing the permitted WD models.

[Fit definition](nuts/definition.json) · [Preflight](nuts/preflight51.json) · [NUTS diagnostics](nuts/nuts_gpu_summary.json) · [Posterior table](joint/posterior_summary.csv) · [Likelihood and quadrature](joint/analysis.json) · [Signed fits](joint/amplitudes.csv) · [Pointwise checks](joint/display_checks.json)

[Fluxes and predictions](joint/tic52869343_joint_fit_orbit_inset_display.npz) · [Sky path](joint/tic52869343_joint_fit_orbit_inset_sky.csv) · [Scan measurements](joint/tic52869343_joint_fit_orbit_inset_sky_constraints.csv) · [Display receipt](joint/tic52869343_joint_fit_orbit_inset.json)

## Figure 3 · Does the full-orbit SAP curve show beaming?

[![Full-phase QLP SAP and fixed model with residuals](phase/tic52869343_phasecurve_prediction.png)](phase/tic52869343_phasecurve_prediction.pdf)

**Fixed prediction.** Phase zero is primary conjunction. With this convention positive radial velocity indicates recession. The measured Gaia RV sine coefficient is -63.09 km/s. Beaming brightens the star near phase +0.25. A photon-weighted Doppler derivative of CK04 spectra through the TESS response gives a coefficient of 3.221 at 5,821 K. The calculation fixes log g = 4.4363, [M/H] = −0.045 and visual extinction = 0.251 mag. It uses the full eccentric velocity curve with light time and the oppositely moving companion. The small WD term uses a blackbody derivative. The leading ellipsoidal term has coefficient 1.3. No aperture dilution correction was applied to the intrinsic overlay.

The intrinsic beaming semi-amplitude is **667 ppm** (16th to 84th percentiles 646–689) and the ellipsoidal semi-amplitude is **36 ppm**. The primary temperature lies within the CK04 interpolation range of 5,000–7,250 K in 7,998 of 8,000 draws. The orange curve averages 256 frozen draws from this set, 64 per chain. Its band shows the central 68% conditional range. The predicted amplitudes and phases were held fixed for this overlay.

**SAP selection.** The [MAST search](phase/coverage.json) yielded [QLP](https://archive.stsci.edu/hlsp/qlp) SAP_FLUX for S6, 7, 33, 34 and 87. No target-specific SPOC or TESS-SPOC light curves appeared. Of 18,700 quality-zero exposures, 18,632 enter 11,742 samples after the time-bin and gap checks. The 30-minute and 10-minute data retain their native cadence. S87 is binned to 10 minutes. The only published flux error per file is a constant scale for the detrended series. We used that scale for relative weights and retained the raw SAP values. There is no clipping or event mask in the figure.

Each sector has a linear baseline. Within each of the 220 phase bins, inverse-variance means are taken separately in each sector, then sectors are weighted equally. Each bin contains 3–5 sectors. Error bars use the standard error across sector residual means. The lower panel subtracts the prediction evaluated at the actual times and averaged with the same weights. These errors describe each bin separately. Adjacent bins share systematics.

**Measurement.** Applying the baseline projection and binning to the templates, then fitting the displayed 220 points with equal bin weights, gives **+335 ± 311 ppm**. Its uncertainty comes from deleting one sector at a time. The time-domain estimates below use the individual samples and 20,000 whole-sector bootstrap resamples. The regression includes the RV-based beaming template, a fundamental cosine, the leading ellipsoidal template and a second-harmonic sine. The data and templates receive the same projection. The masked analyses exclude ±1 d about primary and half-period conjunctions with an exposure guard.

| Time-domain fit | Beaming ± sector SD (ppm) | Delete-one-sector range (ppm) |
| --- | ---: | ---: |
| QLP, full orbit | +388 ± 258 | +195 to +549 |
| QLP, masked | +422 ± 256 | +213 to +583 |
| QLP, masked with background | +604 ± 280 | +350 to +798 |
| QLP, masked with background and centroids | +368 ± 287 | +185 to +610 |
| Matched QLP | +421 ± 257 | +212 to +583 |
| Matched 1.6-pixel aperture | -188 ± 342 | -469 to +100 |
| Matched weighted profile | +498 ± 118 | +416 to +591 |
| Eight sectors, 1.1 pixels | +1,166 ± 530 | +788 to +1,437 |
| Eight sectors, 1.6 pixels | -18 ± 321 | -176 to +178 |
| Eight sectors, 2.1 pixels | +409 ± 405 | +144 to +655 |
| Eight sectors, weighted profile | +360 ± 163 | +293 to +503 |
| Eight sectors, profile with background | +280 ± 163 | +182 to +408 |

The masked QLP semi-amplitudes by sector are S6 +284, S7 +1191, S33 +886, S34 -413, S87 -72 ppm. After removing the other harmonics separately in each sector, 6 of 32 sign configurations reach the observed positive score under zero signal. Two-sided fractions are 12/32 for zero and 14/32 for the predicted mean of 667 ppm. The data allow both amplitudes. This test assumes independent, sign-symmetric sector scores. Shared systematics in adjacent sectors would weaken it. The masked ellipsoidal amplitude is -177 ± 122 ppm. Neither component is secure in SAP.

The matched tests use 8,935 common out-of-conjunction samples and the same weights. The three reductions share exposures. Fitting the difference between the 1.6-pixel aperture and QLP gives -609 ± 336 ppm, with the two reductions resampled together. The eight-sector comparison adds S108–110 with the same pixel extraction in every sector.

The weighted profile gives the most consistent positive signal on the matched frames. Its small bootstrap error comes from five sectors. With separate nuisance harmonics in each sector, the one-sided zero-signal fraction is 2/32. Across eight sectors it is 12/256, rising to 29/256 with a background term. These are exploratory controls with several extraction choices. None supplies an independent confirmation.

The [earlier held-out Gaia epoch photometry](../../20261219/tic52869343/multiwavelength.md#orbital-light-and-spectra) gives +861 ± 226 ppm in G at the previously fitted phase, compared with about 824 ppm predicted in that passband. This separate measurement supports modulation at the expected sign. It shares the orbital information and does not increase the number of independent SAP sectors.

[Comparison plot](phase/tic52869343_phasecurve_checks.pdf) · [220 bins](phase/tic52869343_phasecurve_full_phase_fold.csv) · [Intrinsic curves](phase/tic52869343_phasecurve_intrinsic_curve.csv) · [Unfolded data and predictions](phase/qlp_series.npz) · [Selected draws](joint/phase_draws.npz) · [Sector amplitudes](phase/qlp_amplitudes.csv) · [Robustness table](phase/beaming_summary.csv) · [Matched exposures](phase/matched.json) · [Fold fit and checks](phase/fold_checks.json)

## MCEG record

The [candidate decision](figures.yaml), [inventory](models.yaml) and [tracking record](tracking.yaml) keep the source attribution, lens identity and SAP detection open. The previous [multiwavelength assessment](../../../contracts/tic52869343_followup.yaml) and the SLB5 and SLB6 manuscript adoptions remain in force.

The [report](../../../products/tic52869343_report.json) uses these results unchanged. A fresh build from the [25 inputs](../../../trials/1da7d460d52347609a083136b129022b/start.json) reproduced the PDF byte for byte. The [validation record](../../../trials/1da7d460d52347609a083136b129022b/finish.json) covers all 105 printed percentiles. Compile `tic52869343_report.tex` here with pdfLaTeX. The report has a separate [audit map](report_locations.json).

| Trial | Command and inputs | Result | Export |
| --- | --- | --- | --- |
| Figure 1 | [58 inputs](../../../trials/f0065853aba047aa80e582af2d5b5ac2/start.json) | [9 outputs](../../../trials/f0065853aba047aa80e582af2d5b5ac2/finish.json) | [Product](../../../products/tic52869343_pixels.json) |
| DA orbit | [95 inputs](../../../trials/a58930efd629413982458715f1ee417b/start.json) | [3 outputs](../../../trials/a58930efd629413982458715f1ee417b/finish.json) | [Product](../../../products/tic52869343_nuts.json) |
| Figure 2 and phase draws | [114 inputs](../../../trials/6c089a8cb7724f41aa57c4a660a30e3e/start.json) | [14 outputs](../../../trials/6c089a8cb7724f41aa57c4a660a30e3e/finish.json) | [Product](../../../products/tic52869343_joint.json) |
| Figure 3 and combined PDF | [67 inputs](../../../trials/99414da4e0dc4c48815bb0831bd4c09b/start.json) | [23 outputs](../../../trials/99414da4e0dc4c48815bb0831bd4c09b/finish.json) | [Product](../../../products/tic52869343_phase.json) |

The portable files include the review tables, prediction subset, plots and display arrays. The full chain archive and frozen inputs reside in the local trial store. Each display trial was rerun separately from its recorded inputs in a fresh tree. The [image](pixels/replay.json), [joint](joint/replay.json) and [phase](phase/replay.json) replay checks compare all output hashes. The sampler was checked from the saved state digest, chains and likelihood evaluations.

Use the [pinned reader](../../../requirements.txt) from the repository root. The product audits require the local object store.

```bash
d=mceg/evidence/20261220/tic52869343
.venv-mceg/bin/mceg check "$d/figures.yaml" --decision figure_interpretation --root .
.venv-mceg/bin/mceg coverage . --inventory "$d/models.yaml" --tracking "$d/tracking.yaml" --stage exploration
for key in pixels nuts joint phase
do
    .venv-mceg/bin/mceg audit "mceg/products/tic52869343_$key.json" --root . --artifact-locations "$d/locations.json"
done
.venv-mceg/bin/mceg audit mceg/products/tic52869343_report.json --root . --artifact-locations "$d/report_locations.json"
```
