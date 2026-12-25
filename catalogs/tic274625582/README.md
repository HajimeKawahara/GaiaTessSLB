# TIC 274625582 · TESS eclipse and pixel checks

[Six-page report and difference images](tic274625582_eclipses.pdf) · [Sector measurements](visits.csv) · [All reductions](contrasts.csv) · [Evidence record](../../mceg/evidence/20261225/tic274625582_eclipses.json)

**TIC 274625582 remains a provisional self-lensing candidate.** The available TESS data show a possible dip immediately before the brightening. They do not establish a secondary eclipse. The question motivating this check specified a depth near 200 ppm without an independent event time. The tests below cover the known pulse orbit. They do not search for a separate binary at another period.

## Two tests for dimming

| Signal | Center relative to brightening | Box width | Usable sectors | Signed pixel contrast |
| --- | --- | ---: | ---: | ---: |
| Earlier dip | 4.8–5.5 h before | 4.12 h | 9 | −148 ± 56 ppm |
| Brightening | Pulse epoch | 6.87 h | 9 | +276 ± 51 ppm |
| Occultation | 20.393 d after | 6.98 h | 6 | −9 ± 62 ppm |

The [archived orbit fit](../selection6/lead_orbits.csv) under `valid.dense.chord` sets the pulse epoch at BTJD 835.67467430 and the period at 40.75563613 d. BTJD is BJD on the TDB scale minus 2457000. The original finite-source fit gives a +318 ± 58 ppm **peak** from 12 windows. The new boxes measure mean contrasts on visits with adequate coverage of both features. They leave the adopted survey table unchanged.

The [original timing search](inputs.json) also selected a negative template at BTJD 835.42812786 with period 40.75633132 d. The slightly different periods account for the range of offsets. The original −227 ± 62 ppm used timing selected on all seasons. Predicting each season from the other two gave a combined +56 ± 64 ppm across 11 windows. The initial target selection used the same observations. Neither the selected signal nor the prediction test is independent confirmation.

![Folded flux profiles](profiles.png)

Eight of nine earlier windows are negative. Removing Sector 80 leaves −109 ± 60 ppm. Varying the half-window from 18 to 33.6 h gives −166 ± 57 to −77 ± 57 ppm. The [two-minute SPOC, QLP, TESS-SPOC, TARS and pixel reductions](contrasts.csv) share exposures. Their coverage, detrending and flux normalizations differ. QLP SAP gives −212 ± 60 ppm, or −79 ± 63 ppm without Sector 50. In Sector 50 none of the corresponding early-window image samples pass the TESS-SPOC zero-quality mask. Corrected QLP gives −117 ± 50 ppm and TESS-SPOC PDC gives −88 ± 49 ppm. We do not pool reductions.

The rear timing is the retarded opposite conjunction on the same orbit. Under the archived central crossing, the star would hide its companion at phase 0.500373. The earlier dip cannot be that occultation. Of seven rear windows measured in the original analysis, Sector 25 has only six usable half-hour samples on one baseline side and fails the new two-sided cut. The [timing profile](rear_profile.csv) uses all 73 archived solutions with Gaia Δχ² ≤ 9 at fixed pulse timing. The most negative PRF4 point is −79 ± 61 ppm at a +3.50 h shift. Six or seven visits enter, depending on the timing. These are sensitivity tests for this particular orbit and duration. They supply no unconditional eclipse limit.

## Pixel and instrument checks

![Registered differences and sky fits](pixels.png)

The [input manifest](inputs.json) identifies 17 TESScut sectors, their archived light curves, the three Gaia positions, the reference flux and the parent orbit products. Of 89,601 quality-zero 9 × 9 exposures, the [binned data](series.npz) retain 89,457 in 19,008 bins with more than half the nominal integration time. The archive stores each bin's mean time and exposure count, median-image-subtracted pixels, detector projection, field components, PRFs, WCS offsets, auxiliary data and separately binned light curves. Times are aligned to the stellar correction using spacecraft times for the images and CADENCENO for QLP. The PRF amplitude scale uses the same nominal target rate of 15,039 electrons per second across sectors. Aperture curves use their own median fluxes.

For PRF4, a fit to each image projects out a background plane and both reference-image gradients using the pixel noise. We propagate Gaia proper motions and use the archived image registration. Four time components derived outside the span of the target and both neighbor profiles enter each local regression. PRF omits these components. We fit exposure-integrated boxes with a common linear baseline in a ±1 d window. The first two boxes enter together. A partially populated 30 min bin is approximated by an exposure at its mean time. Large excursions beyond seven first-difference noise scales from a running median are masked before using the phase. We require at least 70% coverage of each box, 30 bins overall, and seven bins per baseline side beyond a 0.04 d buffer.

Off-time fits every 0.125 d exclude centers within 1.55 d of either conjunction. The median normalized contrast removes a local bias. The larger of the off-time MAD scale and the first-difference noise sets the error. We combine visits by inverse variance. Resampling one off-time fit per sector gives the one-sided `control_tail` for fixed timings. Adjacent controls overlap. The reported errors condition on the chosen masks, regressors and timing. The [hourly points](hourly.csv) illustrate residuals after nuisance subtraction. Their error bars show the standard error across sectors.

The [sky grid](maps.csv) tests offsets of ±30″ in 3″ steps. Positive and negative scores correspond to added and missing light. The brightest pulse score occurs at (−9″, +9″) east and north. The earlier dip minimum is at (0″, −3″). The 3″ grid spacing measures sampling only. The [three-position fits](locations.csv) give target–neighbor response correlations near 0.90–0.92 for the earlier dip. The simultaneous signed amplitudes are strongly covariant. No host assignment follows. The upper image panels use a plane and gradient subtraction for display, followed by reprojection. The quantitative fits use the native detector pixels. See [sector omission checks](location_checks.csv).

[Pointing and background checks](instrument.csv) give −121 ± 56 ppm for the earlier dip after adding both pointing corrections and aperture background. Applying the TESS-SPOC quality mask to all contributing exposures gives −179 ± 62 ppm in six visits. See [per-visit estimates](instrument_visits.csv), [instrument diagnostics](quality.csv) and [window choices](sensitivity.csv).

## Search at other phases

![All phases and the rear timing profile](phases.png)

The [fixed-period scan](phase_scan.csv) uses single four-hour and seven-hour boxes at 1,956 centers apiece. All centers have at least five usable sectors. The [rotation comparison](phase_tests.csv) shifts each sector's score, weight and coverage together on the orbital phase circle, independently between sectors. It preserves within-sector structure. The fractions concern a minimum anywhere in one scan. They do not cover the choice of width, the initial period selection or the larger survey.

- The seven-hour minimum at phase 0.2664 gives −264 ± 47 ppm. Omitting Sector 73 gives −185 ± 50 ppm. Corrected QLP and TESS-SPOC PDC give +13 ± 45 and +7 ± 39 ppm. Five of 16 same-CCD controls in S73 have raw scores below −2. The dip is reduction-dependent.
- The four-hour minimum at phase 0.0286 gives −273 ± 59 ppm. In S80 the first pointing correction changes by −0.021 pixel relative to the flanks. Including the pointing and background regressors reduces the combined dip to −98 ± 58 ppm.
- [Comparison stars](detector_peers.csv) use up to 16 nearest non-overlapping stamps on the same CCD, separated by at least 300″. There are 49 distinct controls over 268 star–sector pairs. Each has a plain fit and a four-component fit protecting the comparison star. These are detector diagnostics. See [scan visits](scan_visits.csv) and [cross-checks](scan_comparisons.csv).

The [injection test](injection.csv) adds a −200 ppm target PRF box to off-time windows at the rear duration. We hold masks and field components fixed, rescale the off-time noise to the actual six visits' temporal leverage and draw 4,096 sets. The recovered median is −200 ppm, with 16th and 84th percentiles of −274 and −129 ppm. About 59% reach a nominal negative score below −3. This tests the linear measurement and conditional noise, without rerunning target selection or the archive pipelines.

## Reproduction

Use Python 3.12 with [the pixel requirements](../../requirements/pixels.txt). Run from the repository root in a disposable checkout to regenerate the derived tables and figures. Set single-threaded BLAS for consistency. The independent verification command only reads the committed files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
f=scripts/followup/tic274625582
.venv-pixels/bin/python "$f/verify.py"
.venv-pixels/bin/python "$f/diagnostics.py"
.venv-pixels/bin/python "$f/checks.py"
.venv-pixels/bin/python "$f/figures.py"
```

The original survey archive also contains the uncompressed light curves, imaging cache, PRF calibration and timing grids. With that archive as the working directory and on `PYTHONPATH`, run `extract.py` with a destination directory to reconstruct the two frozen inputs. Run `detector.py` after the main checks to repeat the detector controls on Linux. These two archive stages require the retained local survey inputs. The committed compact data and detector table support the public checks without those files.

Resolved observations with baseline on both sides of the early dip and pulse, and a separate visit near the predicted occultation, would test whether a single source explains the signals.
