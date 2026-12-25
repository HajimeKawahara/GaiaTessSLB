# TESS false positives in the Gaia Selection 3 single-pulse search

This guide accompanies the [12 December 2026 review](../../mceg/evidence/20261212/selection3_search_review_003.json).
The repository includes the source CSV and selected illustrations. Full atlases,
FITS copies and redundant subsets remain in the local archive. Atlas page and
slot numbers below refer to those archived figures. The original review records
also list hashes for the full archive and its original README.

**Match individual events by TIC, sector and time.** An entry applies to the selected brightening. The same star may have other signals worth examining. Repeated events on one star and common disturbances affecting several stars contribute separate rows.

## Files and counts

| Sample | Events | Stars | FP | Likely FP | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current review (`new`) | 127 | 96 | 97 | 29 | 1 |
| Earlier review, checked again (`prior`) | 10 | 10 | 6 | 4 | 0 |
| All high-priority single triggers | 137 | 101 | 103 | 33 | 1 |

Five stars occur in both subsets. No event was promoted to a robust self-lensing binary (SLB) candidate.

- In [review.csv](review.csv), select `subset == "new"` and `disposition == "FP"` together for the 97 FP events on 71 stars in the current review.
- The full review includes all 137 events. Select `subset == "new"` to recover the 127. Select `disposition == "FP"` across both subsets for 103 events on 72 stars. Read TIC and Gaia source IDs as **strings** to preserve every digit.
- [patterns.pdf](patterns.pdf) compares six common failure modes on page 1 and shows all five moving tracks on page 2. The local atlas gives one page per event. Jump to the page numbered by `review_id`. References such as #13 use that number.

## How to interpret a disposition

The labels are visual and quantitative assessments of the existing TESS data, pending independent review. `FP` means a clear alternative explanation for the selected trigger, such as a moving track, repeated short-period variability, or a flux discontinuity with corroborating image or control-star evidence. `likely_FP` indicates suggestive evidence with remaining ambiguity. `unresolved` leaves the photometric origin open. Neither proximity to a gap nor zero sampled transits suffices for an FP decision. The table gives the observed pattern even when its physical cause is uncertain.

| Pattern | What to look for | Current FP count | Atlas example |
| --- | --- | ---: | ---: |
| STEP | Discontinuity or sustained offset between segments | 22 | 20 |
| COMMON | Simultaneous positive fits in other stars on the camera | 18 | 34 |
| RESET | A rise to a plateau or decay as observations resume | 17 | 12 |
| SKY | A sky transient or diffuse gradient in the stamp | 8 | 46 |
| REDUCTION | A peak disappears or reverses in alternative photometry | 7 | 120 |
| SHIFT | Opposite-sign lobes or common image displacement | 6 | 93 |
| VAR | Similar maxima recur far faster than the Gaia orbit | 5 | 2 |
| MOVE | A compact residual moves through the aperture | 5 | 13 |
| COLUMN | A stripe extends along a pixel column | 4 | 35 |
| DIP | An adjacent deep minimum distorts the local baseline | 3 | 55 |
| EDGE | A truncated feature has additional contradictory evidence | 2 | 66 |
| NEIGHBOR | A nearby source dims during the apparent pulse | 0 | 79, likely FP |

A single primary pattern is assigned per event. Read `evidence` for concurrent effects. The counts describe this preselected queue and cannot estimate the underlying rates of the different phenomena.

### Cases worth checking

- **#13, TIC 206489651, S68.** The prepared and cutout fits both give about 2.06%. A compact residual crosses the target from left to right. The fitted centroid alone would miss this behavior. No ephemeris match to a specific Solar System object is claimed.
- **#34, TIC 61517802, S105.** Fourteen of 16 comparison fits exceed +3 in local S/N at the same time and width. Two stars in the stamp show similarly oriented dipoles.
- **#79, TIC 324327565, S13.** The strongest negative pixel is 4.58 pixels from the target. An overlapping dip in the lower-left corner makes the local background estimate sensitive to the sky region. A target contribution remains uncertain.
- **#107, TIC 396367534, S38.** A 0.20 d template at BTJD 2346.26326 gives 4381 ppm in TARS and 2805 ppm in the cutout. A gap starts about 0.07 d after the center and lasts 0.97 d, hiding egress. At the next nominal cycle the S66 local fit has S/N 1.77. The period uncertainty is 6.73 d. The Gaia inclination of 97.216 ± 0.062 degrees and median sampled impact parameter of 65 stellar radii strongly disfavor lensing on this orbit. We leave the photometric cause unresolved.

## Repetition and eclipse checks

Of the 127 current events, 52 have a fit at another nominal cycle and 75 have only the discovery cycle. None passed the original repetition screen. A missing fit means there was insufficient usable coverage. The nominal-cycle test holds the Gaia period fixed and does not propagate its uncertainty.

[pairs.csv](pairs.csv) checks all 59 unordered pairs on 26 stars with multiple high-priority events, including previous reviews. `first_id` and `second_id` are atlas pages. `joint_timing_n` counts the same Gaia draws overlapping both windows in distinct cycles. `joint_timing_and_compact_n` additionally requires the positive compact-lens criterion below. The only nonzero timing count was 109/4096 for #6 and #55 on TIC 233126177. These events fall on opposite sides of deep dips. The pair #11 and #107 has a separation of 766.28 d, within 1.2 quoted period errors of the 774.04 d period, yet none of 2931 valid draws matches both windows. This finite sample limits the resolution of the timing test.

[dip_check.csv](dip_check.csv) gives a separate photometric check on TIC 233126177. For S22 and S73 we averaged times with prepared flux below −8 ppt within 2.5 search widths of each trigger. The two dip centers are 21 cycles apart, giving an approximate period of 65.94430 d. We used this ephemeris in every observed sector near a predicted dip. `cycle` counts from S22, `dip_btjd` is the prediction, and `n_deep` counts points below −8 ppt within 0.23 d of the center. There are 13 observed deep dips.

We masked ±0.23 d around every predicted dip and refit at the original offsets and widths of #6 (`before`) and #55 (`after`). Columns give amplitudes and formal local S/N in prepared flux and SAP. The S73 prepared fit falls from 4721 to 67 ppm (S/N 0.86). S22 retains a pre-dip excess in prepared flux. Only S22 among 13 measurable pre-dip SAP fits exceeds +3. No consistent positive pulse emerges.

## Measurements and data dictionary

The parent search used period-associated Gaia DR4 SB1 and astrometric solutions, inclinations from 80 to 100 degrees, quoted inclination errors below 5 degrees, and periods between 0 and 1000 d. The search covered 2089 of 2122 new sources with usable TESS photometry. The 33 sources without usable data contribute no nondetections. This review covers the high-priority subset of 2291 positive single-event triggers. The other 2154 single triggers and the separate periodic search are outside the scope of this list.

The search used a unit-peak positive pulse with a linear limb-darkening coefficient of 0.6 and a local quadratic baseline. Its initial score threshold was 6. All reviewed triggers had a prepared-flux fit with local S/N ≥ 4, in-pulse residual RMS below three times the noise and RV window overlap ≥ 0.01. The original filter checked duration and amplitude against the model when a positive model scale was available. The review priority and local S/N have no survey-wide false-alarm calibration.

| Fields | Definition |
| --- | --- |
| `review_id`, `event_id`, `subset` | Atlas page, stable search key and review group. Page order carries no confidence information. |
| `tic_id`, `gaia_dr4_source_id`, `ra_deg`, `dec_deg` | Catalog IDs and the sky position used for the cutout, in degrees. |
| `sector`, `camera`, `ccd`, `product`, `flux_column`, `bin_min` | TESS observation, photometry source, prepared column or extraction method, and search bin in minutes. |
| `lc_uri`, `cutout_url` | MAST product URI or extraction request and the 9 × 9 TESScut request. |
| `center_btjd`, `duration_days` | Search center in BJD (TDB) − 2457000 and full template width D in days. Precision reflects the search grid. |
| `disposition`, `pattern`, `evidence` | Event-level judgment, primary observed pattern and rationale. |
| `score`, `search_ppm`, `prepared_ppm`, `local_snr` | Search score, search-series amplitude, prepared amplitude before orbital-harmonic removal and its formal local S/N. |
| `sap_ppm` | Aperture comparison. Six new QLP rows already use SAP as prepared flux. TARS has no SAP column. For custom TESScut extractions this uses the original aperture before outer-pixel decorrelation. |
| `aperture_ppm`, `fixed_sky_ppm`, `sky_pixels` | Alternative 9 × 9 cutout fits with median outer background and with a fixed faint-pixel mean. The count refers to the latter mask. |
| `edge_days`, `n_early`, `n_late` | Distance to the nearest sector endpoint or side of a break longer than the larger of 0.07 d and three search bins. Counts are good native image cadences in each half of D. |
| `offset_pix`, `positive_fraction` | Distance from the target to the centroid of positive fitted pixels above three formal errors, in pixels. The fraction is the share of all positive fitted flux inside the aperture, without thresholding. |
| `max_delta_eps`, `min_delta_eps`, `max_dist_pix`, `min_dist_pix` | Largest and smallest fitted pixel coefficients in electrons per second with the fixed sky mask, and their distances from the target in pixels. |
| `controls_n`, `controls_pos`, `controls_neg` | Number of usable comparison fits and counts above +3 or below −3 in local S/N. |
| `cycles`, `other_max_snr`, `repeat_priority` | Distinct nominal cycles with prepared fits, including the trigger, maximum other-cycle S/N and original repetition flag. The flag requires ≥3 cycles, combined formal S/N ≥4, ≥80% positive fits and reduced chi-square <3 for a common amplitude. |
| `orbit`, `period_days`, `period_error_days`, `inclination_deg`, `inclination_error_deg` | Gaia solution, search period and uncertainty in days, inclination and uncertainty in degrees. |
| `draws`, `impact_median`, `rv_overlap` | Valid draws from 4096 initial Gaussian samples, median projected separation at conjunction in stellar radii, and fraction whose central conjunction window overlaps the fitted window regardless of transit geometry. |
| `geometry_n`, `compact_n` | Counts of detached transiting draws with positive point-lens amplitude and of draws meeting the positive compact-lens screen, respectively. These counts refer to the orbit across all phases. |

Blank CSV entries and FITS NaNs represent unavailable values. The orbit screen tests WD masses of 0.3–1.4 solar masses including approximate occultation, or point lenses of 1.2–100 solar masses. It assumes the associated Gaia orbit, catalog uncertainties and stellar parameters. Finite samples, orbital aliases, model uncertainties and photometric systematics limit the interpretation. There is no injection-based completeness or centroid significance estimate in this review.

## Reading the figures

The figure comparison follows the light-curve and difference-image checks in [Kawahara et al. (2018), Appendix A](https://arxiv.org/pdf/1801.07874#page=17). The plots use TESS images and the measurements below. The moving tracks are identified from their motion across the stamp.

- The full-sector panel shows the prepared light curve. The local panel subtracts each series' median separately. One ppt is 1000 ppm. The auxiliary tracks are scaled to their local 1st–99th percentile ranges and displaced vertically. Empty tracks indicate missing data.
- The local fit extends to the larger of 1.5 d and 2.5 D on each side. Each image uses `QUALITY == 0`. The target cross is the WCS projection of the input coordinates. We sum pixels inside 1.6 pixels and subtract the median outside 3 pixels. The sensitivity test uses the mean of the faintest 40% of those outer pixels, selected by the median outside ±0.7 D. Both amplitudes use the same normalization. The extractions share TESS exposures.
- Each pixel is fit simultaneously with a quadratic and the pulse template. The aperture panel shows residuals from a quadratic fitted outside ±0.7 D. The black curve uses the prepared amplitude. The reported aperture coefficient comes from the simultaneous fit. Red and blue show opposite signs in the fitted image, scaled symmetrically to the 99th percentile of the absolute signal.
- Each sequence divides ±1.05 D into nine equal intervals. We subtract each frame's spatial median and a linear trend per pixel fitted between 1.1 and 2.5 D from the center. Colors share a scale within a row, set by the 99.7th percentile of absolute residuals. A gap can leave the baseline constrained on only one side.
- Comparison stars are other Selection 3 targets on the same camera in the same sector at least 3 arcmin away. We fit their prepared light curves at the same center and width. The 4365 usable fits in the new sample probe shared disturbances. Correlations between targets, different pipelines and unequal coverage preclude interpreting control counts as independent trials.

## Local reproduction

From the GaiaTessSLB project root, with the completed `selection3_search_20261212` batch, orbit samples and photometry caches available, run

```bash
.venv/bin/python -m scripts.search.selection3_single_images
.venv/bin/python -m scripts.search.selection3_single_catalog
.venv/bin/python -m scripts.search.selection3_single_figures
```

The first command can retrieve missing TESScut stamps. The measured diagnostics are reproducible from the input data. The visual decisions are versioned separately in `scripts/search/selection3_single_decisions.csv`. The catalog files can be read offline. The local batch holds comparison fits, input hashes and image arrays under `vetting/single_review/`.
