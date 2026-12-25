# TESS single-pulse false positives in Gaia Selections 1 and 2

The two labels in this table identify **historical search batches**.
In the [published catalog](../../docs/README.md), the manuscript search
mode assigns 177 of the S2 triggers to the faint WD extension in Selection 1.
That gives 3,195 and 115 events for Selections 1 and 2, respectively.
Both conventions cover the same 3,310 events. Keep the original `review_id`
and join by `event_id` when tracing a trigger across releases.

This guide accompanies the [12 December 2026 review](../../mceg/evidence/20261212/selection12_single_review.json).
The repository includes the source CSV and selected illustrations. Full atlases,
FITS copies and redundant subsets remain in the local archive. Atlas page and
slot numbers below refer to those archived figures. The original review records
also list hashes for the full archive and its original README.

**Match a trigger by TIC, sector and BTJD.** A star with a false positive can show a different astrophysical signal at another time. Several templates on one feature and simultaneous changes in different stars can each generate separate entries.

| Sample | Triggers | Stars | FP | Stars with an FP | Likely FP | Unresolved | SLB pulses | Other triggers on SLB hosts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Batch S1 | 3,018 | 1,484 | 2,438 | 1,312 | 548 | 17 | 4 | 11 |
| Batch S2 | 292 | 213 | 222 | 165 | 65 | 4 | 0 | 1 |
| Combined | 3,310 | 1,697 | 2,660 | 1,477 | 613 | 21 | 4 | 12 |

- Filter [review.csv](review.csv) on `disposition == "FP"` for 2,660 events. Filter the result on `selection` for each original batch.
- The review table records every trigger, original decision, new evidence and atlas location. Read `tic_id` and `gaia_dr4_source_id` as strings.
- [patterns.pdf](patterns.pdf) illustrates six examples in the spirit of [Kawahara et al. (2018), Appendix A](https://arxiv.org/pdf/1801.07874#page=17). These are TESS-specific classifications. [previous.pdf](previous.pdf) follows 14 formerly unclassified events through time. [repeat_check.pdf](repeat_check.pdf) shows the five triggers that passed a nominal-period repetition test.
- Each `review_id` maps to one local `atlas`, `page` and `slot` counting from the top.

## Scope

The S1 batch targeted white-dwarf companions. The five archived batches give 3,829 unique sources, 3,762 with usable time series in 24,090 target-sector pairs. The ledger contains all positive triggers with search score at least 6 from the pilot completion (12), remaining 231 targets (104), full sample (2,244), mass boundary (320) and coverage extension (338).

The S2 batch expanded the compact-companion hypotheses. Of 10,718 sources, 10,582 have usable data in 66,258 target-sector pairs. We include all 122 pilot triggers at the same threshold and the **170 individually reviewed triggers out of 11,600** in the remaining sample. The latter include all 66 originally prioritized events. We leave 11,430 other screen entries unclassified and outside these tables. The two selections differ in review coverage. Their raw counts cannot measure relative contamination or survey completeness. Targets without usable data contribute no nondetections. The separate periodic searches and Selection 3 are outside this release.

The unit of assessment is a recorded positive trigger. Prior rejection, a gap, a missing measurement or zero orbital overlaps alone cannot establish an FP. This review combines the archived reviews with uniform quantitative checks and targeted inspection of image sequences, repeated peaks and ambiguous cases. It does not claim an independent visual classification of every row. No additional robust self-lensing binary (SLB) was identified in this review.

- `FP` marks a convincing alternative explanation for this trigger under the tests below. These are working classifications pending external review.
- `likely_FP` marks suggestive evidence, including weak tracks, uncertain morphology or inconclusive refits.
- `unresolved` leaves the photometric cause open. In 5 of 21 cases at least one archived orbit row also allows a conjunction at the trigger. Overlap alone gives no candidate status.
- `SLB_recovery` identifies the four recovered pulses of TIC 272090787. `other_on_SLB` preserves 11 other triggers on this star and one on TIC 382044802. All 16 stay outside the FP lists.

## Primary patterns

| Code | Signature | Selection 1 FP | Selection 2 FP | Example |
| --- | --- | ---: | ---: | --- |
| SHIFT | Opposite-sign image residuals with corroborating evidence | 1,134 | 122 | S2-0254 |
| COMMON | Many simultaneous positive fits on the same camera | 592 | 43 | S1-0112 |
| MOVE | A compact residual traverses the stamp | 215 | 23 | S1-2245 |
| DIP | A deep minimum biases the local pulse fit | 156 | 6 | S2-0013 |
| OFF | Most of the positive residual lies away from the star | 134 | 13 | S1-0077 |
| REDUCTION | The excess weakens or reverses in other extractions | 124 | 9 | S1-0001 |
| GAP | A boundary distorts the baseline with additional evidence | 34 | 2 | S1-0233 |
| VAR | A much shorter timescale explains the recurring maxima | 25 | 1 | S2-0194 |
| SKY | Extended background residuals or gradients | 15 | 2 | S1-0432 |
| COLUMN | Vertical stripes or column contamination | 5 | 1 | S1-2397 |
| SPIKE | One bin dominates and cutout photometry suppresses the peak | 4 | 0 | S1-0217 |

The primary pattern describes an observation. A dipole need not imply a specific pointing failure, and a trail need not identify a particular Solar System body. Other labels describe possible motion (`TRACK`), asymmetry (`ASYM`), complex structure (`SHAPE`), a timing-only concern (`TIMING`), an open case (`OPEN`) or a recovered pulse (`SLB`). See `evidence` for details.

### Previously unclassified triggers

Of the 14 originally retained single events outside SLB5, eight show moving residuals and six remain unresolved. In [previous.pdf](previous.pdf) each row uses 13 bins of 0.0278 d. We subtract the stamp median at each cadence and fit a quadratic at each pixel using offsets from 0.255 to 0.83 d on either side. Each pixel is scaled by its median absolute residual outside the event, floored at 0.8 times the pooled median. A common stretch within a row reveals motion against bright stars. In S1-2245 both cutout fits reproduce the roughly 1% peak, yet the source crosses the target.

### Unresolved events with sampled timing support

| ID | TIC | Sector | BTJD | Contact / usable rows | Remaining issue |
| --- | --- | ---: | ---: | ---: | --- |
| S1-0758 | 379370855 | 86 | 3646.81871 | 44 / 788 | Weak core and variable sky |
| S1-0779 | 441741253 | 86 | 3660.83575 | 12 / 1,031 | Short peak with weak localization |
| S1-2309 | 451596361 | 13 | 1679.89874 | 11 / 129 | Variable surrounding flux |
| S2-0178 | 364539931 | 69 | 3192.76448 | 4 / 21 | Diffuse residual and a smaller cutout amplitude |
| S2-0185 | 148798733 | 61 | 2982.52995 | 1 / 38 | A nearby eclipse biases the aperture fit. The smaller prepared peak persists after masking. |

## Measurement guide

The atlas shows prepared flux in blue, available simple aperture photometry (SAP) in orange, and a new cutout aperture in green. Local light curves have their respective medians removed. The green series uses a quadratic baseline trained outside 0.7 D. The dark reference pulse uses the prepared amplitude. The gold band spans the search width D. Time is relative to the trigger in days and flux is in parts per thousand. Red and blue pixels show positive and negative residuals. Crosses locate the target and circles show a 1.6-pixel aperture. Nine frames span ±1.05 D with a common stretch and a linear pixel baseline from 1.1 to 2.5 D. Blank frames lack coverage.

### Photometry and control stars

- `center_btjd` is BJD in TDB minus 2,457,000. `duration_days` is the template width. `sector`, `camera`, `ccd`, `product`, `flux_column`, `bin_min`, `lc_uri` and `cutout_url` identify the photometry. `ra_deg` and `dec_deg` are the archived sky coordinates. `event_id`, `batch`, `prior_decision` and `prior_category` retain ledger provenance. Blank values or NaNs indicate missing measurements. The atlas uses the unrounded search centers.
- `score` is the original empirically scaled search statistic. `search_ppm` is the original fitted amplitude. We refit the fixed positive template and a quadratic over ±max(1.5 d, 2.5 D), clipping only baseline points. `prepared_ppm` and `sap_ppm` give fitted amplitudes in parts per million. The corresponding `*_snr`, `background_snr`, `cx_snr` and `cy_snr` are signed, local amplitude-to-error ratios. These formal statistics do not include correlated noise or a trials correction.
- `edge_days` gives the distance to the nearest segment boundary, using breaks above max(0.07 d, three bins). `dip_ppm` measures the local median minus the second percentile outside the trigger. `peak_share` gives the largest single-bin fraction of the positive in-window residual.
- `controls_n` counts successful fits to other TICs in the same selection, sector and camera at least 3 arcmin away. We use the same time and width. `controls_pos` and `controls_neg` count fits above +3 and below −3. The 203,193 control fits include 150,773 for Selection 1 and 52,420 for Selection 2. Twenty-two triggers have no comparison fits. Controls can be correlated and can use different pipelines.

### Image diagnostics

There are 2,596 distinct TIC-sector pairs. We verified the WCS position, sector, camera and CCD in each of 2,595 measured cutouts. `image_status` is `strict` for 3,302 triggers with standard quality-zero photometry, `bit2048` for six allowing that bit as a diagnostic, `invalid_norm` for S1-1592 with nonpositive aperture baseline, and `unavailable` for S1-0199 with quality bit 128 on all 51 in-event exposures. Two flagged cases enter the FP table through a photometric dip test. Flagged images supply no independent veto. For S1-0299, S1-1858 and S2-0254 we offset the cutout request while retaining the WCS target position.

- We fit a quadratic and the pulse template to finite pixels in 9 × 9 TESScut images. The primary sky is the cadence median outside a 3-pixel radius. The alternative sky is the mean over a fixed set of faint outer pixels below the baseline 40th percentile. `aperture_ppm` and `fixed_sky_ppm` use the same target aperture, normalization and exposures. Their agreement is a sensitivity test. `n_early`, `n_late` and `sky_pixels` count the two halves of the template and the fixed sky pixels.
- `offset_pix` measures the target distance from the centroid of positive primary residuals above three formal errors. `positive_fraction` gives the fraction of all positive fitted flux inside the aperture. `core_high`, `core_low`, `stamp_high` and `stamp_low` are extrema of primary pixel amplitude-to-error ratios in the aperture and full stamp. `max_delta_eps` and `min_delta_eps` give the fixed-sky extrema in electrons per second with `max_dist_pix` and `min_dist_pix` giving distances from the target.
- We inspected 451 sequences selected by a prior motion flag or motion of the brightest residual across frames, plus the 14 earlier open cases. The visual ledger records 238 clear and 36 tentative tracks. The screening procedure can miss tracks.

### Classification and repeat tests

The rule order and exact combinations are in `scripts/search/selection12_single_catalog.py`. A strong dipole requires both a pixel above +5 and one below −5 inside the aperture. Examples of corroboration include suppression in both aperture fits to below 25% of the prepared value, an absolute sky or centroid ratio above 7, or prior image evidence. The automatic displaced-source test uses a fixed-sky maximum beyond 2 pixels, less than 20% of the positive flux in the aperture and a primary stamp peak above +6. A shared event requires at least four and at least 35% positive controls with corroboration. Visual decisions and the separate tests below supplement these rules. We re-examined the 49 initially unresolved rows individually.

- [dip_check.csv](dip_check.csv) gives 422 minimum-related triggers and five further visual checks. We mask bins below the local median by more than max(0.003, six times the median absolute first difference divided by 0.954). `masked_bins`, `masked_ppm`, `masked_snr` and `ratio` give the removed count, new amplitude, local S/N and amplitude ratio. The automatic DIP test requires a prior dip flag, depth above both 3,000 ppm and twice the fitted amplitude, removed points, a measurable ratio at most 0.5 and residual S/N at most 3. Coverage loss alone is inconclusive.
- `cycles` includes the trigger cycle and counts distinct measurable cycles at the nominal Gaia period. For 1,387 triggers another cycle is available. `other_max_snr` is the strongest other fit. `repeat_flag` requires at least three cycles, inverse-variance mean S/N of at least 4, at least 80% positive amplitudes and reduced chi-square below 3. All five flags on three stars fall on shoulders of deep minima. [repeat_check.csv](repeat_check.csv) reports the 15 fits before and after masking. Seven remain measurable and the largest remaining S/N is +1.55. The screen fixes the period and can miss events with uncertain ephemerides.
- [short_check.csv](short_check.csv) tests 156 initially open or variable cases. In the discovery sector, a Lomb–Scargle search omits ±D and spans max(0.22 d, 1.25 D) to min(7 d, sector span / 3.5, Gaia period / 4). We refit at other cycles of the highest peak (`trial_days`) after masking the original pulse. The 26 passing events require power at least 0.25, at least four other fits at or above +3, at least 75% of measurable other fits at that level, and their median amplitude at least 30% of the original prepared fit. The trial timescale can be a harmonic.

### Gaia checks

`orbit`, `period_days`, `inclination_deg` and `inclination_error_deg` describe the adopted solution. SB1-only solutions lack a measured inclination. We reuse the original discovery samples, including their approximations. Selection 1 kept two conjunction branches even for AstroSpectroSB1. Selection 2 kept two for Orbital and one with a spectroscopic orbit. These counts can differ from later, more detailed fits.

`orbit_rows` counts sampled rows across `branches`. `impact_median` is the median sampled impact parameter in stellar radii. `usable_n` counts finite rows passing the archived companion hypothesis, disk crossing and positive net pulse filters. `contact_n` counts those rows with a nearest sampled center within half the sum of D and the modeled width, flooring the latter at 0.02 d. [pairs.csv](pairs.csv) gives all 4,275 within-star pairs. `both_n` counts usable rows overlapping both events in distinct cycles of the same branch. This count is nonzero for 481 pairs. Finite overlap counts are compatibility checks. They give neither a posterior lensing probability nor a definitive exclusion.

## Local reproduction

Run from the GaiaTessSLB root with the original search batches, processed photometry and orbit caches available. The image step can fetch missing TESScut data. The atlas step uses MuPDF's `mutool`. The visual classifications are in `scripts/search/selection12_single_tracks.csv` and `scripts/search/selection12_single_notes.csv`, with the previously open cases in the catalog script. Local measurements are under `results/selection12_single_review_20261212/`. All release tables and figures can be read offline.

```bash
.venv/bin/python -m scripts.search.selection12_single_images
.venv/bin/python -m scripts.search.selection12_single_metrics
.venv/bin/python -m scripts.search.selection12_single_repeat
.venv/bin/python -m scripts.search.selection12_single_frames
.venv/bin/python -m scripts.search.selection12_single_catalog
.venv/bin/python -m scripts.search.selection12_single_figures
```
