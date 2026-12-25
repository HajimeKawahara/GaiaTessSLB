# TESS false positives that resemble self-lensing pulses

The 123 entries are a subset of the [Selection 1 and 2](../selection12_singles/guide.md)
and [Selection 3](../selection3_singles/guide.md) reviews. Join on `event_id`.
For example, S3-0034 is row 34 of the Selection 3 review. Historical batch
prefixes can differ from the search modes used in the published catalog.

This guide accompanies the [12 December 2026 review](../../mceg/evidence/20261212/lc_lookalikes.json).
The repository includes the source CSV and selected illustrations. Full atlases,
FITS copies and redundant subsets remain in the local archive. Atlas page and
slot numbers below refer to those archived figures. The original review records
also list hashes for the full archive and its original README.

**Match the TIC, sector and time together.** Each entry is a brightening that looked plausible in the target's own photometry but had evidence against self-lensing in the parent review. A different event on the same star needs its own assessment.

- [Examples](examples.pdf) shows five events followed by a comparison across all four TESS cameras in Sector 105.
- The local atlas pairs each light curve with alternative photometry, a difference image and a nine-frame sequence. The red curve is a descriptive pulse fit. The third panel uses the cutout aperture when there is no separate SAP series.
- The [CSV](false_positives.csv) contains 123 events. Read `tic_id` and `gaia_dr4_source_id` as strings. Use `page` and `slot` (from the top, starting at 1) to find an event in the atlas.

| Selection | Reviewed triggers | Parent FP | Native fits | Inspected | Retained FP | Distinct TICs retained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3,018 | 2,438 | 684 | 234 | 113 | 108 |
| 2 | 292 | 222 | 64 | 21 | 9 | 9 |
| 3 | 137 | 103 | 31 | 5 | 1 | 1 |
| Total | 3,447 | 2,763 | 779 | 260 | 123 | 118 |

The photometric screen includes every reviewed trigger regardless of its parent classification. Selection 2 includes the 122 pilot triggers and 170 of 11,600 subsequent triggers. Selection 3 includes the 137 high-priority triggers. The other 11,430 and 2,154 triggers, respectively, and the separate periodic searches are outside this review. These counts cannot measure survey contamination, completeness or relative performance by selection.

## What broke the ambiguity

| Pattern | Events | Diagnostic |
| --- | ---: | --- |
| MOVE | 78 | A compact residual crosses the stamp during the brightening. |
| COMMON | 32 | Other stars brighten at the same time and width. |
| REDUCTION | 6 | Two alternative aperture fits greatly suppress or reverse the excess. |
| OFF | 3 | The signal is concentrated away from the target. |
| SKY | 2 | The image shows extended background structure. |
| SHIFT | 2 | Opposite-sign residuals in the aperture have corroborating evidence. |

For example, TIC 402266644 in Sector 51 has a 3.47-hour, 9,362 ppm pulse in the prepared flux and 9,176 ppm in SAP. The image sequence shows a source moving through the aperture. In Sector 105, 31 different stars share one interval near BTJD 4231.42. Page 2 of the examples uses the same time origin for every star, with no individual peak alignment. These 31 entries describe one shared disturbance. The remaining COMMON event is in Sector 10. Counts refer to target events, and causes can be correlated.

## Selection by light curve

1. Start with the prepared target light curve and the search center and full width D. Require at least four in-pulse bins and seven on each flank from 0.65 D to the larger of 0.60 d and 1.5 D. Keep at least the larger of 0.20 d and 0.45 D between the pulse edge and the nearest gap or endpoint. Allow a linear trend. Test contrast, symmetry, residual scatter, both halves, the largest bin and nearby excursions. The code gives the numerical cuts.
2. Refit the original samples within the larger of 0.26 d and 1.3 D on each side. Fit a central pulse with linear limb darkening of 0.6, a Gaussian and a two-sided exponential with a decay four times slower than the rise. Each fit uses its own center, width, positive amplitude and linear baseline. Average over one median cadence as an exposure approximation. Require formal S/N ≥ 7, at least four samples in the fitted pulse, core RMS ≤ 1.35 times the flank RMS and alternative gain ≤ 2. Where available, require SAP amplitude between 0.5 and 2 times the prepared fit.
3. Inspect the 260 passing target light curves in coded order without image or comparison-star annotations. Keep isolated pulse-like events without an obvious photometric explanation. This judgment is subjective. Of 159 plausible shapes, 129 had parent FP evidence. The other 30 were four recovered SLB5 pulses, 24 likely FPs and two unresolved triggers. All stay outside this FP list. The four SLB5 pulses helped refine the treatment of stellar variability, so their recovery is an internal check.
4. Exclude five events on TIC 314503080 because its own light curve shows a 2.18408 d recurrence in Sectors 75 and 76. At 16 of 22 measurable epochs the prepared 0.12 d pulse fit has local S/N ≥ 3. Merge S1-2959 into S1-2958 on TIC 34614252 because both widths found the same peak. Five other stars each have two separate events.

## Measurements and reproduction

- `review_id` identifies the parent row with a selection prefix. `event_id` is the original trigger key. `also_matched` links a duplicate. `evidence` describes the parent FP judgment. `controls_pos` counts comparison fits above +3 in local S/N out of `controls_n` usable fits.
- `center_btjd` and `duration_days` give the original center and D. BTJD is BJD (TDB) minus 2457000. `fitted_btjd`, `fitted_hours`, `native_min` and `samples` give the fitted center, full width, median cadence and in-pulse sample count.
- `native_ppm` is the fitted peak. `native_sap_ppm` uses the same profile with a separate linear baseline. TARS has no SAP, one QLP entry already uses SAP, and custom TESScut photometry uses the aperture before removal of three outer-pixel principal components as SAP. `prepared_ppm`, `aperture_ppm` and `fixed_sky_ppm` are parent fits at the original time and width with the prepared series and two cutout background treatments.
- `side_rms` is the RMS in ppm about a line outside ±0.65 D in the native fit window. `core_rms_ratio` divides the residual RMS within ±0.6 fitted widths by that scale. `alt_gain` is the pulse residual sum of squares minus that of `best_alt`, divided by the squared flank RMS. Positive values favor the alternative. Correlated noise and trigger selection limit both this comparison and `formal_snr`. Neither gives a calibrated false-alarm probability.

From the GaiaTessSLB root run `OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.search.lc_lookalikes`. This requires the two parent review catalogs, cached light curves and image products, and the decisions in `scripts/search/lc_lookalikes_review.csv`. The standalone tables and figures can be read without the caches.
