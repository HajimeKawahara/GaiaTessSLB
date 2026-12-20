# Selection 5 periodic review

All **684 primary periodic triggers** have a review. Of these, 12 had an earlier scientific decision. We reviewed the remaining 672 from the standard queue and found no further self-lensing candidate. The two SLCs are TIC 52869343 and TIC 63082902. The existing classifications, joint fits and single-event review remain unchanged.

| File | Contents |
| --- | --- |
| [All primary signals](all.csv) | One row per source. P5-0001 through P5-0672 are the additional reviews in numerical TIC order. P5-0673 through P5-0684 retain the [original decisions](../periodic.csv). |
| [Other orbit hypotheses](alternatives.csv) | P5-0685 through P5-0689 cover five alternate periodic solutions on three of the same sources. Two were reviewed previously. Each of the three additional solutions has at most one fit at either width. |
| [Cycle measurements](cycles.csv) | The 26,258 local fits at both widths include the earlier targets and alternate orbits. Match by `review_id` and `width`. An identical width can reproduce an earlier fit. Rows can reuse exposures. |
| [Atlas](atlas.pdf) | Twenty rows per page in review ID order. Each row shows the full fold, the central five search widths and the cycle S/N values. The atlas includes all 689 primary and alternate rows. |
| [MCEG record](../../../mceg/evidence/20261220/selection5_periodic_review.json) | Counts, tests, input references and output digests. The [analysis](../../../scripts/search/selection5_periodic.py) uses read-only survey checkpoints. |

Read identifiers as strings. The key for an orbit is `orbit_key`. The same `event_id` can recur under a different orbit. An empty cell means that a measurement was unavailable or the test did not apply.

## The 672 additional primary decisions

These are first limitations, applied in order at each width. A row can have further limitations. The two columns use the same data. Their counts cannot be added.

| Code | First limitation | Search width | Predicted width |
| --- | --- | ---: | ---: |
| coverage | Fewer than three distinct cycles with local fits | 162 | 142 |
| weak | Combined formal S/N below 4 | 411 | 470 |
| dominant | S/N below 3 after dropping the cycle with the largest individual S/N | 31 | 20 |
| timing | No single sampled orbit covers all centers in either the central-duration or transit test | 49 | 32 |
| geometry | Some central-duration overlap, no shared detached transit | 7 | 3 |
| scale | Shared transits, no shared duration and height match | 12 | 5 |
| compatible | Passed this screen | 0 | 0 |
| **Total** | | **672** | **672** |

At the search width, 41 objects had zero fits, 63 had one and 58 had two. The 672 targets provided 4,250 target–sector pairs, 12,405 local fits at the search width and 13,272 at the predicted width. Of the 68 that passed the three photometric requirements at the search width, 56 lacked a common transit solution. All 12 others were too bright for the sampled transits even after the amplitude allowance. Of the 21 flagged for repetition during the original survey, 17 fall under timing, three under geometry and one under scale.

A `no_promotion` means insufficient support for a new SLC. A negative decision leaves the physical origin open. A `compatible` result is only a reason to inspect. For example, TIC 31916092 passes these numerical tests and shows many similar oscillations. TIC 260476144 remains on hold. TIC 462726753 passes at the predicted width alone and remains unresolved. Both SLCs pass at both widths. The survey statistics for TIC 63082902 include the Sector 46 asteroid crossing. Its [joint analysis](../../../mceg/evidence/20261220/tic63082902/README.md) excludes that event.

## Interpretation of the columns

- `original_days` is the initial search period. Eight capped grids use their refined maxima in `period_days`. Phase zero is `center_btjd` at that period. Times are BJD (TDB) minus 2457000. `hours` gives the search width and `expected_hours` the survey prediction. The predicted-width refit keeps period and phase fixed. A different width can change which cycles have sufficient baseline.
- `raw_` refers to prepared sector photometry before orbital harmonic removal. `removed_` uses the survey residual series, which removes a linear trend and the first two orbital harmonics for periods below 50 days. `sap_` gives available alternate aperture fits. All three use the same exposures. `expected_fit_` gives the results at the predicted width. The local pulse template and quadratic baseline use the survey coverage cuts and clip outliers only outside the pulse.
- `n` counts fits, `cycles` counts distinct orbit numbers, `ppm` is the inverse-variance weighted mean height, `err` its formal error and `snr` their ratio. `other_snr` omits the entire cycle containing the largest individual S/N. In the cycle file, `omitted` marks that cycle. `min_sector_snr` is the smallest S/N obtained by leaving out one sector. Formal errors omit correlated noise and the search over many ephemerides. The summed S/N is a diagnostic.
- `timing_joint` counts draws covering every fitted center using the central duration without a transit requirement. `geometry_joint` uses actual transit durations, detached systems with impact parameter below one and a positive finite point height. The absolute wrapped offset must be less than half the sum of tested and predicted durations, each floored at 0.02 d. An unavailable duration uses the tested width for overlap. `compact_joint` uses the survey's compact selection. Centers are predictions of the folded ephemeris and include cycles with negative flux estimates.
- `duration_joint` and `height_joint` count shared transits passing each scale requirement. `point_joint_scale` requires the same draw to satisfy both. The ratio of tested width to transit duration must lie strictly between 0.4 and 2.2. The measured mean minus twice its formal error must be below 1.5 times the point-lens height. The 99.5th percentile `point_q995_ppm` uses all geometric draws before the timing constraint. A zero count cannot exclude solutions outside the finite sample.
- `flank_` compares the middle width with two equal bands 0.65 to 1.65 widths away. Each band needs at least two samples and 55% of nominal coverage. The median over cycles is compared with offsets on a 64-phase grid farther than 2.15 widths away. Controls require at least three cycles and 60% of the central coverage. `ge` counts controls at least as high as the central value when there are three central cycles and eight controls. The phase comparison was available for 534 additional targets, the SAP check for 587. Neither comparison gives a false-alarm probability.
- `visual` records an inspection of the phase fold. M indicates broad modulation, O several oscillations, E multiple eclipse-like minima, D a prominent localized dip, P a possible excess near zero, X sparse coverage or isolated excursions and U unclear morphology. Earlier decisions retain their own evidence. The [fold labels](../../../scripts/search/selection5_periodic_visual.csv) are descriptive. The 49 `detail_note` entries reflect a second inspection of the local profile and the individual cycles.
- The [velocity checks](../../../scripts/search/selection5_periodic.py) cover 39 primary targets with 1,242 valid Gaia DR4 epochs. These include all 21 repeat flags, signals of S/N at least 3 with shared point-scale support at either width, and persistent search peaks below three times the 99.5th percentile point height. For 37 spectroscopic systems, `rv_delta` is the increase in formal chi-square when conjunction is constrained to within half a search width at both ends of the observed ephemeris. Local fits restart from the catalog, free, fixed-period and constrained solutions. `rv_valid_initial` marks convergence before restarts. TIC 183492760 and TIC 342476241 required retries. For two astrometric systems we fit a signed velocity amplitude and offset at the catalog elements. `rv_fixed_min_d` and `rv_fixed_max_d` use the preferred node. These checks have no jitter model or trial correction.

## Cases worth distinguishing

| TIC | Evidence from this review |
| --- | --- |
| 273582097 | Four fitted cycles and S/N 14.63. The height is 11,638 ppm compared with a 959 ppm geometric 99.5th percentile. No shared transit passes timing. |
| 305253207 | A deep dip follows the tested peak. At the predicted width the S/N falls from 3.05 to 1.92 when the strongest cycle is omitted. |
| 314780409 | A small RV penalty of 1.55 allows a shift in phase. The 23,152 ppm height greatly exceeds the 662 ppm geometric 99.5th percentile. |
| 371697345 | Four positive cycles and 218 timing-compatible transit draws. The mean is 1,498 ± 334 ppm compared with a 149 ppm geometric 99.5th percentile. No shared transit explains the height. |
| 352777614 | The predicted width improves the S/N to 3.21. Without the strongest cycle it drops to 1.88. |

This extension adds zero single-event decisions. Trigger review does not measure the detection efficiency of the periodic search or the occurrence of lenses.
