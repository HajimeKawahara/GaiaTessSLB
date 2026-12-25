# Wide TESS comparison at the Selection 6 cutoff

[Main methods](README.md) · [Source index](../../../catalogs/selection6/final_candidates.csv) ·
[Japanese results, pp. 15–18](../../../catalogs/selection6/selection6.pdf#page=15)

The analysis was frozen on 2026-12-24 at 22:46 UTC. This guide describes
the saved measurements. The source key is the DR4 integer `source_id`.
A rule is a way to rank a signal. A clock specifies the period, time and
width of a proposed pulse. Several rules can select the same clock.

## Accounting for all usable TESS light curves

* The [four disjoint sets](../../../catalogs/selection6/census.json) cover
  74,620 distinct sources. Of these, 73,567 have at least one measured
  sector. The 455,353 usable source–sector pairs include the additional
  1,380 footprint recoveries. The TESS sample ends with partial sector 111.
* [Peak pairs](ARCHIVE.md) supplied the first 9,802 stars, including 9,795
  without any matched DR4 NSS solution, four controls and three additional
  systems. The eight interleaved [extensions](wide_scan.py) supplied
  the remaining 63,765. In total `wide_targets.csv.gz` records 18,374,350
  peak pairs and 644,641 tests from that branch. They share local peaks,
  exposures and aliases. The numbers do not represent independent trials.
* A separate physical grid covers 73,501 stars with FLAME information,
  9,776 in the original dense sample and 63,725 added here. The two
  gravity-based comparisons supplied the remaining 23 and 43 stars
  respectively. The reference overlap in the first gravity comparison
  is counted once. The empirical and physical searches share stars.
* [wide_review.py](wide_review.py) combines all partitions before
  comparing maxima. `wide_counts.csv` and `wide_extremes.csv` keep both
  signs and each statistic separately. The nonreference `all` group
  excludes the four controls. Groups by history, astrometry and NSS status
  overlap. The phase-shift comparison uses 1,023 rotations per statistic.
  The tail is (1 + number at least as large) / 1,024. A star-level tail
  is different from a group maximum and neither covers choices outside
  this comparison.
* `wide_clocks.csv.gz` retains 5,107 hypotheses with 38,020 rows in
  `wide_visits.csv.gz`. For the pair test `pass_cuts` means the strict
  criterion of [pair_review.py](pair_review.py). For the physical grids
  it means `review` with the relevant shape and scale checks. A row
  retained for comparison can fail these criteria. `away_pass` requires
  support in other sectors. The impact and significance of one visit
  differ from the support for a whole sequence.

| Nonreference direction | Passing rows | Distinct stars | New | In selections 1–5 | No matched NSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Increase | 200 | 135 | 77 | 58 | 19 |
| Decrease | 340 | 190 | 93 | 97 | 21 |

Each direction is counted separately. A dip is useful for recognizing
eclipses and symmetric artifacts. A dip count cannot directly calibrate
a positive false discovery rate. The four references contribute 17 more
positive rows across all rules.

## Exterior flux and image support

[wide_bias.py](wide_bias.py) fits a quadratic background while protecting
the pulse and a cadence margin. The exterior fit iteratively rejects large
residuals of either sign at 4.5 robust dispersions. Other times in the
same sector supply the uncertainty calibration. Keep both raw and clipped
values. Of 38,020 visits, 33,208 were measured and 6,621 had exterior
rejections. There were 2,498 sampling failures and 2,314 cases with too
few comparison data. See `wide_bias_tests.csv.gz` and
`wide_bias_visits.csv.gz`. A deep neighboring minimum can make a return
to the usual brightness look like a pulse. One example is TIC 458479571
from Selection 3. Its 36.60 d signal falls to about +53 ± 82 ppm.

[wide_panel.py](wide_panel.py) groups additional proposed tests for
inspection. The 397 clocks on 214 stars are a work list. They do not imply
an image or orbit measurement. The extra image, motion and astrometric
series for this list were interrupted. Of 135 nonreference positive
triggers, 116 have an NSS match. Their status in the wide comparison is
`follow_up_incomplete`, including some with useful earlier measurements.
The subset with no NSS match could be checked against completed panels.

## Exact checks on the 19 missing-NSS sources

[rise_checks.py](rise_checks.py) joins all 28 passing positive rows to
existing pair or sampled image, orbital and moving-object evaluations.
Each join checks the source, sign, period, center, width and original
amplitude. `rise_detector_links.csv.gz` maps trigger identifiers to the
19 distinct clocks on 19 distinct stars. Only pre-existing measurements
from the matching clock enter a decision. The row table is
`rise_checks.csv`. The star and group summaries are `rise_sources.csv`
and `rise_counts.csv`. All 83 measured visits have a motion check.

| Requirement at the same clock | Stars |
| --- | ---: |
| Wide positive trigger | 19 |
| Repeated projected image signal | 11 |
| Both ordinary and locally time-correlated repetition | 5 |
| Both flanks supported as well | 4 |
| Simultaneous separation, exterior, position and motion checks | 1 |
| Central timing and approximate amplitude scale | 1 |
| Comparison-star check on the same detector | 1 |
| No OpenOrbit flag bits | 0 |

For a repeat, require two or more visits, the requested sign in at least
two and at least 60 percent, combined S/N ≥ 3, S/N ≥ 2 without the
strongest visit and S/N ≥ 2 away from the peak sector. The two local
flank statistics must each be ≥ 1. The position screen requires a fitted
position within its recorded 90 percent radius, away from the edge of the
map, with S/N ≥ 3. A moving-source attenuation flag prevents passage.
The central timing screen requires a checked solution with both timing
costs ≤ 9 in chi-square. The scale comparison permits a factor of two
in duration and measured to predicted amplitude ratios of 0.33–3
under the respective mass limits. See [pair_findings.py](pair_findings.py)
and the shared criteria in [wide_findings.py](wide_findings.py).
The extra wide image analysis in the latter module did not complete.

[rise_detector.py](rise_detector.py) retains 83 visits, 78 in the quiet
subset. Its quiet repeat check uses the sign fraction, combined and
strongest-omitted constraints. The individual CCD results remain in
`rise_detector_visits.csv.gz` and `rise_detector_summary.csv.gz`.
The filters do not turn repeated measures of the same image into new data.

**TIC 56033923** (DR4 `3184594834100108160`) is the only quiet scale
pass. Three rules select exactly the same 25.06281 d clock and the same
four increases. The projected amplitude is +12,688 ± 3,056 ppm. The
simultaneous fit gives +13,916 ± 3,246 ppm. The detector check gives
S/N 4.05. Under the all-visit rule 951 of 1,023 rotated maxima in the
no-NSS subset equal or exceed the observed score. The repeat and free
rules give 994 and 1,023. OpenOrbit flag 17 includes the jackknife and
parallax warnings in [Table 1](https://arxiv.org/pdf/2612.30798#page=13).
The different 25.07734 d seasonal test gives S/N 0.08 on withheld
seasons. Neither this measurement nor the local dark-lens mass scale
establishes a compact companion. The final decision is hold.

[Seasonal checks and final catalog](FOLLOWUP.md) covers the other
candidate families, validation keys and the distinction between a
missed observation and a negative measurement.
