# Selection 6 timing checks with Kepler, K2 and TESS

[Survey and reproduction guide](README.md) · [Results](../../../catalogs/selection6/README.md)

These searches ask two questions. Can an uncertain Gaia phase hide a repeating
pulse in TESS? Is there an independent observation at the time predicted by
one mission in the other? A repeated signal can also be an eclipse, variable
star, moving object or detector effect. Only the second question tests data
excluded from the choice of that particular clock. Corrected and aperture
rates share exposures. Multiple clock proposals, survey stages, sector
rotations, neighboring apertures and tests of either sign can overlap.

## Files and time coordinates

Use exact DR4 integer identifiers to join `census.csv.gz` to the tables in
the [survey directory](../../../catalogs/selection6/). Photometric epochs use
BJD on the TDB scale minus 2,457,000 days. Early epochs can be negative.
The field `number` identifies the KIC or EPIC source according to `mission`.
Read absence of a prediction, uncovered windows and quality exclusions as
missing information. Magnitudes are catalog checks and do not set the
relative calibration of the three missions.

[kepler_targets.py](kepler_targets.py) retrieves the Q1–17 DR25 stellar
catalog and the K2 long-cadence target list for campaigns 0–18 from the
[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).
It compares each source at the J2000 position using proper motion, recording
the fallback flags. `kepler_targets.csv` preserves neighbors within 12 arcsec.
A match requires one counterpart in each direction within 2 arcsec per
mission and an absolute Kepler magnitude minus G difference ≤ 2. The precise
flag tightens both bounds to 1. A repeated campaign does not count as a second
star. Of 1,236 matches, 714 are outside Selections 1–5, 168 lack a final
NSS solution and 20 lack a usable TESS light curve. These sets overlap.
`kepler_counts.csv` counts associations. Check usable stars against
`kepler_coverage.csv` and individual files against `kepler_files.csv.gz`.

[kepler_raw.py](kepler_raw.py) reads the
[MAST public archive](https://archive.stsci.edu/pub/) long-cadence listings
and files. [kepler_light.py](kepler_light.py) checks FITS identities and
time references. Keep common usable rows in SAP_FLUX and PDCSAP_FLUX with no
quality bits and require ≥ 80 per section. Treat split K2 campaign products
separately. Preserve the raw aperture, corrected light, sky, centroid and
spacecraft motion information. Validate each associated file and record
missing listings. KIC 3835482 and KIC 12254688 serve as known Kepler
self-lensing systems. These controls are distinct from the four earlier
TESS controls. Neither the Kepler sample nor its extra timing tests add
stars to the 74,620-source census.

## Pulse and period tests

* [kepler_events.py](kepler_events.py) starts at both signs of the corrected
  series in each quarter or campaign part. Test widths of 0.12, 0.20, 0.32,
  0.50, 0.80 and 1.20 days, starting and ending one day inside the data.
  Rescale the local score by the larger of 1 and its robust dispersion. Keep
  local peaks at 5 and above in the tested direction. Require a signed
  aperture score ≥ 2, ≥ 70% same-sign samples and half the fitted level after
  omitting the most influential point. Require a central excess above the
  higher neighboring median ≥ 25% of the fitted level and reduced residual
  sum of squares ≤ 4. The `supported` flag applies those extra filters.
  `kepler_local.csv.gz`, `kepler_scales.csv.gz` and `kepler_events.csv.gz`
  store the star, section-width and individual event results.
* [kepler_orbits.py](kepler_orbits.py) evaluates the sampled OpenOrbit
  clocks with the lens hypotheses of the main survey using the earlier light
  curves alone. Repeat the search at 1,023 within-section shifts, carrying the
  controls separately. Use `kepler_stars.csv.gz` for the denominator,
  `kepler_winners.csv.gz` for the competing hypotheses,
  `kepler_visits.csv.gz` for the per-cycle measurements and
  `kepler_extremes.csv.gz` for population maxima.
* [pair_search.py](pair_search.py) tests clocks with unconstrained phase in
  TESS and the earlier missions separately. Its TESS input includes the 9,795
  stars with TESS coverage and no final NSS solution, four controls and three
  additional cases. [mission_search.py](mission_search.py) uses the overlap
  with both surveys to compare TESS alone (`archive`) with anchoring in
  both missions (`joint`). Require separate peaks in the two data sets for
  the joint test. The joint search uses both series in selection.

For each trial sign compute scores at widths of 0.0625, 0.10, 0.16, 0.25,
0.40, 0.63, 1 and 1.60 days. Pair separated same-sign peaks in the period
interval within three quoted standard deviations and within 0.5–1.5 times
the catalog period. Within one program test the nearest integer number of
cycles and adjacent integers. Across missions test all integers in the
permitted band. Use the actual set of covered visits for the clock. Penalize
a large period displacement and dependence on one strong visit. Rotate
whole sections 1,023 times, repeating the selection on both signs. The
[one-program kernel](pair_scan.cpp) and [joint kernel](mission_scan.cpp)
have independent small-array tests. The files for each `pair_PROGRAM`
contain stars, tests, visits, summary counts and a reviewed row per clock.
Use `test_id` and the signed cycle to recover the epochs. In
`kepler_single_review.csv.gz` use `event` to identify a single peak.

[Pair review](pair_review.py) requires all selected visits to be measured,
combined directional S/N ≥ 4, ≥ 2.5 after omitting the largest visit and
at least two visits and 60% of visits in the chosen direction. Require both
near and distant contrasts ≥ 2 and all four individual flanks ≥ 1. The
`shape` flag also bounds reduced chi-square by 5. A positive search score
and a per-star rotation tail ≤ 0.05 give `ranked`. This tail does not
correct for the number of stars or all other pulse searches.

[Pair timing](pair_match.py) asks whether a **single** orbital draw and
node predicts both anchors within half a width. A compatible scale uses
0.5–2 times the observed width and a signed height divided by the predicted
positive height of 0.33–3. The dip comparison uses the absolute scale.
`matched` requires these tests together. A separate moment approximation
allows a squared period and wrapped phase distance ≤ 9, phase concentration
≥ 0.7 and a compatible scale on the same branch. It adds a quarter-width
timing floor. `strict` combines the ranked test with either timing check.
`direct` requires the ranked test and the same draw. For a single event
`direct` requires a supported peak and a matching draw at that event.
One epoch constrains a time, with many periods still possible.

## Image, timing and moving-object checks in TESS

[pair_panel.py](pair_panel.py) freezes both signs before extracting images.
Keep the strict clocks, shape matches to a draw, ranked scores with S/N ≥ 6
and tail ≤ 0.005, and control winners. Keep the winning clocks of either
sign at selected stars. `pair_panel.csv` identifies the 115 primary tests
among 219 clocks for 73 stars. A test retained for comparison is distinct
from a separate detection. Reuse available images and Gaia products from
the earlier opportunity, sampled and WD panels. [pair_data.py](pair_data.py)
prepares the additional 46 stars.

[pair_native.py](pair_native.py) measures the fixed times in native exposures
using an isolated projection and a simultaneous field fit. Compare the
search amplitude with the image amplitude and the selection with the full
set of covered cycles. Fit a correlated baseline with adjacent dips masked
and test near and distant flanks. Compare background assumptions, recovery
positions and injections. Consult `pair_profiles.csv.gz`,
`pair_location_summary.csv.gz` and `pair_orbits.csv` together. The Gaia
tests retain both free and constrained fits and a separate velocity mask.
A small cost to impose a time does not establish the companion mass.

[pair_motion.py](pair_motion.py) adds every measured positive primary
non-control projection window to the TESS-centered minor-planet check.
[track_review.py](track_review.py) groups overlapping windows of this and
the other four series. Compare the real and reversed tracks using native
exposure times. A track nearby is a warning even if its fitted signal is
small. `pair_findings.csv` and `pair_outcomes.csv` join the measurements
with the signed selection. The repeat flags use ≥ 2 same-sign visits and
≥ 60% same sign, S/N ≥ 3 and S/N ≥ 2 both after omitting one visit and
away from its sector. The persistent flag also requires the masked fit
and near and far side tests. Check timing, scale and localization separately.

## Independent predictions and checks on earlier data

[mission_transfer.py](mission_transfer.py) fixes each clock before
evaluating data from the other mission. It transfers earlier pairs,
orbital selections and direct single matches to TESS. For the latter it
uses the nearest compatible draw's time and period. It also projects
the TESS-only overlap clocks back into the earlier pipeline and aperture
rates. No extra phase fit or change of cycle count occurs in transit.
A pair's `anchor_scale` is an extrapolation diagnostic in pulse-width
units if each timing error is a quarter-width. Long extrapolations can
miss real signals. A large spread or lack of coverage limits a null result.

`mission_clocks.csv.gz` and `mission_visits.csv.gz` keep instrument,
direction, test, time, local contrasts and signed strength. A positive
`repeat` flag requires training support, a measurement at S/N ≥ 3,
the corresponding grid value ≥ 2.5, near and distant local scores ≥ 2 in
the test direction and a conditional tail ≤ 0.01 among 2,047 rotations.
`mission_counts.csv` also compares with maxima over the selected tests by
band, sign and sample. The two prediction directions are correlated.

[earlier_panel.py](earlier_panel.py) preserves direct single-event tests,
repeated orbital winners of interest, earlier and joint pairs, the controls
and every clock that passed a transfer test. [earlier_native.py](earlier_native.py)
measures every covered conjunction, including those outside the original
trigger set. Fit measured sky, pointing corrections and quadratic radial
pointing displacement together with the template and local correlated
noise. Use the same set of exposures in both fluxes. Test the detector
centroid after removing the pointing terms. The centroid tail counts
off-epoch two-coordinate displacements at least as large in units of
the measured dispersions. A tail ≤ 0.01 at any epoch is a warning. These
contrasts are sensitive to pointing and blending and cannot locate a lens.

[earlier_frames.py](earlier_frames.py) and
[earlier_difference.py](earlier_difference.py) cover a subset of the
archival panel. The complete time-series panel contains 608 hypotheses on
191 stars, including 15 without a final NSS solution. The pixel subset
has 115 hypotheses on 56 stars, 249 files and 1,054 predicted visits.
668 have usable differences. Sampling and control requirements excluded
305 and 81, respectively. See `earlier_frames.csv`,
`earlier_anchors.csv.gz`, `earlier_contrasts.csv.gz` and
`earlier_differences.csv`. These estimates reuse the earlier exposures.
The additional Gaia retrieval, fits and combined findings for this panel
were incomplete at cutoff. Their draft code produces no adopted result
in the release. Peak-pair and fixed-epoch data already in the catalog
retain their own timing tests and sample definitions.

### Interpretation at cutoff

Of 1,236 associations, 1,233 have usable data (386 Kepler and 847 K2),
712 were outside the previous lists, 168 lack an NSS solution and 20
lack usable TESS data. Only the 1,213 measured by both programs enter
the 22,404 transfer tests. The three flux choices have 15,078 ranked
tests, 5,877 outside the other mission, 1,417 without a measurement and
32 outside the grid. These counts refer to tests, not stars.

* Among the NSS absences, no increase passes the repeat screen in
  either direction. One decrease, TIC 14394716, repeats in TESS under
  the archived prediction. A deep eclipse at a period of about 220 days
  is consistent with the roughly 18 percent drop in sector 71.
* The recurring positive feature of TIC 271347126 (KIC 7373255)
  matches a known heartbeat variable, listed by
  [Kirk et al. (2016)](https://iopscience.iop.org/article/10.3847/0004-6256/151/3/68/pdf#page=10).
  Repetition in another mission does not determine a lensing origin.
* TIC 158795331 (KIC 7190639) is an earlier Selection 5 target and a
  [previously discussed candidate](https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates).
  At 611.54156 d, three events in Q2, Q8 and Q15 give +659 ± 122 ppm
  in the image profiles. The TESS comparison of +629 ± 2,023 ppm has
  little power. There is no independent identification in this work.

## Execution order

Use the `run_selection6` helper from the [main guide](README.md) and
the recorded inputs from each trial. Acquisition commands are needed
only for missing observations. Keep their responses to reproduce this
snapshot. The trial commands, independent checks and coverage inventory
preserve the precise software, input and output digests.

1. After the census, run `kepler_targets --fetch`, `kepler_targets`,
   `kepler_raw --fetch` and `kepler_light`. Run `kepler_events` and
   `kepler_orbits`.
2. Run `pair_search tess` and `pair_review tess` after the TESS inputs are
   available. Run `pair_search kepler` and `pair_review kepler` for earlier
   rates. Run `mission_search archive` and `mission_search joint` and
   repeat each of these commands with `--review`.
3. After the other image panels and their Gaia inputs, run `pair_panel`,
   then `pair_data images` and `pair_data input`. Supply missing fields
   and TESS images first with the image command's `--queue` and `--fetch`
   options. For missing Gaia data use the input command with `--fetch`.
   Run `pair_native profiles`, `pair_native location`, `pair_native orbits`.
4. Process `pair_motion objects` and `pair_motion tracks` with their prior
   `--fetch` and `--download` steps. Serialize all JPL requests. Run
   `track_review` after all five groups, then `pair_findings`.
5. Run `mission_transfer` and `earlier_panel` once the earlier and joint
   measurements and pair reviews are available. The completed steps are
   `earlier_native`, `earlier_frames` and `earlier_difference`.
6. The main validation uses [check_kepler.py](check_kepler.py),
   [check_pairs.py](check_pairs.py), [check_transfer.py](check_transfer.py)
   [check_earlier.py](check_earlier.py) and [check_pixels.py](check_pixels.py).
   It recomputes the time,
   sign, geometry, statistics, mappings and summary counts from the
   catalog tables and archived measurements.
