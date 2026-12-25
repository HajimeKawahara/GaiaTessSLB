# Final source review and independent checks

[Survey](README.md) · [Wide comparison](WIDE.md) ·
[Japanese results](../../../catalogs/selection6/README.md)

All decisions use observations and analyses completed by 2026-12-24
22:46 UTC. Photometry, timing, deblending and detector variants often use
the same photons. A favorable test with one choice does not erase
an unfavorable result with another. Only the MCEG verification, packaging
and interpretation of existing data continued after this cutoff.

## Reading the final tables

* [final_candidates.csv](../../../catalogs/selection6/final_candidates.csv)
  has one row per DR4 source in the combined review lists. Its 1,750
  stars include the four controls, the original 290 reviewed stars,
  directly measured, physically sampled, seasonal and paired signals,
  earlier mission cases and nonreference wide triggers. This is a
  review index, not a count of credible self-lensing binaries. Read
  `label_ja` and `reason_ja` with `assessment`. The first and the final
  decision are separately preserved. `initial_ids` joins the corresponding
  sample's dispositions on `event_id`. The columns ending in `_ids`
  for direct, sampled, pair, season, wide and earlier tests link to
  `follow_review.csv.gz`, `pulse_review.csv.gz`, `pair_findings.csv`,
  `nss_followup.csv`, `wide_clocks.csv.gz` and `earlier_panel.csv`
  respectively. Whitespace separates identifiers. For a direct fit also
  use stage and source. Use `wide_status` for the scope of the wide branch
  even if another assessment takes priority.
* [nss_status.csv.gz](../../../catalogs/selection6/nss_status.csv.gz)
  lists all 9,920 sources without a matched DR4 NSS solution. None was
  listed in Selections 1–5. There are 9,795 usable TESS sources, 72
  without a sector and 53 without usable photometry. `passing_rise`
  and `passing_dip` refer only to the wide comparison. An empty column
  leaves other branches unconstrained. `mission` and `archive_id` identify
  the additional Kepler or K2 coverage.
* [highlights.csv](../../../catalogs/selection6/highlights.csv) and
  the full local browser (`index.html`) mark 35
  useful examples, including known controls and warnings. The
  local initial browser (`inspect.html`) preserves
  all 328 original events on 290 stars. The selected TESS clocks in
  these views can differ from both the catalog period and each other.
* [final_review.py](final_review.py) uses source IDs as strings for joins.
  Preserve the decimal text in spreadsheets. Do not convert 19-digit
  identifiers to floating point.

## Seasonal sample and complementary data

[held_location.py](held_location.py) fixes one positive and one negative
test on each of 137 stars (133 without an NSS solution, four controls).
The source clock can belong to the coverage-selected or the WD analysis.
There are 274 signed tests. Each clock must match in period, epoch and
width before transferring a value. `held_location_clocks.csv.gz` contains
the original and withheld-season measurements for the same signals.

[held_context.py](held_context.py) compares ordinary and robust exterior
fits with two image estimators. Of 3,462 fits, 3,232 have a measurement,
140 fail sampling and 90 lack adequate controls. A subset of 17 stars has
the [aperture](held_apertures.py), [comparison ensemble](held_ensemble.py)
and [detector](held_detector.py) results. The latter has 158 visits,
151 with a quiet detector. Missing checks in the other rows are empty.
The positive and negative tables are
[nss_followup.csv](../../../catalogs/selection6/nss_followup.csv) and
[nss_reversals.csv](../../../catalogs/selection6/nss_reversals.csv).
They also include the pre-existing Gaia photometric comparisons.
`season_screen` is the initial inclusion rule. `forecast` is the joint
condition after other consistency cuts.

| Sample and sign | Scaled | Two-event scale | Forecast | Two-event clean |
| --- | ---: | ---: | ---: | ---: |
| 133 NSS absences, positive | 9 | 2 | 0 | 0 |
| 133 NSS absences, negative | 19 | 1 | 1 | 0 |
| 4 controls, positive | 4 | 0 | 3 | 0 |
| 4 controls, negative | 1 | 0 | 0 | 0 |

These columns are separate diagnostics. The negative forecast is
TIC 41594984. The two positive two-event scale cases are TIC 341423967
and TIC 181164329. Neither passes the two-event clean condition.

[pipeline_data.py](pipeline_data.py) has 755 TESS products from eight
providers on 14 of 16 requested targets. [pipeline_photometry.py](pipeline_photometry.py)
retains provider-specific reductions. The [common exposure comparison](pipeline_common.py)
uses 120 sectors on five stars. There are 539 measured comparisons and
105 with a gap. Distinct reductions share exposures. In particular, for
TIC 140968070, the same 11 visits give +440 ± 222 ppm from images,
−45 ± 171 ppm in QLP and +58 ± 188 ppm in SAP.

**Ground photometry provenance.** The full saved 137-star run of
[held_ground.py](held_ground.py) was already complete in the preflight
directory. [archive_ground.py](archive_ground.py) verified the recorded
inputs and all six output digests, then copied exactly those tables.
The held_ground MCEG trial covers this transfer. It does not retrospectively
record the original computation. There are 274 links and 272 distinct
ZTF clocks. Where no exposure falls in a window there is no upper limit.
TIC 441804342 has ten measurements with a comparison-corrected estimate
of −3,150 ± 4,385 ppm. This does not settle the TESS interpretation.

## Timing and stability

[aligned_orbits.py](aligned_orbits.py) uses the observed event epoch
when the sample has just one event. The previous fixed reference epoch
could drift on changing the period. The earlier and corrected results
are both preserved. Use `aligned_orbits.csv` and `aligned_ca_orbits.csv.gz`
for the final comparisons. `alignment_changes.csv` identifies seven
single events on four stars. All 190 repeat tests in that panel retain
their original constraints. The WD clock files are separate.

[sky_stability.py](sky_stability.py) compares a linear model, a free
orbit and a timing-constrained orbit on 39 sources. It omits one Gaia
visibility group at a time (four-day separation), holding all exposures
from that group together. The tables are `sky_stability.csv`,
`sky_folds.csv.gz` and `sky_predictions.csv.gz`. The local fits include
the complete data and 1,739 omitted groups, for 5,334 fits and 3,488
held transit predictions. The period spread multiplied by the range
of cycle numbers and divided by the proposed pulse duration is a
sensitivity diagnostic. It is neither a posterior interval nor a
probability of losing the pulse. It gives 1.64 widths for TIC 274625582,
7.86 for TIC 140968070, 35.43 for TIC 441804342, 76.04 for TIC 56033923
and 86.70 for TIC 382302753.

## Verification and cutoff

[check_follow.py](check_follow.py) reconciles signed links, source keys,
ground tables, saved detector results and the final decisions. See
[the MCEG evidence directory](../../../mceg/evidence/20261223/selection6/)
for the validation plan and retained metadata. The earlier five motion
groups include the 19 exact no-NSS wide cases. Additional motion data
for held and wider samples did not finish. Data acquisition for the
earlier Gaia series, the remaining wide sources and the 125 TESS
nonmeasurements stopped before those extra results could be used.
The draft gap and motion modules do not represent a completed search.
Partial downloads have no standing as physical evidence. No joint
model or manuscript adoption was changed.
