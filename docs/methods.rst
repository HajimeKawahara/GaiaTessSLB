Reading the catalog
===================

The `combined catalog <_static/catalog-all.csv>`__ contains 1,994 sources.
It groups the five entries listed in both Selection 6 and the earlier
catalog under their respective selections. Use the Gaia DR4 identifier for joins.
Selections 1–5 retain their published measurements on shared rows.
For shared FP targets the Selection 6 filter shows the corresponding
OpenOrbit triggers. The combined CSV stores these measurements in
the ``openorbit_`` columns.
Selection 6 uses OpenOrbit periods where available, except for the
TESS-selected SLC ephemeris. Blank measurements indicate missing data.

For Selections 1–5, the `target table <_static/catalog.csv>`__ has one row per TIC. The
`FP event table <_static/events.csv>`__ has one row per retained
brightening in those selections. See the separate `Selection 6 FP triggers
<_static/selection6/fp.csv>`__ for OpenOrbit. Match an event using TIC, sector and time. A different
event on the same star requires its own assessment. Read both catalog
identifiers as **text** to preserve all Gaia digits. The target CSV
lists the HTML file relative to the catalog root. In the event CSV,
``review_id``, ``page`` and ``slot`` refer to the original FP atlas. A review
ID identifies the batch. Selections 4 and 5 use stable review IDs with blank atlas page and slot fields. Six events with an S2 prefix came from the
faint white dwarf extension and belong to Selection 1. Use the
``selection`` column to group events by search channel.

Definitions
-----------

* **SLB5 and SLB6** use the period, 10-minute peak and conditional WD
  mass from the joint fits in
  `Kawahara et al. (2026) <https://arxiv.org/abs/2612.16695>`__.
  Counts are primary windows in the joint fit. The pixel analysis used
  10 and 35 primary events, respectively. The CSV includes the lower
  and upper differences from the posterior median for 16–84% intervals.
* **SLC** labels three provisional self-lensing candidates. All three have
  exploratory joint fits for a hydrogen-atmosphere white dwarf. The
  main table gives the median period, 10-minute peak and conditional
  white dwarf mass, plus the number of fitted primary windows.
  For the two :doc:`selection5` candidates the ``search_`` columns
  in ``catalog.csv`` preserve the survey ephemeris and retained fit mean.
  David Jiménez Alba first identified
  `TIC 63082902 <objects/63082902.html>`__ (Candidate A) and
  `TIC 52869343 <objects/52869343.html>`__ (Candidate B) as self-lensing
  candidates in the `SkyDex post of 19 December 2026 <https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates>`__.
  The follow-up uses the same TESS exposures. See Jiménez Alba (2026),
  Zenodo, `DOI: 10.5281/zenodo.25403884 <https://doi.org/10.5281/zenodo.25403884>`__.
  The catalog CSV records this credit in ``skydex_candidate``,
  ``skydex_post`` and ``identification_doi``.
* **Stellar variables** include four selected comparisons, ten
  heartbeat candidates from Selection 4 and six examples from Selection 5.
  The count gives the number of covered positive windows or
  sampled search cycles. TIC 233126177 has only repeated dips after
  review. Its pulse count is zero and its peak is blank. The height
  and count definitions for each target are in the CSV. These examples
  do not constitute a systematic variable-star search.
* **On hold** marks TIC 165313195 and TIC 260476144. The counts give
  the four and fifty survey windows tested, respectively. Both sources
  remain outside the SLB, SLC and FP counts.
* **False positives** use the Gaia binary period. For a single event,
  folding at this period is a diagnostic. The peak is the largest
  retained native-cadence fit. Each target links to all its events.
  A search hypothesis such as an NS mass range carries no classification
  of the companion.
* **Star** is the approximate class in the paper for the SLBs. Other
  letters describe broad Gaia effective-temperature bins with boundaries
  at 3,900, 5,300, 6,000, 7,300 and 10,000 K from cool to hot, guided by
  the `dwarf temperature sequence <https://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt>`__.
  They convey neither spectroscopic confirmation nor luminosity class.
* **Time and units.** BTJD is BJD (TDB) minus 2,457,000. Flux units
  are parts per million (ppm) or parts per thousand (ppt).
  Periods and template widths use days unless otherwise labeled.
  Blank entries indicate an unavailable or inapplicable measurement.

Why these false positives?
--------------------------

The original Selections 1–3 review screened 3,447 archived triggers using only
the target photometry.
Of 779 events checked at native sampling, 260 passed a pulse-shape screen.
It required formal S/N ≥ 7, at least four samples during the pulse, a
core residual RMS no larger than 1.35 times the flank RMS, and no strong
preference for a Gaussian or a fast-rise exponential alternative. Where
available, the aperture peak had to be within a factor of two.

Visual inspection retained 159 plausible shapes. Of these, 129 had
convincing alternative explanations in the parent reviews. We removed
five recurrent events from one star and merged two templates on one
peak. This left 123 events on 118 stars. The review excluded 24 likely
FPs, two unresolved features and four real SLB5 pulses from the FP list.
The SLB5 pulses informed the screening rules. The results cannot estimate
survey completeness or a false-alarm probability.

In the original :doc:`selection4` review, 112 events passed both automated photometric
screens. The site includes all 96 with an identified FP explanation.
We inspected the native light curves and retained examples with complex
baselines as well as isolated peaks. Eight other windows overlap periodic
variability and eight have low priority. The
`Selection 4 FP table <_static/selection4-fp.csv>`__ retains the 289
original decisions and adds events from the moving-source review.

The :doc:`moving-source review <motion>` also includes events that
failed one or both photometric tests. The
`additional events <_static/moving-sources.csv>`__ have a stable
``motion_id``. The ``shape_pass`` column records the first test and
``native_pass`` indicates success in both. Track spans measure the
distance between the first and last aligned peak pixels. The CSV
distinguishes new classifications from earlier moving-source decisions.
These selection differences limit comparisons of event frequencies.

In :doc:`selection5`, the 205 high-priority events and 27 point-lens
supplement events comprise 220 single and 12 periodic triggers. For the
supplement we required compatible timing, either photometric or repeat
priority, a positive local fit below 1.5 times the 99.5th percentile
point-lens amplitude, and a duration between 0.5 times the 0.5th and
1.4 times the 99.5th percentile duration. The
`review atlas <_static/selection5-review.pdf>`__ shows all 232.
Same-camera controls and nine time slices help identify shared signals,
image shifts and moving sources. One event lacked a valid normalization
for aperture photometry. Only definite FP decisions with a passing
native-cadence fit or a moving track have illustrated pages.

Periodic review
---------------

The Selection 5 `periodic ledger <_static/selection5-periodic-all.csv>`__
covers all 684 primary triggers. We kept the initial 12 decisions and
examined the 672 other folds. For each signal we measured the local pulse
at the search width and at the predicted width. At a fixed width we
required three measurable cycles, combined formal S/N of at least four
and S/N of at least three after removing the cycle with the largest
individual S/N. The ``raw_`` fields use photometry before harmonic removal.
The ``expected_fit_`` fields give the predicted-width repeat test.
The ``omitted`` field in the `cycle table <_static/selection5-periodic-cycles.csv>`__
identifies the removed cycle. Missing measurements have empty cells.

One sampled, detached orbit with impact parameter below one had to
cover every fitted center. We allowed a time offset less than half
the sum of the two widths, each floored at 0.02 d. The tested width
had to be between 0.4 and 2.2 times the transit duration. We required
the measured height minus two formal errors to lie below 1.5 times
the point-lens prediction. The timing check first considers central
durations regardless of impact parameter. The geometry check uses the
transit durations of detached crossings. A zero count applies to the
sampled orbits. The five `alternate orbits <_static/selection5-periodic-alternatives.csv>`__
reuse targets and exposures.

These are exploratory criteria. The formal errors omit red noise
and the search over periods and phases. A peak that passes can also
arise from variability, as in TIC 31916092. The `atlas <_static/selection5-periodic-atlas.pdf>`__
shows the original survey windows, including the contaminated Sector 46
window for TIC 63082902. Its joint analysis excludes that crossing.

.. _openorbit-method:

OpenOrbit review
----------------

:doc:`selection6` lists the new candidate and the two recovered Selection 5
candidates, together with 95 FP targets. The two confirmed SLBs keep their
original catalog entries. We include an FP trigger when the final review
retains the initial decision and the event review records an asteroid,
a shared signal, an offset source, a blend or an extraction effect.
The 114 triggers include overlapping windows and repeated tests of the same
event. Each link shows the original evidence. We exclude weak signals and
unresolved cases from this list. For new FP rows the peak is the largest
reported search fit and the count is the number of qualifying triggers.

The `survey membership table <_static/selection6/membership.csv.gz>`__ contains
all 74,620 selected Gaia DR4 sources. Of these, 570 also appear among the 1,901
illustrated entries in Selections 1–5. Overlap in the search lists alone
does not give a star a Selection 6 catalog entry.
Eighteen targets have no TIC. The historical batch (``previous_selection``)
and the search channel in the paper (``catalog_selection``) differ for
6,382 white dwarf targets in the second batch. The search filter uses
the paper's definition. Zero means the target was outside the earlier lists.

We used the OpenOrbit period and covariance for the overlaps as well as
the new targets. The final 455,353 usable target–sector pairs cover
73,567 sources. Data for Sector 111 end at the acquisition cutoff. The
remaining 1,053 sources have no usable photometry. A gap cannot rule
out a pulse.

The wide search applied the same tests to brightening and dimming.
Excluding the four reference systems, 200 positive and 340 negative
rule matches correspond to 135 and 190 distinct stars, respectively.
For the 19 positive triggers without an NSS match, 28 rule matches led
to 19 distinct sets of windows. We checked repeated signals, time
correlations, local baselines, nearby stars, positions, motion, orbit
consistency, amplitude and comparison stars. TIC 56033923 passed these
checks but has orbit and parallax warnings. Follow-up was incomplete for
116 positive triggers with an NSS match. These counts describe the wide
search alone. The `1,750 individual assessments <_static/selection6/final_candidates.csv>`__
also cover other tests, rejected signals, archival observations and controls.

For TIC 274625582, fitting the timing to TESS improves the signal
relative to a prediction from Gaia alone. The season tests omit the
season being predicted when choosing its timing. The original search
already used the same data. The source of the excess light is uncertain.
The two confirmed systems and two earlier candidates remain the
reference set. TIC 274625582 is classified as an SLC in this site edition. No new binary was confirmed in Selection 6.

The `joint fit for TIC 274625582 <objects/274625582.html#joint-fit>`__
uses 11 primary and six secondary windows within one day of the
survey conjunctions. Sector 20 lacks enough baseline. Each exposure
contributes once. A common eccentric orbit links the finite-source
pulse, white dwarf transit, secondary eclipse, Gaia along-scan
positions and radial velocities. We integrate over a quadratic baseline
in each TESS window and allow time-correlated noise. The fit assumes
a foreground crossing and a local range of ±0.6 days at cycle 47.
The timing distribution reaches the early limit. Its weights depend
on the chosen range. See the
`joint analysis note <_static/tic274625582/joint/tic274625582_joint.pdf>`__
and `parameter estimates <_static/tic274625582/joint/parameters.csv>`__.

Figures and limitations
-----------------------

For TIC 274625582, the `12 pulse positions <_static/tic274625582/pulse/positions.csv>`__
use the same difference-image test with a local reference fit. A brighter
star 137″ away can dominate the full stamp. We use a 2.5-pixel radius for
the reference star and the full stamp for the observed and artificial
pulses. The `hourly profiles <_static/tic274625582/pulse/profiles.csv>`__
give per-sector means at both conjunctions. The SAP panels use SAP_FLUX
from QLP and TESS-SPOC. Reductions of the same exposures are correlated.

The `centroid table <_static/centroids.csv>`__ includes individual offsets,
coverage flags and injection counts. We followed the difference-image
test of `Kawahara et al. (2018) <https://arxiv.org/abs/1801.07874>`__.
We fit the TESS pixel response function (PRF) against a background plane
and compare the event with the masked sector mean. A localization near
zero cannot by itself establish lensing. A bright neighbor, a track or
a background gradient can bias a single-source fit.

The SLB panels use the saved PRF results and 67 injections per event.
For the other targets we use positive brightenings or sign-reversed
eclipses. A standard window requires at least four images and 80% of
nominal sampling in the event and each adjacent comparison window, with
a gap limit. Supplementary measurements preserve short gaps in matched
injections and require at least three samples per window. One eclipse lacks a comparison
window. The supplementary S1-1404 fit has 59 matched injections. The
remaining original localizations in Selections 1–3 each have 67. In the initial Selection 4 review
we examined 96 FP windows, the strongest fitted window of each heartbeat
candidate and all four windows on the held system. S4-0848 lacks complete
comparison windows. S4-0033 has five matched injections. The other 108
windows have 67 each. For additional moving sources, the table gives the number of available control windows. A single PRF fit represents the average excess along part of a track. The table flags boundary solutions. These
diagnostics leave the prior classification unchanged.

The two SLB pages use the observational arrays of Figure 2 with the
same baseline and astrometric nuisance corrections. The ten new heartbeat
candidates and TIC 165313195 also have Gaia DR4 epoch velocities. We
retain valid velocities with positive formal errors and convert their
barycentric times from TCB to TDB. Each velocity plot uses the period
and epoch of the corresponding photometric test. The CSV keeps the Gaia
orbital period separate from the adopted phase period.

For Selection 5 the individual field panel shows one illustrative window.
The two Selection 5 SLC reports give the multi-event localization tests. The survey
window diagrams show formal fit errors and an inverse-variance mean.
In TIC 63082902 one window coincides with a moving object. Its red marker
remains visible. The survey mean excludes it, and the displayed folds
mask half a day on either side of BTJD 2561.25787. All other windows
remain eligible. The joint analysis has its own exposure and coverage cuts.

The full-orbit plots follow the data display of Figure 3. We retain
events, remove a linear trend per sector and use 220 equal phase bins.
For both SLBs we use quality-zero SAP, 10-minute sampling and inverse
variance weights. For the other targets we use the prepared search
series, equal weights and all available searched sectors. Long periods
can leave much of the phase range empty. Sector detrending can attenuate
slow variability.

Reproduction
------------

The base snapshot in ``mceg/evidence/20261213/pulse_catalog.json``,
its Selection 4 extension in ``mceg/evidence/20261215/pulse_catalog.json``,
the moving-source review in ``mceg/evidence/20261215/moving_sources.json``
and the Selection 5 snapshot in ``mceg/evidence/20261220/pulse_catalog.json``
store the object records, event identifiers, comparison measurements and input
hashes. The periodic extension in
``mceg/evidence/20261220/selection5_periodic_review.json`` pins the earlier
snapshot, the full periodic tables and the atlas. The
``mceg/evidence/20261220/selection5_slc_notes.json`` record links both
candidate pages to the English notes, the original figures and all 74
parameter intervals in their two tables.
The Selection 6 record in ``mceg/evidence/20261225/pulse_catalog.json``
pins the published tables and figures from
`GaiaTessSLB v1.1.0 (Zenodo) <https://doi.org/10.5281/zenodo.25619780>`__.
The `OpenOrbit catalog <https://arxiv.org/abs/2612.30798>`__ supplies the
astrometric orbits used in that selection.
The compact arrays in ``catalogs/pulse_catalog/`` reproduce the
display without survey-wide caches. The
`provenance file <_static/provenance.json>`__ lists the MCEG record and
CSV hashes. See ``docs/README.md`` in GaiaTessSLB for the build and
the optional steps to regenerate the arrays.

The observations come from the
`ESA Gaia mission and DPAC <https://www.cosmos.esa.int/web/gaia>`__
and the `NASA TESS mission via MAST <https://archive.stsci.edu/missions-and-data/tess>`__.
The field panels use the
`2MASS J survey <https://irsa.ipac.caltech.edu/applications/2MASS/IM/index.html>`__
through `CDS hips2fits <https://alasky.cds.unistra.fr/hips-image-services/hips2fits>`__.
These images are centered on the Gaia catalog coordinates. Stellar
proper motion between surveys can shift apparent positions.
