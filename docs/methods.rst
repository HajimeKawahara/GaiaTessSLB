Reading the catalog
===================

The `target table <_static/catalog.csv>`__ has one row per TIC. The
`FP event table <_static/events.csv>`__ has one row per retained
brightening. Match an event using TIC, sector and time. A different
event on the same star requires its own assessment. Read both catalog
identifiers as **text** to preserve all Gaia digits. The target CSV
lists the HTML file relative to the catalog root. In the event CSV,
``review_id``, ``page`` and ``slot`` refer to the original FP atlas. A review
ID identifies the batch. Selection 4 uses stable review IDs with blank atlas page and slot fields. Six events with an S2 prefix came from the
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
* **Stellar variables** include four selected comparisons and ten
  additional heartbeat candidates from Selection 4. The count gives the number of covered positive windows or
  sampled search cycles. TIC 233126177 has only repeated dips after
  review. Its pulse count is zero and its peak is blank. The height
  and count definitions for each target are in the CSV. These examples
  do not constitute a systematic variable-star search.
* **On hold** marks TIC 165313195. The four windows are measurements
  at the tested period. Their count is independent of the number of
  significant peaks. This source is excluded from the SLB and FP counts.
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

Figures and limitations
-----------------------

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
its Selection 4 extension in ``mceg/evidence/20261215/pulse_catalog.json``
and the moving-source review in ``mceg/evidence/20261215/moving_sources.json``
store the object records, event identifiers, comparison measurements and input
hashes. The compact arrays in ``catalogs/pulse_catalog/`` reproduce the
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
