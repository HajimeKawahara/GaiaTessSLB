Reading the catalog
===================

The `target table <_static/catalog.csv>`__ has one row per TIC. The
`FP event table <_static/events.csv>`__ has one row per retained
brightening. Match an event using TIC, sector and time. A different
event on the same star requires its own assessment. Read both catalog
identifiers as **text** to preserve all Gaia digits. The target CSV
lists the HTML file relative to the catalog root. In the event CSV,
``review_id``, ``page`` and ``slot`` refer to the original FP atlas. A review
ID identifies the batch. Six events with an S2 prefix came from the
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
* **Stellar variables** are four selected comparisons with astrophysical
  variations. The count gives the number of covered positive windows or
  sampled search cycles. TIC 233126177 has only repeated dips after
  review. Its pulse count is zero and its peak is blank. The height
  and count definitions for each target are in the CSV. These examples
  do not constitute a systematic variable-star search.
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

We screened 3,447 archived triggers using only the target photometry.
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
other retained events each have 67. The table flags boundary solutions. These
diagnostics leave the prior classification unchanged.

The two SLB pages use the observational arrays of Figure 2 with the
same baseline and astrometric nuisance corrections. ESA archive errors and maintenance at the AIP mirror prevented
additional Gaia epoch downloads during preparation. For these systems the
catalog shows the actual TESS samples and keeps the Gaia orbital period
separate from the adopted phase period.

The full-orbit plots follow the data display of Figure 3. We retain
events, remove a linear trend per sector and use 220 equal phase bins.
For both SLBs we use quality-zero SAP, 10-minute sampling and inverse
variance weights. For the other targets we use the prepared search
series, equal weights and all available searched sectors. Long periods
can leave much of the phase range empty. Sector detrending can attenuate
slow variability.

Reproduction
------------

The snapshot in ``mceg/evidence/20261213/pulse_catalog.json`` stores the
object records, event identifiers, comparison measurements and input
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
