# Selection 6 · OpenOrbit and TESS

**Public checkout.** Start with the [published tables](../../../catalogs/selection6/README.md)
and [offline checks](../../../mceg/evidence/20261223/selection6/README.md).
The commands below document the original research workspace. They can
retrieve observations and write large intermediate files. The acquisition
caches, full local browsers, trial directories and most detailed products
are outside this checkout. The code records the methods at the cutoff.
Run the full pipeline only in a separate workspace with its original inputs.

See the [survey tables and findings](../../../catalogs/selection6/README.md) and the
[exploratory MCEG record](../../../mceg/evidence/20261223/selection6/README.md).
An event is one test of a pulse, sometimes one of several for the same star.
Use the DR4 source ID to count stars. Follow-up status is separate from the
photometric and orbital screening criteria.

See [the additional timing and archival checks](ARCHIVE.md) for the
free-phase TESS search, Kepler and K2 extraction, between-mission timing
tests, checks on the earlier pixel images, and the fifth source of
moving-object windows. The [full TESS comparison](WIDE.md) includes
the high-resolution search, all-epoch coverage totals, and a separate
review of the 19 triggers lacking a matched NSS solution. For the added
photometric controls, see [follow-up without an NSS solution](FOLLOWUP.md).

**Release boundary.** Measurements were frozen on 2026-12-24 at 22:46 UTC
(2026-12-25 at 07:46 JST). The remaining steps assembled and verified the
existing products. The release includes no new physical identification.
The 116 wider positive triggers with NSS matches have incomplete follow-up.
The additional data for survey gaps, motion tests for other groups and
earlier-mission Gaia program also stopped before completion. This guide
documents the completed processing. The verified trial index determines
which stages contributed to the figures.

## Sample and clocks

[El-Badry et al. (2026)](https://arxiv.org/abs/2612.30798) supply
[OpenOrbit v2.4](https://caltech.box.com/s/m90be6hpsjypknrwswkfvw2npiqfotc3).
The release has 4,141,690 unique DR4 sources, 3,670,350 with zero flag bits.
The [release reader](release.py) checks SHA256SUMS and the 5,214,430,080-byte
FITS file. We screened this catalog geometrically before requesting TESS data.
The TESS sample has **74,620 unique DR4 IDs**. The main sample contains
70,219 (51,765 primary plus 18,454 supplement). Separate extensions add
4,021 faint stars and 380 boundary cases. The following main-sample
counts apply to the 70,219 unless stated otherwise. The thresholds are
exploratory choices for this analysis.

* [fetch](fetch.py) selects a deliberately inclusive parent and queries the Gaia
  archive by exact int64 identifier. [prepare](prepare.py) applies the primary
  cuts, using XP/FLAME mass and radius and the orbital covariance. Standard
  channels require log g ≥ 3.5 and 0.5 ≤ P < 3,000 days. The narrow edge-on
  cut has |i − 90°| < 10° and σᵢ < 5°. At G < 14 the query also admits a wider
  20° band with σᵢ < 10° when the parallax and photocenter axis both exceed ten
  times their errors. The short-period branch admits a 10° band with σᵢ < 10°.
* Main channels overlap. The WD filter uses the narrow cut, P from 50 to 1,000 d,
  primary mass and radius each below 3 in solar units and at least one possible
  positive WD crossing. The massive filter requires both signal-to-noise cuts,
  a nominal dark mass ≥ 0.8 solar masses and a possible positive crossing at
  1.2–100 solar masses. The short branch keeps narrow P < 50 d systems,
  plus a relaxed bright sample with dark mass ≥ 0.45 and a possible crossing.
  For fainter systems the query stops at 1,000 d. It admits short near-edge-on
  orbits or a 5° band with σᵢ < 5° and mass function > 0.02 solar masses.
  After the channel cuts it requires zero flag bits and either P < 50 d with
  G < 16.5 or a predicted score ≥ 3, positive fraction ≥ 0.01 and |i − 90°| ≤ 3°.
  See `parent` and `select` for the bounds on the stellar inputs and extreme
  photocenter masses.
* The primary selection and [disjoint extension](extra_targets.py) together
  contain **every** [bright near-edge-on target](extra.py) without a Gaia
  two-body astrometric solution that satisfies G < 14, log g ≥ 3.5,
  0.5 ≤ P < 3,000 d, |i − 90°| < 10°, σᵢ < 10° and at least one of
  σᵢ < 5°, |i − 90°| ≤ 3σᵢ or P < 50 d. This count is 26,493.
  No positive dark-lens draw or zero quality flag is required for that subset.
  A solar template sets the filter scale in the 66 rows without a usable FLAME pair.
  Their companion scales have no physical interpretation.
* All 41 members of the authors' 45-object black-hole candidate table in the
  FITS release are included. [bh_only](bh_only.py) searches the other four
  separately for single events. They have no OpenOrbit draw set in the FITS.
  The table is a list of candidates and gives no confirmation of a black hole.
* [prior](prior.py) reconciles six local ledgers covering 96,513 previous
  targets. [roster](roster.py) separates listed targets from the 95,054
  with previous usable coverage. The frozen search input `prior` is zero for
  a new source. Its early values 1 and 2 distinguish the WD and NS_BH rankings.
  Both rankings occur in Selection 2. Codes 3–5 correspond to Selections 3–5.
  **Use `previous_selection` to identify the campaign.** [history](history.py)
  uses the archived batches and reconciles 3,829 and 10,718 stars for the first
  two selections. [delivery](delivery.py) attaches this number to the release
  and recomputes the selection-specific totals, checking their sum against the
  original overlap. In the earlier input files join `history.csv` by `source_id`.
  Reprocess all overlaps at the OpenOrbit period, even if the TIC stayed the same.
* [flags](flags.py) reads the DR4 [all-source flags](https://gaia.aip.de/metadata/gaiadr4/all_source_flags/).
  `no_astro_two_body` tests the main and supplementary two-body tables.
  `nss_class` summarizes those tables and the main and supplementary acceleration
  and multiple-orbit tables. On the remaining rows [other_nss](other_nss.py)
  checks nonlinear spectroscopy, VIM and both sides of resolved pairs in both
  catalogs. `no_nss_solution` requires all of these checks to be empty.
  `no_nss_solution_or_multiplicity` further requires no pair count and
  `non_single_star=0`. A blank orbital solution and a zero flag have different
  counts. We make no claim about unpublished Gaia pipeline candidates.

[orbits](orbits.py) takes 4,096 correlated draws per star before invalid draws
are removed. It uses the marginal covariance for fitted parallax, period,
eccentricity, periastron phase and the four Thiele–Innes constants, with
the release's higher precision covariance for nine exceptional identifiers.
It transports the eccentricity vector and rotated constants to first order
near circular solutions. It subtracts the parallax bias, propagates the
primary mass and radius errors including a 15% floor, and evaluates both node
choices on each draw. The epoch is JD 2457936.875 TCB. TESS times are BTJD
(BJD TDB − 2457000). The period matches use TDB days.

Dark mass derives from the photocenter mass function with no secondary light.
We require the star to fit within 90% of its periastron Roche lobe and
projected separation below one stellar radius for a potential crossing.
The positive WD filter (0.3–1.4 solar masses) subtracts the cold WD disk
area from the small-lens, uniform-source signal. The massive filter uses the
point-lens scale. The duration is the chord at conjunction. The two filters
overlap. Companion light, orbital aliases, stellar priors, irradiation, third
light and finite-source effects can change the interpretation. These
samples approximate local uncertainties and carry no population weights.

## Measurements and controls

1. [survey](survey.py) uses the project archive clients, epoch-corrected TIC
   matching within 1 arcsec and Gaia-coordinate apertures for ambiguous or
   distant matches. The sector ledger records the chosen light-curve product
   or TESScut, data quality, sampling and explicit gaps. `searched` counts
   usable star-sector pairs. The generic archive field `usable_30min_bins`
   counts retained bins even when the cadence is shorter.
2. At P ≥ 10 d, [fast](fast.py) and [local_snr.cpp](local_snr.cpp) scan the
   historical local quadratic baseline and positive limb-darkened template.
   Durations include 0.12, 0.2, 0.32, 0.5, 0.8 and 1.2 days and a filter at
   the expected scale. The detector uses both signs and a width-specific
   empirical scatter floor. At P < 50 d, a brightening BLS search follows the
   historical harmonic treatment. We subdivide any saturated trial grid to
   cover the full ±3σ period interval. [audit](audit.py) repeats the positive
   evaluation and tests the negative sign. Keep scores ≥ 6. A local maximum
   over many times, durations or period trials has no direct Gaussian
   detection significance.
3. [stack](stack.py) evaluates repeated visits at P ≥ 10 d on individual
   sampled clocks, including an ungated check and a geometric check.
   [windows](windows.py) tests compact, positive crossings at their own
   predicted durations throughout the sample, including short periods.
   It subtracts two flanking bands, accounts for the mean observation time
   on each side and uses robust scatter from reference windows. Both repeat
   statistics cap single-visit contributions at 8, use at least two visits
   and require ≥ 60% sign agreement, total score ≥ 6 and score after
   removing the strongest visit ≥ 3 (≥ 4.5 with two visits). Their scores
   and BLS scores have different normalizations. Summing the trigger counts
   will double-count stars and can count the same pulse multiple times.
4. [diagnose](diagnose.py) and [review](review.py) refit the pre-harmonic flux,
   the search residual and SAP where available. Check local shape, cadence,
   background, centroid, comparison phases and alternate baselines.
   For a Selection 5 style periodic match, require ≥ 3 usable cycles,
   combined formal S/N ≥ 4 and ≥ 3 after dropping the strongest cycle.
   A single orbit draw must cover all epochs and admit the duration and the
   amplitude tolerance. Test the search and expected widths separately.
   [recurrence](recurrence.py) uses the same draw for single-event size,
   duration, timing and opportunities for other pulses. Zero qualifying
   draws is a warning about a finite sample.
5. [pixels](pixels.py) checks selected individual brightenings in independent
   apertures and difference images, including shifts between early and late
   images. [camera](camera.py) tests simultaneous events in different stars
   on the same camera or CCD. [ccd](ccd.py) adds contemporaneous checks from
   Selection 6 itself, including Sector 111 where the historical list has no data.
   Use at most 96 nearby distinct references on the same CCD, excluding the
   target's TIC and positions within 120 arcseconds. Mark an epoch shared
   if either set flags it. The second set uses groups with ≥ 12 measurements
   on the CCD or from the same product on this CCD, a median formal local
   S/N ≥ 0.65 or at least 16% above 3. The same test is supplied for dips.
   The two sets can overlap. `camera_n` and `ccd_n` in the events table refer
   to historical stars, `s6_ccd_n` to the additional comparison. A repeat
   gets the warning when at least half of the tested epochs are flagged.
   The extended BH table retains the older columns with new epoch checks
   in `ccd.csv.gz`. [follow](follow.py) and [window_rv](window_rv.py)
   compare free Gaia epoch RV fits to the foreground-conjunction constraint,
   repeating with outlier status zero. A missing RV result supplies no
   supporting evidence. The [priority](triage.py) is a reading order.
6. [opposition](opposition.py) pairs the same draw at opposite conjunctions
   for a search for secondary dips and a positive sign control. It also
   reports visit-level robustness for each retained repeat at both widths.
   An eclipse can accompany a genuine positive pulse. The conjunction
   coincident with [asteroid (71543)](../../../mceg/evidence/20261220/tic63082902/pixels/asteroid.json)
   is removed in the explicit repeat check. Other Sector 46 data stay
   in the fit. The blind scan and its raw control table are unaltered.
7. [waveforms](waveforms.py) compares beam, pulse and [K95+ equilibrium tide](https://academic.oup.com/mnras/article/534/1/281/7754187)
   terms at fixed Gaia clocks. [eccentric](eccentric.py) jointly varies the
   orbital elements for TIC 373508969. Its separate local fits and withheld
   sectors take precedence over a fixed-phase comparison. [dynamics](dynamics.py),
   [clock_test](clock_test.py), [draw_check](draw_check.py) and [solo](solo.py)
   use local Gaia epoch fits. [prf](prf.py), [variants](variants.py),
   [repeat_test](repeat_test.py), [phase_control](phase_control.py) and
   [clock_scan](clock_scan.py) provide additional tests on selected sources.
   Reductions of the same exposures are correlated. The astrometric solution
   and the OpenOrbit catalog share Gaia data.
8. [injections](injections.py) takes up to 120 stars per period, magnitude
   and previous-coverage stratum with fixed seed 20261223. It adds
   exposure-averaged templates to existing binned archive flux. For
   P ≥ 50 d, one 0.5 d pulse at 1,000/3,000/5,000 ppm must produce a trigger
   within half a duration. For P < 50 d, repeat at a period within 2σ and
   use 300/1,000/3,000 ppm. At least two cycles must be sampled and ≥ 80%
   of their centers must match within half a duration. The denominator
   omits unusable trials and locations that already triggered at zero
   injected signal. These efficiencies are conditional on coverage and
   preprocessing and stop at the trigger step. They do not measure the
   survey selection function or the prevalence of self-lensing binaries.

## Image gaps and Gaia-only ephemerides

[edge_checks](edge_checks.py) looks for events whose original centered
cutout could not be measured. Use an offset TESScut pointing toward the
active detector. Verify the celestial position and the detector coordinates.
Measure the finite subset of a 1.6-pixel aperture with a median sky or a
fixed set of faint sky pixels. All five affected events in four fields lie
within two detector rows of the boundary. The apertures lose one to three
pixels. Keep the original image flags. These measurements are diagnostics.

[stable_fields](stable_fields.py) records a sector lost to the displacement
filter. For later targeted repeats, [additional_fields](additional_fields.py)
also measures a separate sensitivity case with all native quality-zero
images if no visit has stable pixels. A missing visit means no measurement.
Single-event PRF tests use only the designated sector and quality-zero
images. Each image test has its own cadence and coverage cuts.

[epoch_checks](epoch_checks.py) joins the individual Gaia and PRF checks,
including the four references. Its two tables use one row per trigger and
one per measured visit for each probe. Selection, starts and local bounds
can depend on the discoveries. No photometry enters the free Gaia objective.
Compare the cost in local chi square when tying the epoch (single) or clock
(repeat) to the measured signal. The separate central fit adds an edge-on
constraint. Inspect convergence, residuals and fit degrees of freedom. A
negative difference can indicate local minima. No likelihood ratio here
gives a global false alarm probability. Both candidate selection and the
number of free ephemerides matter.

* `mass_scale` distinguishes RV amplitudes from a dark photocentre assumption.
  The joint models fit the apparent sky scale separately. All masses are
  approximate, particularly in a multi-lined binary, triple, variable source
  or a solution with K near zero. Durations use days, epochs use BTJD (TDB),
  inclinations use degrees, K uses km/s, masses use solar units, and heights
  use ppm. The projected distance b is in units of the primary radius.
* `gaia` uses the free period and conjunction with the central duration even
  if b exceeds one. At b ≥ 1 this is only a timing probe. `chord` uses the
  free duration when b < 1. `other_node` tests the opposite ascending node
  for the astrometric-only solution at its own central duration. Each uses
  the pre-harmonic survey series. An absent or undersampled event contributes
  no visit. Use the fit flags. A best-fit b outside one by itself cannot
  eliminate a candidate, as illustrated by two reference systems.
* `prf` measures the target from images at the selected photometric clock.
  The `unmasked_` position columns describe the original image stack, with
  offsets in arcseconds and counts of injected sources recovered at least
  that far away. The `*_all_` columns retain all cycles before the mask.
  Resolve sector overlaps by the lower error and remove the documented
  (71543) crossing in the same way as in the opposition test. Compare
  counts within a single method. A PRF and survey fit can use different
  visits. Neither provides independent evidence when using the same pixels.
* `fit_path` points to the local optimization results. The input digests in
  `results/selection6_search_20261223/epoch_checks.json` link the images and
  orbits to the archived time series. See ESA's
  [astrometry](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html)
  and [RV](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_single.html)
  specifications for the DR4 DataLink products.

## Moving sources

[motion](motion.py) measures four coincidences. The observation epoch is UTC
after removing the TESS light travel correction from BTJD. The archived
[SkyBoT queries](https://ssp.imcce.fr/webservices/skybot/howto/conesearch/)
use the satellite as observer. Sector 4 was outside the available dates for
that query. The [JPL identification service](https://ssd-api.jpl.nasa.gov/doc/sb_ident.html)
uses the geocentric ICRF state of TESS for that event. For all four objects,
[JPL Horizons](https://ssd-api.jpl.nasa.gov/doc/horizons.html) supplies
astrometric ICRF positions at five-minute intervals from TESS (500@-95).
The local request URLs and responses reside in `results/selection6_search_20261223/skybot`.

Project the moving PRF and measured pixels off the local sky, pointing terms
and instantaneous target flux. Estimate a single brightness on the fixed
track with linear time drifts removed in each pixel. Map that flux back
through the original fixed-position PRF extraction to estimate the residual
pulse. Sampling follows quality-zero native images. The moving model uses
five time samples per exposure. Time-shift controls estimate scatter, and a
time-reversed track provides a directional check. No additional clock fit or
PRF mismatch model enters the quoted errors. Local difference images use
a separate per-pixel reference on both sides of the central half day. The
controls overlap. The trial on TIC 63082902 rechecks a documented contaminant.

[crossings](crossings.py) extends the JPL search to **all** non-reference
single events in the review and caution tiers before adding the second
set of CCD controls. Those extra flags can lower the priority. The final
validator compares both lists. The input ledger and checksums are in
`results/selection6_search_20261223/crossings`. For each event remove
the interpolated TESS TIMECORR from the measured BTJD. Use the resulting
TDB epoch for the inertial geocentric position and velocity from Horizons
and UTC for the JPL identification. Allow at most 0.05 s of difference
for older queries made with a center rounded to six decimals in days.
The pointing is the catalog position. Query a wider field and retain every
second-pass result at a separation ≤ 42 arcsec at pulse center. This
is roughly two TESS pixels. The test can miss faint or uncataloged bodies,
or one close to a star away from the center time.

[crossing_images](crossing_images.py) measures every retained track using
the moving PRF test above. The directional contrast is forward minus
reversed flux divided by the MAD scale of the paired differences from
the same shifted visits. The two earlier identifications of (3477) and
(348750) count once each across the overlapping catalogs. Proximity,
the fitted moving contribution, and residual amplitude on the target
are separate measurements. None of these tests removes the initial
trigger. After completing the image and velocity tables run the
following commands, preserving the query files on subsequent runs.

```bash
run_selection6 crossings --fetch
run_selection6 crossings
run_selection6 crossing_images --fetch
run_selection6 crossing_images
run_selection6 moving_flux
```

For TIC 5675311 all 17 in-pulse images carry quality bit 2048. Keep
this as a separate sensitivity check. The sky, PRF and reference are
calibrated on quality-zero data. Only here do we admit additional frames
with exactly that bit when measuring the moving object and shifted controls.

[moving_flux](moving_flux.py) remeasures each of the 13 distinct encounters
across the two sets. Permit a separate moving amplitude at every exposure
and optionally include the two position derivatives on that trajectory.
Project the stellar template and observations against the sky, pointing
terms, moving profiles and a quadratic per pixel. Verify zero leakage from
each fitted profile and a unit pulse response. Use the same control times,
subtract their median for the S/N columns and use 1.4826 times their median
absolute deviation for errors. The ppm columns retain the measured heights
before centering. The information fraction measures the projected signal
power relative to a fit with no moving nuisance term. A separate linear
response test adds 500 ppm on the target and a variable moving signal
together. Exact recovery by construction checks the implementation under
the assumed optics. The real PRF and trajectory can differ. In particular,
the bright (1026) encounter gives opposite residual signs under the two
flexible models. Preserve its original contaminated status.

## Additional checks on previous targets

[apertures](apertures.py) joins every image-selected single event in the
two FITS cohorts to the original sector product. For a custom TESScut
aperture it checks the net flux inside 1.6 pixels, the background beyond
2.5 pixels, and the median image prior to decorrelation. Nonpositive
net flux and an entirely nonpositive image are warnings. It also checks
the unconstrained Gaia time for TIC 333247308. In Sector 108 it compares
the PRF of TIC 405029985 at all five local peaks with the same duration
and scores above 4.5, using both the measured and constrained widths.
Their separation was noticed after inspecting the data.

[revisited](revisited.py) remeasures the moving-object contribution of
(3477) Kazbegi at the time of S1-0027, after a TESS-centered ephemeris
query. It also tests S5-0182 on TIC 425703690. For this single event use
all available nominal quality-zero PRF frames, because none of the 216
in the pulse window pass the stricter image stability filter. Refit the
QLP light curve, SAP and PRF time series using the same sets of baseline
lengths and polynomial orders. Compare the finite-exposure pulse to a
two-sided exponential flare with a 4:1 decay to rise time. Each shape has
a free height, center and characteristic width. The pulse duration is a
full width, the flare uses a full width at half maximum. The loss uses a
first-difference white-noise scale. These correlated choices test
sensitivity to the reduction and do not supply model probabilities.

For the S5-0182 orbit repeat the joint fit of transit-mean astrometry and
RV after two changes to the position errors, considered separately. Omit
absolute residuals of eight or more reported errors, or inflate each error
by the larger of one and one third of the absolute standardized residual.
Use the original unconstrained fit for these weights. The thresholds follow
inspection. A free prediction advances the fitted conjunction by one period,
propagating the local time-period covariance. An exact or central prediction
uses the recorded brightening epoch as a constraint. The quoted times are
BTJD values conditional on the hypothesis in each row.

[flanks](flanks.py) checks the preferred width on every event in
`repeated.csv`. Use the same unique, unmasked visits as the conjunction
check. Allow an adjacent signed dimming template in a joint fit with the
signed central pulse and a quadratic. Use half-width min(0.43 periods,
max(0.8 d, 2.5 pulse widths)) and the original visit noise. Project the
neighbor off the central pulse and trend before computing its depth.
For each withheld visit, find a phase and duration on the remaining visits.
Scan both directions at offsets from 0.50 to 1.90 times the width in steps
of 0.05 widths, with relative durations of 0.20, 0.30, 0.45, 0.65 or 1.00.
Require at least two sampled training visits covering at least 60% of the
training set. For each signed depth score z use 8z/√(64 + z²), which approaches ±8
without tying the scores of deep eclipses. Maximize their sum divided
by the square root of the number of training visits, and require a positive
result. Evaluate only usable withheld visits, refitting the signed amplitudes.

The warning `near_dip` requires three or more such visits, positive depth in
at least 70%, combined formal S/N of at least 5, and a clipped sum over
square root of count of at least 3 after omitting the best dip. The warning
`sensitive` also requires original local S/N at least 4 in this comparison,
then S/N below 3 or a reduction in height by more than half with the extra
component. Both pulse heights use the same withheld subset, local windows
and exposure-averaged template. These heights can differ from the original
search because clipping, exposure integration and local trends differ.
Errors ignore selection of the pulse and neighbor from overlapping data.
The diagnostic follows the TIC 141280342 case and does not change the
blind search flags, even for an eclipse-like dimming.

## Low-score single visits

[weak_singles](weak_singles.py) is a separate, two-sided extension for 25,015
stars with no astrometric two-body orbit, FLAME scales and P ≥ 50 d. It uses
retained peaks with 4 ≤ |score| < 6. For either sign the raw template must
give a same-sign S/N of at least 4 and in-pulse RMS ≤ 2 noise units. For a
positive WD or massive-companion draw to count, require the center within
half the detected width, predicted width between half and twice that width,
and a scaled prediction (0.4–1.5 times the modeled height) intersecting
the measured height ± 2σ. The reverse sign uses the absolute dip amplitude.
Either physical branch can qualify a draw. Count each draw at most once.

With `z` the smaller of the two absolute scores, `k` the compatible draw
count and `N` the whole draw set, the reading order is z² + 2 ln(k/N).
There is no likelihood interpretation. To calibrate chance alignment, rotate
the conjunction times by a common fraction of each period, retaining each
measured time series and draw set. Each eligible draw contributes one arc in
phase. Sweep the sorted arc boundaries to integrate the measure occupied by
each exact count. For each observed rank, sum these phase fractions over
all eligible peaks of that sign, including those with no match at phase zero.
The result is the expected number of peaks scoring at least as highly under
uniform phase shifts. It is conditional on these peaks and this geometry.
Correlated peaks can share a star. This gives no independent-event
probability or false alarm probability. [weak_checks](weak_checks.py) tests
selected coincidences against Gaia epochs, TESS pixel data and the other
visits predicted by the specific compatible periods.

## Additional repeat check

[coherent](coherent.py) and its [numerical kernel](coherent.cpp) look for a
weak pulse that recurs at a single period even in unequal-quality visits.
This is a separate ranking on the pre-harmonic flux. The comparison uses
all FLAME sources with positive compact draws, irrespective of the
trigger lists. It removes a ±0.35 d interval around the known asteroid
on TIC 63082902 in Sector 46 before computing **any** of its scores.

Discard an orbit if a span of two periods does not fit, the period is under
0.1 d, or the predicted duration is outside [2.2 × shortest bin, 3 d] or
≥ 0.15 periods. Discard visits too short for the particular cadence or
local fit. Use phase-independent sector bounds to skip impossible triples.
`coherent.csv` records the remaining stars, including those with no
three-visit draw at phase zero. The local files record the earlier cuts.
Width is rounded to the nearest log step in 0.1 × 1.2ᵏ days. Centers use
a grid with steps of half to one bin. Fit the positive pulse profile
integrated over five sub-exposures after projecting out a quadratic.
The same projection applies to flux and template. Each fit uses the actual
timestamps and requires coverage in the center and on both sides.

Calibrate the projection for each sector and width by subtracting its median
and dividing by the larger of the robust scatter and a first-difference noise
floor. At each predicted visit let z denote this signed local score and m the
predicted height in units of the calibrated error. The same amplitude factor
(0.5, 1 or 1.5) applies to all visits of a particular orbit. The individual
contribution is 2.5 ln[(4 + z²)/(4 + (z − m)²)], a Student t contrast with
four degrees of freedom. Use negative m to check for dips.

Require ≥ 3 cycles, ≥ 60% sign agreement and at least two positive
contributions. Drop the largest contribution. If the remaining sum q is
positive, add exp(q) − 1 to the support. The reported score is
ln[1 + support/(3 × number of valid orbit draws including both nodes)].
This ordering incorporates the sampled fraction of compatible clocks.
The best term's inverse-variance mean and its trimmed counterpart are
descriptive. A strong outlier can bias either mean. Inspect the individual
measurements in `coherent_visits.csv.gz`. Their periods and centers can
differ from the blind search.

Repeat this calculation after 127 random phase shifts per star. One
shift fraction moves all draws by that fraction of each period, preserving
coherence across sectors. `up_shift_ge` counts ties and larger scores
on the same star. `up_non_control_ge` sums the corresponding frequencies
at the given score over all non-reference stars. The other subsets and
the `down_` columns work similarly. A blank expected count at score zero
is intentional. Broad clocks, eclipses and pulsations can produce large
scores even under shifts. These experiments can reselect real signals.
The shifts use the same exposures. The scores and expected counts have no
independent detection or false-alarm interpretation.

[coherent_review](coherent_review.py) takes positive scores of at least
0.01, best trimmed sums of at least 4, or the four controls. It uses
the best term's period, epoch and width. Check both sides of its pulse,
the raw quadratic fit, subtracted series, SAP, short fit and the 64-phase
median test. The flag `inspect` requires the scale interval to intersect
a repeat measurement within two formal errors. At least one of the raw
or short fits must pass the repeat cuts, the median core must exceed
each neighboring band separately in the paired differences, and either
both fits or the median phase test must support the increase. Neighboring
dips and Gaia RV tension are reported independently. This table measures
alternate clocks on the same data. It adds no events to the blind census.

[coherent_orbits](coherent_orbits.py) compares two clocks on selected cases.
Use the strongest photometric term at its rounded width, then use the
unconstrained Gaia astrometry and RV fit at the central crossing duration.
Both clocks get their own PRF fit and time controls. A failed image
calibration can exclude a sector. The per-clock data cuts can differ.

[variability](variability.py) fits the sector flux outside each predicted
window, withholding the larger of 0.8 widths and one half width plus one
time bin on either side. On the retained data, remove a constant and slope.
Add 2, 4 or 8 periodic terms in sequence, using the maximum Lomb–Scargle
power of the residual at 0.12–8 cycles per day, below 0.45 per bin.
Refit the amplitudes jointly. Measure the change in the pulse projection
on the withheld epochs with the same noise weights in every version.
Compare to the four reference stars with the same mask. The variability
fits have their own uncertainties, which these reference errors omit.
The alternate reductions use the same TESS photons. `PRF_q0` also
retains quality-zero frames outside the image-motion cut.

## Timing of TIC 274625582

[season_test](season_test.py) separates the 17 sectors by gaps longer than
180 days. Recalibrate image photometry using the Gaia fit for the center,
period and duration. Withhold all exposures from one season. Fit the other
seasons' fixed-position contrasts at the 2,453 local period/epoch pairs
from [clock_scan](clock_scan.py), requiring four or more available visits.
Maximize the signed squared S/N, truncated at zero for the wrong sign,
minus the quadratic penalty from the Gaia covariance. Predict the held-out
images at that ephemeris and amplitude. Repeat for each of four seasons
and evaluate other reductions at those same times. Keep the signs separate.

For a predicted height H, measured y and local error σ, sum
(2 H y − H²) / σ² over held-out exposures aggregated by visit. The height
reported next to that score is the inverse-variance mean of y. It does
not enter H. Repeat training and prediction with 4,000 common phase
rotations, counting control results with at least four held-out measurements
in two or more seasons. Times with poor baseline coverage can drop out.
The star was selected using the whole survey. No rotation count is a
survey-wide probability.

[paired](paired.py) restricts each pipeline comparison to coincident FFI
samples, matched within a quarter cadence of the usable image times. Apply
the same local template, polynomial projection and inverse image-variance
weights to all series in a pair. Estimate differences on the paired time
series, including the covariance in the shifted-time errors. This changes
the coverage compared with the season test. Neither alternative reductions
nor partially overlapping epochs are independent detections.

[season_recovery](season_recovery.py) asks how often prediction from other
seasons works at this star's cadence and noise. It verifies all 4,001 original
PRF and pipeline scores at zero injected height. Apply the sampled exposures,
quality cuts and local quadratic projection to unit-height pulse trains.
Shift the period and epoch together using the same local Gaia covariance,
apply each of the original 4,000 rotations, and refit the training seasons
for 0, 180 and 260 ppm peaks. These bracket the measured BLS-phase PRF
signal and the approximate cold WD scale. Retain a common phase separation
of at least two days from the reference phase and its half-period offset.
Count only tests with ≥ 4 valid visits spanning ≥ 2 held-out seasons.
The comparison table requires all three series. Its joint count requires
the masked PRF score at or below its observed value and the QLP and
TESS-SPOC corrected scores both at or above their respective observed values.
These remeasurements share exposures. Nearby rotations overlap, and the
injections after extraction hold the masks, noise and calibration fixed.
They cannot model different pipeline losses, explain the discrepancy by
themselves or establish discovery significance.

[lead](lead.py) tabulates timing hypotheses for 2027. The reference is
BTJD TDB. For a Gaia cycle number n, compute the variance with the row
(n, 1) and the local covariance in period and epoch at cycle zero. The
two alternative times use the nearest cycle at the original BLS maximum
and at the shared photometric maximum with a Gaia penalty. Calendar
strings are labels on the same barycentric TDB coordinate. These are not
observatory times, visibility forecasts or adopted pulse predictions.

## Additional targets and observing opportunities

We kept the two main samples intact. Two further selections have their own
tables, ranks, images and MCEG trials. All four sets are disjoint by DR4 ID.
Every member is tested at the OpenOrbit period, including older targets.
The four objects available only in the BH table remain outside this count.

* [faint_targets](faint_targets.py) reopens the original query at G ≥ 14.
  Among the 4,022 stars without a DR4 two-body astrometric solution that
  failed only the final faint-star screen, one was already included.
  All 4,021 others have new DR4 IDs relative to Selections 1–5. We remove
  that screen, preserving the zero, sparse or flagged cases as such.
  The nominal brightness ranking in the original selector used the TCB
  period. The pulse search uses the converted TDB period.
* [bright_boundary](bright_boundary.py) checks 9,713 further bright
  stars omitted by the gravity criterion with G < 12, 50 ≤ P ≤ 1,000 d,
  |i − 90°| ≤ 10° and σᵢ < 5°. [boundaries](boundaries.py) retains a
  possible positive WD crossing with the historical primary bounds
  (0.5–2.5 solar masses and 0.4–3 solar radii, open intervals). For a
  source without a two-body astrometric orbit it also tries the wider
  WD bounds (0.3–3 and 0.2–3). The first test adds 35 stars, the
  relaxation none. Separately the code revisits the other 15,112
  unused query rows without a DR4 two-body astrometric orbit. It requires
  valid stellar scales, at least one positive draw, zero flag bits and
  either an approximate repeated S/N ≥ 3 or at least 1% positive draws.
  This adds 345 stars. [edge_targets](edge_targets.py) verifies the draws
  before the survey. This 380-star sample includes 111 older targets.
* [faint_scores](faint_scores.py) and [edge_scores](edge_scores.py)
  retain the signed low-score and robust phase tests. They rank within
  each extension. The additional CCD controls include main-sample stars.
  The same photometric review rules are used throughout. In particular
  the repeated-signal table includes some lower-priority events and can
  include a nominally periodic fit supported by a single observed window.
  Always check the number and contribution of individual visits.

[footprint](footprint.py) propagates positions at J2017.5 using DR4 proper
motions (OpenOrbit fallback), models aberration and checks the detector at
the sector midpoint with TESS-Point 0.9.5.post1. We considered sectors
1–111 and the special 1751 observation. **Sector 111 is partial.** The
[mission calendar](https://heasarc.gsfc.nasa.gov/docs/tess/sector.html)
extends to 22 December for that sector. The actual time series in this
snapshot extend only to about BTJD 4383.75 (9 December 2026). The projection
for sectors 112–134 tracks planned coverage separately. Predicted camera overlaps count as
one possible sector. An unexpected projection does not discard an
observation. [field_cubes](field_cubes.py) and [field_margin](field_margin.py)
request or reuse cutouts for predicted gaps. Actual coverage uses the
returned WCS and frame checks. The second request can shift a cutout
toward the detector interior without shifting the photometric target.
[field_series](field_series.py) also tries a finite-pixel extraction from
a clipped stamp. It requires at least 50 usable images, three aperture
and eight outer pixels and positive baselines. Its sky model uses
three components from the outer pixels. We retain the number of clipped
aperture pixels and document failures. [field_search](field_search.py)
repeats the orbital tests after merging the new sectors. Its singles are
limited to the newly added sectors. Use the additional files to inspect
these tests separately. The frozen trigger and injection tables keep
their original denominators.

[census](census.py) joins the four sets and checks all sector sets and
historical labels. The `all`, `new` and `previously_listed` rows in
`census_groups.csv` count source IDs. The NSS absence criteria are nested.
`new_photometry` also counts stars that were listed earlier with no usable
photometry. The window counts are for the original searched sectors and
before any data-dependent exclusions in follow-up. For example,
`at_least_two_windows` counts stars with two covered visits on at least
one draw. It says nothing about whether a pulse occurred or was detected.
A shared TIC can correspond to different source positions. All joins
preserve the DR4 source ID as an exact integer or decimal string.

## Repeat and single-event measurements

The main review queue and the main repeated-signal list have different
membership. The latter has 290 tests on 259 DR4 sources and includes
lower-priority periodic, orbital-stack and compact-window clocks.
[opposition](opposition.py) keeps both tested widths. [repeat_images](repeat_images.py)
checks every available raw visit at the preferred width after the
pre-existing asteroid exclusion. The files retain insufficient frames,
lost fits and unsuccessful field calibrations. The image-level `native`
contrast uses the target pixel-response fit with a quadratic in time.
`pc4` and `pc8` additionally fit four or eight components. A local
control sample has at least 25 usable shifted windows at the same width,
excluding the predicted clock and opposite phase. The dispersion uses
the scaled median absolute deviation of the amplitude times the projected
template norm. Comparison windows can overlap. These S/N values describe
local contrasts and cannot be read as survey detection significances.
For TIC 63082902 the documented passage of (71543) at BTJD 2561.2739
is removed. The next conjunction in sector 46 remains in the analysis.
At the detected width 7 out of 7 remaining contrasts are positive.
At the physical width 8 out of 8 are positive.

[dip_masks](dip_masks.py) checks for a dimming on either side of each
visit in the survey flux. A local dip score ≥ 6 enables a mask out to
0.75 times its fitted span, protecting the pulse core. The identical
exclusion relative to the trial center is used at the comparison times.
The method cannot reliably extrapolate a deep eclipse through the core.
[deep_eclipses](deep_eclipses.py) measures the negative signal directly in
selected cases. The same sensitivity tests in the two further sets use
[extension_masks](extension_masks.py) and [extension_eclipses](extension_eclipses.py).
TIC 142135797 has no finite SAP values in S88. Its eclipse times use
the survey flux in every sector. The S88 SAP contrast stays missing.

[continuum](continuum.py) uses a central median within 0.4 pulse widths
and separate earlier and later medians between 0.75 and 3 widths. It
computes both differences and their midpoint contrast on native image
and aperture flux without a local polynomial. Each band needs at least
three points and 60% expected sampling. A visit also needs usable
comparison phases. In `continuum.csv`, `prf_lower_snr` is the smaller
of the aggregate earlier and later contrasts in local error units.
`prf_lower_other_snr` takes the smaller contrast after omitting the
strongest visit on each side. The two omissions can be different.
A one-sided excess suggests that the other side differs systematically.
A real pulse can also fail if it overlaps an eclipse or an image gap.

[epoch_bundles](epoch_bundles.py) reconciles batch responses with
individual DR4 DataLink series by the exact source and transit identifiers.
[repeat_orbits](repeat_orbits.py) uses along-scan (AL) astrometry and the
same valid epoch RV rule as the earlier checks. It uses a joint fit with
at least nine valid velocities, and repeats with status-zero velocities
when sufficient. At two or more centers the exact constraint fixes both
period and epoch. At one center it fixes the epoch. The specified
foreground and edge-on fits are local solutions. A separate astrometric
fit tests the full clock in cases with too few RVs. The photometric
measurements at the free Gaia solution are reported separately. AL-only
masses assume a dark photocenter. A double-lined or luminous system can
violate that assumption. [orbit_refine](orbit_refine.py) retries the seven
flagged optimizations using additional starts, longer iteration limits
and alternate solvers. The original solutions are preserved. Neither
the χ² difference nor the point-lens amplitude defines a posterior
probability. The uncertainty on the companion light, the stellar radius
and alternate orbital solutions remain important.

[single_images](single_images.py), [single_fields](single_fields.py)
and [single_extra](single_extra.py) cover 52 inspected main single events
and 18 weaker positives. [single_pair](single_pair.py) searches for another
event consistent with an integer period offset. In the additional sets
[extension_singles](extension_singles.py) includes each single-event
review entry and every positive weak peak of rank ≥ 10. The corresponding
[extension_fields](extension_fields.py) test repeats the spatial fit.
A missing epoch flag or failed image is left explicit.

[crowded](crowded.py) allows an astrometric translation of up to 1.2 pixels
per coordinate, determined from the out-of-event reference. A joint
difference-image fit includes at most five additional sources brighter
than 17.5 in RP (G fallback), within 36 arcsec and separated by more than
5 arcsec from the already selected sources. Alternative background estimates
use a different subset of pixels. The estimated errors retain within-visit
correlations between the fitted fluxes. A large loss of precision can occur
at close separations. Fluxes are scaled to the target reference, including
for a neighbor. [focal](focal.py) applies this check to the four controls and
four selected repeats. For TIC 92442500 it compares the strongest visit
to the other measurable visits. This is a sensitivity check selected
after looking at the data.

[flux_scale](flux_scale.py) repeats the fixed-aperture test on all single
and repeat follow-up visits with QUALITY = 0. It uses an aperture of
radius 1.6 pixels, with a median sky or a mean over a fixed subset of
the lowest-background pixels beyond 3 pixels. We recover the variable
flux in electrons per second and divide it by the estimated full target
flux from TIC T, using the [TESS zero point](https://tess.mit.edu/public/tesstransients/pages/readme.html)
of 20.44. This is the relative amplitude required if all the variable
aperture light came from the target and the aperture collected all of
that variation. Lost target light would increase the inferred amplitude.
Values are approximate, especially when the TIC magnitude includes
another star. We compare to the 99.5th percentile point-lens scale over
all detached crossing draws, irrespective of timing. `both_high` means
that even allowing 0.5 mag more target light and subtracting two local
errors leaves both aperture estimates higher than that scale. Neither
the percentile nor this sensitivity flag is a physical bound or a
formal confidence statement. No survey trigger was removed by this test.

## Additional timing and contamination checks

[repeat_objects](repeat_objects.py) extends the spacecraft-centered
minor-planet test to selected repeats. It includes all visits at P ≥ 10 d
without any checked NSS solution. Below 10 d in that group it also takes
individual visits with PC4 S/N ≥ 2.5 or survey S/N ≥ 4.5. For additional
new IDs with P ≥ 10 d and no dip warning the limits are 3 or 4.5.
It also checks stronger visits of TIC 92442500.
[extension_objects](extension_objects.py) includes the additional single
events, all faint repeats and the same repeat criteria on the boundary
sample. [swept](swept.py) supplements the center-distance cut of 42 arcsec
with the distance of closest approach within half the pulse duration
using the listed sky-plane rates. The search only considers objects
returned by the existing JPL request. Orbital uncertainty, faint bodies,
uncataloged objects, curvature and passages outside the core can defeat
this screen. [swept_tracks](swept_tracks.py) uses separate TESS-centered
Horizons positions to test the flagged fields. It fits the moving source
in the pixels at the predicted position and refits the stellar contrast.
A small angular separation alone does not quantify contamination.

[long_profiles](long_profiles.py), [long_stability](long_stability.py),
[long_timing](long_timing.py), [long_blend](long_blend.py) and
[reselect](reselect.py) follow the two long-period stacks and use SLB5
as a control where indicated. They measure the effect of choices of
clock, duration, background and field position. A fixed-ephemeris timing
comparison and a search repeated on 4,095 phase shifts answer different
questions. The latter reselects the winning orbit and width and then
measures the images at the selected time. It is conditioned on these
sources and does not include the selection of the most promising stars.
The local clock grid is constrained to the neighborhood under test.
The simulation in `long_extrapolation.csv` resamples 4,000 actual
comparison windows per setup. Its 90th percentile absolute error for
a given injected signal is conditional on that setup. It omits alias
uncertainty. Geocentric UTC is an approximation for planning. Site
visibility and successful observation are separate questions.

The ground-based comparison uses [ZTF DR24](https://doi.org/10.26131/IRSA598)
and the public [IPAC HATS light curves](https://caltech-ipac.github.io/irsa-tutorials/ztf-lightcurves/).
It keeps source identifiers and comparison stars separate. We interpret
the Heliocentric MJD column as HJD − 2400000.5 in UTC and allow for
timing sensitivity near a window edge. See the
[DR24 release notes](https://irsa.ipac.caltech.edu/data/ZTF/docs/releases/dr24/ztf_release_notes_dr24.pdf#page=17).
Sparse in-window photometry with errors larger than the putative pulse
cannot establish or exclude the proposed signal. All follow-up products
retain the original search result and report additional tests separately.

## Checks on the same period and epoch

[repeat_support](repeat_support.py) places related diagnostics on **one row per
clock**. On each row we check the PC4 measurement after the individual dip
masks and removal of the strongest visit, a median excess over the earlier
and the later continuum measured separately on uncorrected PRF flux, and
the cost of imposing the pulse clock on the Gaia measurements. The last
check uses the retry in `repeat_refined.csv` when present and requires
ordered converged solutions. A single usable visit cannot satisfy the
first check. For the less restrictive Gaia epoch-only constraint, look up
`constraint` before drawing conclusions about the period.

`repeat_sensitivity.csv` varies the two local S/N criteria together between
1 and 3 and the maximum extra χ² between 4 and 25. The illustrative setting
is ≥ 2 for both checks and ≤ 9 in χ² cost. In each row of the sensitivity
table, `sides` requires both photometric checks, `timing` counts the timing
test alone and `combined` requires all three checks **on the same clock**.
`extra` additionally checks both flanks at ≥ 1 after removing the strongest
visit on each side. These thresholds were chosen after looking at the
sample. Their purpose is to show why many high scores lack independent
support. The measurements involve overlapping data and data-dependent
choices. A high rank requires inspection and a low rank can reflect a
problem with the orbit or photometry.

For TIC 198382838, TIC 55451543 and TIC 417641980,
[dip_ephemeris](dip_ephemeris.py) measures eclipse times from the negative
signal, independently of the short increase at the proposed positive clock.
The secondary is included if identified. The period and epoch of the
positive test are unchanged. Try three exclusion radii and three local
baselines. See `eclipse_times.csv`, `eclipse_visits.csv` and
`eclipse_contrasts.csv`. Count complete and partially covered minima
separately. PC4 uses quality-zero frames even if none passes the extra
image-stability filter. The tests of the affected visits keep a blank SAP
measurement where that series is unavailable.

[faint_positions](faint_positions.py) repeats the field fit for each
faint repeated event. It skips only the normalized aperture curves whose
reference flux is nonpositive, retaining those levels and the signed
image contrasts. [short_single](short_single.py) revisits TIC 293339885.
Its test is anchored on the single in S42. Check one earlier and two
later opportunities. Scan 481 periods within ±3 formal period errors
and nine epochs within a quarter of the detected template width of the
single. The same epoch and period predict all three other centers.
The plot in [short_report](short_report.py) uses the same response and
amplitude scale throughout. Recovery takes the other phase controls of
each sector, scaled to the local template information, and adds the
fitted S42 signal or that signal minus two errors. The templates and
image regressors are fixed. A perfect target-PRF injection does not
alter the components estimated orthogonally to that response. This is a
conditional test of the observability of an equal repeat after extraction.
The Gaia pair separation is 1.13 arcsec and the projected profiles are
nearly collinear. Assigning the increase to either component is uncertain.

## Additional checks on the sign and repeatability of a pulse

Use `census.csv.gz` for the disjoint source sample. A negative count-rate
baseline can turn a decrement in the detector counts into an apparent
increment in a divided light curve. The [flux scale check](flux_scale.py)
identifies those sectors. [Detector series](detector_series.py) constructs
an independent reduction of the same exposures in absolute count units.
This covers the usable standard TESScut apertures and footprint additions,
plus the original sectors of the four controls. The second
[detector search](detector_search.py) uses 90,598 remeasured sectors
on 26,249 stars, with the supplied light curves retained in other sectors.
Only remeasured sectors are eligible for additional single-pulse triggers.
The archival count of 455,353 usable star-sector pairs does not increase
when a temporal model, aperture or spacecraft exposure is reused.

The [preliminary RVS check](lia_search.py) compares both conjunctions on
the catalog and locally adjusted clocks. Gaia's preliminary orbital input
and velocities can be shared with OpenOrbit. Treat matches and disagreements
as diagnostics. The retrieved LIA values and the final DR4 solution flags
remain separate columns. [Wider periods](wider_periods.py) also looks at
the orbital and eclipse periods reported for stars within 90 arcsec in
the 1,080 follow-up fields. The field test keeps aliases and the separation
of each match. [Direct coverage](direct_coverage.py) matches the exact
windows for selected direct detections, including members with no usable
pixels at the candidate time.

For a fixed epoch, [profile_follow](profile_follow.py) and
[red_checks](red_checks.py) compare a quadratic baseline, a neighboring
dimming mask and an alternate ramp. They also fit a time-correlated
residual process with parameters estimated outside the pulse. Use the
individual preceding and following intervals of [local_contrasts](local_contrasts.py)
to check for elevated shoulders. A phase defined by a dip can produce
two apparently positive wings. [Partial frames](partial_frames.py) logs
further attempts on missing visits with a relaxed 35% coverage cut,
explicit steps across gaps, finite pixels and their own control times.
These attempts do not change the original measurement mask.
[Coeval tests](coeval.py) compare the same CCD and cadence on other
targets. [Direct objects](direct_objects.py) tests selected additional
windows near the ecliptic or at priority peaks. The initial, expanded and
LIA checks record the windows separately. Use [direct_tracks](direct_tracks.py)
for the constant, variable and differentiated fits on TESS-centered
Horizons paths. Empty searches cannot exclude uncatalogued objects.
For a grid beginning at an exact UTC minute, Horizons can leave
the seconds column out of the output. Compare the time in the request
with the unrounded start time in the response and check the entire
two-minute grid before interpreting the times.

[Track review](track_review.py) groups overlapping windows by source
and sector. The `near` flag records an object in the 42 arcsec region
at any time during the pulse under the local linear approximation.
`imaged` requires measurement along the full Horizons trajectory.
`directed` requires an object with moving-source S/N ≥ 5 and
forward-minus-backward S/N ≥ 3. The `attenuated` subset starts at
a stationary S/N ≥ 3 and has absolute residual S/N below 3 in both
the variable-amplitude and position-derivative fits. `persists`
requires residual S/N ≥ 3 in both fits, irrespective of the motion
score. These diagnostics apply to a given observation. In particular,
the extra (10857) trajectory at BTJD 3246.295 in TIC 63082902 tests
a different clock. Its center lies 4.990 days before the closest
original control pulse. The known (71543) passage in S46 overlaps
a predicted control pulse.

In [follow_review](follow_review.py), `(stage, test_id)` names one test.
The 1,278 entries represent 1,255 distinct signed clocks (source ID,
sign, period, center and duration) on 935 stars. A clock in one search
can match one or more clocks in another search. For 863 direct,
210 preliminary-RVS and 205 long-period tests, compare the shape, common
detector signal and holdout fields on the same observation. The
sensitivity grid records counts by test, clock, star and control. The
single-pulse check in [anchor_results](anchor_results.py) withholds the
discovery visit and, separately, its entire sector. The alternative
[anchor_scan](anchor_scan.py) reselects the period after withholding the
discovery sector. [bls_partitions](bls_partitions.py) removes each sector
or season and redoes the whole period search, including width selection.
[bls_controls](bls_controls.py) provides selected full-grid rotation tests
at both signs. These experiments differ from phase tests at a fixed period.

## TIC 382302753 and the 181-day alternative

The original period stack selected a pulse phase at which the sampled
orbit misses the stellar disk. [Chord test](chord_test.py) fixes that
period and those conjunction times, takes the eccentricity, periastron
argument and epoch from the constrained Gaia fit and varies the chord
on both sides of 90°. The linear astrometric terms and photocenter mass
are conditional on that model. There are 69 along-scan transits and six
spectroscopic measurements in this test. [Chord field](chord_field.py)
compares eight opportunities on larger 13 × 13 detector stamps. S89
has a gap over the pulse. The 4.66 arcsec neighbor, the fitted sky and
the time-dependent field terms affect the height. Measurements on the
smaller stamps reuse the same exposures.

[Timing](chord_timing.py) changes the times at the two ends of the
sequence, interpolating the intermediate visits. It tests shifts up
to 0.30 and 0.75 days. Use the season exclusions and keep the local
grid separate from the original selection. The 316 predictions in
`chord_timing_future.csv` are alternative extrapolations at four future
epochs. None is on a planned detector for the adopted pointing model.
[Activity](chord_activity.py) uses the six sectors with coverage for
both trial durations. Estimate the covariance and optional variation
frequencies away from a 2.8-day interval. [Controls](chord_controls.py)
also refits the noise model at 24 comparison positions per sector.
Compare 4,095 resampled sets with both widths, all three noise models
and 10,201 timing combinations. This comparison conditions on the chosen
sectors, approximate period and stellar source. [The report](chord_report.py)
also checks other stars in the same exposures. A few sectors show
positive offsets away from the target.

## Independent timing fits and repeat tests on the same TESS data

[Predict epochs](predict_epochs.py) refits Gaia data alone after selecting
the 1,080 follow-up stars. The 6,464 predictions include both conjunctions,
free and central inclinations, 793 stars with at least nine valid velocities,
and stricter RV masks where applicable. Several predictions share the
same astrometric fit. The time labels of the raw astrometry and velocities
are converted to BTJD TDB. [Predicted flux](predicted_flux.py) uses a fixed
crossing duration and an alternative broadened by the propagated timing
uncertainty. Retain the sign in detector count units. Important coverage
decisions are explicit in the visits table, including exclusions for gaps,
low comparison counts or excessive phase dispersion.

[Clock ranks](clock_ranks.py) allows the epoch and period to vary jointly
in the Gaia covariance region. Consider the valid-velocity, central
solutions at the foreground node, or both nodes if unresolved, with a
central cost up to 16. Inflate the covariance by the larger of one and
the reduced chi-square. Use the local ellipse through three standard
deviations, with both the nominal and the narrower crossing width.
Compare each side separately relative to both pairs of reference intervals.
On 1,023 within-star rotations repeat the selection across clocks, widths,
series and nodes. [Transfer seasons](transfer_seasons.py) trains all these
choices without each observing season. Only the withheld data enter its
prediction score. The first-stage sample still depends on TESS.

For every one of the 938 stars with measurable rotations,
[rank_frames](rank_frames.py) records sector coverage for both signed
maxima. [rank_follow](rank_follow.py) compares the masked shape, correlated
noise and a Gaia fit at exactly those periods and conjunction times.
[rank_scene](rank_scene.py) repeats the image fits alone and together
with nearby DR4 sources. [arc_frames](arc_frames.py) also covers exposures
along the whole timing ellipse at either allowed node. The wider image
search requests 7,622 star-sector pairs from 10,004 possibilities.
The S111 pointing at TIC 72952677 on a CCD edge yielded no centered
TESS cutout. Its interior pointing gives all 5,470 exposure times,
quality flags and the same 9 × 9 flux pixels as the corresponding
part of the 11 × 11 coverage check. A cutout with a target outside
the PRF grid can still fail a spatial measurement.
[arc_rates](arc_rates.py) stores time-dependent backgrounds, projected
target rates and bright-source decompositions. Nine cutouts have a fixed
missing border at all accepted times. Retain the common rectangle of
measured pixels (at least five by five), evaluate the PRF on the original
grid and keep the same rectangle of that PRF without renormalization.
This recovers 47,138 exposures. Two pointings, TIC 170672295 in S4 and
TIC 149573659 in S63, fall outside the PRF grid. At those positions use
the separate `partial_epochs.csv.gz` aperture checks. No extrapolated
PRF enters the timing survey. In all, 7,620 of the 7,622 pairs supply
53,374,772 exposures after removing 101 for the S46 passage.

[Rank review](rank_review.py) checks each sign and its exact clock.
The `clock9` flag requires a verified fixed-period and fixed-epoch
fit with a Gaia cost of at most nine. `red_repeat` requires both the
masked and the correlated-noise measurements to have local S/N ≥ 3
and S/N ≥ 2 after dropping the largest visit. `red_sides` also requires
S/N ≥ 2 against both near and far flanks on either side. Among the 938
positive choices, 13 meet the first two criteria and four meet all three.
The latter four comprise three controls and TIC 22850671. This star has
a close neighbor and OpenOrbit flags. Its more crowded scene fit gives
S/N −1.67 and the withheld-season rank statistic is 0.13.
These checks are distinct from the six positive per-source tails at
or below 0.01 among the stars without an NSS solution. Page 9 of
`selection6.pdf` shows the latter subset and its eclipse diagnostics.

[arc_scan](arc_scan.py)
uses four detector components and repeats timing selection under 4,095
rotations. [arc_pairs](arc_pairs.py) projects the opposite signed template
out before remeasuring each signal. [arc_shapes](arc_shapes.py) checks
the local flanks, red noise and competing dimmings on the selected and
withheld times, with and without simultaneous field photometry.

## Pulse models for the image search

[lens_search](lens_search.py) compares exposures to simple chord profiles
at b = 0, 0.5 and 0.8 with a linear limb-darkening coefficient of 0.6.
The amplitude hypotheses use a dark point lens and a cold white dwarf
with occultation. [lens_curve](lens_curve.py) uses a white component,
an exponential time covariance and linear nuisance terms. It evaluates
the profile response over each exposure. The robust score uses a narrow
Gaussian with a 1% broad Cauchy contribution. In addition to the total
gain, test the smaller of total gain and √2 times the gain left after
removing the strongest visit. Subtract half the squared distance of the
clock from the Gaia prediction in its local covariance. Retain a separate
choice for each sign and each rule. The free amplitudes in the release
are diagnostics at those selected times.

[lens_forecast](lens_forecast.py) selects the repeat hypothesis without
one season at a time and then evaluates that period, phase, chord and
amplitude on the held data. The same offsets are used across hypotheses
and signs within a star. [lens_population](lens_population.py) compares
the largest scores across fixed source groups, with matched rotation
numbers and independent offsets between sources. The group test excludes
the four positive controls from its nonreference comparison. It leaves
the upstream source selection and image availability unchanged. Counts
in [lens_review](lens_review.py) are exploratory diagnostics. A baseline
pass requires the repeat, opposite-template, shoulder and orbital timing
checks. The amplitude cut accepts 0.33 to 3 times the predicted peak.
The final column also requires a repeatable withheld signal and both
local rotation fractions at most 0.05. Use the positive and negative
counts together. There is no catalog-wide discovery threshold.

## Detailed clock tests of TIC 274625582

The initial BLS review is preserved in `tic274625582.pdf`. Its ephemeris,
width and retained exposures differ from those of the follow-up
`followup_274625582.pdf`. The two results should be read together.
The dense timing search in [lead_grid](lead_grid.py) adds two independent
8,192-point Sobol disks and 11 chord choices. Keep the training clocks
of the omitted seasons separate. [lead_flips](lead_flips.py) uses every
sign combination on the 12 sectors and on the three represented
seasons. [lead_rotations](lead_rotations.py) uses a separate 45-second
evaluation grid with 16,383 rotation replicates, including training
and held prediction. The sign experiment conditions on symmetry, the
rotation experiment on approximate exchangeability in time. Neither
changes the upstream selection or supplies an independent confirmation.

[lead_dynamics](lead_dynamics.py) checks shared astrometric and velocity
orbits at the clocks from the image search. It uses a single luminous
primary for the orbit of the photocenter. [lead_binary](lead_binary.py)
solves the retarded positions, includes the opacity of the white dwarf
and integrates a limb-darkened finite source and the exposure time.
It treats the stellar and lens radii as model inputs and checks individual
perturbations. [lead_profile](lead_profile.py) fits one-hour bins including
the covariance between bins. [lead_rear](lead_rear.py) scans possible
secondary occultations over the eccentricity uncertainty in the timing
of the rear passage. A sum of negative heights at a selected rear phase
does not by itself identify an occultation.

[lead_blend](lead_blend.py) uses the Gaia observations only, with a free
clock and with the putative central transit clock imposed. Let B denote
the companion fraction of the total mass, and β the fraction of the
unresolved G flux supplied by the companion. Ignoring the small differential
light time, the angular orbital semimajor axis of the photocenter scales
as B − β. A single-lined velocity follows the primary (proportional to B).
The comparison cases use a weighted mean of the two velocities with
secondary weights β/2 and β. At equal weights the position and velocity
information becomes nearly degenerate. The code retards each component
before combining them, and profiles nuisance parameters at fixed β.
Negative β is used only to check the sign of a scale residual. The
crossings at Δχ² = 1, 4 and 9 are measured above the best nonnegative
value and have no calibrated confidence interpretation.

[lead_lines](lead_lines.py) looks for calcium lines that move in the
opposite direction to the primary. Use a separate cubic spline for the
common primary spectrum of each line and a local continuum for each
of the 28 usable Gaia RVS transits. The standard case also allows small
shifts and depth variations of the primary. Fit the secondary template
in the original wavelength bins, repeat at alternate velocity shifts
and split the exposures. Compare 21 time-block omissions. The common
amplitude is the fractional absorption relative to the combined continuum
at 854.444 nm. A 1% injection checks the linear response at a fixed clock.
These line depths cannot be equated to the G-band flux fraction.

[lead_location](lead_location.py) compares sky positions with the same
temporal precision operator as the pulse search. Compare displaced-time
injections and null each neighbor separately. [lead_products](lead_products.py)
tests the observed and training clocks on multiple reductions, including
common samples. [lead_detector](lead_detector.py) computes an off-event
regression and a median comparison against other stars on the detector.
The times in [lead_windows](lead_windows.py) are geocentric predictions,
with UTC and JST columns, generated for the alternative measurement
clocks. The range across clocks is a scheduling aid, without guaranteed
coverage or a formal probability. Compare the separate predictions
from the unconstrained Gaia solution.

[Lead recovery](lead_recovery.py) conditions on the same measurements
and error ellipse. For each of six proposed orbits add the response of
the finite-source pulse to the shifted, standardized scores at the
unshifted flux uncertainties. Profile the same detector columns and
use the covariance and scatter fixed before injection. Take the first
2,047 nonzero sets of shifts from the fine rotation test and reoptimize
the 16,897 clocks over 11 chords and both physical amplitude choices.
The reference for the strong subset is the measured positive repeat
score on the 45-second grid. Repeat the nominal injection and the
zero-injection experiment after subtracting the predicted pulse before
rotation. Check both zero-shift limits against the recorded maximum.
Calendar labels 60 and 63 correspond to cycles 88 and 91 on this time
origin. Subtract true center from fitted center. Errors in the tables
are in barycentric hours, before converting to a site clock. The tails
in the table describe recovery under those assumptions. They exclude
changes to the Gaia solution, angular blending, selection of the star
and future observational effects.

### Resolved ZTF test near TIC 274625582

[Neighbor frames](neighbor_frames.py) uses the
[IRSA science-image service](https://irsa.ipac.caltech.edu/docs/program_interface/ztf_metadata.html).
The bright primary saturates in these exposures. Test the Gaia stars
8.33 and 11.15 arcseconds away, especially the northern one. The TESS
images do not fully separate them. Check all 4,471 images in the archived
metadata response against both fixed clocks. Use the UTC midpoint plus
the barycentric correction at the Palomar site. The images include epochs
without released light-curve points. Take the union of both windows and
match each of the resulting 35 exposures to eight different off-event
nights within 200 days at the same field, filter, quadrant and exposure
time. Rank by date, airmass, seeing and limiting magnitude. The 280
matches use 216 distinct comparison images. The reference time must
differ by more than one day and avoid either model's pulses by 0.8 days.

[Neighbor PSF](neighbor_psf.py) fits an elliptical, pixel-integrated
Moffat profile and a common small translation using field stars and the
propagated Gaia coordinates. In the halo of the saturated source, fit
at the catalog position of each possible emitter. Mask saturated pixels
and the primary column. Compare the curved sky plus radial term with
the sky alone, two mask changes, two additional translation derivatives,
and a separate zero-point calibration. Keep rejected images in the
observation table. A phase change of the detector grid, the saturated
trail and chromatic systematics can still affect these measurements.

[Lead neighbor](lead_neighbor.py) compares each calibrated count rate to
the mean of its matched controls and normalizes to the median off-event
count rate. Use at least four measured controls. Fit the change using the
TESS clock and shape with the ZTF exposure duration. Give each science
night unit base weight across its exposures. Separate the two filters.
Propagate the fixed-weight formal errors with the shared measurements
combined first. Also omit whole nights in the signal sample and then in
the reference sample, recomputing the matched means. Hold the calibration
and overall flux scale fixed. Compare the results of these two uncertainty
calculations with resampling of the comparison nights.

[Lead resolve](lead_resolve.py) injects the fractional pulse implied by
the Gaia RP flux ratio under an assumed common shape and color. Include
PSF widths differing by 10%, displacements by 0.2 pixel and shifted
comparison stars from each image. For 16,383 trials per star, filter and
clock, assign a single random priority to each comparison night and use
the top-priority observation in each matched set in place of the exposure
under test. Compare it with the remaining matched nights. This preserves
the overlap in the comparison sets. The trials describe the dispersion
of template measurements in these samples. They do not calibrate the
survey significance. The color, amplitude and stability of an unrelated
variable star are unknown. The saturated primary has no direct ground
measurement here.

## Follow-up selected by coverage among sources lacking NSS

A pulse-triggered target list can miss low-amplitude events. For a separate
check we used [opportunity_input](opportunity_input.py) on the 9,920 stars
that lack an NSS solution under the table checks above. We required at least
one of the sampled OpenOrbit orbits and node choices to have two or more
observed conjunctions and a quadrature S/N of at least six for the predicted
box height (`window_repeat6_draws` > 0). This criterion uses observed scatter
and gaps. It does not use the sign of the measured pulse. It favors well
sampled stars and includes some optimistic height predictions from poor
orbits. The criterion is an exploratory choice. It does not imply a detection
or give a completeness limit.

The 632 targets include 133 in the earlier Gaia epoch follow-up and 499
additional targets. All belong to the original survey. The same four
reference stars accompany them. [opportunity_epochs](opportunity_epochs.py)
determines Gaia-only timings for the 636 stars, with the two velocity masks.
[opportunity_flux](opportunity_flux.py) and
[opportunity_ranks](opportunity_ranks.py) repeat the original timing and
four-flank tests. We keep the overlapping targets for an exact comparison
of the predictions, fixed-time photometry, ranks and sampled maxima.

[opportunity_lens](opportunity_lens.py) uses the same six pulse shapes and
scales as the native image search, when positive. Use the binned direct
series for previously measured sectors, retaining the supplied or recovered
photometry in the others. Fit an offset, a quadratic trend, levels across
supported gaps, and exponential plus white noise. We do not optimize the
choice of product in this test. The integration time is approximated by the
search cadence. Multiple samples at one timestamp are averaged.

[opportunity_images](opportunity_images.py) collects 5,172 sectors with
photometry before imposing a successful Gaia fit. Reuse the detector images
and the Gaia fields wherever possible. [opportunity_rates](opportunity_rates.py)
calculates projected and simultaneous field rates at the original exposures.
[opportunity_native](opportunity_native.py) searches the permitted Gaia
timing region again, without requiring a successful binned search.
[opportunity_forecast](opportunity_forecast.py) predicts the events in
each omitted season from a training fit that excludes that season.
[opportunity_orbits](opportunity_orbits.py) constrains the Gaia fit to
each signed repeat solution and [opportunity_shapes](opportunity_shapes.py)
tests the two projections, four flanks and opposing signals.

[opportunity_population](opportunity_population.py) forms the distribution
of the largest signed and two-sided scores over the entire nonreference
sample, its two disjoint overlap groups, and its zero-flag subset. This is
done for ranks, binned physical pulses and four measures of the native
image search. Within one test use the same draw index across stars,
with distinct sector shifts for each star. Comparisons at withheld times
need at least two seasons with predicted visits. The samples and searches
overlap. The rotations condition on the observed times, errors, stellar
estimates and archived data products.

[opportunity_review](opportunity_review.py) preserves both signs per star
and the same three-visit filter as the other image search. For a separate
long-period check, require two measured visits, an acceptable fixed-clock
Gaia fit (Δχ² ≤ 9), a signed total S/N ≥ 3.5 and at least 2 after dropping
the strongest visit or its sector. The scale check also requires a local
rotation fraction ≤ 0.05 and a signed height 0.33–3 times the physical
template. The stricter comparison further requires both flanks, stability
under projection of the opposite signal, no dominant reverse signal and
a simultaneous field S/N of at least two. The `shared` field requires every
selected native time to match a binned pulse within half the mean duration.
The two series often share the same images. None of these checks assigns
a new SLB identification.

## Searching the sampled orbits without a pulse trigger

[draw_search](draw_search.py) uses the original orbit samples of 7,478
stars without an NSS solution, each with TESS coverage and a positive
compact-lens prediction for at least one draw. A draw can admit a white
dwarf and a dark point lens. Keep both when applicable. Of these stars,
632 have a strong original repeat opportunity, 2,801 a weaker repeat,
3,175 only one window and 870 no window under the original box test.
Include the four controls as a separate group. There is no minimum
predicted S/N for this test. Use the same binned time series and data
product choice as in [opportunity_lens](opportunity_lens.py).

[draw_kernel](draw_kernel.py) uses the physical height and limb factor at
the sampled impact parameter. To share filters, round the width to the
nearest logarithmic step on 0.2 d × 1.2ⁿ and use b = 0.5 for the search
shape. Require both durations below 0.12 P and a filter width of at least
1.5 cadences. Count a cycle at most once. At the winning period and
epoch, remeasure the response using the sampled duration and chord,
including losses of coverage. The two signs use the same rotations.
[draw_peaks](draw_peaks.cpp) evaluates the sum of robust log likelihood
gains and the smaller of this sum and √2 times the sum remaining after
omitting the strongest visit. The latter statistic needs two or more
covered cycles. Repeat the maximization over clocks on 4,095 rotations.

[dense_grid](dense_grid.py) resamples 65,536 orbital realizations per star,
including stars with no crossing in the original set. The 9,772 nonreference
stars have TESS coverage and FLAME scales. The other 23 with photometry but
no usable pair of FLAME inputs remain in the main survey. Keep models with
a nominal quadrature S/N ≥ 3 on the unperturbed sector noise. As in the
previous test, use the actual gaps, both nodes and both permitted compact
models. [dense_search](dense_search.py) adds a free-height repeated score
with the signed significance of a visit clipped at ±7. Use 1,023 rotations
and the same set of shifts for all scores at a given source.

[gravity_grid](gravity_grid.py) covers the other 23 stars and their 125
sectors. It also processes the four references. Use a solar filter and
eight masses from 0.5 through 64 solar masses in factors of two. For each
of the eight, set the radius from the OpenOrbit surface gravity with
R² = GM/g. Use identical orbital draws at all nine scales for each source.
These are trial durations and heights. Stellar evolution, the reported
temperature and a population prior can make some scales very implausible.
Keep every positive, width-compatible, covered pulse model at any nominal
S/N. Re-optimize across the nine scales and the timing grid for each of
4,095 shifts. Exclude references when combining maxima across sources.
Use `scale` in `gravity_scales` for the template name. In
`gravity_winners` that column records the height cut below, as in the
other tests. Read the mass, radius and gravity directly, or use integer
division of `draw` by twice the star's `draws` to select the template
index (0 for solar, 1 to 8 in order of mass). The per-scale index
including the choice of node is `draw_origin`.

[draw_review](draw_review.py) and [dense_review](dense_review.py) use the
same cuts on a complete set of exact profile measurements. Require
S/N ≥ 4 and a within-star rotation fraction ≤ 0.01 for total gain, or
S/N ≥ 3.5 and fraction ≤ 0.05 for repeated scores. Require positive
score and exact gain, signed height between 0.33 and 3 times expectation,
both pairs of flanks at ≥ 1 and both local signed means at ≥ 2.
For repeats require S/N ≥ 2 both without the largest visit and without
its sector. Keep the alternative shape-only test without the physical
scale condition. For either sign, a local fraction uses the count at or
above the observed score plus one divided by rotations plus one. A family
fraction uses the maximum across the relevant nonreference sources on
each rotation. These comparisons condition on the targets, tests and
photometry in the corresponding table.

[draw_injections](draw_injections.py) selects 192 targets per stratum
from the two repeat groups and the one-window group. Generate independent
orbital samples and find a covered pulse at random without inspecting
the measured sign. A total of 550 targets permit injections. Add 0, 0.5,
1 and 2 times the nominal signal and re-estimate the noise and the maxima
using 1,023 rotations. Require one-to-one time matches within half the
injected width for ≥ 80% of each set of visits. Distinguish alignment
from recovery with a positive score and the appropriate local fraction
cut. [draw_efficiency](draw_efficiency.py) estimates the available
information at the injected time and checks grid alignment without
ranking the data. [dense_injections](dense_injections.py) uses the same
simulations to compare the two grids.

## Additional white dwarf search

[wd_panel](wd_panel.py) selects 278 sources with zero OpenOrbit flags and
a repeated white dwarf prediction of nominal S/N ≥ 6 in the denser grid.
No measured pulse or observed sign is required. Of these, 111 met the
earlier opportunity criterion and 167 did not. Include the four references.
The 282 stars have 3,140 sectors. The three routes in
[wd_follow](wd_follow.py) reuse measurements by DR4 ID from the coverage
sample (115 stars including controls), the signed pulse sample (7) and the
additional observations (160).

[wd_grid](wd_grid.py) keeps repeated white dwarf models from the 65,536
draws. Generate further independent batches of the same size until there
are ≥ 2,048 repeat models with nominal S/N ≥ 3 and ≥ 128 with S/N ≥ 6,
or 256 batches have been added. Keep at most 4,096 new models per star,
giving the strong ones priority. Of 282 stars, 233 reach both targets.
[wd_scan](wd_scan.py) tests both signs with the fixed and free-height
repeat rules. The distribution over models is a computational choice
for finding pulses. It cannot be interpreted as a posterior.

[wd_injections](wd_injections.py) uses a new seed to draw one covered
positive white dwarf model for each of the 278 nonreference stars,
requiring two or more visits and S/N ≥ 6 both on the filter grid and
with the continuous-time template. Search up to four batches with
up to 32 proposed injections per batch. Record all 26 failures to
find such an injection. [wd_recovery](wd_recovery.py) and the synthetic
branch of the adaptive search compare the same 252 signals at nominal
amplitude. Count time alignment, a matched positive trigger, and a
matched trigger passing all reading cuts separately. If the unmodified
measurements already produce a matched trigger, exclude that case
from the corresponding denominator. The tests condition on the
observability of each injected profile and on the selected noise samples.
They do not measure the completeness of the full survey.

The second route fits the Gaia epoch data without proposing a time from
the WD maxima. Repeat the signed native-image search, seasonal predictions
and profile tests of the opportunity set on all 282 stars. Keep the
measurements separate from the grid tests. The `wd_review` timing
comparisons track the exact alignment to the sampled maxima.

## Follow-up of individual sampled times

[pulse_panel](pulse_panel.py) selects both signs for follow-up if either
passed the reading cuts. Also follow the free-height cases with good
flags, the shape-only cuts, S/N ≥ 4.5 and at most two larger rotations.
Retain the ordinary repeat winners of both grids at these sources.
[wd_clocks](wd_clocks.py) keeps both signs for each WD repeat rule across
all 282 sources. Combine identical signed draws within a grid, retaining
every link to the score that selected it. The two sets have 197 and
862 signed clocks respectively, 1,059 tests at 309 distinct stars.
The 84 primary choices include 24 on the controls. A repeated draw
between the WD-only grid and the earlier dense grid can appear twice.

- [pulse_profiles](pulse_profiles.py) keeps the sampled period, phase,
  width and impact. Use the exact exposures, including extra visits.
  Keep the measurements using a single target template and the
  simultaneous field fits. Estimate local Matérn baselines and two
  pairs of flank contrasts as sensitivity checks. The 4,095 rotations
  here condition on the selected clock, unlike rotations of the full
  search. [aligned_orbits](aligned_orbits.py) measures the cost of forcing
  these times in the Gaia fits and checks nested fit order.

  Use `aligned_orbits.csv` and `aligned_ca_orbits.csv.gz` in place of the
  historical `pulse_orbits.csv` and `pulse_ca_orbits.csv.gz` in this panel.
  The original single-event branch fixed a phase origin instead of the
  actual observing time when varying the period. The two constraints are
  equivalent only at a fixed period. The corrected run fits all 197 tests.
  It verifies every stored epoch against its individual cycle, reproduces
  the 190 repeated solutions and changes seven signed single-epoch tests
  on four stars, listed in `alignment_changes.csv`. None is a reference.
  [aligned_spectra](aligned_spectra.py) recomputes the corresponding
  calcium measurements, preserving the original fits separately. The WD
  grid has its own files. For a single epoch the later fits use the
  measured center directly or set the cycle to zero.
- [pulse_location](pulse_location.py) uses the same filters on the
  native pixel images as on the target. Compare the peak on a ±42″
  grid at 3″ spacing with 2,047 off-time injections. Project out each
  usable neighbor separately and repeat with an alternative local sky.
  The inferred position precision is conditional on the clock, the
  signal scale and the field model. A peak near the target can still
  be consistent with a close neighbor.
- [pulse_motion](pulse_motion.py) tests all measured, retained positive
  primary visits outside the reference set, plus the twelve visits
  of the dense joint orbit for TIC 274625582. Apply the same serial
  JPL and TESS-centered Horizons procedure as above. Here the ranking
  column `profile_snr` uses the measured pulse shape. The earlier box
  statistic `pc4_snr` is empty. Keep overlapping time hypotheses in
  the per-clock data and group them in the motion totals.
- Compare Gaia photometry at every sampled time. Apply the ZTF and
  calcium tests at the 43 initial and 22 WD follow-up stars. Preserve
  unavailable or unmeasured timing windows. [pulse_review](pulse_review.py)
  joins the results by exact identifier. The image repeat check requires
  three measurements, S/N ≥ 3, and S/N ≥ 2 both without the strongest
  visit and without its sector. The stable subset also requires a local
  Matérn repeat, both pairs of flanks at ≥ 1 and a converged timing
  penalty Δχ² ≤ 9. The scaled subset adds the 0.33 to 3 height range.
  Count the simultaneous field test, localization and other surveys
  separately. Read both signs, the earlier search fractions and the
  original clocks before interpreting any of these conditional checks.

[Pulse calendar](pulse_calendar.py) keeps all 25 positive nonreference
sampling choices (23 stars), including cases with contrary evidence.
It also includes positive Gaia-based opportunity and WD choices at
the physical scale, two-visit scale or held-season diagnostic screen.
Passing the last screen alone does not establish successful prediction.
These include 22 links to additional clocks. Combine rows of
the same star only at exactly matching period, center and width.
Link overlapping contact intervals separately with `window_group`.
For every center in S112–134 list both geocentric UTC and JST, using
the star's barycentric light-time correction. The planning flag uses
the uncorrected detector projection. The interior flag requires the
same camera and CCD with annual aberration, margins of at least
4.5 pixels and 2 days beyond either contact to a sector boundary.
Use the windows to plan checks of those specific clocks. They do not
contain timing uncertainty, interrupted coverage or later schedule
changes. See also the detailed separate windows for TIC 274625582.

## Additional Gaia, field-star and ground-based evidence

[Gaia light](gaia_light.py) retrieves the public DR4
[epoch photometry](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_photometry/ssec_dm_epoch_photometry.html)
for 1,364 selected stars. It uses the measured times of each G, BP and RP
observation and keeps the transit identifiers. [Gaia windows](gaia_windows.py)
adds the exact clocks from the timing and image searches. Several input
analyses can point to one clock or transit. An epoch in a window is a
coverage observation. The amplitude and the alternate quality masks
must also be checked. [Resolved light](resolved_light.py) tests Gaia
transits for the closest and optically brightest neighbors in selected
fields. A comparison without a visit during the predicted pulse has
no power to localize the event. The ZTF comparison in
[more_ground](more_ground.py) and [arc_ground](arc_ground.py) retains
the source position, observation times, comparison stars and missing fields.

[Coverage light](coverage_light.py) extends the Gaia tests to the
636 sources in the coverage-selected TESS check and 23 more with no
FLAME mass and radius. Of these 659, 157 have entries in the initial
archive, 110 in the additional one and 392 require new measurements.
Match by the integer DR4 ID before reading any transit.
[Coverage windows](coverage_windows.py) collects eligible central
predictions from the Gaia fit with valid velocities, both signs of the
TESS timing, lens and image peaks and the gravity template peaks.
Retain a link to every originating record, including shared clocks.
Test all three bands and both Gaia quality masks. Unobserved phases
remain in the denominator of proposed times.

[Gaia phase](gaia_phase.py) then joins the initial, extended, sampled
and coverage checks on star, period, center and width. Separate rise,
dip and Gaia-only proposals at the same clock. For G, collapse transits
within 60 seconds of the first time in each group. Use the median flux,
epoch and uncertainty in a group, preserving all its transit IDs. Repeat
for the basic mask, strict mask and strict mask with BTJD ≥ 0. The last
is a sensitivity check on the early data. It is a time cut chosen for
this analysis. The [DR4 calibration notes](https://gea.esac.esa.int/archive/documentation/GDR4/Data_processing/chap_cu5pho/cu5pho_sec_photProc/cu5pho_ssec_photCal.html)
describe limitations of formal photometric errors.

Require at least ten retained epochs. Subtract the full median, use
the larger of the quoted error and the scaled median absolute deviation
and clip at ±7. Average the standardized deviations inside each orbital
visit. At least two visits must contribute. Score each direction using
the smaller of the signed sum divided by the square root of the number
of visits and the analogous score after dropping the strongest visit
multiplied by √2. The reported ppm mean gives one vote per visit
without clipping. The single-clock comparison integrates the lengths
of all phase intervals allowing two or more visits. The matched version
requires as many visits as the recorded clock.

For the star and sample comparisons, apply the same shifted fraction
of a period to all clocks of a star on each of 4,095 trials. Use
independent shifts between stars, preserve unobserved phases, separate
the four references and recompute maxima at every trial. The usual
tail includes empty trials. `supported_tail` omits shifts with no
eligible clock for that star. A large flux residual at one assumed
ephemeris alone gives no measure of the significance of a discovery.
These tests reuse data and rely on phase exchangeability.
[The audit](check_phase.py) checks the deduplication, events, scores
and sample comparisons against the recorded shifts and measurements.

[Gaia RVS](gaia_rvs.py) reads public
[DR4 transit spectra](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_spectrum.html).
The [line model](rvs_score.py) uses the calcium triplet at 850.035,
854.444 and 866.452 nm in vacuum, on the provided 846–870 nm grid.
Fit the continuum per line and epoch, then compare a common absorption
template at the predicted velocity, the reversed sign and zero amplitude.
Allow an adjustable velocity amplitude as a separate diagnostic.
[ca_spectra](ca_spectra.py) and [arc_spectra](arc_spectra.py) evaluate
the triplet coherently on the actual timestamps. The signed semi-amplitude
is relative to the chosen clock and foreground node. At large speeds
the velocity grid can truncate a search. A low-velocity probe at that
phase is labeled separately. Resample whole time groups, check the
time and line splits, and separate uncertain or contaminated spectra.
An absence of absorption at a predicted shift is inconclusive if the
target has little usable absorption. Gaia's released velocities can use
these spectra too. The two tests cannot be counted as separate data.

[RVS templates](rvs_templates.py) uses measured spectra of TIC 272090787,
382044802 and 274625582 to test the four controls, the three initially
deferred cases and TIC 382302753. For each template, shift the clean
transits into the rest frame of its free Gaia solution and combine them
with robust rejection. Always exclude the target's own template.
Fit a shared line scale and a quadratic continuum in each interval and
transit, using one weight per transit. Evaluate both nodes and the
stationary case with the same ±170 km/s range around the catalogue
velocity. Also allow K between −130 and +130 km/s. Increase the
sensitivity checks by removing regions within 1.05 nm of each Ca line
and by tightening the transit mask. The band excludes the 862 nm
diffuse interstellar band. For the controls, the central comparison
uses the coherent pulse times. Check 2,047 resamples of whole groups
separated by more than two days, fitting an independent velocity offset
for each hypothesis and resample. A strong match to the mean spectrum
can coexist with poor information on velocity changes. Compare the
direction and constant-velocity scores. The results share observations
with the triplet test and Gaia velocities.

[beam_fit](beam_fit.py) compares the phase-dependent velocity signal
against broad-band G/BP/RP and ZTF photometry. It uses a Planck spectrum,
the stellar temperature and the [SVO profiles](https://svo2.cab.inta-csic.es/theory/fps/)
for a reference beaming factor. No companion spectrum, extinction or
atmosphere fit is inferred. The alternative fits include tidal, seasonal
and scan-dependent nuisance terms when available. Multiple observations
from one day are grouped in the uncertainty check.

## Archival radial velocity checks

[External visits](external_visits.py) uses an 8 arcsec search around 54
distinct stars with a primary test of either sign and seven individually
reviewed systems. The five VizieR tables cover [LAMOST DR11](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=V/162),
[APOGEE DR17](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=III/286/allvis)
and [RAVE DR6](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=III/283/ravedr6).
They include duplicates and neighboring stars. The public
[LAMOST DR12 release](https://www.lamost.org/data) supplies the LRS and
MRS spectra and exposure headers. [External times](external_times.py)
combines the two MRS arms and counts the coadd once. It uses matching Gaia
IDs within 3 arcsec and 0.25 mag for LAMOST and a positional limit of
1.2 arcsec for the two other instruments. The nominal epochs use UTC
and the geocentric barycentric correction for photon arrival times.
The tables preserve alternate epochs where the headers disagree and
flag the cases with fiber, velocity, arm timing or other quality issues.
The 24 associated visits include 13 passing the filters, on seven stars.
The five input tables and the DR12 spectra sample the same sky. DR11 and
DR12 rows describing the same visit count once.

[GALAH](external_galah.py) searches all 74,620 positions against the
[DR4 allspec release](https://www.galah-survey.org/dr4/the_catalogues/).
Keep a conservative identity match across Gaia releases within 3 arcsec,
a single reported component, a finite velocity and positive uncertainty,
and the four zero flags described by the [survey](https://www.galah-survey.org/dr4/overview/).
The cross-release ID filter can miss stars. For this table use the
tabulated MJD as UTC and vary it by an hour in either direction for
sensitivity. These time limits are approximate. Among the 3,955
associated stars, 2,147 have at least one usable spectrum, including
173 without a matched NSS solution. GALAH covers three of the 61
individually selected targets. Only TIC 382044802 passes all four flags.
The spectra of the four references can overlap those used in earlier work.

[External LRS](external_lrs.py) registers each repeated low-resolution
pair using the logarithmic vacuum wavelengths in the released spectra.
Average normalized correlations computed in both interpolation directions
within wavelength bands, then average over the retained bands on the
common grid from −360 to +360 km/s. Check the sign with shifts of
±125 km/s, omit individual bands and resample whole bands 4,096 times.
The resulting interval describes internal variation. It omits calibration
errors, possible template bias and the visit-level warnings.
[Sampled velocities](external_nodes.py) reconstructs the same draws with
both choices of the foreground node and checks the direction and size
of changes for same-instrument pairs. It includes clean pairs for GALAH
and retains flags for the smaller panel. The two positive clocks of
TIC 35203957 predict changes of −90.6 and −103.9 km/s under the dark
companion hypothesis. The two LRS spectra give +8.8 km/s by registration
and +4.7 km/s from their catalog values. One uses a pipeline redshift
and the other has discrepant time headers. These issues limit the
inference. No measured velocity entered the original sampled-clock cuts.

[External velocity](external_velocity.py) tests free and constrained Gaia
fits at the public observation epochs. The absolute predictions require
a fitted systemic velocity. Relative predictions from astrometry use
the photocenter as the primary orbit, with the reversed direction
available for comparisons of velocity differences. The TIC 274625582
shared fit includes light travel time. The only LAMOST LRS visit has
fiber mask 64 and cannot distinguish those ephemerides. Preserve the
recorded warning when inspecting the prediction. All velocity differences
are later minus earlier. Pairs sharing an observation and models fitted
to the same Gaia data are dependent. The quoted velocity errors omit any
extra systematic floor and uncertainty in the fitted orbital elements.
[Independent checks](check_external.py) include a bisection solution for
the anomalies, the visit counts, velocity signs and registration maxima.

## Reproduction

Use the repository root and Python 3.12. The pinned environment and exact
commands for the released trials belong to [MCEG](../../../mceg/evidence/20261223/selection6/README.md).
The trial store, orbit arrays, MAST products, previous survey ledgers and
reference light curves are local. A source checkout alone cannot recreate
the survey offline. Use a fresh working copy for a new reduction. Reusing
the dated workspace resumes checkpoints and can overwrite derived tables.

The following order is serial for clarity. `context` switches output paths
in a fresh Python process. The acquisition and downstream checks can overlap
using the saved source and sector records. `pilot prefetch` only warms the
cache. The survey does its own completeness checks. Restore the pilot star
list from the trial store when TAP splits differ from the original batches.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_selection6() { .venv/bin/python -u -m "scripts.search.selection6.$1" "${@:2}"; }
run_selection6 release
run_selection6 fetch
run_selection6 pilot targets
run_selection6 control
out=results/selection6_search_20261223
g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra scripts/search/selection6/local_snr.cpp -o "$out/local_snr.so"
run_selection6 fast
run_selection6 prepare --workers 12
run_selection6 flags
run_selection6 other_nss
run_selection6 context extra
run_selection6 context extra_targets --workers 8
run_selection6 context flags
run_selection6 context other_nss
run_selection6 bh_only
run_selection6 roster
run_selection6 history
run_selection6 survey --workers 18 --passes 3
run_selection6 context survey --workers 12 --passes 3
run_selection6 diagnose --watch --workers 4
run_selection6 context diagnose --watch --workers 3
run_selection6 review --watch --workers 3
run_selection6 context review --watch --workers 2
run_selection6 follow --watch --workers 2
run_selection6 context follow --watch --workers 1
run_selection6 audit --watch --workers 2
run_selection6 windows --watch --workers 2
run_selection6 window_rv --watch --workers 2
run_selection6 recurrence --watch --workers 2
run_selection6 camera --watch --workers 2
run_selection6 pixels --watch --workers 3
run_selection6 injections --watch --workers 2 --limit 120
g++ -std=c++17 -O3 -Wall -Wextra -fPIC -shared scripts/search/selection6/coherent.cpp -o "$out/coherent.so"
run_selection6 coherent --workers 3 --watch
run_selection6 coherent_review --workers 3
run_selection6 weak_singles --workers 3
run_selection6 ccd --workers 4
run_selection6 delivery
run_selection6 prior_events
run_selection6 opposition --workers 3
run_selection6 flanks --workers 3
```

[prior_events](prior_events.py) compares positive triggers on the same DR4/TIC
pair. Single events must be in the same sector within half of the wider
duration. For earlier periodic triggers, a new BLS, stack or orbital-window
trigger must agree in period within 1% and meet the same time tolerance
at both reported reference epochs. Preserve all associations, including
multiple detections of one feature. The closest association is ordered by
the time difference in units of that tolerance. The old screening results
are from the primary trigger tables, with reviewed or labeled subsets.
Alternative orbital fits are not separate positives. Selection 1 contributes
single triggers only. A blank historical label is not a physical rejection.
No classification or detection status is inherited across the surveys.

[baseline_checks](baseline_checks.py) applies the same moving-object test to
(348750) using a TESS-centered JPL search. Its separate sensitivity checks
change the local baseline at fixed times. For TIC 45636452 exclude the
interval from −0.18 to −0.056 days because it contains a deep dip. For
TIC 37533378 fit only data after the Sector 62 gap. The new fits have
separate shifted-time errors. Both masks followed inspection. Neither
sensitivity test changes the survey scores.

For TIC 274625582, after the trial-specific image, Gaia and variant steps,
use the commands below.

```bash
run_selection6 clock_scan 1419782601691058304 --draws 4000 --nrad 28
run_selection6 season_test --draws 4000
run_selection6 paired
run_selection6 season_recovery
run_selection6 lead
```

The individual checks use additional Gaia epoch downloads, fields and
cutouts. See the input digests, commands and parent records of those trials.
Run `run_selection6 edge_checks --fetch` and `run_selection6 edge_checks` for the clipped fields.
Run `run_selection6 epoch_checks` once the targeted Gaia and PRF trials are complete.
Run `run_selection6 apertures --workers 2` after the image tests and the targeted
single-event check of TIC 405029985.
Run `run_selection6 revisited` after obtaining the JPL and PRF measurements for S1-0027 and S5-0182.
Follow the arguments in the weak check, waveform, coherent orbit and
variability records. Rebuild the
dispositions and atlas after the targeted review. Generate the overview
with `run_selection6 overview` using the IPAexGothic typeface. Run `run_selection6 validate`
to compare the source, sector and event keys, weighted visits, control
outcomes, injection results, reviewer notes and figure inputs independently.
[nss_subset](nss_subset.py) produces the separate list of targets absent from
all checked DR4 NSS solution tables. Use `run_selection6 nss_subset` after
the atlas, weak and coherent tables and before validation. The two axes
of `nss_breakdown.csv` are disjoint apart from the marginal totals labeled
`all`. In `nss_missing.csv` the event IDs, decisions, origins and atlas pages
are space-separated in matched order. `weak_up` and `weak_down` point to
the separate lower-threshold table. A blank `coherent_inspect` means no
entry in the weighted follow-up table. Opportunity bins prioritize usable
photometry, then FLAME stellar scales, then the maximum number of distinct
covered conjunctions on any *one* positive orbital draw, capped at two.
This is an optimistic window test, not an inferred number of real pulses.
A measured signal can be present even if a predicted crossing was missed.

### Additional samples and checks

The trial records specify the arguments for the individual follow-ups.
Run `repeat_images` and `repeat_orbits` after staging the matching fields
and Gaia epoch products. `epoch_bundles` verifies the archived DataLink
extractions and `orbit_refine` retains the earlier fits in a separate table.
Follow these with `dip_masks`, `continuum`, `deep_eclipses`, `dip_ephemeris`
and `focal`. Run `flux_scale main` after completing `single_images`.
For the spacecraft checks stage the queries sequentially, reuse the saved
responses and use the measured-visit records in the trial store.
Use `swept` after `repeat_objects` and the additional single and long
checks, then `swept_tracks` and `moving_report`. The local
`--approximate` plots are previews and do not replace Horizons positions.

1. Use `faint_context faint_targets`, `faint_context flags`,
   `faint_context other_nss` and `faint_context faint_audit roster`.
   Use `bright_boundary` and `boundaries` before `edge_context edge_targets`,
   then repeat the flags and roster steps with the boundary context.
   Install the same compiled kernels in each batch directory.
2. For each extension run `survey`, `diagnose`, `review` and `follow`
   in its context. In the faint context run `faint_audit` with
   `sectors` and `windows`, then `faint_checks` with `images`, `window_rv`,
   `recurrence`, `comparison` and `injections`. In the boundary context
   the equivalent commands use `edge_audit`. Apply `faint_scores` and
   `edge_scores` directly with `coherent`, `coherent_review`,
   `weak_singles` and `ccd`. Build `faint_context faint_catalog`
   and `edge_context edge_catalog`. Each context runs in its own process.
3. Stage the extra epoch series with `faint_epochs` using the sample
   argument even for the boundary extension. Retain all unavailable
   requests and verify the split responses against the individual
   series. Use `faint_repeats` or `edge_repeats` for profiles, images
   and orbits. The extension wrappers also run directly, with the
   sample argument where required. They handle the dip masks, local
   continuum, deep eclipses, single events, fields and known moving
   sources. Run `flux_scale` for each. The extra checks use
   `faint_positions`, `short_single` and `short_report`.
4. Add the extracted TESS-Point module to PYTHONPATH for `footprint`
   and the original and boundary field tests. Match the file digests
   recorded in the pointing trial. Run the sector checks before
   `field_series`, then combine the recovered coverage in `field_search`
   after the catalog step. The boundary wrapper is `edge_field`.
   The final combined tables use `census` and `repeat_support`.
   Fresh online observations can change the target ledger and
   invalidate fixed counts, comparisons and specific event selections.

### Reproducing the detector and timing follow-ups

The [trial index](../../../mceg/evidence/20261223/selection6/trials.json)
gives the precise command via each entry's `directory/start.json`.
Use that record for worker counts, masks, seeds, local readers, input
digests and compiled kernels. Each retained run uses the command in its
own start record. The brief order below supplements the earlier steps.

- Prepare the sector levels, alternative filters, inverted-aperture,
  control and moving-source checks. After `detector_series` use
  `detector_search`, `direct_images` and the sector opportunity checks.
  Load the orbital period tables and preliminary RVS elements before
  the LIA search. Stage all additional stamps, field sources and Gaia
  epoch bundles before the direct, long-period and preliminary-orbit
  fits. Use the staged observations for every follow-up.
- Run `profile_follow` and `red_checks` with the relevant stage arguments.
  Follow the discovery-sector, seasonal, scene and coeval checks with
  `follow_review`. For each of `initial`, `expanded` and `lia`, run
  `direct_objects` followed by `direct_tracks`. Precede each step with
  its acquisition mode (`--fetch` or `--download`) when the recorded data
  are missing. Run the JPL queries serially. Include the sampled
  orbits below and the [TESS peak pairs](ARCHIVE.md) as the fourth and
  fifth sets of windows in `track_review`.
- Prepare the additional 13 × 13 full-frame cutouts with `chord_frames`.
  Run `chord_test`, `chord_field`, `chord_timing`, `chord_activity`
  and `chord_controls` for TIC 382302753. The figure in `chord_report`
  also requires the contemporaneous detector comparisons.
- Use `predict_epochs`, `predicted_flux`, `clock_ranks` and
  `transfer_seasons`. Before `arc_frames --fetch`, restore the S111
  edge stamp with `arc_frames --margin`. Check both the full `rank_frames` set and the wider `arc_frames`
  set with `--check`. Reconcile `rank_follow` at both signs, `rank_scene`,
  `rank_review` and `partial_frames`. Store `arc_rates`, then run the arc
  and physical searches with their paired, profile, prediction and
  orbit tests. `lens_population` precedes `lens_review`.
- For the additional sample, run `opportunity_input --fetch` and then
  `opportunity_input`, `opportunity_epochs`, `opportunity_flux`,
  `opportunity_ranks` and `opportunity_lens`. Use `opportunity_images`
  with `--fields` and `--fetch` before the unqualified image inventory.
  For fields still unavailable after synchronous queries,
  `queued_fields opportunity` submits the same cones to the ESA
  archive queue, one at a time. Use `queued_fields pulse` or
  `queued_fields wd` for the other populations when needed. Retain the
  full 180 arcsec region even in crowded fields. If a 30,000-row query
  truncated the field, keep the incomplete response separate and fetch
  it again with the 200,000-row limit.
  Then run `opportunity_rates`, `opportunity_native`, `opportunity_forecast`,
  `opportunity_shapes`, `opportunity_orbits`, `opportunity_population`
  and `opportunity_review`. [Check the overlap](check_opportunity.py)
  alongside the independent Gaia, rotation and image checks.
- The detailed TIC 274625582 sequence starts with `lead_map` and
  `lead_folds`. Fit the wide `lead_grid` after `lens_forecast`. The timing,
  detector, location, product, rotation and sign checks use its recorded
  choices. Use `lead_windows` before `lead_dynamics`, and the latter for
  `lead_profile`, `lead_blend`, `lead_lines` and `lead_rear`. Use
  `lead_rotations` and `lead_dynamics` before `lead_recovery`. After
  `lead_grid` and `lead_location`, use `neighbor_frames` for the ZTF
  cutouts and run `lead_neighbor` followed by `lead_resolve`.
- Run `draw_search`, `draw_review`, `draw_injections` and `draw_efficiency`.
  Then run `dense_grid`, `dense_search`, `dense_review` and `dense_injections`.
  Use `gravity_grid` after the compiled kernels from `dense_search` are available.
  Run `pulse_panel` after the two general reviews. For the WD subset use `wd_panel`,
  `wd_injections`, `wd_recovery`, `wd_grid`,
  `wd_scan` and `wd_clocks`. Keep all simulated measurements out of the follow-up queue.
- Stage the `pulse_input` and `pulse_images` products for the signed sample
  and repeat with `--wd-extra` for the other 160. Acquire ZTF data with
  `pulse_ground` and `wd_ground`. Run `pulse_profiles`, `pulse_location`
  and `pulse_orbits` in both modes, the second with `--wd`. Repeat
  the opportunity epochs, native, forecast, shapes, orbits, population
  and review steps with `--wd`. Run `extra_light` and `gaia_windows --pulse`
  as well as `arc_spectra --pulse` and `wd_spectra`. Repeat the corrected
  timing and spectral steps with `aligned_orbits` and `aligned_spectra`.
  After both sets of
  pulse profiles, run `pulse_motion objects`, `pulse_motion tracks` with
  their respective acquisition steps. Run `track_review` after the additional
  [peak-pair checks](ARCHIVE.md) and follow with `pulse_review`.
  Run `pulse_calendar` after `pulse_review`, `wd_review`, `opportunity_review`
  and `held_location`. Only the earlier five motion groups completed.
  See [the frozen comparison](WIDE.md) for the wider sample and
  [follow-up](FOLLOWUP.md) for the seasonal and image records.
- Use `coverage_light --flags-only`, `coverage_light --fetch` and
  `coverage_light` with the original and extra epoch archives staged.
  Then use `coverage_windows` once the coverage-selected peaks and
  `gravity_grid` are ready. Run `gaia_phase` after all four sets of
  Gaia epoch checks, including `gaia_windows --pulse`.
- For the public spectra use `external_visits --fetch` and
  `external_visits`. Stage `external_catalogs --spectra` and
  `external_catalogs --rave` and preserve the VizieR table descriptions
  in `field_spectra`. Use `external_times`, `external_galah --fetch`,
  `external_galah`, `external_lrs`, `external_nodes` and finally
  `external_velocity` after the corresponding orbital fits.
  Run `rvs_templates` after `ca_spectra` and `lead_lines`.
- Finish the Gaia, ZTF and nearby-star tests before the corresponding
  summary figures. The archived `ground/reader` and `pointing/reader`
  folders provide the local readers, with PYTHONPATH as recorded.
  The final order is `lead_report`, `final_review`, `summary_report`,
  `viewer` and `dashboard` after their input tables. The report_release
  record makes the denominators explicit in the p. 17 caption. Its input
  is the unchanged recovery table of summary_report. The earlier PDF is
  retained in the original local run folder. For a clean build, the same
  current module can write the table and the final PDF together.
  A smoke run writes to the scratch tree. Subset previews are excluded.
  The separate held_ground archive step verifies and copies a complete
  earlier 137-star preflight. Its trial covers this transfer only.
- Use `run_selection6 validate --check-only --record-paths` to populate
  the numerical audit's inventory. The validation trial includes the
  union of these reads, the entire Selection 6 package, shared search
  code, and the MCEG requirements file. The trial pins the finish
  digest of each successful preceding study. Its final command checks
  that all measured project inputs appear in the declared plan.

[Viewer](viewer.py) links every initial decision to its atlas entry.
[Dashboard](dashboard.py) additionally joins physical templates, Gaia
measurements, the follow-up interpretations and selected moving-object
checks. It serializes DR4 IDs as decimal strings. The moving-object panel
uses `track_review.csv.gz`, counts overlapping windows once for its summary
and displays the original times and S/N of each close approach. The
panel covers the detector searches, sampled windows and peak pairs. The
independent initial review also has the crossing tests described above.
Use the index's `?scope=none`, `?scope=opportunity`, `?scope=additional`,
`?scope=wd`, `?scope=sampled` and `?scope=planned` filters to limit the
initial view. The sampled clocks have a separate choice of target-only
and simultaneous measurements. Positive and negative scores in this
index always refer to the physical direction of the brightness change
unless the displayed notes specify a trial direction. The tables keep
the trial sign separately. The conditional calendar links use the
same test identifiers as the period and epoch records.

### Offline unit tests

Run the unit tests from the repository root in the original search
environment. The native scanner is optional. To include its three
numerical tests, first compile it locally with a C++17 compiler.

```bash
out=results/selection6_search_20261223
mkdir -p "$out"
g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra scripts/search/selection6/local_snr.cpp -o "$out/local_snr.so"
.venv/bin/python -m unittest discover -s scripts/search/selection6 -t . -v
```

Eight further tests use the full local archive and skip in the public
checkout. These cover the parent FITS file, the saved timing grid, raw
control checkpoints and related survey caches. The portable release
checks above use the smaller public tables.

The global joint-model inventory and manuscript fits remain separate.

This work uses data from ESA's Gaia mission, processed by DPAC, and NASA
TESS, Kepler and K2 observations, including community light-curve
products accessed via MAST. The NASA Exoplanet Archive provided the
earlier mission target lists. Credit the original product teams and the OpenOrbit authors when
using these tables. Public archives and their contents can evolve.
