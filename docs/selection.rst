Gaia–TESS selection criteria
============================

We started with Gaia DR4 binary orbits and looked for brief brightenings
in TESS light curves. The selection number tells you which search found
a target. The companion masses used for selection were hypotheses.
For example, SLB6 entered through the neutron-star channel in Selection 2.

.. list-table::
   :header-rows: 1

   * - Selection
     - Gaia sources
     - With TESS data
     - Triggers reviewed
     - Listed targets
     - FP events
   * - `1 · White dwarfs <#selection-1>`__
     - 11,017
     - 10,853
     - 3,195
     - 115
     - 119
   * - `2 · Massive companions <#selection-2>`__
     - 3,530
     - 3,491
     - 115
     - 6
     - 3
   * - `3 · Matched orbits <#selection-3>`__
     - 2,122
     - 2,089
     - 137
     - 3
     - 1

Selections 1 and 2 account for the 14,344 light curves in
`Kawahara et al. (2026) <https://arxiv.org/abs/2612.16695>`__.
Selection 3 adds 2,089 light curves. The :doc:`catalog <index>` lists
124 distinct targets. A target can have several false-positive (FP)
events. Each reviewed single-pulse trigger has a time and a template
width. Review coverage differs across searches.

Here *P* is the orbital period, *i* is the inclination (90° is edge-on)
and *G* is the Gaia magnitude. M₁ and R₁ are the primary star’s mass and
radius in solar units. The radial velocities of a single-lined
spectroscopic binary (SB1) alone leave *i* undetermined. We used Gaia
astrometry to constrain *i* when an orbital solution was available.

Selection 1
-----------

**White dwarf search.** We took Gaia DR4 Orbital and AstroSpectroSB1
solutions from the main and supplementary catalogs. The bright sample required G < 12,
50 ≤ P ≤ 1,000 d, 80° ≤ i ≤ 100°, inclination uncertainty below 5°,
orbital significance above 10, goodness of fit below 5, and positive
parallax with S/N above 10. The FLAME primary had to satisfy
0.5 < M₁ < 2.5 and 0.4 < R₁ < 3 in solar units.

At least one orbital covariance draw had to give a dark companion of
0.3–1.4 solar masses, impact parameter below unity and a net brightening.
An initial cut on the nominal companion mass was relaxed while retaining
the draw requirement. This channel recovered `SLB5 <objects/272090787.html>`__.

We extended the white dwarf search to 12 ≤ G < 13 with log g ≥ 3.5,
0.3 < M₁ < 3 and 0.2 < R₁ < 3. We kept the period and orbit-quality
cuts and required 80° < i < 100° with uncertainty below 5°. This
extension added 7,188 sources to the original 3,829.

Selection 2
-----------

**Neutron star and black hole search.** We used G < 13, log g ≥ 3.5,
0.5 ≤ P < 3,000 d, 0.3 < M₁ < 30 and 0.2 < R₁ < 20. We retained the
orbit-quality and parallax requirements from Selection 1. Astrometric
solutions required 70° < i < 110° with uncertainty below 10°. For SB1
solutions without astrometry we required a mass function above 0.15
solar masses and sampled isotropic inclinations.

We required a nominal companion mass of at least 0.8 solar masses,
using the edge-on minimum for SB1. Sampled masses of 1.2–100 solar
masses had to give a transit, a positive net signal and a detached
primary. `SLB6 <objects/382044802.html>`__ entered through this search.

Selection 3
-----------

**Matched spectroscopic and astrometric orbits.** We paired a distinct
SB1 row with an Orbital or AstroSpectroSB1 row for the same source. Both
periods had to agree to within three combined standard errors and 5% of
the SB1 period. The measured inclination had to be 80°–100° with a positive
uncertainty below 5°. We used 0 < P < 1,000 d, G < 13, log g ≥ 3.5,
0.3 < M₁ < 30 and 0.2 < R₁ < 20. The orbit-quality cuts applied to
both solutions, and both source and astrometric parallaxes had to be
positive with S/N above 10. We required K₁ > 0 and 0 ≤ e < 0.99 for SB1.

Of 3,129 distinct associated sources, 1,007 had already been assessed.
The remaining 2,122 entered the search without a companion-mass cut or
a minimum number of favorable transit draws. The period match alone
cannot establish that both solutions describe the same orbit.

Matching and coverage
---------------------

We preferred a unique nonduplicate TIC entry carrying the same Gaia ID.
The fallback required a unique position within 1 arcsec after propagation
from J2000 to J2017.5 and a G magnitude difference below 0.75 mag.
TESScut aperture photometry supplemented available light-curve products.

We reviewed 3,018 archived triggers from the bright white dwarf sample.
The subsequent pilot and extension included both Selections 1 and 2.
We reviewed all 122 pilot triggers and 170 of 11,600 extension triggers.
Of those 292 triggers, 177 belonged to Selection 1 and 115 to Selection 2.
In Selection 3 we reviewed 137 of 2,291 triggers. Missing sectors and unreviewed
triggers do not count as nondetections. See :doc:`methods` for the
subsequent light-curve and image checks.
