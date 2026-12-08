> Historical record captured before the 2026-12-08 reorganization. Commands and scientific status are dated; links point to retained files where available. The exact original bytes are in `source.tar.gz`.

# Gaia--TESS model and follow-up records

## TIC 382044802 observational follow-up

The independent [follow-up contract](../../contracts/tic382044802_followup.yaml)
records the requested Kawahara-style **35-event / 2345-injection** pixel analysis,
its two retained discrepant events, and the real **2MASS J-band** sky panel used
in `doc_SLB6` Figure 1. It also records the new single-photosphere SED check
(**W3 +0.44 sigma; W4 +2.07 sigma**) and the archival radio search (**no secure
counterpart or known pulsar**). The displaced 3.36-RMS RACS-mid pixel is retained;
it is not present in the low-band image. Radio non-detection does not exclude an
NS companion, and no calibrated radio flux-density limit is asserted.

The [review](../../evidence/20261207/tic382044802/review.json) ties these results to their
input files, original analysis/figure commits, manuscript copy and limitations.
The [verification](../../evidence/20261207/tic382044802/validation.json) passed 18
explicit numerical/data-integrity checks, including the infrared interpolation,
59 input hashes and the manuscript figure comparison. Historical pixel checks
were inspected, not rerun. The current contract pins **409 files**, contains **seven
claims and ten evidence records**, and has a fingerprinted interpretation
decision. Its six scoped numerical assessments are supported; the physical
source/companion assessment remains **unknown**.

The [toolchain receipt](../../evidence/20261207/tic382044802/toolchain.json) verifies
upstream main at `6ec17655c20e3afa36dd0ef3a1685647a491d475` on 2026-12-07:
**Core 0.1.1, schema 0.6**. The existing TIC 272090787 model records below remain
unchanged. Outputs include the [contract check](../../tic382044802_validation.json),
[decision/integrity check](../../tic382044802_decision_check.json) and
[graph export](../../tic382044802_graph.json). These checks report no failures;
unknown/unprovided physical or handling information is not promoted to support.

```bash
.venv-mceg/bin/mceg check mceg/contracts/tic382044802_followup.yaml
.venv-mceg/bin/mceg check mceg/contracts/tic382044802_followup.yaml \
  --decision followup_interpretation --root . --json
```

The [Figure 1 display revision](../../evidence/20261207/tic382044802/figure_style_update.json)
removes the overall title/subtitle and identifies the 31 sectors with eight colors
and four marker shapes. Observed and artificial pulses share the sector style.
The numerical centroid products are unchanged; figure hashes and the manuscript
reference have been updated.

The [manuscript merge and placeholder review](../../evidence/20261207/tic382044802/manuscript_placeholder_review.json)
records the resolved Overleaf branch and independently checked search counts:
**3979 assessed / 3912 searched / 67 without usable photometry**, plus
TIC 382044802 / Gaia 4763604543604790272, its **21.70524-day** search period,
and **67 artificial pulses per event**. This editorial audit does not change
the physical-model assessments.

The [pixel bundle audit](../../evidence/20261207/tic382044802/pixel_bundle_review.json)
adds the complete 17-file local source closure and the small inputs needed for
reproduction. Fourteen existing source files had not been pinned by this
follow-up contract. The [manifest](../../evidence/20261207/tic382044802/pixel_bundle_manifest.json)
records 330 tracked files and the URLs/hashes of 34 omitted TESS FITS files
(369.35 MiB). Small PRF/2MASS images remain included.
The [bundle validation](../../evidence/20261207/tic382044802/pixel_bundle_validation.json)
passes five checks, including exact offline Figure 1 PNG/metadata reproduction
and recovery from missing FITS/NPZ using the original local sector-1 ZIP.
No new 2345-injection fit or live 34-sector archive retrieval is claimed.
[README_pixels.md](../../../README_pixels.md) provides the environment and commands.

The [2026-12-08 centroid-tail review](../../evidence/20261208/tic382044802/centroid_tail_review.json)
compares the **99.90084 arcsec** maximum observed offset with all artificial
pulses: **1/35 observed versus 28/2345 artificial**. The event-wise probability
of at least one such offset is **34.53%** under independent empirical draws.
It remains **21.59%** without boundary mocks and **29.22--30.34%** after thinning
the artificial windows to avoid overlap. The S39 point is compatible with this
localization tail. The earlier S32/S39 per-event 95-percent labels are retained
as descriptive historical records, not evidence of an ensemble inconsistency.
PRF errors and unresolved blending remain uncalibrated, so physical source
identity is still **unknown**. The
[suggested English paragraph](../../../results/compact_pilot_20261207/tic382044802/centroid_tail_review_20261208/suggested_pixel_paragraph.tex)
is stored only in GaiaTessSLB; **doc_SLB6 was not modified**.

## TIC 382044802 primary and epoch-data fit

The [new fit evidence index](../../evidence/20261207/tic382044802/joint_primary_epochs.json)
pins the completed A100 NUTS run for **40 TESS primary windows, 31 epoch RVs,
and 681 AF CCDs in 77 transits**. Secondary and SED data are excluded; the
epoch astrometry replaces a catalogue orbital/parallax likelihood. The model
definition, 14-check preflight, independent jaxoplanet orbit comparison,
posterior and title-free pulse/dip/astrometry/RV figure are linked by hashes.
Four chains retain 3750 draws each, with zero divergences/depth-limit hits,
maximum rank R-hat 1.00560 and minimum bulk/tail ESS 555/440.
The manuscript figure is in `doc_SLB6` Figure 2.

The [2026-12-08 display update](../../evidence/20261208/tic382044802/figure_update.json)
adds an enlarged sky-orbit inset with all 77 one-dimensional transit constraints
to Figure 2; the AL predictions are shown without chronological connectors.
Figure 3 adds SLB6 to the preserved period–mass comparison, with the horizontal
axis labelled compact object mass. SLB6 replaces the candidate designation in the
manuscript and current figures at the user's request; this naming change does
not establish a WD identity or alter the conditional WD-model mass estimate.
Projection, posterior-quantile and unchanged-comparison-row checks are recorded;
the original HMC posterior and its evidence remain unchanged.

This is an evidence index for a conditional WD-model fit. It does not assign
a new formal MCEG assessment or transfer the TIC 272090787 model's support.
The observational follow-up contract above and its physical-identity status
remain the earlier scoped record.

The separate [NS-limit fit index](../../evidence/20261208/tic382044802/ns_joint_primary_epochs.json)
records a GPU refit with the compact object's geometric shadow and optical
flux set to zero. It uses the identical primary/epoch-RV/epoch-AL inputs and
primary-star priors, but extends the free companion-mass prior to
0.400001–3 solar masses. Temperatures integrate out; no NS mass-population
or equation-of-state prior is added. Four A100 chains retain 3,250 draws each:
zero divergences/depth-limit hits, maximum rank R-hat 1.00561 and minimum
bulk/tail ESS 1089/470. The companion mass is 1.025 (+0.075 / −0.078) solar
masses and the primary radius is 1.652 (+0.098 / −0.104) solar radii, with
16–84% intervals. The numerical preflight, complete
sampling history, saved state, source snapshots and WD/NS comparison are
hashed separately. This case does not replace the frozen WD fit or establish
a neutron-star identity. It adds no formal MCEG assessment and has not been
inserted into the manuscript.

## TIC 272090787 / SLB5 epoch-data refit

The independent [2026-12-08 refit record](../../evidence/20261208/tic272090787/epoch_refit.json)
replaces the former catalogue orbital/parallax likelihood with **660 epoch AF
CCDs in 74 transits**, together with the same **40 epoch RVs**. The MAST coverage
audit adds QLP primary events in S88/S94/S97 and secondary events in S90/S93:
**11 primary + 6 secondary events, 4,710 ten-minute photometric bins**. S87 and
S63/64 have no usable central secondary coverage. S88 contains the complete
primary but has a short subsequent baseline, which is marginalized in the fit.

The main model uses a DA WD atmosphere integrated through the actual TESS/G
responses, the retained thick-H CO cooling-radius relation and original TIC
stellar priors. The primary spectrum remains a blackbody; no SED or FEROS
likelihood has been imported. Both inclination signs are marginalized exactly.
Four A100 chains retain **2,750 draws each**, with zero divergences/depth-limit
hits, maximum rank R-hat **1.00537**, and minimum bulk/tail ESS **884/474**.
The controlled old-TESS/blackbody epoch fit retains **2,500 draws per chain**,
also passing two consecutive convergence checks with zero divergences.

The new period is **79.6031054 (+0.0001148 / −0.0001132) days**, WD mass
**0.6371 (+0.0470 / −0.0465) solar masses**, model-derived WD radius
**0.012240 (+0.000589 / −0.000564) solar radii**, and DA temperature
**8,735 (+1,068 / −944) K**. The secondary depth is **507 ± 69 ppm**.
Intervals are 16–84%, conditional on the stated stellar and noise priors,
cooling relation and spectral models.

The [controlled comparison](../../../results/full_sample/candidate_272090787/epoch_refit_20261208/refit_comparison.json)
finds that the additional TESS events reduce the period uncertainty by **52%**
and the secondary-depth uncertainty by **32%**, while mass and radius widths
change by less than 1% in the matched blackbody models. The tighter Zenodo
mass/radius precision also uses much tighter stellar constraints and an empirical
primary SED. The current M1/M2 correlation is **0.99446**. That archive's adopted
C0 joint posterior is kept separate from its atmosphere Monte Carlo products.

Validated full-likelihood temperature transport gives **8,453
(+1,009 / −889) K** for a blackbody WD. The pure-He spectral comparison and a
wider QLP calibration prior also pass importance-sampling diagnostics. The
imported narrow stellar priors and the longer-OU-time-scale comparison do
**not** have adequate importance-sampling precision and are not adopted as
converged alternative fits. In particular, robustness to that alternative
long-time noise prior has not been established. TESS alone does not identify
the WD atmosphere composition; the He comparison retains the thick-H radius
and is not a self-consistent thin-H/He evolutionary fit.

The [fit figure](../../../results/full_sample/candidate_272090787/epoch_refit_20261208/full_DA/joint_fit_pulsedip_epochs.png)
shows separate thin lensing/shadow curves, the secondary, RV and epoch AL data,
with unconnected projected AL predictions and a sky-orbit inset. The
[Japanese report](../../../results/full_sample/candidate_272090787/epoch_refit_20261208/refit_report.txt)
and [reproduction instructions](../../../slb5_epochs/README.md) document all assumptions,
convergence rules, numerical checks, raw-input hashes and sensitivity limitations.
This evidence record does not silently revise the historical MCEG contract or
renew a formal physical-adequacy assessment. The old source, posterior and
Zenodo archive remain unchanged.

The [manuscript update record](../../evidence/20261208/tic272090787/manuscript_update.json)
adds the completed DA epoch posterior as the rightmost SLB5 column of
`doc_SLB6` Table 1, alongside the existing SLB6 WD+MS and NS+MS columns.
The table includes catalogue G/T magnitudes, approximate F/G primary classes,
posterior distances, and SLB5 temperatures; the SLB6 temperature cells are blank.
The new Figure 3 places pulse, secondary, epoch AL, and epoch RV in four main
columns, with thin lensing/shadow components and residual subpanels. Its display
retains the correlated-noise realization. The period--mass diagram becomes
Figure 4 and uses the updated SLB5 point; the other 3452 comparison rows are
unchanged. All 135 hashed refit inputs, products, execution artifacts, and
analysis sources remain intact. This is a manuscript update, not a new fit or
formal model-adequacy assessment. The document changes were pushed to
`doc_SLB6/main` at commit `0f7dc7150d1e980763a6d00fa4570954957a7772`.

The subsequent [Figure 3 inset update](../../evidence/20261208/tic272090787/sky_orbit_inset.json)
adds the Figure 2 sky-orbit convention for SLB5: all 74 transits appear as
one-dimensional AL constraints with residual links and AL error bars. The
unmeasured AC coordinates are anchored to the same representative orbit.
East/North scales are equal, and the inset occupies reserved space above the
main AL points and intervals. Projection, residual and error recovery agree
within 1e-12 mas. The cached fit data and all 135 frozen artifacts are unchanged.
The updated manuscript PDF was inspected and pushed to `doc_SLB6/main` at
commit `f868ee73df6dd0708738dd1d6bf6283a42b838de`, preserving the intervening
Overleaf text update `fa30eec`.

## TIC 272090787 catalogue-summary joint models

The retained differentiable catalogue-summary model contract is
[contracts/joint_slb_jax.yaml](../../contracts/joint_slb_jax.yaml), mathematical-model
revision **2**. It uses JAX float64, the **jaxoplanet 0.2.0** transit kernel for
both occultation and the inverted-transit lens pulse, and a NumPyro NUTS
potential. The original NumPy [v1 contract](../../contracts/joint_slb.yaml) remains
unchanged. Its exports, validation and documentation are preserved under
[history/v1](../v1/archive_manifest.json); support was not silently
transferred to the new implementation.

The **2026-12-07 evidence update** records the production GPU fit and subsequent
discussion. The pre-update JAX record is preserved in
[history/v2_before_production_20261207](../v2_before_production_20261207/archive_manifest.json).
The equations, physical model and mathematical-model revision remain **2**.

Additional saved-result products were organized on **2026-12-07**:
the [pulse/dip fit figure](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/joint_fit_pulsedip.png),
[WD mass–period diagram](../../../results/full_sample/candidate_272090787/period_mass_comparison/period_mass_updated.pdf)
and [Aryg WD comparison](../../../results/full_sample/candidate_272090787/joint_model/zenodo_comparison/comparison.json).
The [repository-update record](../../evidence/20261207/repository_update.json) links
their inputs and checks. These additions do not change the fitted model or
renew the formal assessments of its physical adequacy.
The current [internal report](https://github.com/HajimeKawahara/doc_SLB5)
adopts the SLB identification; historical candidate labels and dated assessment
language remain in the original records.

Both joint-model records use **MCEG schema 0.6**, read by Core **0.1.1** at upstream commit
[`6ec17655c20e3afa36dd0ef3a1685647a491d475`](https://github.com/HajimeKawahara/mceg/commit/6ec17655c20e3afa36dd0ef3a1685647a491d475),
checked against upstream main on 2026-12-06. The older sibling checkout was not
modified. [toolchain.json](../../toolchain.json) records the authoring environment.
[jax_runtime.json](../../jax_runtime.json) records the historical test environment;
[production_runtime.json](../../evidence/20261207/production_runtime.json) records the
actual GPU run: **JAX/jaxlib 0.10.0, jaxoplanet 0.2.0, NumPyro 0.21.0**, using
the project `.venv-nuts` and an A100. These versions differ from the original
requirements; the saved GPU preflight independently passed all 11 checks.

The JAX record connects **28 equations through 71 explicitly defined quantities**:
finite-temperature WD radius, TESS/G photon flux ratios, a nonsingular Kepler
orbit, lensing plus occultation, exposure integration, binary light travel, RVs,
the luminous photocentre, covariance/noise models, marginalized local baselines,
priors, and the exact sampling-coordinate density transformation. The 21 bounded
parameter coordinates are mapped from affine-scaled logits. Their Jacobian is
included once, separately from the existing log-noise prior Jacobians.

`coupling_review` supports only the pinned JAX source snapshot and **11 numerical
checks**. These include reference parity, selected finite-difference gradients,
all 21 finite gradients at a circular orbit, contact/grid-knot cases, OU and
marginalized-baseline checks, and the logit Jacobian. Cooling-grid derivatives
remain piecewise; numerical differentiation support is not a claim of global
smoothness or physical accuracy.

`nuts_execution_review` separately supports the recorded **20-warmup / 20-draw,
one-chain** execution check: all states and energies were finite, bounds held,
and no divergences occurred. **All 20 retained transitions reached the depth-4
limit**, so this does not establish mixing or convergence.

## Production fit and its scope

The run completed with **4 sequential chains, 1000 warmup and 1000 retained
draws per chain**, in 13,430.5 seconds (3 h 43 min 50 s). It uses the default
12 TESS windows (3456 points), 40 Gaia epoch RVs and the six-dimensional Gaia
catalogue constraint. The saved outputs are [samples](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_samples.npz),
[sampler summary](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_summary.json),
[analysis](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/analysis.json)
and [figure report](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/posterior_analysis.pdf).

The [post-fit review](../../evidence/20261207/postfit_review.json) recomputed the
stored quantiles and rank diagnostics and checked source/data hashes. There
are **zero divergences**, **zero depth-limit hits**, maximum rank R-hat
**1.00393**, minimum bulk ESS **914.93** and minimum tail ESS **763.35**.
`production_diagnostics_review` supports this explicitly limited claim.

| Parameter | Median and equal-tailed 16–84% interval |
| --- | --- |
| Period | 79.6033918 (+0.0002366 / −0.0002389) days |
| Primary mass | 1.0778 (+0.1441 / −0.1307) solar masses |
| Primary radius | 0.9261 (+0.0665 / −0.0656) solar radii |
| WD mass | 0.6373 (+0.0466 / −0.0447) solar masses |
| WD temperature | 7932 (+1079 / −1012) K |
| WD radius | 0.012190 (+0.000555 / −0.000567) solar radii |

These are **conditional WD-model results**, using a CO thick-H cooling grid
and blackbody fluxes. The WD radius is imposed by that grid. The model-adequacy
checks below concern parameter inference; the current system classification
follows the internal report. Full quantities,
scope and limitations are in [conditional_posterior.json](../../evidence/20261207/conditional_posterior.json).
The analysis recomputes equal-tailed intervals; the sampler summary's
original NumPyro interval labels must not be interpreted as these percentiles.

All direct chains sampled **cos(i) > 0**, at **Gaia branch 0**. Physical-density
importance reflection reconstructs the negative-cos(i) mode with probability
**0.42459**, Kish ESS **3902.94** and PSIS k **−0.0249**. The physical parameter
summaries barely change in the reflected mixture. This is conditional
reconstruction, not observed MCMC mode crossing or an analysis of the other
Gaia node branch. Total Hamiltonian energy was not saved, so E-BFMI is unavailable.

`sampling_review` therefore remains **unknown** for global exploration, while
`physical_review` remains **unknown** for scientific adequacy. The primary/WD
mass correlation is **0.99457**. OU/baseline and primary-prior sensitivities,
WD atmospheres/envelopes, exact lensing and blending still need assessment.
The OU timescale median is about 0.87 days, with 8.85% of draws above 1.8 days
under its 2-day upper bound. Matching hashes and good within-mode diagnostics
do not resolve these physical questions.

## Recorded decisions and discussion

The default Gaia term uses the full marginal covariance of six quantities;
h/k are omitted because their low-eccentricity Gaussian transformation is not
calibrated. The optional full-eight mode is a sensitivity check. The input
catalogue solution must be astrometry-only `Orbital`; the same epoch RVs are
not also counted through a derived mass or RV-orbit prior.

- **SED remains outside the likelihood.** The [W3 check](../../../results/full_sample/candidate_272090787/joint_model/nuts_gpu_analysis/w3_consistency.json)
  predicts a WD contribution of **0.0246%**, or 0.000267 mag, against AllWISE
  W3 = **8.940 ± 0.024 mag**. This is compatible with the user's non-excess
  condition. It is not an absolute SED fit and assigns no infrared spectrum
  to the TESS third-light parameter. `sed_external_only` records the choice
  and circumstances that would justify reconsideration.
- **Epoch astrometry was retrieved on 2026-12-07 at 09:52 UTC.**
  The [new retrieval record](../../../results/full_sample/candidate_272090787/epoch_astrometry/retrieval_summary.json)
  retains 90 FoV transits and a selected 660 AF CCD measurements across 74
  transits, with the original VOTable and full masked ECSV. The current fit
  and formal model assessments are unchanged; no epoch likelihood or refit
  was added. The [earlier status snapshot](../../evidence/20261207/epoch_astrometry_status.json)
  and [01:41 UTC failure record](../../../results/full_sample/candidate_272090787/joint_model/epoch_astrometry_feasibility.json)
  preserve the previous HTTP 503 results. `epoch_data_status_review` audits
  that historical evidence; it is not a new assessment of the retrieved data.
- **The gain from epoch fitting remains to be measured.**
  [Astrometry priority](../../evidence/20261207/astrometry_priority.json) records that
  Gaia measures nearly the primary orbit for this faint companion. At fixed
  mass function, dM_WD/dM_primary = **0.3293**; the current primary-mass error
  alone propagates to about **0.0469 solar masses**, nearly the full WD-mass
  error. This suggests limited additional mass precision from epoch fitting;
  the gain has **not** been measured with comparison fits. Epoch residuals,
  phase and the period offset of **3.125 catalogue formal errors** make it
  valuable for validation. That offset is not a significance calculated from
  independent posterior and catalogue estimates. The epoch likelihood must
  **replace** the catalogue astrometric/parallax term to avoid double counting.
- **SLB0 means KOI-3278.** The [comparison record](../../evidence/20261207/slb0_comparison.json)
  includes [Kruse & Agol 2014, Table 1](https://arxiv.org/pdf/1404.4379#page=5)
  and [Yahalomi et al. 2019, Table 6](https://arxiv.org/pdf/1904.11063#page=13).
  The periods and ~0.1% pulses are similar, and the system is about 6.6
  times closer than the 2014 KOI-3278 distance estimate. The original WD
  mass **0.634 (+0.047/−0.055) solar masses** was revised to
  **0.5250 (+0.0082/−0.0089)** in the 2019 Brewer joint analysis. The apparent
  2014 mass agreement must retain this qualification. TESS/Kepler bandpasses
  differ; the WD temperature difference is not strongly significant.
  The 2019 WD radius was fitted independently, whereas ours uses a cooling
  grid. Only the cited source sections were inspected; no full-paper audit or
  common-evolution conclusion is claimed.

The graph includes six new scoped assessments and three basis-pinned decisions:
`report_conditional_posterior`, `sed_external_only` and `astrometry_schedule`.
The original smoke execution record is retained. Open follow-ups cover global
mode/prior sensitivity, physical calibration, epoch likelihood/refitting and
the actual precision gain/primary-star constraints.

## Inspect and regenerate

From the **GaiaTessSLB root**, use a separate MCEG authoring environment:

```bash
python -m venv .venv-mceg
.venv-mceg/bin/pip install -r mceg/requirements.txt
.venv-mceg/bin/mceg mceg/contracts/joint_slb_jax.yaml
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment coupling_review --root . --json
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment physical_review --require-handling --root . --json
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment sampling_review --require-handling --root . --json
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml --assessment production_diagnostics_review --root . --json
.venv-mceg/bin/mceg graph mceg/contracts/joint_slb_jax.yaml --root . --provider GaiaTessSLB > mceg/graph.json
.venv-mceg/bin/mceg model mceg/contracts/joint_slb_jax.yaml --model joint_slb --revision 2 --format json --output mceg/mathematical_model.json
.venv-mceg/bin/mceg model mceg/contracts/joint_slb_jax.yaml --model joint_slb --revision 2 --format tex --output mceg/model_definition.tex
```

Open [graph.json](../../graph.json), an official `mceg_graph_v1` export, in the
separately installed MCEG Viewer (`mceg-viewer --no-ai`, **Open graph JSON**).
The [mathematical-model JSON](../../mathematical_model.json) and
[TeX definition](../../model_definition.tex) are standard MCEG exports.
No external publishing or AI request is required.

The [validation receipt](../../validation.json), [coupling check](../../coupling_check.json),
[physical check](../../physical_check.json) and [sampling check](../../sampling_check.json)
preserve actual outcomes, including scientific unknowns. Code/data changes
require affected tests and a new reviewed Subject/Assessment; replacing hashes
alone must not renew support. MCEG remains separate from the runtime model.
