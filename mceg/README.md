# Adopted analyses and evidence

This is the current evidence index for the SLB6 manuscript. Reproduction
commands are in the [repository README](../README.md). Dated records describe
the data, model assumptions, decisions and checks at their recorded time;
subsequent adoption is identified here without rewriting earlier evidence.

Model Contracts and Evidence Graphs ([MCEG](https://github.com/HajimeKawahara/mceg))
links model claims, assumptions and applicability limits to evidence and scoped
assessments, so people and AI assistants can trace and resume an investigation.
Our current contracts use **schema version 0.6**; the reader implementation is
pinned in [requirements.txt](requirements.txt). Numerical checks and physical
validation have distinct scopes; a recorded decision does not establish support.

## Current primary analyses

| Analysis | Adopted evidence | Manuscript use |
| --- | --- | --- |
| Manuscript support-file locations | [Relocation record](evidence/20261210/paper_materials_relocation.json), [materials and commands](../paper_materials/README.md) | Figure and table reproduction; submission dependencies unchanged |
| Survey sample and selection counts | [Selection-accounting record](evidence/20261210/manuscript_search_selections.json) | Abstract; Section 2; Summary |
| SLB6 pixels | [Follow-up review](evidence/20261207/tic382044802/review.json), [bundle](evidence/20261207/tic382044802/pixel_bundle_review.json), [centroid-tail interpretation](evidence/20261208/tic382044802/centroid_tail_review.json) | Figure 1; 35 events / 2345 injections |
| SLB5 pixels | [Retained PRF index](evidence/20261208/tic272090787/pixel_index.json) | Contamination discussion; 10 primary + 7 secondary events |
| SLB6 WD+MS with secondary | [DA primary/secondary fit](evidence/20261208/tic382044802/secondary_fit.json), [Figure 2 update](evidence/20261208/tic382044802/secondary_figure2.json), [numerical adoption](evidence/20261208/tic382044802/secondary_manuscript_numbers.json) | Figure 2 (upper); Table 1; Figure 4 |
| SLB6 primary-only reference | [Primary-only epoch fit](evidence/20261207/tic382044802/joint_primary_epochs.json), [original sky-inset display](evidence/20261208/tic382044802/figure_update.json) | Historical results and the separate SAP prediction check |
| SLB6 NS+MS (historical) | [Independent NS-limit fit](evidence/20261208/tic382044802/ns_joint_primary_epochs.json) | Removed from the current manuscript fit section and table |
| SLB5 WD+MS | [DA epoch refit](evidence/20261208/tic272090787/epoch_refit.json), [manuscript update](evidence/20261208/tic272090787/manuscript_update.json), [sky inset](evidence/20261208/tic272090787/sky_orbit_inset.json) | Figure 2 (lower); Table 1; Figure 4 mass |
| WD mass–period plot | [Updated SLB5 point](evidence/20261208/tic272090787/manuscript_update.json), [three literature additions and J1314 mass correction](evidence/20261208/figure4_literature_update.json) | Figure 4; SLB6 and SLB5 DA posteriors |
| Primary-star isochrone ages and cooling-model comparison | [Kento Masuda adoption and BaSTI propagation](evidence/20261209/kemasuda_isochrone_adoption.json), [SLB6](../isochrone/tic382044802/README.md), [SLB5](../isochrone/tic272090787/README.md) | Figure 5; age discussion |

SLB6 WD adopts `slb6_secondary_DA_v4_20261208` (2000 draws per chain);
the NS fit adopts `nuts_gpu_ns` (3250). SLB5 adopts `full_DA` (2750).
All three use four chains and epoch astrometry in place of the catalogue
orbital/parallax term. Both WD fits include primary and secondary photometry;
the NS fit includes primary photometry only. SED data are outside these joint
likelihoods. The SLB6 DA posterior uses 40 primary and 36 secondary PDCSAP
windows and the original Gaia epoch data. It is adopted in Figure 2, Table 1,
the text's WD numerical results, and Figure 4. The original primary-only WD
posterior and its SAP check remain historical references; the current Figure 3
uses the secondary-inclusive WD posterior.
The [numerically equivalent Kepler derivative](evidence/20261208/tic382044802/secondary_fit_acceleration.json),
[sampler configuration review](evidence/20261208/tic382044802/secondary_sampler_review.json),
and [legacy source compatibility checks](evidence/20261208/tic382044802/secondary_legacy_compatibility.json)
record the execution and reproduction support for this fit.

The historical NS receipts retain their original manuscript-adoption statements;
the current manuscript no longer includes that model in the fit section or table.
The joint-fit panels are combined in Figure 2 (SLB6 above SLB5); the SAP
check is Figure 3, the period–mass comparison is Figure 4, and the age
comparison is Figure 5. The period–mass reproduction task keeps the name
`figure4`. SLB5's `old_BB`, atmosphere transports and
prior/noise sensitivity comparisons remain supplementary; failed importance diagnostics are retained
as limitations. The two pixel selections are independent of the fit selections.

The [Figure 2 median-display record](evidence/20261209/figure2_pointwise_medians.json)
adopts pointwise medians from 512 posterior draws (128 per chain) in both blocks,
including the sky coordinates and residuals at actual observation times.
The earlier representative-draw figures remain historical products. Baselines,
display scales, data selections and posterior samples are unchanged. Marginal
medians of sky coordinates and AL predictions need not project onto each other;
the inset displays the AL residuals anchored to the median sky positions. The
caption identifies these as summaries, rather than a single Keplerian orbit.
This is a display update, not a new fit or physical-adequacy assessment.

The manuscript now adopts Kento Masuda's isochrone results from the merged
`isochrone-results` branch at `854fb0d`: SLB6 is 2.40 [1.99, 2.78] Gyr and
SLB5 is 3.67 [1.01, 8.19] Gyr. These replace the earlier local GALAH/FEROS
trial ages. The [adoption record](evidence/20261209/kemasuda_isochrone_adoption.json)
identifies the saved chains, inputs, jaxstar revision, validation and limitations.
Figure 5 retains the correlated-posterior Montreal cooling ages and adds BaSTI
intervals using the same WD samples with explicit boundary extrapolation.
The collaborator's progenitor-lifetime comparison and suggested stellar priors
remain separately available under `isochrone/`; the adopted joint binary fits
have not been rerun with those priors.

## Record scope

The fit records are evidence indexes, not new formal MCEG
physical-adequacy assessments. Their adoption does not transfer support from
the older SLB5 catalogue-summary contract. WD radii remain conditional on the
cooling relation; SLB6's WD and dark-companion fits do not independently settle
companion identity. Pixel injections do not calibrate unresolved blending or
PRF-model errors.

- [SLB6 follow-up contract](contracts/tic382044802_followup.yaml): numerical
  follow-up evidence, with physical source/companion identity still unknown.
- [SLB5 JAX revision 2](contracts/joint_slb_jax.yaml): historical catalogue-summary
  fit, production diagnostics and scoped decisions. Its global sampling and
  physical-adequacy assessments remain unknown.
- [Original NumPy contract](contracts/joint_slb.yaml), [v1 history](history/v1/README.md)
  and [pre-production v2 history](history/v2_before_production_20261207/README.md):
  preserved earlier model records.

[Reorganization evidence](evidence/20261208/reorganization.json) records the
source relocation, newly retained SLB5 files and current reproduction checks.
This is a repository/reproduction change, with no new posterior sampling or
formal physical-assessment renewal.

## Historical records and contract checks

The [pre-reorganization index](history/pre_reorganization_20261208/README.md)
contains the former repository/model READMEs, search logs, exact source-layout
snapshot and path mapping. Historical source hashes refer to that layout.
Use the pinned MCEG commit, not just its package version string:

```bash
python3.12 -m venv .venv-mceg
.venv-mceg/bin/python -m pip install -r mceg/requirements.txt
.venv-mceg/bin/python -m scripts.history /tmp/gaiatessslb-historical
.venv-mceg/bin/mceg check mceg/contracts/joint_slb_jax.yaml \
  --assessment production_diagnostics_review --root /tmp/gaiatessslb-historical --json
.venv-mceg/bin/mceg check mceg/contracts/tic382044802_followup.yaml \
  --decision followup_interpretation --root /tmp/gaiatessslb-historical --json
```

The restored view contains verified source/record copies of the referenced
scientific inputs and products. Use it for historical read-only
checks; run new calculations through the current isolated-output entry points.
New evidence must name its inputs, implementation, result and validation scope.
Changing paths or hashes alone does not renew scientific support.

## Current survey census and selection counts (2026-12-10)

The [selection-accounting record](evidence/20261210/manuscript_search_selections.json)
links the saved survey ledgers to manuscript commit
[`1b696ec`](https://github.com/HajimeKawahara/doc_SLB6/commit/1b696ecb25b70e60c2eb18417f4443e8aa8a6c4a).
Each source is counted once in the channel used for its search:

| Search channel | Assessed sources | Sources with analyzed photometry | Sources without usable photometry |
| --- | ---: | ---: | ---: |
| Selection 1: WD search | 11,017 | 10,853 | 164 |
| Selection 2: massive-companion search | 3,530 | 3,491 | 39 |
| Combined unique total | 14,547 | 14,344 | 203 |

Selection 1 comprises the historical WD-search batches and targets searched
with stored mode `WD`; Selection 2 uses stored mode `NS_BH`. Alternative
admissible hypotheses for the same source are not counted again. These are
search assignments, not confirmed companion classifications. SLB5 entered
through Selection 1 and SLB6 through Selection 2.

The earlier **3,297** count refers to searched photometry in the initial
3,355-source WD-search stage, before the uncertainty-tail and faint-WD
additions. The later **3,979**-source and **10,568**-source execution batches
each contain both selections. The current **14,344** is the combined searched
total across Selection 1 and Selection 2.

The final batch's candidate triage retains zero additional robust candidates
under the recorded priorities. The 203 sources without usable photometry and
16 unprocessed sectors on partly analyzed targets remain missing data. This
census update adds no detection-completeness, occurrence-rate, or physical
absence claim; the dated evidence and decision ledgers remain unchanged.

Recompute the counts and verify input hashes using the Python standard library:

```bash
python mceg/evidence/20261210/check_manuscript_search_selections.py
# Also verify the pinned manuscript commit in an available doc_SLB6 checkout:
python mceg/evidence/20261210/check_manuscript_search_selections.py --manuscript-repo /path/to/doc_SLB6
```

## Remaining survey parent (candidate triage, 2026-12-10)

The [current vetting record](evidence/20261210/parent_search_vetting_007.json)
closes the selected follow-up queue with **zero new robust SLB candidates
retained**. All **11,600** single triggers and **1,711** periodic triggers from
the frozen **10,568**-source parent received uniform automated triage; **170**
single events and **109** periodic targets have manual dispositions. The
recorded priority lists are fully covered, including the exploratory baseline
sensitivity checks. Independent image tests distinguish background gradients,
stellar image-motion residuals, and moving contaminants from target pulses.
TIC 439002789 and TIC 364539931 are no longer retained as robust detections;
the physical origin of their weak residuals remains unestablished.

This is a candidate-retention result under the recorded search and triage
conditions, **not a completeness-calibrated proof of SLB absence**. Most
below-priority triggers were screened rather than individually disproved.
**10,432** sources have some analyzed photometry (**65,416** target-sector
pairs); **136** have none, and **16** partly analyzed targets each retain one
failed sector. Those missing data are not nondetections. The
[earlier execution snapshot](evidence/20261210/parent_search_status_006.json)
and its frozen ledgers preserve the previous incomplete-vetting status.
The current inventories are in `results/compact_remaining_20261210/status007/`.
The entries below describe earlier stages of the same search.

The [parent-search record](evidence/20261210/parent_search.json) starts the
remaining **10,568** sources in the frozen `logg >= 3.5` parent (7138 WD,
3368 NS-mass and 62 BH-mass hypotheses). Four targets and 52 target-sector pairs
passed the initial execution check before the complete list was launched.
The record pins the target list, original assessment ledger, source files and
launch settings. Live progress is in
`results/compact_remaining_20261210/progress.json`; search and subsequent
candidate vetting are tracked separately. This launch is not a completion or
new-candidate claim. [Commands](../scripts/search/README.md) resume the run.

The [initial review](evidence/20261210/parent_search_review_001.json) records the
first 12 visually inspected periodic triggers: ten rejected detected signals
and two pending individual-sector checks, with no confirmed new candidates.
Full-batch diagnostic generation is queued behind the ongoing search.

The [second interim review](evidence/20261210/parent_search_review_002.json)
updates the first two pending periodics to rejected detected signals.
TIC 439002789 remains a weak follow-up target with a few-hundred-ppm excess,
but its width/amplitude exceed current lensing predictions and it is not a
confirmed candidate. Most triggers remain unreviewed while the search runs.

The [third interim review](evidence/20261210/parent_search_review_003.json)
checks 20 additional periodic targets and eight single events without promoting
a new lensing candidate. Repeated weak excesses in TIC 405942445 and
TIC 84861495 occur about 2.50 and 2.92 d before the current Gaia foreground
conjunction predictions. TIC 439002789 remains a weak, unconfirmed follow-up.

The [fourth interim review](evidence/20261210/parent_search_review_004.json)
checks 20 additional periodic targets and 36 single events without promoting
a new lensing candidate. TIC 20227700 has a weak approximately 98 +/- 23 ppm
repeated excess (formal white-noise error), but baseline curvature and pulse
morphology remain unresolved. It is pending alongside TIC 155470087 and
TIC 374853169; the latter has only two usable Gaia timing draws. Two additional
single events need native photometry and pixel checks. The search and most
trigger vetting remain in progress.

The [TIC 20227700 follow-up](evidence/20261210/tic20227700_followup.json)
changes its pending decision to a rejected selected lensing signal. Two deep
eclipses repeat at approximately 45.13653 d and their decrement maps match the
observed target light profile. The weak excess occurs between the two conjunctions,
near the nominal Gaia periastron. Its approximately 100 ppm amplitude persists
in SAP but is sensitive to pulse width and smooth-baseline choice. The object
is consistent with an eccentric luminous eclipsing binary; no physical binary
or heartbeat model has been fitted. Earlier frozen interim records retain the
original pending decision.

The [pending-target follow-up](evidence/20261210/pending_followup_005.json)
rechecks four periodic targets and four single events. TIC 157854713,
TIC 155470087 and TIC 374853169 fail the current Gaia conjunction timing
check even after removing the companion-mass cut; three single events fail
image/photometry checks. TIC 439002789 is downgraded because its repeated
excess depends on correction, width and baseline choice, with dipolar image
residuals. It and the background-affected single event TIC 364539931 remain
low-priority unresolved cases, not promoted candidates. The full search and
most trigger vetting remain in progress.
