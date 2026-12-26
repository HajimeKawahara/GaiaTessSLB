# Adopted analyses and evidence

This is the current evidence index for the SLB6 manuscript. Reproduction
commands are in the [repository README](../README.md). Dated records describe
the data, model assumptions, decisions and checks at their recorded time;
subsequent adoption is identified here without rewriting earlier evidence.

Model Contracts and Evidence Graphs ([MCEG](https://github.com/HajimeKawahara/mceg))
links model claims, assumptions and applicability limits to evidence and scoped
assessments, so people and AI assistants can trace and resume an investigation.
The current contracts use **schema version 0.6**. The [pinned reader](requirements.txt)
checks the adopted model snapshots and SymPy connections. A numerical check
has its own scope and does not establish physical validation.

## Adopted physical and statistical models

For the joint fits in Figure 2 and Table 1, start with the
[model guide and verification commands](adoptions/README.md). The
[epoch DA contract](contracts/epoch_wd.yaml) describes the shared orbit,
TESS, RV and Gaia predictions, likelihoods, priors and sampling transform.

| Model revision | Adopted fit | Replay of the four chains |
| --- | --- | --- |
| [slb5_epoch_da@1](adoptions/slb5_epoch_da.yaml) | SLB5 full DA including QLP | [SLB5 residuals](evidence/20261213/epoch_wd/slb5_epoch_da.json) |
| [slb6_epoch_da@1](adoptions/slb6_epoch_da.yaml) | SLB6 primary and secondary DA | [SLB6 residuals](evidence/20261213/epoch_wd/slb6_epoch_da.json) |

The [adoption records](adoptions/) pin each fit to its own implementation,
observations, saved posterior, model and numerical review. For questions
about the current fits, use these selections before the older contracts.

### Check for unfinished model work

The [source inventory](models.yaml) and [tracking record](tracking.yaml)
cover the joint fits. Run `mceg coverage . --stage exploration` while
developing a change. Before using the results for the manuscript, run
`mceg coverage . --stage publication` and `python -m scripts.model_records.tests -v`
in the pinned environment. The [maintenance guide](adoptions/README.md#keep-the-model-current-through-a-new-analysis)
explains the five sections, independent result checks, the two uncontracted
historical SLB6 cases and the scope of CI.

## SLB candidates (SLC)

These Selection 5 and 6 follow-ups retain their TIC identifiers and separate
exploratory records. The adopted SLB5 and SLB6 fits are unchanged.

The [Selection 5 catalog review](#selection-5-catalog-review-2026-12-20)
links both candidates to the final survey coverage and the local site.

David Jiménez Alba first identified TIC 63082902 (Candidate A) and
TIC 52869343 (Candidate B) as self-lensing candidates in the
[SkyDex post of 19 December 2026](https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates).
The follow-up uses the same TESS exposures. See Jiménez Alba (2026),
Zenodo, [DOI: 10.5281/zenodo.25403884](https://doi.org/10.5281/zenodo.25403884).
The [candidate page record](evidence/20261220/selection5_slc_notes.json)
links the English analysis notes, all 74 parameter intervals, and the
original figure files to the two catalog entries. The
[v0.4.2 local build](evidence/20261220/pulse_catalog_site_v0.4.2.json)
records the downloadable files and browser checks.

### TIC 52869343

The [three-page English analysis note](evidence/20261220/tic52869343/tic52869343_en.pdf)
combines Figures 1–3 and 35 joint parameter estimates with their 16th and 84th percentiles.

The [figure review](evidence/20261220/tic52869343/README.md) includes the
[reproduction guide](evidence/20261220/tic52869343/reproduction.md),
[two-page Figures 1–3 PDF](evidence/20261220/tic52869343/phase/tic52869343_figures_1-3.pdf),
[four-chain DA results](evidence/20261220/tic52869343/joint/posterior_summary.csv)
and [220-bin QLP SAP fold](evidence/20261220/tic52869343/phase/tic52869343_phasecurve_full_phase_fold.csv).
The repeated brightening is consistent with a massive faint companion.
The SAP amplitude varies with sector and aperture. The
[figure decision](evidence/20261220/tic52869343/figures.yaml) leaves both
beaming detection in SAP and companion identity open. The
[review checks](evidence/20261220/tic52869343/README.md#mceg-record)
cover the four trials and their separate candidate inventory.

This [exploratory candidate](evidence/20261219/tic52869343/README.md) has
a [multiwavelength report](evidence/20261219/tic52869343/multiwavelength.md),
a [comparison with SkyDex Candidate B](evidence/20261219/tic52869343/comparison.pdf)
and a [provisional decision](contracts/tic52869343_followup.yaml).
The [candidate inventory](evidence/20261219/tic52869343/models.yaml) and
[tracking record](evidence/20261219/tic52869343/tracking.yaml) keep companion
identification incomplete.

Check the earlier follow-up from the repository root with the [pinned reader](requirements.txt).
Its decision and inventory use the portable files. The three product audits
also need the local objects under `results/trial-store/`.

```bash
d=mceg/evidence/20261219/tic52869343
mceg check mceg/contracts/tic52869343_followup.yaml --decision followup_interpretation --root .
mceg coverage . --inventory "$d/models.yaml" --tracking "$d/tracking.yaml" --stage exploration
for product in mass multi comparison
do
    mceg audit "mceg/products/tic52869343_$product.json" --root . --artifact-locations "$d/locations.json"
done
```

### TIC 63082902

The [four-page English analysis note](evidence/20261220/tic63082902/tic63082902_en.pdf)
adds two white dwarf radius plots to the [three-page report](evidence/20261220/tic63082902/tic63082902_report.pdf).
The first three pages follow the TIC 52869343 layout with Figures 1–3, an
aperture comparison and [39 posterior intervals](evidence/20261220/tic63082902/comparison/posterior.csv).
Its DA fit shares one free radius between occultation and emission.
The [Selection 5 review](evidence/20261220/tic63082902/README.md) also links
[Figures 1–3 with independent light fractions](evidence/20261220/tic63082902/report/tic63082902_figures_1-3.pdf)
and the [Japanese research note](evidence/20261220/tic63082902/report/tic63082902.pdf).
The [decision](contracts/tic63082902_followup.yaml) reports the opaque radius
limit separately from the conditional DA radius inferred with XP and GALEX.
The [candidate tracking record](evidence/20261220/tic63082902/tracking.yaml)
leaves physical inflation unresolved. The [reproduction guide](evidence/20261220/tic63082902/reproduction.md)
covers both report editions and the underlying trials.

Run `bash scripts/tic63082902/audit.sh` from the repository root with the
[pinned reader](requirements.txt). Add `--objects` for all 30 product audits
using the local trial store.

### TIC 274625582

The [26 December joint fit](../catalogs/tic274625582/joint/README.md) uses
11 TESS primary and six secondary windows, 645 Gaia along-scan positions
and 29 radial velocities. Its [conditional estimates](../catalogs/tic274625582/joint/parameters.csv)
and [sampling checks](../catalogs/tic274625582/joint/diagnostics.json)
apply to a local crossing model. The
[tracking record](evidence/20261226/tic274625582/tracking.yaml) leaves
the companion and the source of the brightening unresolved.

Run the [pinned reader](requirements.txt) from the repository root.
Expect a pending exploration record and an unknown identity assessment.
The numerical checks and the decision pins can be verified offline.

```bash
d=mceg/evidence/20261226/tic274625582
mceg coverage . --inventory "$d/models.yaml" --tracking "$d/tracking.yaml" --stage exploration
mceg check "$d/joint.yaml" --decision interpretation --root . --no-trial-guidance
for review in conditional_fit_review identity_review
do
    mceg check "$d/joint.yaml" --assessment "$review" --require-handling --root . --no-trial-guidance
done
```

The [Selection 6 candidate](../catalogs/tic274625582/pulse/README.md) has a
[three-page English note](../catalogs/tic274625582/pulse/tic274625582_en.pdf)
and a [pulse position record](evidence/20261225/tic274625582_pulse.json).
Ten of twelve measured offsets lie within the 95th percentile of the
same-sector injection offsets. The physical source remains uncertain.
The note includes the two SAP folds and the light curves at the predicted
secondary eclipse. The [earlier timing checks](evidence/20261225/tic274625582_eclipses.json)
remain available separately.

## Current primary analyses

| Analysis | Adopted evidence | Manuscript use |
| --- | --- | --- |
| Manuscript support-file locations | [Relocation record](evidence/20261210/paper_materials_relocation.json), [materials and commands](../paper_materials/README.md) | Figure and table reproduction; submission dependencies unchanged |
| Survey sample and selection counts | [Selection-accounting record](evidence/20261210/manuscript_search_selections.json) | Abstract; Section 2; Summary |
| SLB6 pixels | [Follow-up review](evidence/20261207/tic382044802/review.json), [bundle](evidence/20261207/tic382044802/pixel_bundle_review.json), [centroid-tail interpretation](evidence/20261208/tic382044802/centroid_tail_review.json) | Figure 1; 35 events / 2345 injections |
| SLB5 pixels | [Retained PRF index](evidence/20261208/tic272090787/pixel_index.json) | Contamination discussion; 10 primary + 7 secondary events |
| SLB6 WD+MS with secondary | [DA primary/secondary fit](evidence/20261208/tic382044802/secondary_fit.json), [Figure 2 update](evidence/20261208/tic382044802/secondary_figure2.json), [numerical adoption](evidence/20261208/tic382044802/secondary_manuscript_numbers.json) | Figure 2 (lower); Table 1; Figure 5 |
| SLB6 primary-only reference | [Primary-only epoch fit](evidence/20261207/tic382044802/joint_primary_epochs.json), [original sky-inset display](evidence/20261208/tic382044802/figure_update.json) | Historical results and the original SAP prediction check |
| SLB6 NS+MS (historical) | [Independent NS-limit fit](evidence/20261208/tic382044802/ns_joint_primary_epochs.json) | Removed from the current manuscript fit section and table |
| SLB5 WD+MS | [DA epoch refit](evidence/20261208/tic272090787/epoch_refit.json), [manuscript update](evidence/20261208/tic272090787/manuscript_update.json), [sky inset](evidence/20261208/tic272090787/sky_orbit_inset.json) | Figure 2 (upper); Table 1; Figure 5 mass |
| WD mass–period plot | [Updated SLB5 point](evidence/20261208/tic272090787/manuscript_update.json), [three literature additions and J1314 mass correction](evidence/20261208/figure4_literature_update.json), [WD mass label](evidence/20261209/figure4_wd_mass_label.json), [current five-system Yamaguchi comparison](../paper_materials/old_figures/period_mass_ultramassive_provenance.json) | Figure 5; SLB6 and SLB5 DA posteriors |
| WD cooling ages | [Mass--temperature propagation](evidence/20261209/wd_cooling_age.json), [provisional comparison and layout](evidence/20261209/age_comparison.json), [collaborator ages and BaSTI comparison](evidence/20261209/kemasuda_isochrone_adoption.json) | Figure 4; Table 1; SLB5 and SLB6 cooling ages |
| Primary-star isochrone ages and cooling-model comparison | [Kento Masuda adoption and BaSTI propagation](evidence/20261209/kemasuda_isochrone_adoption.json), [SLB6](../isochrone/tic382044802/README.md), [SLB5](../isochrone/tic272090787/README.md) | Figure 4; age discussion |

SLB6 WD adopts `slb6_secondary_DA_v4_20261208` (2000 draws per chain);
the NS fit adopts `nuts_gpu_ns` (3250). SLB5 adopts `full_DA` (2750).
All three use four chains and epoch astrometry in place of the catalogue
orbital/parallax term. Both WD fits include primary and secondary photometry;
the NS fit includes primary photometry only. SED data are outside these joint
likelihoods. The SLB6 DA posterior uses 40 primary and 36 secondary PDCSAP
windows and the original Gaia epoch data. It is adopted in Figure 2, Table 1,
the text's WD numerical results, and Figure 5. The supplemental [SAP prediction
check](evidence/20261209/tic382044802/phasecurve_secondary_update.json) uses
the same posterior and 100,536 points after excluding all 76 fit windows.
Current Figure 3 uses the [full-phase display](../paper_materials/old_figures/tic382044802_phasecurve_full_phase_provenance.json):
122,346 points including primary and secondary events, intrinsic beaming and
ellipsoidal predictions, and one residual panel. Its renderer is
`paper_materials/plot_phasecurve_results.py`; the masked comparison and amplitude
diagnostics remain supplemental products.
The [numerically equivalent Kepler derivative](evidence/20261208/tic382044802/secondary_fit_acceleration.json),
[sampler configuration review](evidence/20261208/tic382044802/secondary_sampler_review.json),
and [legacy source compatibility checks](evidence/20261208/tic382044802/secondary_legacy_compatibility.json)
record the execution and reproduction support for this fit.

The historical NS receipts retain their original manuscript-adoption statements;
the current manuscript no longer includes that model in the fit section or table.
Figure 2 places SLB5 above SLB6; Table 1 lists SLB5 then SLB6, including
cooling ages and noise terms. The full-phase SAP display is Figure 3, the age
comparison is Figure 4, and the period–mass comparison is Figure 5. Reproduction
tasks `figure2` and `figure3` retain the SLB6 and SLB5 fit renderers, respectively;
`figure4` produces the earlier period–mass plot. Current Figures 3–5 are rendered
from [paper_materials](../paper_materials/README.md). SLB5's `old_BB`, atmosphere transports and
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

The supplemental [SLB6 phase-curve prediction check](evidence/20261208/tic382044802/phasecurve_prediction_check.json)
compares frozen beaming and ellipsoidal predictions with SAP outside the
fiducial windows. Its linear-baseline diagnostic gives 432 +/- 43 ppm for
beaming (prediction 421 ppm) and 31 +/- 39 ppm for ellipsoidal modulation
(prediction 48 ppm at assumed alpha=1.3). These are sector-bootstrap errors;
structured residuals and correction sensitivity remain. This is evidence
about previously unused phases. Its later [manuscript adoption](evidence/20261208/tic382044802/phasecurve_manuscript_update.json)
added Section 3.1 and the then-numbered Figure 5 in `doc_SLB6` at commit
`af048e0`, without changing the joint posterior or Table 1. These dated records
predate the current full-phase Figure 3.

The [manuscript archive and cooling-age table record](evidence/20261209/manuscript_figure_archive_and_cooling_table.json)
documents the earlier move to `doc_SLB6/old_figures/` and addition of derived
WD cooling ages to Table 1. The [later relocation](evidence/20261210/paper_materials_relocation.json)
retains helper files in `paper_materials/`; all six included figure PDFs now
reside at the manuscript repository root. Historical paths and hashes are preserved.

The manuscript now adopts Kento Masuda's isochrone results from the merged
`isochrone-results` branch at `854fb0d`: SLB6 is 2.40 [1.99, 2.78] Gyr and
SLB5 is 3.67 [1.01, 8.19] Gyr. These replace the earlier local GALAH/FEROS
trial ages. The [adoption record](evidence/20261209/kemasuda_isochrone_adoption.json)
identifies the saved chains, inputs, jaxstar revision, validation and limitations.
Figure 4 retains the correlated-posterior Montreal cooling ages and adds BaSTI
intervals using the same WD samples with explicit boundary extrapolation.
The collaborator's progenitor-lifetime comparison and suggested stellar priors
remain separately available under `isochrone/`; the adopted joint binary fits
have not been rerun with those priors.

Figure 4 places isochrone age on the horizontal axis and WD cooling age on
the vertical axis, [both on logarithmic scales](evidence/20261209/age_comparison_log_axes.json).
The [IK Peg reference record](evidence/20261209/age_comparison_ikpeg.json)
documents the separately plotted literature age range and its citations.

## Record scope

The December 8 fit records remain evidence indexes. The December 13 contract
adds separate numerical and physical assessments for the two adopted DA fits.
Only the selected numerical interfaces at the checked draws have support.
Physical adequacy remains `unknown` for both systems. The older SLB5
catalogue-summary contract retains its original scope. WD radii depend on
the cooling relation. SLB6's WD and dark-companion fits do not independently
settle companion identity. Pixel injections do not calibrate unresolved blending or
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

The later [top-level cleanup](evidence/20261208/top_level_cleanup.json) moves
the remaining root Python files, launchers, environment lists and pixel guide
into their corresponding directories. The original source bytes remain in a
separate snapshot; verification checks both those bytes and the pinned current
files. Actual-data likelihood values and gradients for all three adopted models
are unchanged at the checked saved-chain points. Figure/table reproduction and
the beaming validation pass; no new sampling or physical assessment is implied.

The [publication consolidation](evidence/20261210/publication_cleanup.json) retains the
remaining analysis code and selected inputs, reconciles the current manuscript
guidance, and records successful figure/table reproduction from a checkout
containing only tracked files. The completed survey records and adopted
posteriors are preserved.

## Historical records and contract checks

The [pre-reorganization index](history/pre_reorganization_20261208/README.md)
contains the former repository/model READMEs, search logs, exact source-layout
snapshot and path mapping. Historical source hashes refer to that layout.
Use the [historical MCEG pin](requirements-historical.txt) for the archived
checks. The package version alone does not identify the implementation.

```bash
python3.12 -m venv .venv-mceg-history
.venv-mceg-history/bin/python -m pip install -r mceg/requirements-historical.txt
.venv-mceg-history/bin/python -m scripts.history /tmp/gaiatessslb-historical
.venv-mceg-history/bin/mceg check mceg/contracts/joint_slb_jax.yaml \
  --assessment production_diagnostics_review --root /tmp/gaiatessslb-historical --json
.venv-mceg-history/bin/mceg check mceg/contracts/tic382044802_followup.yaml \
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

The current verifier checks the [archived verifier bytes](../scripts/search/archive/check_manuscript_search_selections_20261210.py.txt)
against the original hash. Recompute the counts and verify the inputs with
the Python standard library.

```bash
python scripts/search/check_manuscript_search_selections.py
# Also verify the pinned manuscript commit in an available doc_SLB6 checkout:
python scripts/search/check_manuscript_search_selections.py --manuscript-repo /path/to/doc_SLB6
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

## Single-event reviews and Selection 3 completion (2026-12-12)

The [Selections 1 and 2 review](evidence/20261212/selection12_single_review.json)
covers 3,310 archived triggers. The [review table and guide](../catalogs/selection12_singles/guide.md)
retain the original batch labels. The manuscript moves 177 WD triggers
from batch S2 into Selection 1. This accounts for the two different
breakdowns of the same 3,310 events.

For Selection 3 the [launch](evidence/20261212/selection3_search_launch.json),
[execution receipt](evidence/20261212/selection3_execution_finish.json)
and [completion record](evidence/20261212/selection3_search_complete.json)
account for 2,122 new sources. Of these, 2,089 have usable photometry in
17,270 target–sector pairs. The other 33 are coverage gaps. Paths in the
execution receipt are relative to the repository. This interim record
had one pending target. Use the [final progress](../results/selection3_search_20261212/completion/progress.json)
for counts. The [first](../results/selection3_search_20261212/runtime_revision_001/transition.json)
and [second](../results/selection3_search_20261212/runtime_revision_002/transition.json)
runtime updates account for the [final source hashes](../results/selection3_search_20261212/completion/run_manifest.json).
Publication flags refer to the time of execution. The full runtime
archive remains local.

The [first review](evidence/20261212/selection3_search_review_001.json)
and [second review](evidence/20261212/selection3_search_review_002.json)
precede the [final high-priority single-event review](evidence/20261212/selection3_search_review_003.json).
The [137 events on 101 stars](../catalogs/selection3_singles/guide.md)
include 103 FPs, 33 likely FPs and one unresolved brightening on TIC 396367534.
Lower-priority and periodic triggers remain outside this single-event table.
No additional robust SLB was identified in these reviews.

The [light-curve review](evidence/20261212/lc_lookalikes.json) selects
[123 pulse-like FPs on 118 stars](../catalogs/lc_lookalikes/guide.md)
from the three batches. The review receipts cover the original local
archive, including large figures and duplicates omitted here.

## Gaia DR4 – TESS pulse search catalog (2026-12-13)

The [v0.1.0 snapshot](evidence/20261213/pulse_catalog.json) records
SLB5 and SLB6, four examples of stellar variability and 123 photometric
false positives on 118 targets. The [display arrays](../catalogs/pulse_catalog/)
and [build instructions](../docs/README.md) reproduce the site and its
457 figures without the survey caches. The [verification record](evidence/20261213/pulse_catalog_site_v0.1.0.json)
includes the build, CSV hashes and independent reproduction checks.

Selection 1 includes the faint white dwarf extension, following the
[manuscript census](evidence/20261210/manuscript_search_selections.json).
Selection 2 covers neutron star and black hole hypotheses. Selection 3
adds matched spectroscopic and astrometric orbits. The three channels
contribute 115, 6 and 3 catalog targets, respectively. Review IDs retain
their original batch prefixes.

The Selection 3 heartbeat-like signal on TIC 70983169 has a fixed-orbit
comparison. TIC 143150847 is a morphology-based heartbeat candidate.
The two further comparisons show eclipses or recurrent dips. This small
set does not measure the prevalence of variable stars. Only the two SLBs
have Gaia epoch panels in the snapshot. The additional PRF localizations
are diagnostics and preserve the earlier classifications.

In Sector 105 the 31 listed targets share one interval. A fixed-window
test also found a positive contrast in 324 of 340 other TESScut targets
and 21 of 22 SPOC SAP series. The median SPOC contrast decreases from
1,644 ppm in SAP to 99 ppm in PDCSAP. Its physical cause remains open.

## Selection 4 · SB1 systems without astrometric orbits (2026-12-15)

The [launch](evidence/20261213/selection4_launch.json) and
[final search record](evidence/20261215/selection4_search.json) cover 61,079
previously unassessed Gaia DR4 sources. After the aperture and coverage audit,
60,157 stars had usable photometry in 362,466 target–sector pairs. Another
662 stars had no coverage and 260 had no usable samples. Neither group counts
as a nondetection. No new high-confidence SLB was identified in the review.

The [review checks](evidence/20261215/selection4_review.json) separate
289 false-positive triggers on 261 stars from the subset of 96 on 94 stars
that passed both photometric screens. Of the 112 triggers passing those
screens, eight others coincide with variability and eight have low priority.
Ten systems are provisional heartbeat candidates. The selected reviews do
not measure survey completeness.

**TIC 165313195 remains on hold.** A foreground conjunction is consistent
with its 55 Gaia velocities. Outside discovery sector 22, the mean peak falls
from 842 ppm in PDCSAP to 443 ppm in SAP and 126 ppm in an independent
2.5-pixel aperture. In that aperture 21.28% of shifted controls reach the
tested height. The repeat is sensitive to the extraction. The shifted windows
overlap, so the fraction does not give a calibrated false-alarm probability.

The [v0.2.0 catalog extension](evidence/20261215/pulse_catalog.json) adds
105 targets to the original 124. The [v0.2.0 event ledger](../catalogs/selection4/false_positives_v0.2.0.csv)
includes a reason for each of the 289 FP decisions. Ten of the 96
illustrated events coincide with the shared Sector 105 signal, bringing
that group to 41 stars. The [local build record](evidence/20261215/pulse_catalog_site_v0.2.0.json)
documents the offline rebuild, input checks and HTML verification.

## Moving sources in Selections 1–4 (2026-12-15)

The [v0.3.0 review](evidence/20261215/moving_sources.json) screened 41,720
single triggers. It tested 5,038 archived and 2,048 additional TESS image
sequences independently of Gaia conjunction timing or repetition. The
[review ledger](../catalogs/moving_sources/review.csv) includes 1,999
nominations outside the earlier illustrated sample. Of these, 109 had
inconclusive motion and two lacked usable native-cadence photometry.

The [additions](../catalogs/moving_sources/README.md) include 1,702 new
MOVE classifications and 186 previously identified crossings on 1,684
TICs in total. The two events on TIC 17592832 (Gaia DR4 667904492982561792)
span 8.00 and 8.25 pixels in Sectors 44 and 72. The [Selection 4 ledger](../catalogs/selection4/false_positives.csv)
retains all 289 original rows and adds 1,268 new ones. TIC 165313195 stays
on hold. The search does not establish completeness or identify individual
Solar System objects.

The [local build record](evidence/20261215/pulse_catalog_site_v0.3.0.json)
covers 1,887 target pages and 2,107 illustrated FP events. It records the
independent offline build, input hashes and HTML checks.

## Selection 5 catalog review (2026-12-20)

The [final coverage ledger](../catalogs/selection5/coverage.csv) counts
18,765 Gaia sources once each. Two late archive responses and four
aperture rechecks resolve all six pending targets from the five search
passes. We searched 118,074 target–sector pairs for 18,464 sources.
235 sources had no requested sectors and 66 had no usable measurements.
The [review record](evidence/20261220/selection5_review.json) retains
the original checkpoints under `search` and `screen`. Use `coverage` for
the reconciled totals of 26,684 single and 684 periodic triggers.
The [search completion record](evidence/20261220/selection5_search.json)
agrees on the coverage, candidate identities and three review ledger
hashes. Its aperture tests use a different extraction from the joint fits.

The [review ledgers](../catalogs/selection5/README.md) and
[atlas](../catalogs/selection5/review.pdf) cover 205 high-priority
and 27 supplemental triggers. Of 220 single events, 136 have an FP
explanation, 66 are likely FPs and 18 remain open. The 12 periodic
decisions comprise two SLCs, six variables, one hold and three open
cases. Eight alternate-orbit entries use a separate ledger. The late
Sector 82 trigger on TIC 299154497 is a separate image-motion check.

The [v0.4.0 catalog extension](evidence/20261220/pulse_catalog.json)
adds 14 illustrated targets including both SLCs. The main table uses
the candidate joint fits. Separate panels show the original survey
windows and the Sector 46 crossing by asteroid (71543) on TIC 63082902.
The [local build record](evidence/20261220/pulse_catalog_site_v0.4.0.json)
records site checks and outstanding interpretations. The trigger review
is selective and the single-pulse injection tests do not establish
survey completeness. The public site has not been updated by this build.

### Complete periodic review

The [periodic record](evidence/20261220/selection5_periodic_review.json)
extends the initial review to all **684 primary periodic triggers**.
The [ledger](../catalogs/selection5/periodic_review/all.csv) and
[atlas](../catalogs/selection5/periodic_review/atlas.pdf) include
the 12 earlier decisions and the remaining 672. The five
[alternate orbit checks](../catalogs/selection5/periodic_review/alternatives.csv)
reuse three targets. The single-event review is unchanged.

At the search width, 162 of the 672 had fewer than three measurable cycles.
Another 411 had combined S/N below four and 31 fell below three when
we omitted the strongest cycle. Of the remaining 68, 56 lacked a shared
transit in the sampled orbits. All 12 others exceeded the point-lens
height allowance. Repeating the test at the predicted width yielded
no new SLC. The [methods and individual checks](../catalogs/selection5/periodic_review/README.md)
include Gaia epoch velocities for 39 targets and explain the limits
of the finite orbit sample. Both SLCs remain provisional.

The [v0.4.1 build record](evidence/20261220/pulse_catalog_site_v0.4.1.json)
documents the local catalog update. The joint model selections are unchanged.

## Selection 5 · TIC 52869343 (2026-12-19)

The [individual pixel review](evidence/20261219/tic52869343/pixel_review_ja.md)
and [evidence record](evidence/20261219/tic52869343/pixel_review.json)
retain this source for follow-up. A fixed 3.42-hour profile gives a positive
amplitude in all 12 usable conjunctions and a mean peak of 1,171 ± 175 ppm.
The location is consistent with the target. A neighbour 6.34 arcsec away
remains unresolved. The best circular astrometric inclination lies outside
the crossing range, though a crossing orbit fits nearly as well.

The identification and companion type remain open. The review uses the
discovery exposures and gives no survey-wide false-alarm probability or
Selection 5 census. The adopted joint fits are unchanged.

## Selection 5 · TIC 260476144 and TIC 178968052 (2026-12-20)

The [individual review](evidence/20261220/selection5_pair/README.md),
[diagnostic plots](evidence/20261220/selection5_pair/pair_review.pdf) and
[evidence record](evidence/20261220/selection5_pair/review.json) cover two
exploratory follow-ups. TIC 260476144 remains on hold. Its 20.30276-day
signal gives 286 ± 139 ppm in 52 usable PRF windows and 141 ± 116 ppm
when the background is quiet. The predicted white-dwarf pulses are
generally smaller.

For TIC 178968052, all five comparison stars brighten during the Sector 108
event. The sensitivity to background subtraction and the changing location
favor a shared systematic. The source of any residual flux remains open.
Neither review changes a survey disposition or an adopted joint fit.

## Selection 6 · OpenOrbit and TESS, December 2026

The [frozen results](../catalogs/selection6/README.md) and
[exploratory evidence](evidence/20261223/selection6/README.md) cover
74,620 distinct Gaia DR4 sources. The four references are recovered.
No additional SLB is adopted. The [public contract](contracts/selection6.yaml)
records checks available from this checkout. The [original review](evidence/20261223/selection6/full/verification.json)
records the full local scope. Physical identification remains open. The scoped
[inventory](evidence/20261223/selection6/models.yaml) and
[tracking record](evidence/20261223/selection6/tracking.yaml) preserve
the existing manuscript model scope.

The [v0.5.3 build record](evidence/20261226/pulse_catalog_site_v0.5.3.json)
for GaiaTessSLB v1.1.2 covers 1,994 distinct Gaia DR4 sources. The
Selection 6 list contains three candidates and 95 targets with false-positive
signals. Five of the 98 targets also appear in Selections 1–5. The
[archived survey](evidence/20261223/selection6/README.md) retains the full
sample. The [joint fit](evidence/20261226/tic274625582/joint.yaml)
leaves TIC 274625582 at candidate status.

The [v0.5.1 build record](evidence/20261225/pulse_catalog_site_v0.5.1.json)
links the [OpenOrbit snapshot](evidence/20261225/pulse_catalog.json) to the
English catalog in GaiaTessSLB v1.1.1. The combined table counts 75,951
distinct DR4 sources. It lists TIC 274625582 as a provisional SLC alongside
the two Selection 5 candidates. The archived review retains its original
follow-up priority for TIC 274625582.

### TIC 274625582 · eclipse and pixel checks

The [25 December follow-up](evidence/20261225/tic274625582_eclipses.json)
records a possible dip 4.8–5.5 hours before the pulse. Fitting the two windows
together gives −148 ± 56 ppm for the dip. The archived seasonal prediction
test gives +56 ± 64 ppm. At the predicted occultation 20.39 days after the
pulse, six usable windows give −9 ± 62 ppm. The
[difference images and controls](../catalogs/tic274625582/README.md)
leave the source of the light uncertain. The SLC classification remains
provisional. Review independent timings and resolved photometry before
interpreting a companion flux ratio.
