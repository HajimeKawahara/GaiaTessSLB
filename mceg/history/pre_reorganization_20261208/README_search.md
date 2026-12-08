> Historical record captured before the 2026-12-08 reorganization. Commands and scientific status are dated; links point to retained files where available. The exact original bytes are in `source.tar.gz`.

# Gaia–TESS self-lensing search
Search-workspace snapshot through 2026-12-07. See [README.md](../../../README.md) for the merged repository, production GPU environment and current TIC 272090787 posterior. The earlier model and transfer sections below describe the original local CPU checks; production results and newer MCEG assessments take precedence. Survey-wide cached light curves, images and orbit draws are not all included in Git.

The 2026-12-07 coverage extension and fixed WD/NS/BH pilot are complete. **The new pilot retains TIC 382044802 as an unconfirmed periodic self-lensing candidate, compatible with a heavy WD.** It does not establish an NS or BH companion, and its publication status has not been established. The earlier TIC 272090787 recovery is already published according to the user.

The current [aggregate ledger](../../../results/all_assessed_status.csv) has **3,979 unique assessed targets**, of which **3,912 have searched photometry in 24,932 target-sector pairs**; 67 lack usable photometry. It contains two retained periodic targets including the known recovery, and fourteen unclassified single events. [Aggregate counts](../../../results/all_assessed_summary.json) distinguish the dated batches. This exploratory search does not establish detection completeness or an occurrence rate.

## Coverage and compact-companion extension (2026-12-07)

The TESScut audit succeeded for all 3,829 previously assessed targets. Its 2,542 previously unsearched footprint matches in 1,504 targets are resolved: **1,245 additional target-sector pairs in 700 targets were searched**, and 1,297 footprints were unusable because of detector coverage or unavailable cutout data. All 338 positive triggers were manually reviewed, including 43 independent image checks; none was retained. Footprints without usable photometry are not nondetections. See the [coverage summary](../../../results/coverage_extension_20261207/summary.json), [sector outcomes](../../../results/coverage_extension_20261207/sector_outcomes.csv), and [per-target coverage](../../../results/coverage_extension_20261207/target_summary.csv).

Expanded Gaia retrieval returned 212,506 source/model rows, yielding 17,488 ranked distinct sources. Requiring catalogue `logg >= 3.5` leaves 10,770 sources; this is a broad dwarf/subgiant proxy, not an MS classification. After excluding earlier targets, the fixed pilot selected the first 50 sources per mass hypothesis by ranking score. **All 150 were searched**, using available supplied light curves plus TESScut fallback for missing sectors, with no predicted-conjunction-window cut.

| Selection hypothesis | Targets searched | Target-sector pairs | Retained periodic targets | Unclassified single events |
| --- | ---: | ---: | ---: | ---: |
| WD | 50 | 299 | 0 | 1 |
| NS mass | 50 | 314 | 1, also compatible with WD | 0 |
| BH mass | 50 | 229 | 0 | 0 |
| Total | 150 | 842 | 1 | 1 |

All 892 requested pilot target-sector pairs are resolved: 842 searched and 50 unusable. The 69 periodic triggers were manually reviewed: 68 rejected and one retained. Of 122 single-pulse triggers, 121 were rejected and one remains unclassified. Twenty-four single triggers received pixel checks; the periodic candidate received eight separate, time-spaced image checks. The final accounting has zero unresolved processing errors or pending manual reviews. Three pilot sectors do not resolve the expected pulse duration at their native cadence; all period grids stayed below their resolution cap.

See the [pilot summary](../../../results/compact_pilot_20261207/summary.json), [per-target results](../../../results/compact_pilot_20261207/target_summary.csv), [periodic decisions](../../../results/compact_pilot_20261207/periodic_vetting.csv), and [single-event decisions](../../../results/compact_pilot_20261207/vetting_decisions.csv). TIC 392864935/S41 is the retained ambiguous single event: its approximately 2,166 ppm positive residual has only one sufficiently covered nominal-period epoch, unfavorable sampled Gaia timing, and unresolved neighbor/background contamination. It is not counted as a Gaia-associated SLB candidate. Two initially plausible TIC 402024660/S43 pulses are moving-source crossings; sequential images show the sources traversing the aperture.

**TIC 382044802 (Gaia source 4763604543604790272)** has a search period of 21.70523886 days, consistent with Gaia's 21.70503514 +/- 0.00129022 days. The positive box excess is 252 ppm and the selected width is 5.03 hours. Local pulse-template peaks average 323 ppm in PDCSAP, with a formal 14 ppm error and 21 ppm scatter-based standard error across epochs. These are exploratory search measurements, not physical joint-fit parameters or calibrated detection significances.

All 38 sufficiently covered predicted epochs have positive PDCSAP template amplitudes; 37 of 38 SAP amplitudes are positive. Independent apertures at eight epochs selected by time, without amplitude cuts, also show positive amplitudes. The aligned difference-image stack peaks near the target, while several individual images have low SNR or dipole residuals. This is qualitative localization, not a precision PRF-centroid result; unresolved blends remain possible. Forty-two usable sectors were searched, and two additional footprint sectors fall outside the science region. See the [candidate diagnostic figure](../../../results/compact_pilot_20261207/tic382044802/candidate_diagnostics.png), [numerical summary](../../../results/compact_pilot_20261207/tic382044802/candidate_summary.json), and [all predicted-epoch fits](../../../results/compact_pilot_20261207/tic382044802/all_predicted_pulses.csv).

The nominal companion mass is 1.08 solar masses from the dark-photocentre assumption and 1.03 from the catalogue RV orbit with the adopted primary mass/inclination. The NS selection label comes from uncertainty overlap with draws truncated below 1.2 solar masses; its conditional median of 1.23 is not an unconstrained mass measurement. A heavy WD is plausible. Gaia foreground timing supports the signal; no physical classification or novelty claim is made.

The Gaia DR4 epoch products for TIC 382044802 are now cached. [Epoch RVs](../../../results/compact_pilot_20261207/tic382044802/gaia_epochs/epoch_rv_valid.csv) contain 31 valid single-lined transits over 2015 January–2020 January, with a median quoted error of 0.905 km/s. [Epoch astrometry](../../../results/compact_pilot_20261207/tic382044802/gaia_epochs/epoch_astrometry.ecsv) contains 84 FoV-transit records. The [AGIS-used AF subset](../../../results/compact_pilot_20261207/tic382044802/gaia_epochs/epoch_astrometry_af.csv) contains 681 finite CCD measurements in 77 transits over 2014 November–2020 January, with median formal AL error 0.102 mas. All original records remain available; the CCD measurements within a transit are not independent epochs. These are along-scan local-plane positions with scan angles and parallax factors, as described in the [Gaia epoch-astrometry data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html).

[Retrieval and quality checks](../../../results/compact_pilot_20261207/tic382044802/gaia_epochs/epoch_data_summary.json) record source IDs, transit uniqueness, time conventions, data selection and raw-response hashes. RV times are already barycentric TCB; astrometric spacecraft times require their supplied barycentric correction. Both derived tables include BTJD TDB. Reproduce with `OPENBLAS_NUM_THREADS=1 .venv/bin/python fetch_candidate_epochs.py`. No orbit refit has yet been performed. The existing AstroSpectroSB1 catalogue orbit shares observations with these data and must not be multiplied in as an independent likelihood in a future epoch-data fit.

The [remaining ranked dwarf/subgiant list](../../../results/compact_extension_20261207/remaining_ms_sources.csv) contains **10,568 unassessed sources: 7,138 WD, 3,368 NS-mass, and 62 BH-mass hypotheses**. The 150-target pilot is complete; the full expanded parent catalogue has not been searched. The [mass–period selection figure](../../../results/compact_extension_20261207/mass_period_selection.png) shows how this pilot extends the earlier WD selection.

The faint WD channel uses 12 <= G < 13, primary mass 0.3-3 solar masses, primary radius 0.2-3 solar radii, P = 50-1000 days, i = 80-100 degrees, and inclination error below 5 degrees. The sampled WD mass interval remains 0.3-1.4 solar masses; the cold-WD radius is only a ranking approximation.

The NS/BH channel uses G < 13 and 0.5 <= P < 3000 days. Astrometric solutions use i = 70-110 degrees and inclination error below 10 degrees. An additional SB1 channel selects mass functions above 0.15 solar masses and samples isotropic orientations. Both channels retain significance > 10, gof < 5, and parallax SNR > 10. Primary limits broaden to 0.3-30 solar masses and 0.2-20 solar radii. The nominal companion-mass prefilter is 0.8 solar masses, an edge-on minimum for SB1, followed by sampled masses of 1.2-100 solar masses, transiting geometry, and a detached-primary Roche-lobe check. The ranking sets the compact lens's occulting radius to zero.

“NS mass” (1.2-3 solar masses) and “BH mass” (>=3 solar masses) are working hypothesis labels, not classifications or exact physical boundaries. WD and NS ranges overlap. Astrometric masses assume a dark photocentre companion; luminous companions, triples, erroneous orbits, and uncertain stellar parameters remain possible. The SB1 mass-function prefilter is not complete for all massive primaries or low inclinations.

Spectroscopic omega resolves the foreground conjunction: only that branch is retained for AstroSpectroSB1 and SB1. Purely astrometric solutions retain both ambiguous branches. Gaia TCB epochs are converted to BTJD TDB. For P < 50 days, the pilot removes the first two orbital harmonics robustly and searches repeated positive box-shaped events within +/-3 catalogue period errors. P >= 10 day targets also use the single-pulse search; P < 10 day targets use the periodic search alone. Formal SNR values are uncalibrated, and all detections require manual light-curve/image review.

[Five scientific checks](../../../results/compact_extension_20261207/validation.json) pass: mass roots through 100 solar masses, isotropic SB1 geometry, injected pulses at 0.5 and 3 days, and the foreground branch of the four recovered TIC 272090787 pulses. They do not measure completeness; the earlier failed SLB3 blind control remains a limitation. The [final validation record](../../../results/compact_extension_20261207/final_validation.json) verifies the frozen selection, manual decisions, prior-ledger preservation, and accounting. All 2,087 added raw light-curve files passed SHA256 and FITS sector/target checks; processed-file hashes are also retained. Historical window/injection columns in the aggregate ledger are explicitly labelled as pre-extension diagnostics, not recomputed coverage probabilities.

The archive client now rejects interrupted transfers even when their HTTP status is 200, including truncated CSV responses. Official public TESS S3 copies are tried before MAST downloads where the product name supports them; one equivalent product was checked byte-for-byte. TESScut requests share a four-starts-per-second rate limit.

To regenerate final reports from the retained inputs and manual decisions:

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python validate_compact_extension.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python report_current_extensions.py --validate
OPENBLAS_NUM_THREADS=1 .venv/bin/python summarize_tic382044802.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python finalize_extensions.py
```

Initial acquisition used `expand_coverage.py audit`, `run_coverage_blocks.py`, `expand_compact.py fetch`, `run_compact_rank_blocks.py`, and `search_compact.py choose --per-class 50` / `search_compact.py run`. The dated ranking and target list are frozen. A fresh ranking must use the original prior-assessment snapshot, not the post-pilot aggregate, when reproducing this selection. Review tables contain manual decisions; regenerating plots does not perform review. Run `finalize_extensions.py` after any historical batch reports, which otherwise restore older aggregate ledgers.

The broader parameter-space motivation follows [Masuda & Hotokezaka (2019)](https://arxiv.org/abs/1808.10856); Gaia-based NS-mass targets also include wide eccentric systems, as illustrated by [El-Badry et al. (2024)](https://arxiv.org/abs/2405.00089). The joint WD model and its GPU/NUTS inputs were not changed.

## Extension across the nominal companion-mass boundaries

This fixed batch contains the **474 additional sources** in the [selection-relaxation audit](../../../results/selection_relaxation_audit.json). Only the nominal dark-companion-mass cut is removed. The Gaia orbital/quality, primary-star, covariance, and sampled positive-transit requirements are unchanged. At least one usable covariance draw must still have companion mass 0.3–1.4 solar masses, impact parameter below one, and positive predicted lensing amplitude. Of the new targets, 473 have nominal dark-companion masses below 0.3 solar masses and one is above 1.4. Selection uses uncertainty overlap; it does not identify these companions as WDs or enlarge the sampled mass interval.

| Stage | Result |
| --- | ---: |
| New targets assessed and matched to TIC | 474 |
| Targets with usable TESS photometry searched | 465 |
| Targets without usable TESS coverage | 9 |
| Supplied light-curve products downloaded | 3,106 |
| Usable target-sector light curves searched | 3,105 |
| Positive triggers with exploratory score >= 6 | 320 in 164 targets |
| Triggers manually reviewed in light curves | 320 |
| Triggers checked with independent pixel images | 145 |
| New periodic SLB candidates | 0 |
| Unclassified single events retained | 3 |
| Unresolved processing errors | 0 |

All selected available supplied sectors were attempted, without a predicted conjunction-window cut. Seven targets have no nominal TESScut sector coverage. TIC 71600715 and TIC 235687840 have nominal sector-92 coverage but lie outside the CCD science region. The QLP product for TIC 82460066/S46 has no usable photometry; its image fallback also places the target outside the CCD science region. These three image attempts are resolved coverage limitations. The nine targets without usable observations are not nondetections.

Most triggers are data-gap/step or eclipse-baseline residuals, ordinary variability, image dipoles, background structure, or displaced/moving signals. Two TIC 397486685/S72 image checks required allowing the predicted stray-light quality bit (2048) to inspect their cadences; both show extended image structure and were rejected. This diagnostic exception is recorded in [pixel_quality_exceptions.csv](../../../results/mass_boundary474/pixel_quality_exceptions.csv) and does not change the blind search's quality selection.

| Retained single event | Sector | Center (BTJD) | Search amplitude (ppm) | Template duration (hours) |
| --- | ---: | ---: | ---: | ---: |
| TIC 368630909 | 43 | 2489.312973 | 2,775 | 2.88 |
| TIC 8964320 | 70 | 3230.926696 | 1,041 | 4.80 |
| TIC 387143050 | 44 | 2505.677324 | 3,963 | 2.88 |

These events persist in native photometry and independent apertures, but have no usable additional nominal-period epoch demonstrating a repeat. Their timing is unfavorable under the finite usable Gaia covariance draws; TIC 387143050 has only six such draws. Image localization is not conclusive, and neighbor/background contamination remains possible. They are follow-up records, not new Gaia-associated SLB candidates. Amplitudes are exploratory search fits, and durations are template choices, not physical parameter measurements.

The [per-target table](../../../results/mass_boundary474/target_summary.csv), [summary](../../../results/mass_boundary474/summary.json), [320 decisions](../../../results/mass_boundary474/vetting_decisions.csv), [three retained events](../../../results/mass_boundary474/unclassified_single_events.csv), [review plots](../../../results/mass_boundary474/plots), and [validation record](../../../results/mass_boundary474/validation.json) preserve the results. Validation checks all 3,106 raw-file hashes and FITS target/sector identifiers, the fixed selection and search hashes, all recorded manual reviews, resolved product outcomes, and preservation of the prior 3,355 target rows. The aggregate at the end of this historical batch contained 3,829 unique targets; the current total is reported at the top of this README.

```bash
.venv/bin/python relax_mass_sample.py
export GAIA_TESS_BATCH=mass_boundary474
.venv/bin/python finish_sample.py query
.venv/bin/python finish_sample.py download
.venv/bin/python finish_sample.py search
.venv/bin/python ffi_remaining.py
.venv/bin/python pixel_vet.py
.venv/bin/python report_expansion.py
```

The fixed review sheets and decisions are manual records; regeneration does not perform visual review. Run this batch's report after the earlier historical reports to reconstruct its 3,829-target ledger; then run `finalize_extensions.py` to restore the current aggregate. It appends to the preserved pre-extension ledger in `results/mass_boundary474/history/`. The search and ranking code are unchanged. Only 346 targets have nonzero sampled geometry/conjunction coverage; this conditional fraction is not a detection efficiency. The earlier failed SLB3 blind control and uncalibrated search threshold still prevent a completeness or occurrence-rate inference.

## Completion of the original 19 targets

The original pilot searched 57 of 101 listed sectors, selecting sectors by sampled geometry/window coverage. Re-querying with the later batch's product selection adds six sectors, giving 107 selected available sectors. All 107 were searched with the existing completion-batch cadence/duration policy and no geometry/window cut. This closes 44 previously known gaps plus six newly listed sectors: **50 additional target-sector records across 16 targets**. The original 57 sectors were rerun for a consistent assessment.

| Stage | Completion result |
| --- | ---: |
| Targets searched | 19 |
| Selected available sectors searched | 107 / 107 |
| Previously unsearched sectors completed | 50 |
| Positive triggers with exploratory score >= 6 | 12 in 6 targets |
| Triggers checked with independent pixel images | 6 |
| Surviving SLB candidates or retained single events | 0 |
| Unresolved processing errors | 0 |

Four triggers are eclipse-baseline residuals and two are recurring variability. The six image-checked triggers comprise two features in TIC 18178958 and four template detections within one outlier complex in TIC 219345200. Their difference images have positive/negative stellar residuals, and independent aperture amplitudes are much smaller than the pipeline triggers. Native-cadence plots show pipeline/background disagreement or sharp outliers. The finite usable Gaia timing draws also miss these features; this conditional timing diagnostic does not identify their physical origin or exclude additional system components.

[Per-target results](../../../results/pilot_completion/target_summary.csv), [summary and audit counts](../../../results/pilot_completion/summary.json), [12 final decisions](../../../results/pilot_completion/vetting_decisions.csv), [review plots](../../../results/pilot_completion/plots), and [pixel diagnostics](../../../results/pilot_completion/pixels) retain the evidence. The [50 newly searched sectors](../../../results/pilot_completion/newly_searched_sectors.csv) and [six newly listed sectors](../../../results/pilot_completion/newly_available_sectors.csv) are recorded separately. Original pilot outputs remain under `results/`; pre-update aggregate ledgers are saved in `results/pilot_completion/history/`.

```bash
export GAIA_TESS_BATCH=pilot_completion
.venv/bin/python finish_sample.py query
.venv/bin/python finish_sample.py download
.venv/bin/python finish_sample.py search
.venv/bin/python complete_pilot.py
```

The fixed target list and manual decisions are retained in this batch. `complete_pilot.py` verifies all 107 raw-file hashes, source/sector accounting, search version, all final decisions and diagnostics, then replaces the 19 rows in the 250- and 3,355-target ledgers without appending duplicates. When rebuilding historical results, run it after those reports, which can restore the earlier pilot ledger, then run the `mass_boundary474` report above, followed by `finalize_extensions.py`, to restore the current aggregate ledger. The historical injection tests and failed SLB3 blind control remain sensitivity limitations; closing these sector gaps does not establish detection completeness.

## Expansion beyond the original query cap

The public [Gaia TAP capabilities](https://gea.esac.esa.int/tap-server/tap/capabilities) advertise a 50,000-row anonymous output limit, not 1,000. The original `TOP 2000` was a local query cap. Removing it with the same orbital and brightness cuts returned 20,766 main-catalogue rows; the supplementary catalogue contributes 437 rows, giving 21,040 unique sources. The stellar, conditional dark-companion-mass, and sampled-transit cuts leave 3,353 ranked sources. Excluding the previously assessed targets gives **3,105 new targets**, without truncating to a further 1,000.

A single wide parameter query timed out. Retrieval therefore used the complete source-ID query followed by cached, indexed parameter lookups in groups of 500. Every selected ID is accounted for; the smaller parameter requests are not a new selection cut. The exact requests, response files, and hashes are cached under `data/raw/`.

| Stage | Expansion result |
| --- | ---: |
| New targets assessed and matched to TIC | 3,105 |
| Targets with usable TESS photometry searched | 3,049 |
| Targets without usable TESS coverage | 56 |
| Supplied light-curve products downloaded | 18,512 |
| Usable target-sector light curves searched | 18,504 |
| Positive triggers with exploratory score >= 6 | 2,244 in 1,127 targets |
| Triggers with manual light-curve review | 1,960 |
| Conditional orbital-timing-only rejections | 284 |
| Triggers checked with independent pixel images | 671 |
| Retained periodic candidates | 1 target, 4 blind events |
| Retained unclassified single events | 10 in 10 targets |
| Unresolved processing errors | 0 |

The sector count is 9,694 TESS-SPOC, 5,097 QLP, 2,425 TARS, 1,268 SPOC, and 20 independent TESScut reductions. All selected available supplied sectors were attempted, including those with poor predicted conjunction coverage. Five multi-sector DIAMANTE aggregate products were excluded after verifying that their actual sectors were already represented by preferred products. Sector 1751 is a valid short sector and was retained.

Image fallback attempted 44 target-sector reductions: 20 were usable, 22 placed the target outside the CCD science region, and two were unavailable from TESScut. The unavailable responses were for TIC 397068394/S50 and TIC 98676800/S63 and explicitly said that sector information was missing; these were not classified as outside the detector. Of 28 initially unusable supplied products, 19 were recovered with image photometry and nine remain unusable with recorded reasons. The 56 targets without usable photometry are missing observations, not SLB nondetections.

### TIC 379370855: RV availability and complete TESS coverage

An archive audit on **2026-12-07** confirms that this target has ten publicly listed TESS sectors: **18, 19, 25, 52, 58, 59, 78, 79, 85 and 86**. The fresh MAST light-curve inventory and TESScut FFI footprint inventory agree exactly with the ten searched sectors. Their usable cadences span November 2019 to December 2024, with observing gaps and quality exclusions. No additional FFI-only sector was found for this source. This audit is specific to TIC 379370855: the survey's earlier fallback queried FFI coverage for targets with no supplied products or a failed product, and did not exhaustively audit FFI-only sectors for every other target.

Gaia DR4 `all_source_rvs` reports **29 valid RV transits** spanning 1,951 days, velocities from 12.19 to 30.68 km/s, and a mean epoch uncertainty of 2.20 km/s. The epoch data could not be retrieved: ESA returned HTTP 503 for repeated CSV, VOTable and POST requests, and the AIP mirror returned HTTP 502. **No epoch-RV fit was performed.** Request/response records are in `data/raw/followup_379370855_20261207/`.

The published **AstroSpectroSB1** solution already includes RV information: P = 571.674 +/- 0.824 days and K1 = 7.015 +/- 0.534 km/s. These give a mass function of 0.02043 solar masses and a companion mass of 0.416 solar masses for the adopted primary mass of 1.462 solar masses and inclination of 89.048 degrees. This is a catalogue-derived check, not an independent mass measurement or a WD identification.

**The orbital phase weakens the self-lensing interpretation of the single brightening.** Using the primary-star RV convention in [Gaia's combined-orbit model](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_combined/ssec_cu4nss_combined_processing.html), the foreground dark-companion conjunction is near BTJD 3363.996, about 282.823 days from the observed event at BTJD 3646.819. The opposite conjunction, with the companion behind, is near BTJD 3644.860. The 404 usable foreground-branch covariance draws all miss the event by at least 270.68 days. Those are finite conditional Gaussian draws, not a calibrated posterior exclusion. The earlier selection searched both conjunction branches without distinguishing the foreground component. Under the published orbit and dark-companion interpretation, the event does not have the required foreground-lens geometry; TIC 379370855 should not be prioritized as a self-lensing candidate. Its transient origin remains unclassified.

No other nominal-period recurrence of the observed bump lies in the usable TESS cadences. See the [coverage table](../../../results/full_sample/followup_379370855/tess_coverage.csv), [recurrence coverage](../../../results/full_sample/followup_379370855/nominal_period_coverage.csv), [assessment](../../../results/full_sample/followup_379370855/assessment.json), and [coverage/phase figure](../../../results/full_sample/followup_379370855/coverage_and_catalogue_phase.png). Reproduce the cached-data audit with `OPENBLAS_NUM_THREADS=1 .venv/bin/python inspect_379370855.py`. The ten input-file hashes, sector accounting and RV-branch sign checks passed; the unresolved task is retrieval and fitting of the actual epoch RVs when the public service becomes available.

### Periodic candidate: TIC 272090787

Gaia source **5213080743808714112** has four blind positive triggers in sectors 6, 27, 39, and 97. Their search-grid centers follow an approximate **79.60225-day** period, with a typical pulse amplitude of **1,000 ppm (0.1%)** and a nominal duration of **0.2297 days (5.5 hours)**. The four timing residuals are within ten minutes of a linear ephemeris. Native flux and independent image photometry support repeated positive pulses.

Forced fits at six additional observed epochs have positive amplitudes, but their reliability differs; these are not six additional independent blind detections. Sector 65 is weak, sector 94 has a dipolar image residual and baseline curvature, and sector 27 has relatively diffuse/displaced localization. The expected sector-88 event falls in a gap. See the [folded profile](../../../results/full_sample/candidate_272090787/folded_pulse.png), [all predicted epochs](../../../results/full_sample/candidate_272090787/all_predicted_pulses.png), and [candidate assessment](../../../results/full_sample/candidate_272090787/assessment.json).

Gaia gives **79.566936 +/- 0.011665 days**, a difference of about **3.03 Gaia formal standard errors**. The photometric estimate has no calibrated period uncertainty, so this ratio is not a joint significance. The nominal companion mass is **0.620 solar masses only under the negligible-companion-light assumption** and adopted primary mass; it is not a WD identification or a mass measured from the pulses. Blends, orbit systematics, and other variable-star explanations remain unresolved. No novelty claim is made. The subsequent PRF and epoch-RV checks below support the association and a companion mass near 0.62 solar masses; the companion nature remains unconfirmed.

### TIC 272090787: stellar properties and secondary check

The catalogue parameters describe a **solar-like G-type dwarf**, not a measured spectral classification. Gaia gives Teff = 5,522 K, log(g) = 4.50, [M/H] = +0.36, mass = 1.03 solar masses and radius = 0.94 solar radii. The adopted bias-corrected parallax gives about 123 pc; G = 10.54 and T = 10.05. The TIC independently labels it DWARF, with mass 1.04 and radius 0.97, but its older temperature estimate is 5,787 K. These are model-dependent catalogue estimates for an unresolved binary. The source is in Chamaeleon, also TYC 9385-01210-1 / 2MASS 07425931-7711196. A usable SIMBAD record or measured spectral type was not retrieved. See [parameters and provenance](../../../results/full_sample/candidate_272090787/star_parameters.json).

**A shallow secondary-occultation feature is present near phase 0.5, but remains tentative.** The primary ephemeris is fixed at BTJD 1488.762167 + 79.60225039 N. An exposure-integrated box of duration 0.22969 days (5.5 hours, fixed rather than measured) was scanned over +/-2 days around the opposite conjunction, with local quadratic baselines and 10-minute/native-cadence bins. Both Gaia conjunction branches were considered. The covariance draws give a relative-phase 95% interval of about +/-1.23 days and a 99.7% interval of +/-1.85 days after anchoring to the photometric ephemeris. The nominal Gaia branches are at phase 0.49568 or 0.50432; their uncertainties admit phase 0.5.

Seven epochs have full event coverage: sectors 11, 34, 37, 66, 87, 90 and 93. The predicted phase-0.5 event between sectors 63 and 64 is in a gap. In the four SPOC/TESS-SPOC epochs, the strongest fixed-duration fit lies at phase **0.50026** (30 minutes after exact half-period), with depth **325 +/- 53 ppm** under formal white-noise errors. At the same phase, SAP gives **377 +/- 52 ppm**. The four individual corrected depths are 245, 470, 235 and 254 ppm; sector 34 provides the clearest individual decrement. SAP and corrected flux share exposures and are not independent detections.

The formal significance is optimistic: the off-phase S/N scatter is 2.30 times the nominal white-noise expectation, giving an illustrative error of 123 ppm and scaled S/N of **2.65**, not a calibrated detection significance. Phase/duration trials and the parent survey selection are uncalibrated. Changing quadratic baseline half-windows from 0.75 to 2.5 days changes the depth from about 429 to 236 ppm; linear baselines are less stable. Alternate trial widths of 0.12, 0.35 and 0.5 days were retained in the scan. No precise duration, global false-alarm probability, companion temperature or calibrated upper limit is inferred.

Independent 9x9 image checks were completed at all seven epochs. Sector 34 has fading in the stellar core in both halves, with about 500 ppm depth in 1.6- and 2.2-pixel apertures. Sector 11 has weak core fading with an adjacent positive residual. Sectors 37, 66, 87, 90 and 93 have varying degrees of dipolar residuals, baseline changes or pipeline disagreement. In particular, the 2,187 ppm TARS dip in sector 87 falls to about 607 ppm in an independent aperture and has a strong image dipole; it is not reliable supporting evidence. These checks leave a plausible secondary feature while unresolved blends, stellar variability and image systematics prevent confirmation.

- [Folded secondary profile](../../../results/full_sample/candidate_272090787/secondary/secondary_folded.png), [individual epochs](../../../results/full_sample/candidate_272090787/secondary/secondary_epochs.png), and [phase scan](../../../results/full_sample/candidate_272090787/secondary/secondary_scan.png).
- [Numerical assessment](../../../results/full_sample/candidate_272090787/secondary/secondary_assessment.json), [per-epoch fits](../../../results/full_sample/candidate_272090787/secondary/secondary_epoch_fits.csv), and [image assessments](../../../results/full_sample/candidate_272090787/secondary/secondary_image_checks.json).
- [Sector-34 difference image](../../../results/full_sample/candidate_272090787/secondary/pixels/secondary_s0034_t2245.004379.png) and [model/accounting checks](../../../results/full_sample/candidate_272090787/secondary/validation.json).

Reproduce the numerical checks with `.venv/bin/python inspect_secondary.py` and `.venv/bin/python inspect_secondary_pixels.py`. Manual assessments are preserved separately in `secondary_assessment.json`; regeneration does not perform visual review. The original search and its candidate count are unchanged. A joint eclipse/variability/pointing model and independent spectroscopy remain necessary to establish the companion's nature.

### TIC 272090787: PRF difference-centroid analysis

Following the difference-image approach in [Kawahara et al. (2018), Appendix A.1](https://arxiv.org/abs/1801.07874), fit a position-dependent TESS PRF plus a background plane to the event difference and the event-masked sector mean. The in-event window is 5.5 hours; the two adjacent out-of-event windows each have the same duration and equal weight. Fading images have their sign reversed. Each event has 67 artificial signals inserted at other covered times in the same sector, retaining the observed image variability. The injections assume 1,000 ppm primary pulses and 325 ppm secondary fading. All 17 events and 1,139 injections were fitted; optimizer and synthetic position-recovery checks passed.

The ten primary epochs are consistent with the sector-mean position at the measured injection scatter. For the four blind pulses (S6, S27, S39, S97), the unweighted mean east/north offset is **(+1.26, -2.18) arcsec**, compared with mock-mean scatter **(3.08, 3.47) arcsec**. S27 has the largest blind-event offset (0.57 pixels) and structured residuals, but its offset is not unusual among the injections. These empirical ranks are localization diagnostics, not calibrated detection significances.

For secondary fading, S11 and S34 have offsets of **0.20 and 0.35 pixels** and fading in the target core. Other epochs have weaker or structured images. **S37 and S87 reach the position bounds and cannot localize a source**; their large offsets and secondary-group averages must not be interpreted as physical source positions. The secondary feature remains tentative.

A wider TIC query identifies TIC **272090791** (Gaia **5213080743808714880**, T = 12.77) about **27 arcsec northeast**. The primary centroids cluster near TIC 272090787. A single-PRF sector reference can still be biased by blended light, and the injected PRF does not calibrate errors in the PRF itself; this is not a complete multi-source deblending analysis. Injection windows may overlap, and absolute PRF/WCS errors are uncalibrated.

- [Centroid comparison](../../../results/full_sample/candidate_272090787/prf_centroids/centroid_offsets_zoom.png), [catalogue field](../../../results/full_sample/candidate_272090787/prf_centroids/field_centroids.png), and [difference-image montage](../../../results/full_sample/candidate_272090787/prf_centroids/difference_montage.png).
- [Per-event centroids](../../../results/full_sample/candidate_272090787/prf_centroids/centroid_summary.csv), [assessment](../../../results/full_sample/candidate_272090787/prf_centroids/assessment.json), and [validation](../../../results/full_sample/candidate_272090787/prf_centroids/validation.json).

Reproduce with `.venv/bin/python inspect_prf_centroids.py` followed by `.venv/bin/python finish_centroid_checks.py`. Detector-grid PRFs and input images are cached under `data/raw/`; the event JSON records include PRF provenance. Manual interpretation is stored separately in `prf_centroids/assessment.json`.

### TIC 272090787: Gaia epoch-RV orbit

Gaia DR4 DataLink supplies **40 valid single-lined epoch RVs**, spanning August 2014 to January 2020 (1,955.66 days). The median epoch error is **0.79 km/s**. Per the [Gaia data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_spectroscopy/ssec_dm_rvs_epoch_parameters_single.html), `obs_time_rv + 2455197.5` is already barycentric JD(TCB). Convert to TDB for comparison with TESS; do not apply the Roemer or RV corrections twice.

A weighted period search over 1-2,000 days selects the 79.6-day signal. With period and phase fitted freely, the adopted circular orbit gives:

| Parameter | RV result |
| --- | ---: |
| Period | 79.6172 +/- 0.0145 days |
| Semi-amplitude K | 22.053 +/- 0.187 km/s |
| Systemic velocity | 49.695 +/- 0.128 km/s |
| Chi-square / degrees of freedom | 36.63 / 36 |
| Residual RMS | 0.764 km/s |
| Mass function | 0.08848 solar masses (16-84%: 0.08605-0.09066) |
| Companion mass, fixed primary mass and inclination | 0.6233 solar masses (16-84%: 0.6156-0.6301) |
| Companion mass with assumed 15% primary-mass uncertainty | 0.6239 solar masses (16-84%: 0.5747-0.6685) |

The eccentric fit has e = 0.0071, consistent with zero, and improves chi-square by only 0.71 for two extra parameters. Circular BIC is lower by 6.67. Five hundred parametric bootstrap fits per model check the uncertainties. Removing the ten deblended/reblended transits gives P = 79.6216 +/- 0.0199 days and K = 22.067 +/- 0.236 km/s; excluding nonzero outlier-status rows also leaves the result stable.

The RV-only period agrees with the TESS search-grid estimate **79.60225 days** at about one RV standard error; that photometric estimate has no calibrated uncertainty. Fixing the TESS period gives chi-square = **37.72 / 37**. At the primary pulse, RV decreases through the systemic velocity, as expected when the primary is farthest away and a companion is in front of it. The RV-only circular conjunction is **+0.0075 days** from the reference pulse, with bootstrap 16-84% offsets **-0.119 to +0.127 days**. The circular predicted secondary phase is about **0.5002**, with 16-84% range **0.4986-0.5017**, compatible with the tentative photometric feature at 0.50026. These phase comparisons do not confirm that feature. The astrometric period remains somewhat discrepant: fixing it gives chi-square = 48.95 / 37. No combined significance is claimed for correlated Gaia products.

The companion mass follows from the **RV mass function**, adopting primary mass **1.031 solar masses** and inclination **89.923 degrees**. The wider mass interval assumes a 15% Gaussian primary-mass uncertainty and propagates the catalogue inclination error; this uncertainty floor is a modelling choice. The RV primary orbital radius, **0.1614 au**, agrees with the Gaia photocentre radius, **0.1606 au**, under the adopted parallax correction, supporting a faint companion. Neither the mass nor this agreement identifies a WD by itself. A full joint astrometric/photometric/RV fit and calibrated treatment of correlated errors remain outstanding.

- [RV orbit and residuals](../../../results/full_sample/candidate_272090787/epoch_rv/epoch_rv_orbit.png), [period search](../../../results/full_sample/candidate_272090787/epoch_rv/rv_period_search.png), [epoch table](../../../results/full_sample/candidate_272090787/epoch_rv/epoch_rv.csv), and [full fit summary](../../../results/full_sample/candidate_272090787/epoch_rv/rv_summary.json).
- [Model validation](../../../results/full_sample/candidate_272090787/epoch_rv/validation.json) checks synthetic eccentric-orbit recovery, conjunction direction, and mass-function inversion. Original DataLink responses and requests are in `data/raw/candidate_272090787_rv/`.

Reproduce with `.venv/bin/python inspect_epoch_rv.py`. The fit uses the cached calibrated RVs and does not impose the TESS period or Gaia orbital solution in the free RV fits. Bootstrap errors assume independent Gaussian measurement errors. Binary light-travel delays are neglected; they are small compared with the RV conjunction uncertainty.

### TIC 272090787: joint finite-temperature WD model

The executable model in [`joint_slb/`](../../../joint_slb) couples the WD temperature and mass to its radius, optical luminosity, lensing pulse, occultations, RVs and Gaia photocentre orbit. The model record uses **MCEG schema 0.6**, with the latest upstream implementation pinned by commit in [`mceg/toolchain.json`](../../toolchain.json). The NumPy reference definition is [`mceg/contracts/joint_slb.yaml`](../../contracts/joint_slb.yaml); the JAX/NUTS revision is recorded separately below. This implementation is a conditional WD model for the candidate, not a demonstration that the companion is a WD.

The same physical parameters drive all data products:

- **WD structure:** `R_WD(M_WD, T_WD)` is interpolated from 17 Montreal/Bédard CO-core thick-H cooling tracks over 0.4–1.2 solar masses and 3000–40000 K. Extrapolation is rejected. Cached inputs and hashes are in [`data/raw/wd_model/provenance.json`](../../../data/raw/wd_model/provenance.json).
- **Band fluxes:** photon-weighted Planck spectra are integrated through the actual TESS and Gaia G response curves. Gaia DR3 G proxies DR4 G. This is a blackbody approximation; a WD-atmosphere temperature calibration and alternate composition/envelope grids are not implemented.
- **Shared orbit:** `P, lambda0, h=e cos(omega), k=e sin(omega), cos(i), node, M1, M2` determine the orbit. `omega` belongs to the primary; positive line-of-sight position/RV is away from us. The reference epoch is BJD(TDB) − 2457000 = 1488.762167. Retarded apparent positions of both components include binary light-travel timing at first order.
- **Primary pulse:** the Kawahara et al. inverted-transit approximation gives `2 D(R_E/R1) - D(R_WD/R1)`, where `D` is the blocked fraction of the quadratic limb-darkened primary and `R_E^2 = 4 G M_WD d_los / c^2`. Thus the opaque WD transit subtracts from the lensing pulse.
- **Secondary eclipse:** the primary blocks the finite WD disk according to the same orbit. Its unocculted light ratio is `f_TESS = (R_WD/R1)^2 S_TESS(T_WD)/S_TESS(T1)`. Both events are normalized by `1+f_TESS` and residual third light. The WD disk is uniform; no WD limb-darkening prescription is imposed.
- **Integration:** annular quadrature evaluates the blocked light; 31-point exposure integration uses an effective box spanning each contiguous bin; internal gaps are rejected. The lens itself is approximate, not exact finite-source ray tracing.
- **RV:** `K1 = 2 pi a [M2/(M1+M2)] sin(i)/(P sqrt(1-e^2))`, with a fitted systemic velocity and positive jitter. The RV-only derived companion mass is not added as another constraint.
- **Gaia:** `a0 = parallax * a * abs(B-beta_G)`, where `B=M2/(M1+M2)` and `beta_G=f_G/(1+f_G)`. Gaia constrains the photocentre, not the relative orbit. A parallax-bias nuisance parameter has an assumed 0.02 mas Gaussian uncertainty around the catalogue correction. The implementation requires `beta_G < B`; the two astrometric node branches are explicit.

The likelihood adds TESS, epoch RV, and Gaia astrometric-summary terms. Each photometric event has a multiplicative quadratic baseline with independent coefficient priors `N(0,0.02^2)`, integrated out analytically. An exponential (OU) correlated-noise covariance plus quoted errors and fitted white jitter is evaluated with Kalman innovations, including its determinant. The noise hyperparameters are shared across the included events in this minimal model. The positive noise amplitudes have half-normal priors; their log-coordinate Jacobians are included. These nuisance terms allow a weak secondary to remain weak instead of fixing its depth to the earlier search result.

The default input is **12 SPOC/TESS-SPOC event windows (8 primary, 4 secondary), 3456 flux points, and 40 Gaia RVs**. Each exposure/product enters once. QLP and TARS products, including the blind S97 pulse, are excluded from the default because their dilution/error treatment differs; `--include-other` enables an explicitly diagnostic 18-window fit. Search-grid pulse centers only select broad windows, and the earlier pulse/secondary-depth estimates are not extra data. Input files, exclusions, errors, exposure integration, and hashes are recorded in [`input_manifest.json`](../../../results/full_sample/candidate_272090787/joint_model/input_manifest.json).

Gaia is an **astrometry-only Orbital** solution; joint astrometric/spectroscopic catalogue solutions are rejected to avoid reusing the epoch RV information. The full published orbital/parallax covariance is read and transformed to nonsingular eccentricity and mean-longitude coordinates. A Monte Carlo audit found that the phase transform is stable but the Gaussian `h,k` approximation is poor at this low eccentricity. The default therefore uses the marginal covariance for **parallax, a0, inclination, node, period and mean longitude**; `--gaia-full` also uses the approximate `h,k` constraints as a sensitivity check. Marginalization uses a covariance submatrix, not a precision submatrix. This remains a catalogue-summary Gaussian likelihood, not a fit to Gaia epoch astrometry. Cross-product calibration correlations are unavailable and are neglected.

Primary mass/radius priors use TIC with 15% uncertainty floors, and primary temperature uses TIC with a 200 K floor. Gaia FLAME mass/radius estimates are not multiplied in as independent priors. The WD-temperature prior is log-uniform within the grid; the other explicit bounds and noise/dilution priors are defined in [`joint_slb/fit.py`](../../../joint_slb/fit.py) and recorded by MCEG. The `h,k` prior is uniform on the specified rectangle; it is not uniform in eccentricity.

```bash
# Independent numerical/model and likelihood checks
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.test_model
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.test_likelihood

# Local MAP initialization of the joint model (not posterior sampling)
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.fit --maxiter 200

# Sensitivity configurations; use separate output files
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.fit --gaia-full --output fit_gaia_full.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.fit --gaia-scale 3 --output fit_gaia_scale3.json
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.fit --branch 1 --output fit_branch1.json
```

The numerical tests compare occultation with analytic disk overlap, RVs with the geometric line-of-sight derivative, retarded conjunctions with the expected light-travel delay, and exposure integration against higher-order quadrature. Likelihood tests compare the OU innovations and marginalized baselines against dense Gaussian covariance calculations. These checks validate scoped implementation properties, not the physical adequacy of the WD interpretation. Global beaming/ellipsoidal/reflection variations are outside the selected local event model. Posterior sampling, atmosphere-systematic propagation, and source deblending remain separate inference work.

The first local optimization converged after **171 iterations**. Its conditional solution has P = **79.60340 days**, M_WD = **0.62298 solar masses**, T_WD = **7852 K**, and R_WD = **0.012373 solar radii**. These are initialization values, not posterior estimates or temperature measurements. The OU timescale reaches its **2-day upper bound**, so noise/baseline sensitivity and posterior exploration are needed before quoting parameter intervals. See the [initial joint fit](../../../results/full_sample/candidate_272090787/joint_model/fit_summary.json), [diagnostic plot](../../../results/full_sample/candidate_272090787/joint_model/fit_summary.png), and [fit assessment](../../../results/full_sample/candidate_272090787/joint_model/fit_assessment.json). The MCEG [graph export](../../graph.json), [equations](../../model_definition.tex), and [validation/reproduction instructions](../../README.md) describe the model independently of this local fit.

### JAX / jaxoplanet implementation for HMC and NUTS

[`joint_slb/jax_model.py`](../../../joint_slb/jax_model.py) implements the same physical model with JAX float64. The primary occultation, inverted-transit lens pulse and secondary occultation use `jaxoplanet.core.limb_dark.light_curve`; a separate custom transit integrator is not used in the JAX path. The cached WD grids and passband responses are loaded before tracing. WD interpolation retains the original piecewise log-linear rule, so its derivatives can change at grid knots.

The orbit uses eccentric longitude `F - h sin(F) + k cos(F) = lambda` and nonsingular position/velocity expressions, keeping physical derivatives finite at `h=k=0`. Exposure integration and binary light travel remain included. [`joint_slb/jax_fit.py`](../../../joint_slb/jax_fit.py) provides `JaxJointLikelihood.log_likelihood`, `log_prior`, and an unconstrained `potential` usable with HMC/NUTS. OU innovations use `jax.lax.scan`, with the same analytically marginalized event baselines and full likelihood normalization.

The NumPyro runner uses affine-scaled logit coordinates for the existing bounded parameters. It adds the logit Jacobian exactly once, retaining the existing log-amplitude prior Jacobians and physical priors. Gaia's discrete node branch is chosen separately for each run. The original NumPy implementation and v1 MCEG record remain available for comparison. The active JAX record is [`mceg/contracts/joint_slb_jax.yaml`](../../contracts/joint_slb_jax.yaml), with the current [graph export](../../graph.json) and [MCEG instructions](../../README.md).

```bash
# Short execution check on all default real data; not a posterior analysis
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.jax_fit \
  --warmup 20 --samples 20 --chains 1 --max-tree-depth 4 \
  --target-accept 0.9 --smoke --output nuts_smoke

# Example scientific run; assess diagnostics and robustness before interpretation
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m joint_slb.jax_fit \
  --warmup 1000 --samples 1000 --chains 4 --target-accept 0.9 --output nuts
```

Validate with `.venv/bin/python -m joint_slb.test_jax_model` and `.venv/bin/python -m joint_slb.test_jax_likelihood`. The six forward-model tests and five likelihood/gradient tests passed. In their representative checks, JAX and NumPy fluxes differ by at most 0.00471 ppm, and all 21 circular-orbit potential gradients are finite.

The recorded real-data execution check used 20 warmup steps and 20 retained draws in one chain. All 21 parameter draws and energies were finite, all bounds were respected, and there were **zero divergences**. All 20 retained draws reached the deliberately small depth-4 limit, so the check does not establish posterior mixing or convergence. CPU execution took about 366 seconds including sampler setup/compilation. See [smoke diagnostics](../../../results/full_sample/candidate_272090787/joint_model/nuts_smoke_summary.json) and [execution validation](../../../results/full_sample/candidate_272090787/joint_model/nuts_smoke_validation.json).

Outputs are `*_samples.npz` and `*_summary.json` under `results/full_sample/candidate_272090787/joint_model/`. They retain physical/unconstrained draws, divergences, acceptance probability, tree-depth saturation, ESS, and R-hat when multiple chains are present. The runner selects sequential chains and does not force the JAX backend. The current installed environment is CPU; an appropriate JAX accelerator installation can be used separately. The default initializer reads the saved local MAP, moving exact bound values slightly inside only for initialization. Existing WD-atmosphere, Gaia-summary, noise-prior and candidate-validation limitations remain unchanged.

### Copying the NUTS model to a GPU server

Use the clone/install/run instructions in [README.md](../../../README.md). The production
GPU requirements differ from the original local search environment recorded
above. `nuts_transfer_files.txt` contains the TIC 272090787 inputs and current
MCEG evidence for optional rsync transfer; cloning also includes TIC 382044802.
The fit implementation still targets TIC 272090787; TIC 382044802 has follow-up
data but no target-specific joint likelihood yet.

### Results and interpretation

- [Per-target results](../../../results/full_sample/target_summary.csv), [numerical summary](../../../results/full_sample/summary.json), and [selection provenance](../../../results/full_sample/selection.json).
- [All 3,979 assessed targets](../../../results/all_assessed_status.csv), including the 150-target compact-companion pilot. Of these, 3,912 have searched photometry in 24,932 target-sector pairs after the footprint-coverage extension; the original 19-target pilot includes all 107 selected available supplied sectors.
- [All 2,244 trigger decisions](../../../results/full_sample/vetting_decisions.csv), [four candidate events](../../../results/full_sample/candidate_events.csv), and [ten unclassified single events](../../../results/full_sample/unclassified_single_events.csv).
- [Light-curve and image review sheets](../../../results/full_sample/plots), [individual pixel diagnostics](../../../results/full_sample/pixels), and [native-cadence and recurrence checks](../../../results/full_sample/single_event_followup).
- [Product manifest](../../../results/full_sample/download_manifest.csv), [unusable products](../../../results/full_sample/unusable_products.csv), [duplicate aggregates](../../../results/full_sample/excluded_duplicate_products.csv), and [image fallback outcomes](../../../results/full_sample/ffi_results.json).

Every trigger has a final decision and diagnostic record. Most are variability, eclipse/baseline residuals, image dipoles, background changes, or displaced/moving contamination. The 284 automatic timing-only rejections require every finite phase draw to miss a generous duration-dependent margin and at least 1,000 usable geometry draws. Other timing exclusions followed manual review and are identified separately. All timing exclusions are conditional on the selected Gaia orbit and finite Gaussian covariance samples; they do not identify a transient's origin or exclude additional system components. The ten retained single events have no established periodicity; some remain plausible flares, blends, or moving-source contamination. Nominal-period recurrence checks do not propagate period uncertainty.

The search code and threshold are unchanged from the 231-target batch. Predicted durations extend down to 0.0148 days; the four-bin minimum and 10-minute/native-cadence floor limit sensitivity to the shortest pulses. The joint sampled geometry/observing-window fraction is nonzero for 2,275 targets and is not a detection efficiency. **The earlier SLB3 blind control failed: neither the candidate count nor the rejected signals establish completeness or an occurrence rate.** Score 6 is an exploratory threshold, not a calibrated 6-sigma detection or global false-alarm probability.

### Reproducing the expansion

```bash
.venv/bin/python expand_sample.py
export GAIA_TESS_BATCH=full_sample
.venv/bin/python finish_sample.py query
.venv/bin/python finish_sample.py download
.venv/bin/python finish_sample.py search
.venv/bin/python ffi_remaining.py
.venv/bin/python pixel_vet.py
.venv/bin/python report_expansion.py
```

The fixed review rounds and event decisions are manual scientific records. Reinspect them if inputs or settings change; rerunning the report does not perform manual review. `report_expansion.py` verifies target/product accounting, input hash metadata and search version, final trigger decisions, diagnostic files, all 671 completed pixel checks, and all fallback outcomes before writing the final summary. The unchanged search-code SHA-256 is `d2b29b1437b7266c799f169866c1ca1421bac664f477f0b3168e8ebe7a414a6c`.

## Completion of the remaining 231 targets (historical results)

| Stage | Result |
| --- | ---: |
| Targets assessed and uniquely matched to TIC | 231 |
| Targets with usable light curves searched | 229 |
| Targets outside the available TESS science-region coverage | 2 |
| Supplied light-curve products downloaded | 1,130 |
| Usable target-sector light curves searched | 1,129 |
| Positive triggers with exploratory score >= 6 | 104, in 67 targets |
| Isolated triggers checked with independent image cutouts | 35 |
| Retained self-lensing candidates | 0 |

The new batch searched every selected available light-curve sector, including sectors with low predicted conjunction coverage. It used 532 TESS-SPOC, 345 SPOC, 128 QLP, and 124 TARS light curves. All retrieval and image-review jobs are accounted for. One downloaded QLP product was unusable rather than a processing failure left unresolved.

Current outputs:

- [231-target summary](../../../results/remaining231/target_summary.csv): per-target status, assumed companion mass, sampled observing-window fraction, noise, sector coverage, and trigger counts.
- [All 250 targets](../../../results/all250_status.csv): merged ledger, with the initial 19 and remaining 231 explicitly distinguished.
- [Numerical summary](../../../results/remaining231/summary.json) and [104 event decisions](../../../results/remaining231/vetting_decisions.csv).
- [Isolated-signal diagnostics](../../../results/remaining231/isolated_signal_diagnostics.csv), [image-review plots](../../../results/remaining231/plots), and [individual pixel diagnostics](../../../results/remaining231/pixels).
- [Unusable product](../../../results/remaining231/unusable_products.csv) and [image fallback results](../../../results/remaining231/ffi_results.json).

At this historical stage, 248 targets had been searched in 1,186 target-sector light curves, with 109 positive triggers reviewed, while the original 19 remained limited to window-selected sectors. The completion above updates the 250-target ledger to 1,236 sectors and 116 reviewed triggers; the historical batch summary retains its original counts.

### Associations and missing data

There are 223 identical-Gaia-ID TIC associations and eight unique positional associations after propagating TIC J2000 coordinates to Gaia J2017.5 with proper motion, requiring separation below 1 arcsec and G agreement within 0.75 mag. This resolves the earlier unmatched Gaia source 6345896578791113472 as TIC 451599528; its triggers are eclipse/gap-related residuals.

TIC 408087157 (Gaia 2470314731659881728) and TIC 6964853 (Gaia 4252622874165957888) have no supplied light curves. TESScut returned nominal sectors 3/97/108 and 80, respectively, but WCS-to-detector checks place the target outside the CCD science region in each case. These are missing observations, not SLB nondetections. Nominal cutout availability alone does not guarantee valid target photometry.

The QLP sector-31 product for TIC 435292434 has entirely NaN SAP/KSPSAP flux. Its target position is also outside the CCD science region. Other sectors of this target were searched. The original search exception is retained for provenance and resolved explicitly in `unusable_products.csv`.

### Signal vetting

Every positive trigger has a recorded decision and light-curve plot. The 35 isolated signals received 9x9-pixel TESScut checks using independent aperture photometry, local per-pixel pulse fits, and early/late difference images. Six show a moving positive source crossing the aperture; their early/late positive centroids shift by approximately 1.5–4.5 pixels. These are moving-contamination signatures, not identified asteroid ephemerides. Opposite-sign image lobes in many other cases indicate image motion or background changes; a displaced positive centroid alone was not treated as proof of an asteroid.

Three targets show excesses near BTJD 3469.8, supporting a common instrumental origin. TIC 51035958 has a nearly target-centered event, but native 2-minute SAP and PDCSAP show a rapid rise followed by slower decay, a flare-like profile rather than a self-lensing pulse. See [the native-cadence profile](../../../results/remaining231/pixels/tic51035958_s0034_t2249.847448_d0.120000_native.png) and [moving-source checks](../../../results/remaining231/plots/moving_source_checks.png).

One weak transient in TIC 194720468, sector 39, remains unclassified in physical origin. It is excluded from the selected Gaia-orbit SLB candidate list because none of 66 usable orbital draws overlaps the event; the 1st-percentile conjunction-time distance is 40.6 days. Finite Monte Carlo non-overlap is not an exact zero probability. Rejected signals do not exclude WDs, tertiary companions, or other variability in these systems.

### Search settings and limits

The batch adds QLP, using `SYS_RM_FLUX` where available and otherwise `SAP_FLUX`, with `QUALITY = 0`; the variability-removed QLP flux is not used. SPOC/TESS-SPOC use PDCSAP and TARS uses its supplied normalized flux. Pipeline attenuation remains uncalibrated.

The default bin is 30 minutes. Targets with predicted duration below 0.12 days request 10-minute bins, limited by the native product cadence; 36 sectors use the shorter search step. The six original pulse durations are supplemented by each target's predicted duration, with a four-bin minimum and a 1.8-day maximum. The actual bin and duration grid are recorded per sector. The inherited `usable_30min_bins` column in the sector file means the number of usable search bins, including shorter bins; the target summary calls this `usable_binned_points`.

Three controlled white-noise checks recover pulses of duration 0.04, 0.32, and 1.3532 days at the intended cadence. Recovered amplitudes are within 6% of the injected 1,500 ppm. The broadest event's recovered center differs by 0.026 days; these are implementation checks, not precision timing or completeness tests. See [validation](../../../results/remaining231/validation.json).

Only 156 targets have a nonzero sampled joint geometry/observing-window fraction; 73 searched targets have none in the finite orbital samples. Coverage takes a union over sectors and checks sampling at the center and +/- 0.45 pulse duration. It does not represent detection efficiency. Masses and phase predictions retain the dark-companion, Gaussian-covariance, and equally weighted conjunction-branch assumptions below.

**The earlier SLB3 control was not recovered blindly, and the 19-target injection experiment does not calibrate this 231-target batch.** Consequently, the absence of a retained candidate is not an exclusion of self-lensing companions or an occurrence-rate constraint. Score 6 remains an exploratory threshold, not a calibrated 6-sigma or global false-alarm probability.

### Reproducing the completion batch

The fixed target list, queries, checksummed products, processed light curves, and per-sector checkpoints are cached. Interrupted download/search stages can be resumed. The two review rounds and final decisions are manual scientific review records; inspect them again if data or search settings change.

```bash
.venv/bin/python finish_sample.py query
.venv/bin/python finish_sample.py download
.venv/bin/python finish_sample.py search
.venv/bin/python ffi_remaining.py
.venv/bin/python pixel_vet.py
.venv/bin/python review_pixels.py
.venv/bin/python inspect_isolated.py
.venv/bin/python validate_batch.py
.venv/bin/python complete_summary.py
```

`complete_summary.py` checks the fixed 231/250 target sets, all 1,130 product outcomes, search-code and input hashes, all 104 event decisions, and all 35 image checks. The separately retained sector-31 image check is in `failed_product_image_checks.json`. Original pilot files remain under `results/`; completion outputs are under `results/remaining231/`.

## Initial 19-target pilot (historical results)

- Retrieved 2,437 Gaia DR4 binary solutions: 2,000 main-catalogue and 437 supplementary-catalogue rows.
- Selected 250 targets under a dark-companion hypothesis; SLB3 is an additional control. Matched 23 of the first 24 priorities to TIC. At that stage one association was unresolved and one accepted association was positional; the completion batch resolves the missing association.
- Searched 19 targets in 57 TESS sectors: 38 SPOC, 9 TESS-SPOC, and 10 TARS light curves. Four other matched targets had a joint geometry/sector-window fraction of at most 1% and were not searched.
- Five positive triggers exceeded the exploratory score threshold of 6. Visual inspection rejected all five: eclipse-induced baseline residuals in TIC 289947843 and TIC 332229735, and recurring stellar variability in TIC 468335242. These decisions concern the signals, not a definitive classification of every component in the systems.
- The sparse injection test recovered **1/57** pulses at the estimated WD pulse amplitude and **24/57** at 1,000 ppm. There were no pre-existing threshold-crossing triggers at the injection times. Injections were added to already processed light curves, so this does not test attenuation by the upstream archive pipelines or provide a survey completeness estimate.
- Simple independent aperture photometry of SLB3 did **not** recover its published pulses blindly. Fits at the known times gave local S/N of 1.72 and 1.69. This control is a sensitivity limitation, not a successful rediscovery.

The geometric selection is effective, but ordinary stellar companions and photometric sensitivity limit this particular pilot. The absence of a surviving trigger is not evidence that the selected systems cannot contain WDs.

## Inclination advantage

For conjunction separation `r`, the approximate transit requirement is `abs(cos(i)) < R_star/r`. Under isotropic orientation, the geometric probability is approximately `R_star/r`. A Gaia inclination measurement concentrates probability near this narrow range.

For an isotropic geometric probability of 0.1%, the allowed range is approximately `90 +/- 0.057 degrees`. If the measured inclination is exactly 90 degrees and its uncertainty is Gaussian:

| Inclination uncertainty (1 sigma) | Geometric probability |
| --- | ---: |
| 1 degree | 4.6% |
| 0.2 degrees | 23% |

For the original 24 pilot priorities, the conditional geometric fractions range from **22% to 96%, with a median of 63%**. Their isotropic reference has a median of **1.2%**: these relatively short-period systems and relatively large primaries are not a population with a universal 0.1% geometric probability. The median per-target enhancement is about **38 times**.

These are Gaussian-draw fractions conditional on the dark-companion and stellar-parameter assumptions, not probabilities that the objects are WDs or confirmed SLBs. The actual observing window and detection sensitivity must also be included. The observing-window calculation takes the union over sectors; it does not add overlapping probabilities.

See [geometry and coverage](../../../results/plots/geometry_and_coverage.png) and [the 24-target summary](../../../results/target_summary.csv).

## Selection and approximations

The exact ADQL and request provenance are in `fetch_gaia.py` and `data/raw/pilot_*.request.json`. The cuts are `Orbital` or `AstroSpectroSB1`, period 50–1,000 days, inclination 80–100 degrees, inclination error below 5 degrees, significance above 10, goodness of fit below 5, positive parallax with S/N above 10, and G below 12.

**The historical pilot query reached its TOP 2000 cap** and covered only G = 5.92–9.33 in that subset. The expansion above removes this cap under the stated selection. The supplementary query returned 437 rows. Neither stage is a survey of every G < 12 star.

The initial stellar cuts are 0.5–2.5 solar masses and 0.4–3 solar radii. Companion masses use the photocentre mass function under negligible secondary light, with `corrected_parallax = parallax - tentative_parallax_bias`. Nominal inferred companion masses must lie between 0.3 and 1.4 solar masses. This admits ordinary binaries with luminous companions; no SED-based WD identification has been performed.

Ranking uses 4,096 Gaussian draws from each published orbital covariance, independent primary mass/radius draws with 15% uncertainty floors, and an approximate zero-temperature WD radius. Unphysical draws are rejected. Both conjunctions have equal weight, including for AstroSpectroSB1; the foreground body has not been resolved using RV information. The geometry uses the nearly edge-on conjunction approximation. The two-body orbit and single-star AP parameters may be inappropriate for blends or triples. The parallax-bias correction is treated as fixed; its systematic uncertainty is not propagated.

Gaia's J2017.5 time reference is used numerically against TESS BTJD. The TCB–TDB difference, below a minute here, is neglected relative to the 10–30 minute search bins and much larger orbital timing uncertainties. These results are not precision ephemerides.

The ranking brightness proxy is intentionally crude. Actual sensitivity is evaluated separately, rather than interpreting the ranking's `rough_snr` as a measurement.

## Original pilot search and validation

SPOC and TESS-SPOC use finite PDCSAP flux with QUALITY = 0. TARS provides normalized flux without per-cadence quality, SAP, or centroid columns in these files; those missing diagnostics are recorded. Data are binned to 30 minutes without positive-flux clipping.

The search fits positive limb-darkened pulse templates of 0.12, 0.2, 0.32, 0.5, 0.8, and 1.2 days with local quadratic baselines. It requires data inside and around a pulse and rejects gaps. Outliers outside the pulse are iteratively excluded from the baseline fit. Very deep eclipses can still distort that baseline, so full-sector and local diagnostic plots are inspected. SAP, background, and centroid series are compared when available.

Scores are divided by a robust empirical scatter for each duration. **A score of 6 is not a calibrated 6-sigma detection or a global false-alarm probability.** Negative events are also retained. Each positive trigger has an orbital-overlap fraction, but the search itself is blind in time within the selected sectors.

Injection/recovery uses three reproducibly sampled, sufficiently covered times in the highest-coverage sector for each of the 19 targets, at both its estimated WD amplitude and 1,000 ppm. Recovery requires a positive score of at least 6 near the injected time. Durations are clipped to the searched 0.12–1.2 day range. With only three trials per target/amplitude, the resulting fractions are diagnostics, not precision efficiency estimates. The injection shape matches the search-template family and does not span all physical SLB profiles.

The SLB3 control uses 7x7-pixel TESScut images in sectors 41 and 56, a fixed 1.6-pixel aperture, an outer-pixel background estimate, and three background principal components. The known event times are BTJD 2424.734 and 2843.449. This minimal reduction is less sophisticated than the published reduction and does not validate sensitivity to SLB3-strength signals.

Additional checks passed: mass-function inversion, circular-orbit conjunction timing, the lensing amplitude unit conversion, and blind recovery of a 1,000 ppm pulse in controlled white noise. Details are in `results/scientific_checks.json`.

## Original pilot files and reproduction

The environment uses Python 3.12, curl, and the four libraries in `requirements.txt`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python fetch_gaia.py
.venv/bin/python rank_candidates.py
.venv/bin/python fetch_tess.py
.venv/bin/python download_lcs.py
.venv/bin/python fetch_control.py
.venv/bin/python pulse_search.py
.venv/bin/python inspect_events.py
.venv/bin/python inject_recover.py
.venv/bin/python summarize.py
```

Public requests and downloads are cached. `data/raw/control_orbit.json` is the retained Gaia DR4 SLB3 orbit/stellar snapshot from the same date. `results/vetted_events.csv` contains manual decisions for this dated run; review it again if inputs or search settings change before regenerating a scientific summary.

Main outputs:

- `results/target_summary.csv`: all 24 priorities, masses under the dark-companion assumption, geometric fractions, observing windows, injection results, and search status.
- `results/ranked_candidates.csv`: the wider 250-target ranking plus the SLB3 control.
- `results/pulse_events.csv` and `results/vetted_events.csv`: detector output and the five visually rejected triggers.
- `results/searched_sectors.csv` and `results/download_manifest.csv`: product provenance, quality metadata, checksums, and measured noise.
- `results/injection_recovery.csv` and `results/control_validation.json`: sensitivity limitations.
- `results/pilot_summary.json` and `results/plots/`: compact numerical results and diagnostic figures.

The most useful next extension is to combine the inclination selection with checks on companion light and the measured TESS noise, then apply more careful photometry or coherent multi-event searches where the measured sensitivity warrants it. Expanding the archive query alone will also expand ordinary-binary and variable-star contamination.

## Sources

- [Gaia DR4 two-body orbit data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_two_body_orbit.html)
- [Gaia DR4 parallax-bias correction](https://www.cosmos.esa.int/web/gaia/dr4-parallax-bias-correction)
- [MAST API](https://mast.stsci.edu/api/v0/_services.html) and [TARS data products](https://archive.stsci.edu/hlsp/tars)
- [Sorabella et al.: the published SLB3 TESS pulses](https://arxiv.org/html/2401.01477)
- [Yamaguchi et al.: an earlier TESS search including Gaia NSS targets](https://arxiv.org/html/2410.13939)

Additional archive references for the completion batch:

- [TIC coordinate epochs and catalogue notes](https://outerspace.stsci.edu/spaces/TESS/pages/111023212/TIC%2Bv8.2%2Band%2BCTL%2Bv8.xx%2BData%2BRelease%2BNotes)
- [QLP flux columns and processing notes](https://tess.mit.edu/qlp/)
- [TESS detector science-region convention](https://archive.stsci.edu/hlsp/tica)
