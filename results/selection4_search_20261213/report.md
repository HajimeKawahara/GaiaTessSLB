# Selection 4 · Gaia DR4 RV-only SB1 systems and TESS

Local results · 2026-12-15 · No catalog release

**No convincing new self-lensing binary (SLB) passed review.** One signal remains on hold. There are ten selected heartbeat candidates. The sample has unknown sensitivity to weak signals. This search cannot rule out SLBs in all systems.

## Coverage

The [parent definition](../../scripts/search/selection4.md) uses the Selection 3 SB1 and stellar cuts with G < 13 and a period below 1,000 d. A source was removed if either NSS table contained an astrometric orbit, even with a different period or poor quality. See the [Gaia astrometric orbit models](https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html). Of 92,837 eligible SB1s, 29,942 had such a solution. Of the remaining 62,895, 1,816 had already been assessed in Selection 2. We retained all 61,079 new sources, including 434 with a photometric binary solution.

| Period in days | Gaia sources | With photometry | No usable photometry | Searched target–sectors | Single triggers | Periodic triggers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 < P < 10 | 35,728 | 35,215 | 513 | 214,919 | 0 | 28,042 |
| 10 ≤ P < 50 | 17,021 | 16,753 | 268 | 98,483 | 17,295 | 14,748 |
| 50 ≤ P < 1,000 | 8,330 | 8,189 | 141 | 49,064 | 7,394 | 0 |
| Total | 61,079 | 60,157 | 922 | 362,466 | 24,689 | 42,790 |

The [source ledger](final_coverage.csv) counts one row per Gaia source. Of 384,315 requested target–sectors, 21,849 did not yield usable measurements. At source level, 662 had no requested sector and 260 had no usable data in the sectors requested. Missing coverage carries no nondetection claim.

Five passes left 62 records incomplete in the original [checkpoint](progress.json). The [combined summary](summary.json) includes these checks.

- A unique TIC match was unavailable for 29 targets. Apertures at Gaia coordinates yielded data for 29. Their TIC fields remain empty. The [204 aperture time series](followup/position_only.csv) have positive median source flux, though contamination and identification remain uncertain.
- 30 targets had a sector with fewer than 50 usable samples. TESScut recovered 28 of these sectors. Three more archive responses explicitly reported no full-frame images for one sector each. Other sectors of these stars were retained.
- The audit of 362,245 measured target–sectors flagged 11 [TARS](https://archive.stsci.edu/hlsp/tars) series below 5 ppm point-to-point scatter. All fell beyond the adopted CCD science boundary in the independent cutouts. We removed these sectors and repeated the searches. The [alternate aperture review](followup/aperture_checks.csv) lists 8 priority events from the replacement searches.

## Detection and review

We searched all available sectors with usable data. We used a periodic search below 50 d after subtraction of two orbital harmonics and a single-event search at periods of 10 d or longer. The overlap received both tests. The table reports threshold crossings at score or formal S/N of 6. A single system may produce many triggers. We refined all 15 capped period grids. None produced an additional high-priority event.

The RV mass function sets a lower mass bound for an assumed primary mass. We drew 4,096 orbital realizations per source with an isotropic orientation prior. The RV data alone supply no inclination measurement. We searched the 29,430 systems with zero favorable draws as well. The cold-WD approximation includes occultation. We also tested point lenses and NS/BH mass hypotheses. Finite sampling and the stellar priors limit these comparisons.

The initial [screen](screen/summary.json) identified 1,582 single and 2,767 periodic priority triggers. We added 36 checks using a permissive point-lens amplitude range. These diagnostic counts refer to the original runs. The coverage table uses the replacement photometry where available.

- Of 1,095 [tests of one orbit across observed cycles](checks/coherence.csv), 27 had at least one draw consistent with the nominal timing, width and permissive point-lens scale. We inspected all of them. Some epochs are predictions anchored to a single trigger. A timing match alone does not demonstrate a repeat.
- Of 1,595 image checks, three lacked any quality-zero cadence during the event. A [separate test](checks/quality_2048/summary.csv) using only the additional [predicted stray-light flag](https://tess.mit.edu/qlp/) placed less than 10% of the positive difference flux in the target aperture for each. All three failed the light-curve shape test.
- The [manual decisions](followup/manual.csv) cover selected events. No all-trigger visual completeness, calibrated false-alarm rate or injection-recovery efficiency is implied.

## Signals of interest

**TIC 165313195** · Gaia DR4 1547679958899014784 · P = 180.02984 d · minimum companion mass 0.489 solar masses. The 55 valid epoch RVs permit a foreground companion at the tested times. After omitting discovery sector 22, the mean in sectors 15, 48 and 75 is 842 ppm in corrected photometry, 443 ppm in SAP and 126 ppm with 163 ppm empirical scatter in a separate 2.5-pixel aperture. In that aperture, 21.28% of 50,000 shifted controls reached at least this height. We keep this case on hold because the repeat depends on extraction. The controls overlap and were evaluated after selection. See the [windows](followup/tic165313195_windows.png) and [control experiment](followup/tic165313195_controls.json).

**Heartbeat candidates** · The [ten selected folds](followup/heartbeat_candidates.png) peak within 0.05 in phase of periastron in RV fits at the tested periods. Their eccentricities span 0.46–0.76. For TIC 140133997 and TIC 283768729 we also compared the central waveform to a tidal model using the [heartbeat prescription](https://arxiv.org/abs/2407.18621). These are provisional interpretations. No novelty check was attempted.

**Other weak signals** · In TIC 461334177 the 55 ppm signal falls to 19 ppm in SAP. TIC 231121561 has a 110 ppm mean with widely varying amplitudes. Among the sampled WD orbits matching the timing and width, maximum amplitudes were about 15 and 25 ppm, respectively. Both remain low priority. The [epoch RV table](followup/rv_checks.csv) includes the ten heartbeat candidates, the hold and these two weak cases. The RV fits use formal errors and no jitter term.

## False positives

The [local FP list](followup/false_positives.csv) merges 255 classifications from the [interim review](../../catalogs/selection4_review/README.md) and 95 in the survey notes. Removing 61 shared event IDs gives **289 triggers on 261 TICs**. The stricter subset with `native_pass=True` has **96 triggers on 94 TICs**. It passed both the pulse-shape test and a fit at native sampling. This is a working list for review. Selection for a public catalog still requires visual assessment.

| Pattern | Native subset | Broader list |
| --- | ---: | ---: |
| Moving residual | 41 | 85 |
| Changing sky background | 16 | 68 |
| Image motion or extraction change | 13 | 17 |
| Simultaneous comparison-star signal | 12 | 81 |
| Off-target residual | 11 | 35 |
| Reduction-dependent feature | 3 | 3 |

The native subset includes 10 Sector 105 signals within 0.1 d of BTJD 4231.42. The event near BTJD 4223.55 is distinct. Counts refer to triggers. Overlapping windows, several stars affected together and multiple observations of the same star can represent a single physical disturbance.

## Reproduction

Use the survey environment in [selection4.md](../../scripts/search/selection4.md). After the main search and screen, run the Selection 4 checks, supplement, coherence, frames, controls, grid and aperture modules. The aperture module takes `--audit`. The [local recheck](followup/recheck.py) and [quality test](checks/quality_2048/recheck.py) use the same environment. The summary module combines the frozen decisions and coverage. Raw data, diagnostic products and the individual notes are kept locally.
