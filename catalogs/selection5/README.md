# Selection 5 · Gaia DR4 and TESS

The [catalog extension](../../docs/selection5.rst) covers the 13 ≤ G < 14 search. The review follows 205 high-priority triggers and 27 further events within the point-lens envelope. The [MCEG review](../../mceg/evidence/20261220/selection5_review.json) records the source counts, separate archive retries, control tests and file digests. The [site inputs](../../mceg/evidence/20261220/pulse_catalog.json) pin those results and the joint-analysis reports.

## Candidate decisions

| TIC | Gaia DR4 | Class | Joint period (d) | 10-minute peak (ppm) | Primary windows |
| --- | --- | --- | ---: | ---: | ---: |
| [52869343](../../mceg/evidence/20261220/tic52869343/README.md) | 5583084926455785728 | SLC | 16.6187724 | 978 | 11 |
| [63082902](../../mceg/evidence/20261220/tic63082902/README.md) | 668547707285277440 | SLC | 10.2985673 | 1,235 | 8 |

SLC denotes a provisional self-lensing candidate. The quoted medians assume a hydrogen-atmosphere white dwarf. TIC 52869343 has an unresolved neighbor, no secure secondary eclipse and a mass close to the model grid edge. For TIC 63082902, [asteroid (71543)](../../mceg/evidence/20261220/tic63082902/pixels/asteroid.json) crossed the brightest survey window. Its nine other local fits give 1,415 ± 204 ppm. The joint analysis uses its own coverage cuts. The inferred white dwarf radius remains model dependent. Neither candidate changes the adopted SLB5 and SLB6 fits.

## Review files

| File | Scope |
| --- | --- |
| [Source coverage](coverage.csv) | One final record per Gaia source, including the two repeated archive queries and four aperture rechecks. A completed request can have zero usable sectors. |
| [Review atlas](review.pdf) | Twelve survey-period folds on page 1. Pages 2–12 show nine successive difference images per single trigger, in review ID order. |
| [Periodic signals](periodic.csv) | Two SLCs, six variable stars, TIC 260476144 on hold and three unresolved cases. The search periods, epochs and local amplitudes precede the joint fits. |
| [Single events](singles.csv) | 220 decisions with image, extraction and same-camera comparison statistics. A single event has one review ID. |
| [False positives](false_positives.csv) | The 136 single events with definite FP classifications. Five have catalog pages because they pass the native-cadence test or show a moving track. |
| [Timing tests](coherence.csv) | Thirteen selected tests using one sampled orbit across all tested cycles. Four have at least one compatible point-lens draw. The draw counts test compatibility with the sampled orbits. |
| [Other orbits](alternate_orbits.csv) | Eight selections from 373 other orbit hypotheses. Match on both `orbit_key` and `event_id`. The same TESS exposure can occur in several hypotheses. |

In the single-event file, `SHIFT` flags image motion, `SKY` background, `OFF` a displaced residual, `COMMON` a shared signal, `MOVE` a moving source and `REDUCTION` sensitivity to extraction. `likely_FP` (66) and `unresolved` (18) stay outside the definite FP count. S5-0142 has an invalid aperture normalization. Its difference frames remain available. S5-0002 on TIC 178968052 has [dedicated simultaneous comparisons](../../mceg/evidence/20261220/selection5_pair/README.md). S5-0182 on TIC 425703690 remains open because the pulse versus flare comparison depends on the extraction and baseline.

Read Gaia IDs as strings. A blank measurement means unavailable or outside the test. A survey fit can be negative. The individual fits share TESS exposures with the follow-up reductions. The parent population, a reviewed event, and a listed TIC use different denominators. The review cannot establish a survey-wide false-alarm rate or lens occurrence rate.

See the [offline build and refresh instructions](../../docs/README.md). The independent review cache under `results/selection5_review_20261220/` keeps the original search checkpoints intact.
