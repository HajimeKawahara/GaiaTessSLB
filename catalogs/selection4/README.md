# Selection 4 false positives

[false_positives.csv](false_positives.csv) contains 1,557 reviewed events on 1,364 TICs. Each row identifies one brightening by `event_id`. The illustrated catalog includes 1,405 of these events on 1,239 TICs.

The [original ledger](false_positives_v0.2.0.csv) contains 289 events on 261 TICs, including the 96 that passed both photometric checks. The [review record](../../mceg/evidence/20261215/selection4_review.json) defines this earlier sample. The [moving-source review](../moving_sources/README.md) added illustrations for 41 more of those events and found 1,268 new crossings. Use `event_id` to match the two tables. The `native_pass` column still records the two photometric checks.

- Read `tic_id` and Gaia DR4 `source_id` as strings to preserve every digit.
- `sector`, `center_btjd` (BJD TDB − 2457000) and `duration_hours` describe the original trigger. `local_ppm` gives the fit to the prepared flux. The illustrated pages use the fit at native cadence for the peak.
- `pattern` summarizes the evidence. MOVE indicates a moving source, COMMON a shared signal, SKY background, OFF a source away from the target, SHIFT image motion and REDUCTION an extraction effect. Read `evidence` for the individual assessment.
- `review` identifies the origin of the FP decision (survey, interim catalog, both or motion review). `review_id` retains the [interim IDs](../selection4_review/singles.csv) and extends them for additional events. Join records by `event_id`.
