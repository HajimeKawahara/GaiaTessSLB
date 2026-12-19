# Moving sources in the four Gaia–TESS selections

The [FP table](false_positives.csv) adds 1,888 events on 1,684 TICs to the illustrated catalog. The [review ledger](review.csv) records all 1,999 nominations outside the previous 219 illustrated events. The [MCEG record](../../mceg/evidence/20261215/moving_sources.json) preserves the counts and measurements. See [the build instructions](../../docs/README.md) to reproduce the figures.

| Selection | Single triggers | Image sequences | New MOVE | Prior MOVE | Added | TICs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11,670 | 3,579 | 308 | 141 | 449 | 409 |
| 2 | 3,070 | 220 | 80 | 0 | 80 | 72 |
| 3 | 2,291 | 191 | 46 | 4 | 50 | 46 |
| 4 | 24,689 | 3,096 | 1,268 | 41 | 1,309 | 1,157 |
| Total | 41,720 | 7,086 | 1,702 | 186 | 1,888 | 1,684 |

The review imposed no Gaia conjunction, amplitude prediction or repeat requirement. It tested all 5,038 archived image sequences and requested 2,048 more from the shape, aperture, sky and centroid screen. The [methods](../../docs/motion.rst) describe the cuts. The review score is `n + 0.27 min(12,C) + 0.30 span − 1.5 rms − 0.33 offset`, with `n` aligned peaks, mean contrast `C` in robust scatter units and distances in pixels. The score ranks tracks for inspection. Completeness is unknown.

- Join on `event_id`. Read Gaia and TIC IDs as strings. `motion_id` indexes the new review. In the HTML use `objects/{tic_id}.html#{review_id}`. Earlier Selection 4 IDs are preserved.
- `motion_origin` distinguishes the 186 previously identified crossings from new MOVE classifications. Nine of the latter had the tentative label TRACK. The other 109 inconclusive nominations and two tracks without usable native photometry stayed outside the additions.
- `center_btjd` and `duration_days` refer to the search. `fitted_btjd` and `fitted_hours` refer to the native light curve. `shape_pass` records the initial photometric test and `native_pass` records success in both. The evidence for MOVE is a compact excess crossing the detector.
- Frame indices run from 1 to 9. Pixel coordinates start at (0, 0) in the lower left. `track_offset_pix` refers to the fitted position at the trigger time. The endpoint span is measured between observed peaks. The classification applies to an event and does not identify a particular Solar System body.
- Eleven `bit2048` sequences used the predicted stray-light exception. For M31516 the independent aperture baseline was non-positive (`invalid_norm`), so its secondary aperture amplitudes are empty. The native QLP and SAP series and the nine residual images remain usable. For M22848 and M22849 the TESS cutout was shifted two pixels towards the active detector. The aperture uses the original sky position.
