# Selection 4 · TESS event review

Local draft for the ongoing survey. The primary checks are from 2026-12-15 08:36 JST. The review also includes the 30 supplementary triggers available when the inputs were saved at 08:53 JST. Match **TIC, sector and BTJD** together. A classification applies to one trigger. Overlapping windows and common disturbances can produce multiple rows.

- [False positives](false_positives.csv) and [image atlas](false_positives.pdf) cover 255 triggers on 229 stars. The **first 62** have `native_pass=True`. These passed the automatic pulse-shape and native-sampling tests. Admission to the separate light-curve lookalike catalog requires its own visual selection.
- [Single-trigger table](singles.csv) covers all 1,043 reviewed triggers. Among 75 native passes, [the other 13](remaining.pdf) comprise 8 windows overlapping periodic variability, 2 low-priority cases and 3 unresolved events. [Extended sequences](extended.pdf) show three moving sources and the three unresolved cases.
- [Periodic table](periodic.csv) and [folded light curves](folds.pdf) cover 292 periodic triggers passing both the RV and repeat screens, including 12 earlier reviews. Three single-trigger entries also passed both screens. They are included in the single-trigger table.

| Pattern | Native passes | All FP rows | Observation |
| --- | ---: | ---: | --- |
| MOVE | 29 | 73 | A compact bright residual travels across the cutout during the event. |
| COMMON | 8 | 77 | Many comparison stars brighten at the same time and width on the same camera. |
| SKY | 9 | 61 | A changing gradient or extended structure affects the background. |
| OFF | 8 | 32 | The difference signal is displaced from the target. |
| SHIFT | 8 | 12 | Adjacent positive and negative residuals evolve together, consistent with image motion or extraction changes. |

For example, TIC 291193113 in sector 105 has a moving residual at BTJD 4229.53624 and a separate brightening at BTJD 4231.43207 shared by 126 of 147 comparison stars. The two entries are on pages 30 and 2 of the FP atlas.

## Reading the evidence

`event_id` links to the search products. Keep Gaia and TIC identifiers as strings. BTJD is BJD (TDB) minus 2457000. The `atlas`, `page` and `slot` columns locate a row from the top, starting at 1. The nine 9 × 9 residual images span ±1.05 trigger widths. Red shows positive flux, blue negative flux and the cross marks the target. Each row uses one common stretch. MOVE coordinates are the brightest pixels at two visually selected frames, with the origin at the lower left. The three rows citing `extended.pdf` use its 19 frames instead. Motion identifies contamination without assigning a specific asteroid. The extended track on TIC 66734464 updates an earlier low-priority judgment.

`origin` distinguishes prior decisions, image inspection and diagnostic tests. The original survey decisions remain intact. `controls_pos` counts local S/N above +3 among `controls_n` usable comparison fits. Native passes and repeat triggers use all available comparison stars in the same sector and camera from Selections 1 and 2. Other rows use up to 64. The new COMMON entries require at least half of 12 or more controls plus an aperture, centroid, background or pixel anomaly. The two aperture estimates use different sky treatments on the same cutout. Three nonpositive aperture baselines have blank amplitudes. Two failed image measurements remain unresolved.

Only `disposition=FP` enters the FP table. The other single triggers include 564 provisional flags (`likely_FP`), 193 unresolved, 27 variable, 3 low-priority and 1 on hold. A rejected pulse fit alone gives no physical cause. These counts describe the selected review sample.

The first 280 folds are the new inspections. Phase zero is the trigger center. Each curve uses 120 bin medians at the detected period before orbital harmonic subtraction. MOD indicates broad modulation, DIP an eclipse-like trough, OSC multiple features, WEAK an indistinct peak and PEAK or PEAK_TROUGH a localized maximum. These are descriptive. `n_snr3` counts local fits with S/N ≥ 3. `other_snr` excludes the strongest cycle. `photometric_orbit` flags a Gaia eclipsing-binary solution in this sample.

None of the 280 had a point-lens draw satisfying timing, width and amplitude together. For the compact-companion calculation all 280 already had zero usable draws before the timing test. One had no detached transiting geometry in the samples. The finite orbit samples and correlated photometry limit the test. No FP classification rests on this calculation alone.

## Local rebuild

With the original caches and the frozen inputs in `results/selection4_search_20261213/catalog_review_20261215/input`, run from the repository root.

```bash
export GAIA_TESS_BATCH=selection4_search_20261213
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.search.selection4_review --workers 4
.venv/bin/python -m scripts.search.selection4_catalog
.venv/bin/python -m scripts.search.selection4_atlas
```

The keyed visual notes are in [selection4_visual.csv](../../scripts/search/selection4_visual.csv). The CSV files and figures can be used independently of the local caches.
