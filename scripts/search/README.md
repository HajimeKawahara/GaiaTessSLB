# Survey and candidate search

These modules retain the survey selection, light-curve search and review
procedures supporting the manuscript. Run them from the repository root with
`python -m scripts.search.MODULE`, using the original search dependencies in
`requirements/original.txt`. They may download data and update search caches.

The completed survey ledgers remain under `results/`. Historical commands,
counts and interpretations are preserved in the
[search record](../../mceg/history/pre_reorganization_20261208/README_search.md).
Use the [source mapping](../../mceg/history/pre_reorganization_20261208/path_mapping.json)
to locate former root scripts. Full survey reproduction requires omitted
large caches or archive retrieval. It is separate from the six primary
SLB5/SLB6 reproduction tasks in the root README.

## Completed search (2026-12-10)

The [current census](../../mceg/README.md#current-survey-census-and-selection-counts-2026-12-10)
records 14,547 assessed sources, with analyzed photometry for 14,344: 10,853
in Selection 1 and 3,491 in Selection 2. The initial 3,297-source searched
WD subset is part of Selection 1. Final triage retained no additional robust
SLB candidates; 203 sources without usable photometry and 16 failed sectors
remain missing data. The [final vetting record](../../mceg/evidence/20261210/parent_search_vetting_007.json)
describes the review scope.

## Single-event reviews for Selections 1–3

The [Selection 1 and 2 guide](../../catalogs/selection12_singles/guide.md)
explains how the batch IDs map to the manuscript channels. The
[Selection 3 search](selection3.md) links the nearly edge-on parent
to its [high-priority singles](../../catalogs/selection3_singles/guide.md).
The [pulse-like false positives](../../catalogs/lc_lookalikes/guide.md)
are a subset of these reviews. Use `event_id` for joins across tables.

Run `python -m scripts.search.check_single_reviews` from the repository root
to check the receipts, dispositions, event links and channel counts offline.
Rebuilding the observations and full atlases requires the original caches.

## Final parent batch and rerun commands

`complete_parent` freezes and searches all **10,568** previously unassessed
sources in the existing `logg >= 3.5` parent: **7138 WD, 3368 NS-mass, 62 BH-mass
hypotheses**. It preserves the completed 150-source pilot and earlier assessment
ledger. The scientific search remains in `search_compact`; `GAIA_TESS_BATCH`
selects the output directory and defaults to the historical pilot.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.search.complete_parent prepare
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m scripts.search.complete_parent run --workers 10 --passes 3
.venv/bin/python -m scripts.search.complete_parent status
```

The retained batch is `results/compact_remaining_20261210/`. `selection.json`
pins the target list and prior ledger; `run_manifest.json` pins the executed
sources. `full_run_launch.json`, `full_run.log`, and `progress.json` describe
the recorded background launch and execution status. A process lock prevents duplicate
runs. Repeating `run` resumes unresolved targets and reuses completed sectors.
A nonzero exit means some of the full target list remains unresolved, including
when `--limit` deliberately processes only a validation subset.

**Search completion and candidate vetting are separate.** Score >= 6 triggers
remain unconfirmed until light-curve/image review. Large raw downloads and
per-sector caches remain local; the fixed inputs and evidence index are tracked.
The [launch evidence](../../mceg/evidence/20261210/parent_search.json) records the
initial successful check of four targets and 52 target-sector pairs.

The recorded `postprocess_launch.json` command waited on the same run lock, then
ran `review_compact_periodic` and `review_batch full`. Its log is
`postprocess.log`; its final count/coverage record is `diagnostics_status.json`.
Diagnostic generation does not complete manual candidate vetting.
