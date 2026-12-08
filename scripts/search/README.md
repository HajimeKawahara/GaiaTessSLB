# Survey and candidate search

These modules retain the survey selection, light-curve search and review
procedures supporting the manuscript. Run them from the repository root with
`python -m scripts.search.MODULE`, using the original search dependencies in
`requirements-original.txt`. They may download data and update search caches.

The completed survey ledgers remain under `results/`. Historical commands,
counts and interpretations are preserved in the
[search record](../../mceg/history/pre_reorganization_20261208/README_search.md).
Use the [source mapping](../../mceg/history/pre_reorganization_20261208/path_mapping.json)
to locate former root scripts. Full survey reproduction requires omitted
large caches or archive retrieval. It is separate from the six primary
SLB5/SLB6 reproduction tasks in the root README.
