# Pre-reorganization record (2026-12-08)

- [Former repository README](repository_readme.md): results and reproduction history.
- [Former MCEG README](model_records.md): model/follow-up history, including the local SLB5 epoch update.
- [Search record](README_search.md) and [earlier search history](README_history.md).
- [Source snapshot](source.tar.gz), [checksum manifest](manifest.json), and [path mapping](path_mapping.json).

The archive contains 177 original source, environment and record files,
including the completed but previously untracked SLB5 code and evidence.
Its original base commit is recorded in the manifest. The readable Markdown
copies have links adjusted for their new location; the archive retains the
exact original bytes. Scientific data and products keep their existing paths.

Restore the original layout with `python -m scripts.history NEW_DIRECTORY`
from the repository root. This is a read-only historical-check view, with
copies of referenced inputs/products. Current commands are documented in the
[root README](../../../README.md); adoption and superseding records are in the
[current MCEG index](../../README.md).
