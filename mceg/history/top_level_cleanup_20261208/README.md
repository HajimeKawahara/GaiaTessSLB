# Source layout before the top-level cleanup

`source.tar.gz` preserves the live source and guide bytes immediately before
the second directory cleanup, including the local phase-check additions.
`manifest.json` records their hashes and the Git base. Scientific data and
completed fit outputs are not duplicated in this archive.

`moved_paths.json` lists files relocated from the repository root.
`nuts_transfer_files.txt` is the original transfer inventory; its historical
paths are preserved and are not a current transfer instruction.

The active mapping in `scripts/common/source_layout.json` pairs each original
file and checksum with its reviewed current path and checksum. Source checks
validate both versions and reject any later unrecorded edit. New runs store
current source paths and hashes. The original sampling receipts are unchanged.

Older MCEG contracts continue to use the separate pre-reorganization snapshot
through `python -m scripts.history DESTINATION`.
