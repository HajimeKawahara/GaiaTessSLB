"""Verify recorded sources across the documented repository layout change.

Historical receipts remain unchanged. A relocated source must match both the
recorded snapshot and the explicitly reviewed current file; arbitrary edits
are never accepted. New runs record their actual paths and content hashes.
"""
import hashlib
import json
import tarfile
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = Path("scripts/common/source_layout.json")
SUPPORT = ("scripts/common/source_layout.py", str(LAYOUT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def layout():
    return json.loads((ROOT / LAYOUT).read_text())


@lru_cache(maxsize=1)
def archived_sources():
    record = layout()
    archive = ROOT / record["snapshot"]
    if digest(archive) != record["snapshot_sha256"]:
        raise RuntimeError("Source-layout snapshot checksum mismatch")
    with tarfile.open(archive) as stream:
        return {name: hashlib.sha256(stream.extractfile(name).read()).hexdigest()
                for name in record["files"]}


def canonical_name(name):
    return layout()["files"].get(name, {}).get("new", name)


def verify_recorded_source(name, expected):
    """Accept exact current bytes or one explicitly pinned layout conversion."""
    direct = ROOT / name
    if direct.is_file() and digest(direct) == expected:
        return direct
    record = layout()["files"].get(name)
    if record is None or record["before_sha256"] != expected:
        raise RuntimeError("Recorded source or artifact changed: " + name)
    target = ROOT / record["new"]
    if not target.is_file() or digest(target) != record["after_sha256"]:
        raise RuntimeError("Relocated source changed: " + record["new"])
    if archived_sources()[name] != expected:
        raise RuntimeError("Historical source checksum mismatch: " + name)
    for support, checksum in layout()["support_sha256"].items():
        if digest(ROOT / support) != checksum:
            raise RuntimeError("Source-layout verifier changed: " + support)
    return target


def verify_sources(recorded, current=None):
    for name, expected in recorded.items():
        verify_recorded_source(name, expected)
    if current is not None:
        covered = {canonical_name(name) for name in recorded}
        missing = set(current) - covered - set(SUPPORT)
        if missing:
            raise RuntimeError("Incomplete source provenance: " + ", ".join(sorted(missing)))
        for name, expected in current.items():
            if digest(ROOT / name) != expected:
                raise RuntimeError("Current source changed during verification: " + name)
    return len(recorded)


def support_paths():
    return [ROOT / name for name in SUPPORT]
