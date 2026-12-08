"""Resolve pinned repository inputs or the original isolated physical snapshot."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[3]
SOURCES = Path(__file__).with_name("input_sources.json")


class InputBundle:
    def __init__(self, snapshot=None, manifest=None):
        if snapshot is not None and manifest is not None:
            raise ValueError("Choose a snapshot or a repository manifest, not both.")
        self.snapshot = Path(snapshot).resolve() if snapshot is not None else None
        self.manifest_path = self.snapshot / "manifest.json" if self.snapshot else Path(manifest or SOURCES)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.records = {r["snapshot"]:r for r in self.manifest["files"]}

    def path(self, alias):
        record = self.records[str(alias)]
        return self.snapshot / record["snapshot"] if self.snapshot else ROOT / record["source"]

    def verify(self):
        for alias, record in self.records.items():
            path = self.path(alias)
            if not path.is_file():
                raise FileNotFoundError(f"Missing pinned phase-check input: {path}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
                raise ValueError("Phase-check input hash mismatch: " + str(path))
        return self.manifest

    def fingerprint(self):
        return hashlib.sha256(self.manifest_path.read_bytes()).hexdigest()
