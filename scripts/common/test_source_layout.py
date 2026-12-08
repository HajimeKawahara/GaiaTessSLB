"""Ensure relocation support preserves source-integrity failures."""
import hashlib
import io
import json
import tempfile
import tarfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import source_layout as sources


class SourceLayoutTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.old = b"value = 1\n"
        self.new = b'"""Relocated module."""\nvalue = 1\n'
        self.old_hash = hashlib.sha256(self.old).hexdigest()
        self.new_hash = hashlib.sha256(self.new).hexdigest()
        (self.root / "code").mkdir()
        (self.root / "code/model.py").write_bytes(self.new)
        archive = self.root / "before.tar.gz"
        with tarfile.open(archive, "w:gz") as stream:
            info = tarfile.TarInfo("model.py")
            info.size = len(self.old)
            stream.addfile(info, io.BytesIO(self.old))
        manifest = dict(snapshot="before.tar.gz", snapshot_sha256=sources.digest(archive),
                        support_sha256={}, files={"model.py": dict(new="code/model.py",
                        before_sha256=self.old_hash, after_sha256=self.new_hash)})
        target = self.root / sources.LAYOUT
        target.parent.mkdir(parents=True)
        target.write_text(json.dumps(manifest))
        self.patch = patch.object(sources, "ROOT", self.root)
        self.patch.start()
        sources.layout.cache_clear()
        sources.archived_sources.cache_clear()

    def tearDown(self):
        self.patch.stop()
        sources.layout.cache_clear()
        sources.archived_sources.cache_clear()
        self.temp.cleanup()

    def test_recorded_and_current_closures(self):
        historical = {"model.py": self.old_hash}
        current = {"code/model.py": self.new_hash}
        self.assertEqual(sources.verify_sources(historical, current=current), 1)
        self.assertEqual(sources.verify_sources(current, current=current), 1)

    def test_changed_current_source_is_rejected(self):
        (self.root / "code/model.py").write_bytes(b"value = 2\n")
        with self.assertRaisesRegex(RuntimeError, "Relocated source changed"):
            sources.verify_sources({"model.py": self.old_hash})

    def test_unrecognized_historical_hash_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Recorded source or artifact changed"):
            sources.verify_sources({"model.py": "0" * 64})

    def test_corrupt_snapshot_is_rejected(self):
        (self.root / "before.tar.gz").write_bytes(b"not the recorded archive")
        with self.assertRaisesRegex(RuntimeError, "snapshot checksum mismatch"):
            sources.verify_sources({"model.py": self.old_hash})

    def test_incomplete_closure_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "Incomplete source provenance"):
            sources.verify_sources({"model.py": self.old_hash},
                                   current={"code/model.py": self.new_hash, "missing.py": "0" * 64})


if __name__ == "__main__":
    unittest.main()
