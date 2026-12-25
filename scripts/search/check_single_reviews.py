"""Verify the public Selection 1–3 tables from saved receipts, without a survey run."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "mceg/evidence/20261212"
BATCH = ROOT / "results/selection3_search_20261212"


def load(path):
    return json.loads(path.read_bytes())


def rows(path):
    with (ROOT / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


class SingleReviews(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.early = rows("catalogs/selection12_singles/review.csv")
        cls.third = rows("catalogs/selection3_singles/review.csv")
        cls.lookalikes = rows("catalogs/lc_lookalikes/false_positives.csv")
        cls.batch12 = load(EVIDENCE / "selection12_single_review.json")
        cls.batch3 = load(EVIDENCE / "selection3_search_review_003.json")
        cls.subset = load(EVIDENCE / "lc_lookalikes.json")

    def test_receipts(self):
        # These keys are the public portion of the original archive.
        for receipt, key, directory, names in (
            (self.batch12, "catalog_sha256", "selection12_singles",
             "review.csv dip_check.csv pairs.csv repeat_check.csv short_check.csv "
             "patterns.pdf previous.pdf repeat_check.pdf"),
            (self.batch3, "artifact_sha256", "selection3_singles",
             "review.csv pairs.csv dip_check.csv patterns.pdf"),
            (self.subset, "sha256", "lc_lookalikes", "false_positives.csv examples.pdf"),
        ):
            for name in names.split():
                path = f"catalogs/{directory}/{name}"
                self.assertEqual(digest(path), receipt[key][path], path)
        for pins in (self.batch12["script_sha256"], self.batch3["artifact_sha256"],
                     self.subset["sha256"]):
            for path, sha in pins.items():
                if path.startswith("scripts/search/"):
                    self.assertEqual(digest(path), sha, path)

    def test_selection3_completion(self):
        interim = load(EVIDENCE / "selection3_execution_finish.json")
        final = load(EVIDENCE / "selection3_search_complete.json")
        self.assertEqual(interim["progress"]["pending_targets"], 1)
        for name in ("progress.json", "run_manifest.json"):
            path = BATCH / "completion" / name
            self.assertEqual(digest(path), final["artifact_sha256"][str(path.relative_to(ROOT))])
        progress = load(BATCH / "completion/progress.json")
        self.assertEqual(progress, final["progress"])
        self.assertTrue(progress["search_complete"])
        self.assertFalse(progress["vetting_complete"])
        self.assertEqual(progress["pending_targets"], 0)
        self.assertEqual(progress["resolved_targets"], len(rows(BATCH / "targets.csv")))
        self.assertEqual(progress["resolved_with_photometry"], 2089)
        self.assertEqual(progress["resolved_without_photometry"], 33)
        self.assertEqual(progress["searched_target_sectors"], 17270)
        launch = load(EVIDENCE / "selection3_search_launch.json")["source_sha256"]
        target = "results/selection3_search_20261212/targets.csv"
        self.assertEqual(digest(target), launch[target])
        # Apply both recorded changes to the launch hashes in time order.
        pins = {k: v for k, v in launch.items() if k.startswith("scripts/")}
        first = load(BATCH / "runtime_revision_001/transition.json")
        for name, before in first["original_sha256"].items():
            key = "scripts/search/" + name
            self.assertEqual(pins[key], before)
            pins[key] = first["patched_sha256"][name]
        second = load(ROOT / final["runtime_transition"])["patch"]
        self.assertEqual(pins[second["file"]], second["old_sha256"])
        pins[second["file"]] = second["new_sha256"]
        self.assertEqual(pins, load(BATCH / "completion/run_manifest.json")["source_sha256"])
        for path, sha in pins.items():
            self.assertEqual(digest(path), sha, path)

    def test_counts(self):
        for data, summary in ((self.early, self.batch12["overall"]),
                              (self.third, self.batch3["all_high_singles"])):
            self.assertEqual(Counter(r["disposition"] for r in data), summary["decisions"])
            self.assertEqual(len({r["tic_id"] for r in data}), summary["sources"])
        self.assertEqual(Counter(r["selection"] for r in self.early), {"1": 3018, "2": 292})
        self.assertEqual(Counter(r["subset"] for r in self.third), {"new": 127, "prior": 10})
        parent = ROOT / "results/compact_remaining_20261210"
        modes = rows(parent / "prior_assessed_status.csv") + rows(parent / "targets.csv")
        channels = {r["source_id"]: {"": 1, "WD": 1, "NS_BH": 2}[r["mode"]] for r in modes}
        counts = Counter((r["selection"], channels[r["gaia_dr4_source_id"]]) for r in self.early)
        self.assertEqual(counts, {("1", 1): 3018, ("2", 1): 177, ("2", 2): 115})
        release = load(ROOT / "mceg/evidence/20261220/pulse_catalog_site_v0.4.2.json")
        self.assertEqual(release["selection_counts"]["single_triggers_reviewed"][:3],
                         [counts["1", 1] + counts["2", 1], counts["2", 2], len(self.third)])

    def test_false_positive_subset(self):
        counts = self.subset["counts"]
        parents = {r["event_id"]: r for r in self.early + self.third}
        self.assertEqual(len(parents), len(self.early) + len(self.third))
        self.assertEqual(len(parents), counts["reviewed"])
        self.assertEqual(len(self.lookalikes), counts["retained_fp_events"])
        self.assertEqual(len({r["event_id"] for r in self.lookalikes}), len(self.lookalikes))
        self.assertEqual(len({r["tic_id"] for r in self.lookalikes}), counts["retained_fp_stars"])
        for row in self.lookalikes:
            parent = parents[row["event_id"]]
            self.assertEqual(row["disposition"], "FP")
            for field in ("tic_id", "gaia_dr4_source_id", "sector", "center_btjd",
                          "pattern", "disposition"):
                self.assertEqual(row[field], parent[field], (row["event_id"], field))


if __name__ == "__main__":
    unittest.main()
