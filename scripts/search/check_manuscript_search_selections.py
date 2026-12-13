"""Verify the saved manuscript survey census without downloads or search reruns."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
BATCH = "results/compact_remaining_20261210/"
WD_BATCHES = {"pilot_completion", "remaining231", "full_sample", "mass_boundary474"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def census(rows):
    searched = [int(row["searched_sectors"] or 0) for row in rows]
    return dict(sources=len(rows), sources_with_analyzed_photometry=sum(n > 0 for n in searched),
                sources_without_usable_photometry=sum(n == 0 for n in searched),
                analyzed_target_sector_pairs=sum(searched))


def verify(root, manuscript_repo=None):
    record = json.loads((root / "mceg/evidence/20261210/manuscript_search_selections.json").read_text())
    for name, expected in record["input_sha256"].items():
        assert digest((root / name).read_bytes()) == expected, name
    # Preserve the original verifier bytes named by the dated record.
    archived = {"mceg/evidence/20261210/check_manuscript_search_selections.py": "scripts/search/archive/check_manuscript_search_selections_20261210.py.txt"}
    for name, expected in record["source_sha256"].items():
        assert digest((root / archived.get(name, name)).read_bytes()) == expected, name

    def rows(name):
        with (root / name).open() as stream:
            return list(csv.DictReader(stream))

    prior = rows(BATCH + "prior_assessed_status.csv")
    targets = rows(BATCH + "targets.csv")
    status_rows = rows(BATCH + "status007/target_vetting_status.csv")
    status = {row["source_id"]: row for row in status_rows}
    prior_ids = {row["source_id"] for row in prior}
    target_ids = {row["source_id"] for row in targets}
    assert len(prior_ids) == len(prior)
    assert len(target_ids) == len(targets) == len(status_rows) == len(status)
    assert target_ids == set(status) and prior_ids.isdisjoint(target_ids)
    assert census(prior) == record["execution_batches"]["initial_search"]
    assert census(status_rows) == record["execution_batches"]["extension_search"]

    groups = {"Selection 1": [], "Selection 2": []}
    source_ids = {key: set() for key in groups}
    for row in prior + targets:
        mode = row["mode"]
        assert mode in ("", "WD", "NS_BH"), mode
        if not mode:
            assert row["batch"] in WD_BATCHES
        group = "Selection 2" if mode == "NS_BH" else "Selection 1"
        sid = row["source_id"]
        assert sid not in source_ids[group]
        source_ids[group].add(sid)
        groups[group].append(status.get(sid, row))
    assert source_ids["Selection 1"].isdisjoint(source_ids["Selection 2"])
    counts = {key: census(value) for key, value in groups.items()}
    assert counts == record["selection_counts"]
    assert census(prior + status_rows) == record["combined_search"]
    assert {key: sum(group[key] for group in counts.values())
            for key in record["combined_search"]} == record["combined_search"]
    for group, ids in source_ids.items():
        encoded = ("\n".join(sorted(ids, key=int)) + "\n").encode()
        assert digest(encoded) == record["selection_source_ids_sha256"][group]

    historical = [row for row in prior if row["batch"] in WD_BATCHES - {"mass_boundary474"}]
    original = json.loads((root / "results/full_sample/summary.json").read_text())
    historical_count = record["historical_3297_count"]
    assert len(historical) == historical_count["sources"] == original["overall_targets_assessed"]
    assert census(historical)["sources_with_analyzed_photometry"] == historical_count[
        "sources_with_analyzed_photometry"] == original["overall_targets_with_searched_lightcurves"]
    assert {row["source_id"] for row in historical} <= source_ids["Selection 1"]
    for system in record["identified_systems"].values():
        assert system["gaia_source_id"] in source_ids[system["selection"]]

    final = json.loads((root / "mceg/evidence/20261210/parent_search_vetting_007.json").read_text())["result"]
    assert sum(int(row["failed_sectors"]) for row in status_rows) == final["unresolved_target_sector_pairs"] == 16
    assert all(row["retained_candidate"] == "False" for row in status_rows)
    assert final["retained_new_candidates"] == final["remaining_selected_followups"] == 0
    assert final["selected_followup_complete"] and not final["full_data_search_complete"]

    manuscript_checked = False
    if manuscript_repo is not None:
        manuscript = record["manuscript"]
        blobs = {}
        for name, expected in manuscript["files_sha256"].items():
            data = subprocess.check_output(["git", "-C", str(manuscript_repo), "show",
                                            manuscript["commit"] + ":" + name])
            assert digest(data) == expected, name
            blobs[name] = data
        provenance = json.loads(blobs["search_sample_provenance.json"])
        for key in ("selection_counts", "combined_search", "selection_source_ids_sha256", "historical_3297_count"):
            assert provenance[key] == record[key], key
        manuscript_checked = True
    return dict(passed=True, input_hashes_verified=len(record["input_sha256"]),
                source_hashes_verified=len(record["source_sha256"]),
                selection_counts=counts, combined_search=record["combined_search"],
                selection_overlap=0, historical_3297_reproduced=True,
                final_batch_scope_preserved=True, manuscript_commit_verified=manuscript_checked)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manuscript-repo", type=Path,
                        help="Optional doc_SLB6 checkout containing the recorded manuscript commit.")
    args = parser.parse_args()
    print(json.dumps(verify(args.root, args.manuscript_repo), indent=2))
