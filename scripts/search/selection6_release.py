"""Offline checks for the public OpenOrbit review. Never run the detector.

Use the MCEG environment in mceg/requirements.txt. The optional --census
argument compares the published membership with the private full census.
"""
import argparse
from collections import Counter
import csv
from graphlib import TopologicalSorter
import gzip
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAT = ROOT / "catalogs/selection6"
EVIDENCE = ROOT / "mceg/evidence/20261223/selection6"
HISTORY = ROOT / "results/compact_remaining_20261210"
COLUMNS = (
    "source_id", "tic_id", "sample", "previous_selection", "catalog_selection",
    "new_source", "prior_photometry", "no_astro_two_body", "no_nss_solution",
    "no_nss_solution_or_multiplicity", "total_sectors",
)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as source:
        yield from csv.DictReader(source)


def early_channels():
    """Use the original mode, as in docs/targets.py, instead of the batch ID."""
    channel = {"": "1", "WD": "1", "NS_BH": "2"}
    result = {}
    for name in ("prior_assessed_status.csv", "targets.csv"):
        for row in table(HISTORY / name):
            sid = row["source_id"]
            check(sid not in result, f"Duplicate early source {sid}")
            result[sid] = channel[row["mode"]]
    check(Counter(result.values()) == {"1": 11017, "2": 3530}, "Early channel counts")
    return result


def projection(path):
    """Project the closed full ledger in its original order without rounding IDs."""
    validation = read(EVIDENCE / "validation.json")
    check(sha(path) == validation["catalog_sha256"]["census.csv.gz"], "Full census digest")
    channels = early_channels()
    data = io.StringIO(newline="")
    writer = csv.DictWriter(data, fieldnames=COLUMNS, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in table(path):
        sid, batch = row["source_id"], row["previous_selection"]
        check((sid in channels) == (batch in {"1", "2"}), f"Early batch mismatch for {sid}")
        row["catalog_selection"] = channels.get(sid, batch)
        writer.writerow(row)
    return data.getvalue().encode("utf-8")


def unique(name):
    result = {}
    for row in table(CAT / name):
        sid = row["source_id"]
        check(sid.isdecimal() and sid not in result, f"Invalid or duplicate ID in {name} {sid}")
        result[sid] = row
    return result


def census_checks(census=None):
    path = CAT / "membership.csv.gz"
    if census is not None:
        check(projection(census) == gzip.decompress(path.read_bytes()), "Membership projection")
        print("Full census projection matches the public table")
    channels = early_channels()
    members = unique(path.name)
    groups = read(CAT / "census.json")["groups"]
    counts = Counter()
    data = Counter()
    sectors = Counter()
    for sid, row in members.items():
        check(tuple(row) == COLUMNS, "Membership header")
        batch = row["previous_selection"]
        check((batch == "0") == (row["new_source"] == "True"), f"Previous search for {sid}")
        check((sid in channels) == (batch in {"1", "2"}), f"Previous channel for {sid}")
        check(channels.get(sid, batch) == row["catalog_selection"], f"Catalog channel for {sid}")
        count = int(row["total_sectors"])
        check(count >= 0, f"Negative sector count for {sid}")
        keys = ["all", row["sample"], "new" if batch == "0" else "previously_listed"]
        if batch != "0":
            keys.append(f"selection_{batch}")
        for flag in ("no_astro_two_body", "no_nss_solution", "no_nss_solution_or_multiplicity"):
            if row[flag] == "True":
                keys.append(flag)
        for key in keys:
            counts[key] += 1
            data[key] += int(count > 0)
            sectors[key] += count
    for key, size in counts.items():
        group = groups[key]
        expected = (group["targets"], group["with_data"], group["total_sectors"])
        check((size, data[key], sectors[key]) == expected, f"Census totals for {key}")
    check((counts["all"], data["all"], sectors["all"]) == (74620, 73567, 455353), "Coverage")
    check((counts["new"], counts["previously_listed"]) == (46034, 28586), "Historical overlap")
    check((counts["no_nss_solution"], data["no_nss_solution"]) == (9920, 9795), "NSS counts")
    print(f"Membership totals match across {len(counts)} groups")
    return members


def review_checks(members):
    decisions = unique("final_candidates.csv")
    missing = unique("nss_status.csv.gz")
    highlights = unique("highlights.csv")
    controls = unique("controls.csv")
    rises = unique("rise_sources.csv")
    followup = unique("nss_followup.csv")
    reversals = unique("nss_reversals.csv")
    check(len(decisions) == 1750 and len(highlights) == 35, "Review size")
    for subset in (decisions, missing, highlights, controls, rises, followup, reversals):
        for sid, row in subset.items():
            parent = members[sid]
            for key in parent.keys() & row.keys():
                check(row[key] == parent[key], f"Source mismatch for {key} on {sid}")
            if subset is not missing:
                check(sid in decisions, f"Missing assessment for {sid}")
    expected = {sid for sid, row in members.items() if row["no_nss_solution"] == "True"}
    check(missing.keys() == expected, "NSS membership")
    for sid, row in missing.items():
        check(row["new_source"] == "True", f"Unexpected overlap for {sid}")
        check((row["candidate_index"] == "True") == (sid in decisions), f"Index for {sid}")
        check((row["tess_status"] == "searched") == (int(row["total_sectors"]) > 0), sid)

    def stage(status):
        return {sid for sid, row in decisions.items() if row["wide_status"] == status}

    check(stage("reviewed") == rises.keys() and len(rises) == 19, "Wide positive set")
    pending = stage("follow_up_incomplete")
    check(len(pending) == 116 and not pending.intersection(missing), "Incomplete follow-up")
    check(stage("reference") == controls.keys(), "Reference status")
    check({r["tic_id"] for r in controls.values()} ==
          {"272090787", "382044802", "52869343", "63082902"}, "Control IDs")
    check(len(followup) == 137 and followup.keys() == reversals.keys(), "Paired checks")
    rules = list(table(CAT / "rise_checks.csv"))
    check(len(rules) == 28 and {r["source_id"] for r in rules} == rises.keys(), "Wide rules")
    quiet = [(r["tic_id"], r["flag_bits"], decisions[sid]["assessment"])
             for sid, r in rises.items() if r["quiet_scale"] == "True"]
    check(quiet == [("56033923", "17", "hold")], "No-NSS hold")
    check(all(r["quiet_clean"] == "False" for r in rises.values()), "Orbit warnings")
    priority = [(r["tic_id"], r["no_nss_solution"]) for r in decisions.values()
                if r["assessment"] == "priority"]
    check(priority == [("274625582", "False")], "Priority target")
    for row in highlights.values():
        for reference in row["files"].split():
            path = CAT / reference.split("#")[0]
            check(path.is_file() and path.suffix == ".pdf", reference)
    print("1,750 assessments, 9,920 no-NSS rows, 35 highlights and 4 controls agree")


def trial_checks(subject):
    """Check the recorded graph. The underlying input and output trees remain local."""
    trials = read(EVIDENCE / "trials.json")
    good = {r["trial_id"]: r for r in trials["entries"] if r["execution"] == "completed"}
    failed = {r["trial_id"] for r in trials["entries"] if r["execution"] == "failed"}
    check(len(good) == trials["completed"] == 476 and len(trials["entries"]) == 480, "Trials")
    check(failed == set(trials["failed_attempts"]) and len(failed) == 4, "Excluded attempts")
    check(not failed.intersection(good) and not trials["open"], "Trial states")
    parents = {trial: set() for trial in good}
    for trial, row in good.items():
        check((row["capture"], row["verify"], row["input_check"]) ==
              ("complete", "PASS", "matched"), trial)
        for part in ("start", "finish"):
            name = f"mceg/trials/{trial}/{part}.json"
            check(subject[name] == row[part + "_sha256"], name)
    for edge in trials["edges"]:
        source, target = edge["source"], edge["target"]
        check(good[source]["finish_sha256"] == edge["finish_sha256"], f"Parent of {target}")
        parents[target].add(source)
    check(sum(map(len, parents.values())) == len(trials["edges"]) == 2707, "Trial edges")
    order = list(TopologicalSorter(parents).static_order())
    final = order[-1]
    check(good[final]["name"] == trials["final"] == "validation", "Final validation trial")
    check(parents[final] == set(good) - {final}, "Validation parents")
    print("476 completed trials, 2,707 links and 4 excluded attempts in the saved index")


def archive_checks():
    """Compare the distributed files with the original MCEG records."""
    import yaml
    from mceg import ContractV06, decision_basis_digest
    from mceg.coverage import Inventory
    from mceg.provenance import trace_provenance

    archive = EVIDENCE / "full"
    record = read(archive / "verification.json")
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

    def archived(name, original):
        data = gzip.decompress((archive / name).read_bytes())
        check(hashlib.sha256(data).hexdigest() == record["evidence_sha256"][original], name)
        return yaml.load(data, Loader=loader)

    full = archived("selection6.yaml.gz", "mceg/contracts/selection6.yaml")
    survey = archived("models.yaml.gz", "mceg/evidence/20261223/selection6/models.yaml")
    Inventory.model_validate(survey)
    inventory = yaml.load((EVIDENCE / "models.yaml").read_bytes(), Loader=loader)
    Inventory.model_validate(inventory)
    check(inventory["contract_roots"] == ["mceg/contracts/selection6.yaml"], "Public scope")
    contract = ContractV06.model_validate(full)
    decision, = contract.decisions
    check(decision.selected == "explore" and len(decision.basis) == 15, "Full decision")
    for item in decision.basis:
        check(decision_basis_digest(contract, item.kind, item.id) == item.sha256, item.id)
    check(len(contract.evidence) == 19, "Full evidence count")
    for item in contract.evidence:
        check(trace_provenance(contract, item.id)["recorded_audit_complete"], item.id)
    identity, = [a for a in contract.assessments if a.claim == "physical_identity"]
    check(identity.status == "unknown", "Physical identification")
    pins = full["subjects"][0]["selected_files"]
    check(len(pins) == record["files_audited"] == 2492, "Full file count")
    for item in full["evidence"]:
        for obj in item["artifacts"]:
            check(pins[obj["source"]] == obj["sha256"], obj["source"])
    trial_checks(pins)

    public = yaml.load((ROOT / "mceg/contracts/selection6.yaml").read_bytes(), Loader=loader)
    active = ContractV06.model_validate(public)
    check(active.decisions[0].selected == "explore", "Public decision")
    for item in active.decisions[0].basis:
        check(decision_basis_digest(active, item.kind, item.id) == item.sha256, item.id)
    for item in active.evidence:
        check(trace_provenance(active, item.id)["recorded_audit_complete"], item.id)
        for artifact in item.artifacts:
            check(sha(ROOT / artifact.source) == artifact.sha256, artifact.source)
    selected = public["subjects"][0]["selected_files"]
    for name, expected in selected.items():
        check(sha(ROOT / name) == expected, name)
    validation = read(EVIDENCE / "validation.json")
    check(validation["passed"] and len(validation["catalog_sha256"]) == 988, "Local audit")
    check(len(validation["combined"]["rechecks"]) == 199, "Local numerical checks")
    for key, expected in validation["catalog_sha256"].items():
        check(pins[f"catalogs/selection6/{key}"] == expected, key)
    # Two test modules add cache guards. Release notes describe the smaller scope.
    changes = {str(path.relative_to(ROOT)) for path in
               (ROOT / "scripts/search/selection6/README.md",
                ROOT / "scripts/search/selection6/FOLLOWUP.md",
                ROOT / "scripts/search/selection6/test_archival_pairs.py",
                ROOT / "scripts/search/selection6/test_followup.py",
                CAT / "README.md", EVIDENCE / "README.md")}
    shared = (pins.keys() & selected.keys()) - changes
    for name in shared:
        check(pins[name] == selected[name], name)
    # The historical inventory digest was checked on the decompressed file above.
    original_inventory = "mceg/evidence/20261223/selection6/models.yaml"
    for name, expected in record["evidence_sha256"].items():
        if name in selected and name not in changes and name != original_inventory:
            check(selected[name] == expected, name)
    public_tables = [k for k in selected if k.startswith("catalogs/selection6/")]
    originals = set(public_tables) - {"catalogs/selection6/membership.csv.gz",
                                     "catalogs/selection6/README.md"}
    check(len(originals) == 50 and originals <= shared, "Original catalog files")
    for name, row in inventory["files"].items():
        check(row["sha256"] == selected[name], f"Public inventory hash for {name}")
    for name, row in survey["files"].items():
        if name.startswith("scripts/"):
            check(name in selected, f"Missing source {name}")
            check(row["sha256"] == pins[name], f"Original inventory hash for {name}")
            if name in changes:
                check(row["role"] == "support", f"Unexpected change in {name}")
    print(f"{len(selected)} public hashes checked, {len(shared)} matching full-study files")
    print("50 original tables and figures, 19 archived traces and 15 decision bases agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, help="Optional original census.csv.gz")
    args = parser.parse_args()
    archive_checks()
    review_checks(census_checks(args.census))


if __name__ == "__main__":
    main()
