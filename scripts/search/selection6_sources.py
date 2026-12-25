"""Link the Selection 6 numerical checks to their primary execution records.

Run this file with .venv-mceg/bin/python after seal.py.
It verifies the frozen trial inputs, original outputs and immutable snapshot
before updating the MCEG trace metadata. It never changes a trial or a result.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import yaml
from mceg import ContractV06, decision_basis_digest
from mceg.coverage import Inventory
from mceg.provenance import trace_provenance

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
EV = ROOT / "mceg/evidence/20261223/selection6"
BASE = ROOT / "results/selection6_search_20261223/release_checks/before_sources"
CONTRACT = ROOT / "mceg/contracts/selection6.yaml"
INVENTORY = EV / "models.yaml"
ORIGINAL = {
    CONTRACT: "86cfbac7a3a1a81e9ad52b177d4bd797aa3c0798d997fcc6190866e9d8dba185",
    INVENTORY: "c228e573daac8eab2701568910873a02b165f4d7d34cc1ca7911adc93dd64445",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read(path):
    return json.loads(path.read_bytes())


def verify_records(selection):
    manifest = read(EV / "trials.json")
    assert not manifest["open"] and not manifest["changed_project_files"]
    assert manifest["completed"] == 476 and manifest["final"] == "validation"
    good = [e for e in manifest["entries"] if e["execution"] == "completed"]
    assert len(good) == 476
    final, = [e for e in good if e["name"] == "validation"]
    base = ROOT / final["directory"]
    start = read(base / "start.json")
    finish = read(base / "finish.json")
    assert start["study"] == "slb.selection6.validation"
    assert start["trial_id"] == finish["trial_id"] == final["trial_id"]
    expected = {r["trial_id"]:r["finish_sha256"] for r in good if r != final}
    assert len(start["parents"]) == len(expected) == 475
    assert {q["trial_id"]:q["finish_sha256"] for q in start["parents"]} == expected
    pins = {**start["inputs"], **finish["outputs"]}
    emitted = {}
    for r in good:
        assert r["input_check"] == "matched" and r["verify"] == "PASS" and r["capture"] == "complete"
        folder = ROOT / r["directory"]
        for part in ("start", "finish"):
            path = folder / (part + ".json")
            assert digest(path) == r[part + "_sha256"] == selection[relative(path)]
        end = read(folder / "finish.json")
        assert end["start_sha256"] == r["start_sha256"] and end["trial_id"] == r["trial_id"]
        for path, value in end["outputs"].items():
            if pins.get(path) == value:
                emitted[path] = r["name"]
    report = read(EV / "validation.json")
    assert report["passed"] and not report["preliminary"]
    assert len(report["combined"]["rechecks"]) == 199
    for name, h in report["catalog_sha256"].items():
        file = "catalogs/selection6/" + name
        assert file in emitted and pins[file] == h == selection[file]
    assert len(report["catalog_sha256"]) == 988
    assert digest(EV / "trials.json") == selection[relative(EV / "trials.json")]
    return pins, emitted, [base / "start.json", base / "finish.json", EV / "validation.json"]


def linked(doc, inventory):
    originals = deepcopy(doc["assessments"])
    choice, = doc.pop("decisions")
    assert choice["selected"] == "explore"
    selection = doc["subjects"][0]["selected_files"]
    pins, emitted, primary = verify_records(selection)
    key = "execution_records"
    sources = [relative(p) for p in primary]
    for path in primary:
        assert selection[relative(path)] == digest(path)
    assert len(doc["evidence"]) == 18
    n = 0
    for row in doc["evidence"]:
        if row["kind"] != "numerical_test":
            continue
        assert row["result"] == "passed" and row["provenance"]["role"] == "implementation"
        assert not row["provenance"].get("derived_from")
        products = set()
        for item in row["artifacts"]:
            k = item["source"]
            assert selection[k] == item["sha256"] == digest(ROOT / k), k
            if k == relative(EV / "trials.json"):
                assert row["id"] == "trials"
                continue
            assert pins[k] == item["sha256"], k
            if k in emitted:
                products.add(k)
            else:
                assert k.endswith(".md"), k
        if row["id"] == "trials":
            note = ("The 475 parent IDs and finish hashes match the verified index. "
                    "The validation output matches its finish record. Four failed attempts are separate.")
        else:
            assert products
            note = (f"Matched {len(products)} saved products to the validation pins and their producing "
                    "trial outputs. Any accompanying method notes match the same validation inputs. "
                    "Agreement concerns file identity, including tests that disfavor a lens.")
        row["provenance"]["derived_from"] = [dict(evidence=key, comparison="consistent", note=note)]
        n += 1
    assert n == 16
    doc["evidence"].append(dict(
        id=key, kind="observation", summary="Primary execution ledger and the signed comparison results at cutoff.",
        scope="Local input and output records for the 475 parent trials and the final numerical audit.",
        sources=sources, artifacts=[dict(source=k, sha256=selection[k]) for k in sources],
        provenance=dict(role="primary", location=sources[0], inspection="inspected",
                        note="Verified all parent records and the 988 catalog file digests. These observations concern the execution history.")))
    # This metadata check is subsequent to the frozen calculations.
    script = relative(HERE)
    selection[script] = digest(HERE)
    inventory["source_roots"].append(script)
    inventory["files"][script] = dict(sha256=selection[script], role="support",
        note="Post-validation comparison of the numerical evidence with the recorded primary file hashes.")
    Inventory.model_validate(inventory)
    body = ContractV06.model_validate(doc)
    assert doc["assessments"] == originals
    for item in choice["basis"]:
        assert item["kind"] == "assessment"
        item["sha256"] = decision_basis_digest(body, item["kind"], item["id"])
    doc["decisions"] = [choice]
    full = ContractV06.model_validate(doc)
    for ev in full.evidence:
        assert trace_provenance(full, ev.id)["recorded_audit_complete"]
    print("Source traces", len(full.evidence), "Numerical comparisons", n, "Pinned files", len(selection))
    return doc, inventory


def run(apply):
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    values = []
    for path, h in ORIGINAL.items():
        old = BASE / path.name
        src = old if old.exists() else path
        assert digest(src) == h, path
        values.append(yaml.safe_load(src.read_bytes()))
    revised = linked(*values)
    updates = {}
    for path, record in zip(ORIGINAL, revised, strict=True):
        new = yaml.safe_dump(record, allow_unicode=True, sort_keys=False, width=108).encode()
        if path.read_bytes() != new:
            assert digest(path) == ORIGINAL[path], path
            updates[path] = new
    if apply and updates:
        BASE.mkdir(exist_ok=True, parents=True)
        for path, new in updates.items():
            old = BASE / path.name
            if not old.exists():
                with old.open("xb") as stream:
                    stream.write(path.read_bytes())
            assert digest(old) == digest(path) == ORIGINAL[path]
            tmp = BASE / (path.name + ".revision")
            with tmp.open("xb") as stream:
                stream.write(new)
            tmp.replace(path)
    print("Metadata files differing from target", len(updates), "write enabled", apply)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apply", action="store_true")
    run(**vars(cli.parse_args()))
