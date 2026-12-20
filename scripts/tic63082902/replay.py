"""Stage one verified MCEG input bundle in a new directory, offline.

The command is displayed for inspection, and is never executed by this
module. The small import supplement is part of the figure replication
trial. The original start/finish records remain unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "tic63082902_"
STORE = ROOT / "results/trial-store/objects/sha256"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def relative(s):
    p = Path(s)
    if p.is_absolute() or ".." in p.parts or not p.name:
        raise ValueError(f"Non-local file {s}")
    return p


def records(name):
    if not re.fullmatch("[a-z0-9_]+", name):
        raise ValueError(name)
    path = ROOT / "mceg/products" / f"{PREFIX}{name}.json"
    product = read(path)
    if product["id"] != PREFIX + name:
        raise ValueError(path)
    refs = [product["references"][x] for x in product["adopted"]]
    fp = ROOT / relative(refs[0]["record"])
    sp = fp.with_name("start.json")
    first, last = read(sp), read(fp)
    if not (
        first["study"] == "gaiatessslb.tic63082902"
        and first["trial_id"] == last["trial_id"] == fp.parent.name
        and last["execution"] == "completed"
        and last["capture"] == "complete"
        and last["start_sha256"] == digest(sp)
        and all(
            ROOT / relative(x["record"]) == fp and x["record_sha256"] == digest(fp)
            for x in refs
        )
        and set(first["expected_outputs"])
        == set(last["outputs"])
        == {x["source"] for x in refs}
    ):
        raise ValueError(f"Inconsistent MCEG links for {name}")
    return first, last


def files(name, outputs=False):
    start, finish = records(name)
    if outputs:
        return finish["outputs"]
    files = start["inputs"].copy()
    if name in ("measurements", "pixels"):
        extra = "pixels"
    elif name in ("report", "replication"):
        extra = None
    else:
        extra = "model"
    if extra:
        for s, h in read(Path(__file__).with_name("imports.json"))[extra].items():
            if files.setdefault(s, h) != h:
                raise ValueError(f"Conflicting versions of {s}")
    return files


def locate(s, h):
    if not re.fullmatch("[a-f0-9]{64}", h):
        raise ValueError(h)
    for source in (STORE / h[:2] / h, ROOT / relative(s)):
        if source.is_file() and digest(source) == h:
            return source
    raise FileNotFoundError(f"{s} with SHA-256 {h} was unavailable")


def stage(name, folder, outputs=False):
    sources = files(name, outputs)
    folder.mkdir(parents=True, exist_ok=False)
    for s, h in sources.items():
        p = folder / relative(s)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(locate(s, h), p)
        if digest(p) != h:
            raise ValueError(f"Staged content differs for {p}")
    return len(sources)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", help="Product suffix, e.g. joint, geometry, report")
    p.add_argument("destination", type=Path, help="New staging directory")
    p.add_argument(
        "--outputs", action="store_true", help="Restore audited outputs only"
    )
    args = p.parse_args()
    n = stage(args.name, args.destination, args.outputs)
    print(f"{n} files verified in {args.destination}")
    if not args.outputs:
        print(records(args.name)[0]["command"])


if __name__ == "__main__":
    main()
