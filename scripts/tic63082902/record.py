"""Freeze reviewed inputs before a calculation and export completed MCEG trials.

The work tree can have concurrent studies. Only the current trial ticket is used.
"""
import argparse
from pathlib import Path
import hashlib
import json
import subprocess

from . import WORK, ROOT, EVID, SID, TIC

STORE = Path("results/trial-store")
LOG = WORK / "record"
CLI = ".venv-mceg/bin/mceg"


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    path.write_text(json.dumps(obj,indent=2)+"\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trial(*args):
    return subprocess.check_output([CLI,"trial",*args,"--store",STORE],text=True).strip()


def begin(key, plan):
    log = LOG/key
    assert not (log/"ticket").exists()
    log.mkdir(parents=True,exist_ok=True)
    folder = WORK.relative_to(ROOT)
    inputs = set()
    for pattern in plan["inputs"]:
        paths = [p for p in Path(".").glob(pattern) if p.is_file()]
        if not paths:
            raise FileNotFoundError(pattern)
        inputs.update(str(p) for p in paths)
    outputs = [str(folder/key/p) for p in plan["outputs"].values()]
    assert all(not Path(p).exists() for p in outputs)
    definition = dict(study="gaiatessslb.tic63082902",scope=plan["scope"],
                      revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                      settings=dict(tic=TIC,gaia_dr4=SID,**plan["settings"]),
                      inputs=sorted(inputs),command=plan["command"],expected_outputs=outputs)
    if "parent" in plan:
        par = (LOG/plan["parent"]/"ticket").read_text().split(".")[0]
        finish = STORE/"trials"/par/"finish.json"
        assert read(finish)["execution"]=="completed"
        definition.update(parent=dict(trial_id=par,finish_sha256=digest(finish)))
    dump(log/"definition.json", definition)
    dump(log/"names.json", plan["outputs"])
    ticket = trial("begin",log/"definition.json","--work",".")
    (log/"ticket").write_text(ticket+"\n")
    print(ticket,definition["command"])


def finish(key, result):
    log = LOG/key
    ticket = (log/"ticket").read_text().strip()
    ident = ticket.split(".")[0]
    if not (STORE/"trials"/ident/"finish.json").exists():
        dump(log/"result.json",result)
        receipt = trial("finish",ticket,log/"result.json","--work",".","--json")
        (log/"finish.json").write_text(receipt+"\n")
    verify = json.loads(trial("verify",ident,"--json"))
    assert verify["status"]=="PASS" and verify["state"]=="closed"
    dump(log/"verify.json",verify)
    if result["execution"]!="completed":
        return
    folder = WORK.relative_to(ROOT)/key
    adopt = []
    for k,name in read(log/"names.json").items():
        adopt.extend(["--adopt",f"{k}={folder/name}"])
    out = log/"export"
    if not out.exists():
        receipt = trial("export",ident,"--root",out,"--product","tic63082902_"+key,*adopt,"--json")
        (log/"export.json").write_text(receipt+"\n")
    print(read(log/"export.json"))


def publish(keys):
    def copy(src,dest):
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            assert digest(src)==digest(dest),dest
        else:
            dest.write_bytes(src.read_bytes())
    locations={}
    for key in keys:
        log=LOG/key
        out=log/"export"
        for src in (out/"mceg").rglob("*.json"):
            copy(src,src.relative_to(out))
        product = Path("mceg/products")/f"tic63082902_{key}.json"
        assert digest(product)==read(log/"export.json")["sha256"]
        manifest_data=read(product)
        for name in manifest_data["adopted"]:
            obj=manifest_data["references"][name]
            assert digest(obj["record"])==obj["record_sha256"]
            source=Path(obj["source"])
            assert digest(source)==read(obj["record"])["outputs"][str(source)]
            if source.stat().st_size<3_000_000 and key!="measurements" or source.suffix in (".json",".csv"):
                destination = EVID if key == "comparison" and source.stem == "tic63082902_report" else EVID/key
                copy(source, destination/source.name)
        manifest=read(out/"locations.json")
        for row in manifest["locations"]:
            loc=(row["source"],row["sha256"])
            assert locations.setdefault(loc,row)==row
    dump(EVID/"locations.json",dict(format=manifest["format"],locations=[locations[k] for k in sorted(locations)]))
    for key in keys:
        subprocess.run([CLI,"audit",f"mceg/products/tic63082902_{key}.json","--root",".",
                        "--artifact-locations",EVID/"locations.json"],check=True)


if __name__=="__main__":
    assert ROOT==Path.cwd()
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["begin","finish","publish"])
    p.add_argument("keys",nargs="+")
    p.add_argument("--config",type=Path)
    args=p.parse_args()
    if args.action=="publish":
        publish(args.keys)
    else:
        for key in args.keys:
            (begin if args.action=="begin" else finish)(key,read(args.config)[key])
