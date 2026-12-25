"""Recover missing extension-sample DR4 requests and retain the bulk products.

Use low-rate, serial DataLink batches. Stage only verified complete responses
for the existing epoch readers. Their regular quality and duplicate checks
still apply. Each staged per-source product points back to the bulk response.
"""
import argparse
from pathlib import Path
import time

from . import ROOT,load,dump,sha


def batches(items,n):
    values = sorted(set(items),key=int)
    return [values[i:i+n] for i in range(0,len(values),n)]


def attempts(out):
    for base in (out,out/'windows',out/'coherent'):
        for p in sorted((base/'velocity/events').glob('*.json')):
            e = load(p)
            if e.get('outcome')=='unavailable':
                assert e['request']['available']
                yield e['source_id']


def requested(extra,rv_only=()):
    from . import OUT,CAT,epoch_inputs as source
    from .roster import index
    from .epoch_bundles import files
    stars = index(CAT/'targets.csv')
    assert len(stars)=={'faint':4021,'edge':380}[CAT.name]
    existing = {(s,k) for k,p,r in files() for s in r['parameters']['ID'].split(',')}
    missing = set(attempts(OUT))
    pending = []
    for k,chunk in [('epoch_rv',32),('epoch_astrometry',12)]:
        flag = source.PRODUCTS[k][-1]
        ids = set(extra)
        if k=='epoch_rv':
            ids |= missing | set(rv_only)
        for group in batches([s for s in ids if stars[s][flag].lower()=='true' and
                          (s,k) not in existing and not source.locate(s,k)],chunk):
            pending.append((k,group))
    print('Unavailable stars',len(missing),'requested',[(k,len(ids)) for k,ids in pending],flush=True)
    return pending


def fetch(extra,passes,rv_only):
    from . import epoch_bundles as bundle
    bundle.ARCHIVE.mkdir(parents=True,exist_ok=True)
    todo = requested(extra,rv_only)
    for i in range(passes):
        if not todo:
            break
        retry = []
        for j,(kind,group) in enumerate(todo):
            if not bundle.get(kind,group,'GET' if (i+j)%2 else 'POST'):
                retry.append((kind,group))
            time.sleep(12)
        todo = retry
        if todo and i+1<passes:
            time.sleep(58.)
    print('Unresolved',[(k,len(g)) for k,g in todo],flush=True)


def populate():
    from . import OUT,epoch_bundles as bundle
    from .epoch_inputs import locate
    bundle.normalize(True)
    preview = OUT/'smoke/epoch_split'
    provenance = load(preview/'checks.json')
    ready = []
    for name,h in provenance['outputs'].items():
        if not name.endswith('.request.json'):
            continue
        req = preview/name
        assert sha(req)==h
        record = load(req)
        sid = record['source_id']
        k = bundle.KIND[record['parameters']['RETRIEVAL_TYPE']]
        if locate(sid,k):
            continue
        bulk = ROOT/record['derived_from']
        f = ROOT/record['path']
        assert bulk.is_relative_to(bundle.ARCHIVE) and sha(bulk)==record['source_sha256']
        assert f.parent==preview/sid and sha(f)==record['sha256']
        base = OUT/'followup'/sid
        base.mkdir(exist_ok=True,parents=True)
        destination = base/f.name
        marker = base/req.name
        if marker.exists():
            prev = load(marker)
            assert prev['source_id']==sid and not prev.get('complete')
            # Keep the failed transport receipt even after a successful retry.
            failed = marker.with_suffix('.incomplete.json')
            if not failed.exists():
                dump(failed,prev)
        tmp = destination.with_suffix('.staged')
        tmp.write_bytes(f.read_bytes())
        assert sha(tmp)==record['sha256']
        tmp.replace(destination)
        dump(marker,dict(record,path=str(destination.relative_to(ROOT))))
        assert locate(sid,k)
        ready.append((sid,k))
    print('Additional complete cache entries',len(ready),ready,flush=True)


def share_velocity():
    """Copy only a verified product to a reader that retained a transport failure."""
    from . import OUT
    from .epoch_inputs import locate
    count = 0
    for sid in sorted(set(attempts(OUT))):
        hit = locate(sid,'epoch_rv')
        if not hit:
            continue
        _,source,data = hit
        verified = load(source)
        for base in (OUT/'followup',OUT/'windows/velocity/followup',OUT/'coherent/followup'):
            req = base/sid/'epoch_rv.request.json'
            if not req.exists():
                continue
            prior = load(req)
            if prior.get('complete'):
                continue
            assert prior['source_id']==sid and prior['parameters']==verified['parameters']
            failed = req.with_suffix('.incomplete.json')
            if not failed.exists():
                dump(failed,prior)
            dest = req.with_name(data.name)
            interim = dest.with_suffix('.staged')
            interim.write_bytes(data.read_bytes())
            assert sha(interim)==verified['sha256']
            interim.replace(dest)
            dump(req,dict(verified,path=str(dest.relative_to(ROOT))))
            count += 1
    print('Filled incomplete reader caches',count,flush=True)


def run(extra,passes,stage,sample,rv_only):
    if sample=='edge':
        from .edge_context import paths
        paths()
        from .edge_audit import activate
    else:
        from .faint_context import paths
        paths()
        from .faint_checks import activate
    activate()
    if stage=='check':
        requested(extra,rv_only)
    elif stage=='fetch':
        fetch(extra,passes,rv_only)
    elif stage=='stage':
        populate()
        share_velocity()
    elif stage=='split':
        from . import epoch_bundles
        epoch_bundles.normalize(False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','fetch','stage','split'])
    parser.add_argument('--passes',type=int,default=4)
    parser.add_argument('--sample',choices=['faint','edge'],default='faint')
    parser.add_argument('--rv-only',nargs='+',default=[])
    parser.add_argument('--extra',nargs='+',default=[])
    run(**vars(parser.parse_args()))
