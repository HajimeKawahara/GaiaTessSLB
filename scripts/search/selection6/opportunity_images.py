"""Retrieve complete TESS sectors and Gaia reference fields for the opportunity test.

Request all available sectors before using any Gaia-only fit or measured
polarity. Existing stamps, including those used only for timing checks,
take precedence. Store new material outside all previous measurements.
"""
import argparse
from collections import Counter,defaultdict
import time
from unittest.mock import patch

from . import OUT,CAT,ROOT,sha,load,dump
from . import opportunity_input as oi,rank_frames as rf,lia_images as li,anchor_frames as af
from . import direct_fields as fields,imaging,direct_coverage
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'opportunity/imaging'


def neighbors(star,pins):
    try:
        return fields.read(star,pins)
    except FileNotFoundError:
        with patch.object(fields,'PLACE',STORE):
            return fields.read(star,pins)


def region(stars,passes):
    todo=[]
    for star in stars:
        try:
            neighbors(star,{})
        except FileNotFoundError:
            todo.append(star)
    print('Missing fields',len(todo),flush=True)
    with patch.object(imaging,'FIELDS',STORE):
        for j in range(passes):
            again=[]
            for i,star in enumerate(todo,1):
                try:
                    imaging.field(star)
                    field=neighbors(star,{})
                except Exception as exc:
                    print('Retry',j,i,star['source_id'],str(exc)[:150],flush=True)
                    again.append(star)
                else:
                    print('Field',j,i,star['source_id'],len(field),flush=True)
                time.sleep(5.)
            if not again:
                return
            time.sleep(60.)
            todo=again
    raise RuntimeError([s['source_id'] for s in todo])


def inventory(stars,pins):
    ids={q['source_id'] for q in stars}
    ledger=direct_coverage.sectors(ids,pins)
    stamp={(q['source_id'],int(q['sector'])):q for q in source(CAT/'detector_sectors.csv.gz',pins)
           if q['status']=='measured' and q['source_id'] in ids}
    for r in stars:
        sid=r['source_id']
        data=li.match(r,pins)
        use=data.get('tmag') not in (None,'')
        mag=float(data['tmag'] if use else r['g_mag'])
        base=dict(source_id=sid,tic_id=r['tic_id'],sample=r['sample'],magnitude=mag,
                  scale='T' if use else 'G',nominal_eps=10.**(.4*(20.44-mag)))
        assert len(ledger[sid])==int(r['total_sectors'])
        for s,info in sorted(ledger[sid].items()):
            row=dict(base,sector=s,first=info['first_btjd'],last=info['last_btjd'],
                     original=(sid,s) in stamp)
            if row['original']:
                v=stamp[sid,s]
                row.update(origin=v['origin'],file=v['file'],raw_sha256=v['raw_sha256'])
            else:
                path=rf.lookup(r,s) or STORE/sid/f's{s:04d}.json'
                if path.is_file():
                    pin(pins,path)
                    v=load(path)
                    assert v['source_id']==sid and v['sector']==s
                    row.update(origin='stamp',file=v['path'],raw_sha256=v['sha256'],
                               metadata=str(path.relative_to(ROOT)))
            yield r,row


def run(smoke,preview,check,fetch,fields,passes):
    assert not preview or smoke
    pins={}
    stars=oi.subset(pins)
    if fields:
        return region(stars,passes)
    work=defaultdict(list)
    missing=[]
    for r,v in inventory(stars,pins):
        work[r['source_id']].append(v)
        if not v.get('file'):
            missing.append((r,v['sector']))
    print('Image stars',len(work),'sectors',sum(map(len,work.values())),'missing',len(missing),flush=True)
    if fetch:
        with patch.object(af,'PLACE',STORE):
            return af.fetch(missing,passes)
    unavailable=set()
    entries=[]
    for star in stars:
        sid=star['source_id']
        try:
            field=neighbors(star,pins)
        except FileNotFoundError:
            unavailable.add(sid)
            continue
        if not all(r.get('file') for r in work[sid]):
            continue
        for r in work[sid]:
            r.update(field=len(field))
            entries.append(r)
    covered={q['source_id'] for q in entries}
    print('Fields missing',len(unavailable),'complete',len(covered),len(entries),flush=True)
    if check:
        return
    assert (not missing and not unavailable and len(covered)==len(stars)) or preview
    assert len(entries)==len({(q['source_id'],q['sector']) for q in entries})
    for q in entries:
        pin(pins,ROOT/q['file'],q['raw_sha256'])
    path=(OUT/'smoke' if smoke else OUT)/'opportunity_images'
    path.mkdir(exist_ok=True,parents=True)
    table=(path if smoke else CAT)/'opportunity_images.csv.gz'
    write(table,entries)
    stats=dict(stars=len(covered),sectors=len(entries),origin=Counter(x['origin'] for x in entries),
               old_detector=sum(x['original'] for x in entries),
               added=sum(x.get('metadata','').startswith(str(STORE.relative_to(ROOT))) for x in entries))
    dump(path/'checks.json',dict(inputs=pins,files={table.name:sha(table)},summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    select=cli.add_mutually_exclusive_group()
    for flag in ('check','fetch','fields'):
        select.add_argument('--'+flag,action='store_true')
    cli.add_argument('--passes',type=int,default=5)
    run(**vars(cli.parse_args()))
