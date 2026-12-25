"""Contemporaneous control stars for both isolated and repeated events.

Use the earlier independent sector ledger, never other light curves of the
same star. A shared signature is a warning, not an automatic rejection.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import time

import numpy as np

from scripts.common.pulse_search import fit_pulse,PROCESSED
from scripts.search.selection3_review import clean,write_table
from . import OUT,ROOT,CONTROL,dump,load,sha
from .roster import BATCHES,records
from .audit import camera
from .window_rv import eligible

REFERENCE=ROOT/'results/selection12_single_review_20261212/sectors.csv'
EXTRA=OUT/'bh_outside_fits'
DEST=OUT/'comparison'


def windows(part,sid):
    if part=='outside_fits':
        r=load(EXTRA/'results.json')[sid]
        tic=r['target']['tic_id']
        for e in r['events']:
            key=f"table_{sid}_s{e['sector']:04d}_t{e['center_btjd']:.6f}"
            yield key,'table',tic,e
        return
    base=BATCHES[part]
    screen=base/'screen/targets'/(sid+'.json')
    review=load(base/'review/targets'/screen.name)
    assert review['input']==sha(screen)
    entries=load(screen)
    details={r['key']:r for r in entries['detail']}
    for e,x in zip(entries['events'],review['measurements'],strict=True):
        key=e['event_id']
        assert key==x['event_id']
        if e['kind']=='single':
            if e['inspect'] or x['follow'] or (x['native_shape'] and x['plausible']):
                yield key,'single',e['tic_id'],e
        elif e['shared'] or x['two_or_more'] or x['focus'] or int(sid) in CONTROL:
            mode='expected' if (e['diagnostic']!='compatible' and e['pred_diagnostic']=='compatible') else 'measured'
            for b in details[key][mode]['fits']:
                yield key,e['kind'],e['tic_id'],b
    w=load(OUT/'windows/targets'/screen.name)
    assert w['signature']==entries['signature']
    if eligible(w):
        e=w['event']
        mode='expected' if (e['diagnostic']!='compatible' and e['pred_diagnostic']=='compatible') else 'measured'
        for b in w['detail'][mode]['fits']:
            yield e['event_id'],'window',e['tic_id'],b


def initialize():
    global BY_CAMERA
    BY_CAMERA=defaultdict(list)
    for row in records(REFERENCE):
        s=int(row['sector'])
        BY_CAMERA[s,int(row['camera'])].append((row['label'],int(row['ccd']),
                    row['source_id'],row['tic_id'],float(row['search_bin_days']),row['provenance']))
    for k in BY_CAMERA:
        BY_CAMERA[k].sort()
        assert len(BY_CAMERA[k])==len({r[2] for r in BY_CAMERA[k]})


@lru_cache(maxsize=160)
def read(label):
    f=PROCESSED/(label+'.npz')
    with np.load(f) as z:
        return z['time'],z['flux'],sha(f)


def summarize(v):
    if not v:
        return dict(n=0)
    snr,ppm=np.asarray(v).T
    return dict(n=len(v),pos=sum(snr>3),neg=sum(snr<-3),p50_ppm=np.median(ppm),
                median=np.median(snr),p90=np.quantile(snr,.9),p10=np.quantile(snr,.1),
                fraction_gt0=np.mean(snr>0),strongest=max(snr))


def stats(task):
    part,sid,key,kind,tic,block=task
    s=block['sector']
    tag=f"{key}_s{s:04d}_t{block['center_btjd']:.7f}"
    output=DEST/'epochs'/(tag+'.json')
    if output.exists():
        return
    if part=='outside_fits':
        meta=load(EXTRA/f'{sid}_s{s:04d}.json')['product']
    else:
        meta=load(BATCHES[part]/'sectors'/f'{sid}_s{s:04d}.json')['sector']
        assert meta['source_id']==sid and meta['tic_id']==tic
    cam,ccd=camera(ROOT/meta['path'])
    on=BY_CAMERA.get((s,cam),[])
    tc=block['center_btjd']
    w=block['duration_days']
    rows=[]
    sources={}
    groups=defaultdict(list)
    for same in (True,False):
        group=[r for r in on if (r[1]==ccd)==same and r[2]!=sid and (not tic or r[3]!=tic)]
        if len(group)>96:
            group=[group[j] for j in np.linspace(0,len(group)-1,96).astype(int)]
        for label,detector,star,t,dt,prod in group:
            tm,flux,digest=read(label)
            sources[label]=digest
            f=fit_pulse(tm,flux,tc,w,bin_days=dt)
            if not f:
                continue
            u=[f['local_snr'],f['amplitude_ppm']]
            if same:
                groups['ccd'].append(u)
            groups['camera'].append(u)
            if meta['provenance']==prod:
                groups['product'].append(u)
            rows.append([label,detector,*u])
    r=dict(source_id=sid,tic_id=tic,sample=part,event_id=key,kind=kind,sector=s,
           cam=cam,detector=ccd,provenance=meta['provenance'],btjd=tc,width=w,
           tested=len(sources))
    for k in ['ccd','camera','product']:
        r.update({k+'_'+name:value for name,value in summarize(groups[k]).items()})
    r.update(common_positive=any(r[k+'_n']>=12 and (
                r[k+'_median']>=.65 or r[k+'_pos']/r[k+'_n']>=.16)
                for k in ('ccd','camera','product')))
    dump(output,clean(dict(summary=r,sources=sources,measurements=rows)))


def collect(epochs):
    items=[]
    signatures={}
    source={}
    for f in sorted((DEST/'epochs').glob('*.json')):
        a=load(f)
        signatures[f.stem]=sha(f)
        for label,digest in a['sources'].items():
            assert source.setdefault(label,digest)==digest
        items.append(a['summary'])
    assert len(items)==epochs
    keys={r['event_id'] for r in items}
    totals=dict(epochs=len(items),events=len(keys),stars=len({r['source_id'] for r in items}),
                reference_files=len(source),measurements=sum(r['camera_n'] for r in items),
                fewer_than_twelve=sum(r['camera_n']<12 for r in items),
                positive=sum(r['common_positive'] for r in items))
    dump(DEST/'summary.json',totals)
    dump(DEST/'signatures.json',dict(controls=source,outputs=signatures))
    write_table(DEST/'controls.csv',items)
    print(totals,flush=True)


def run(workers,watch,smoke):
    global DEST
    if smoke:
        DEST=OUT/'smoke/comparison'
    (DEST/'epochs').mkdir(exist_ok=True,parents=True)
    files=[Path(__file__),Path(__file__).with_name('window_rv.py'),Path(__file__).with_name('audit.py'),
           ROOT/'scripts/common/pulse_search.py',EXTRA/'results.json',REFERENCE,OUT/'windows/manifest.json',
           *[d/'review/manifest.json' for d in BATCHES.values()]]
    marker=DEST/'manifest.json'
    state={str(f.relative_to(ROOT)):sha(f) for f in files}
    if marker.exists() and not smoke:
        assert state==load(marker)
    else:
        dump(marker,state)
    seen=set()
    epochs=0
    with ProcessPoolExecutor(workers,initializer=initialize) as pool:
        while True:
            done=all((d/'review/summary.json').exists() for d in BATCHES.values()) and (OUT/'windows/summary.json').exists()
            jobs=[]
            for sid in sorted(load(EXTRA/'results.json')):
                if sid not in seen:
                    jobs.append(('outside_fits',sid))
            for part,d in BATCHES.items():
                jobs.extend((part,f.stem) for f in sorted((d/'review/targets').glob('*.json'))
                            if f.stem not in seen and (OUT/'windows/targets'/f.name).is_file())
            if smoke:
                jobs=[job for job in jobs if job[0]=='outside_fits' or int(job[1]) in CONTROL or job[1] in smoke]
            target=[]
            for part,sid in jobs:
                assert sid not in seen
                seen.add(sid)
                target.extend((part,sid,*window) for window in windows(part,sid))
            for _ in pool.map(stats,target,chunksize=8):
                epochs+=1
                if epochs%500==0:
                    print('Fit',epochs,flush=True)
            print('Inputs',len(seen),'epochs',epochs,'new',len(target),flush=True)
            if smoke:
                break
            if done:
                assert len(seen)==sum(load(d/'selection.json')['targets'] for d in BATCHES.values())+4
                break
            if not watch:
                return
            time.sleep(300)
    collect(epochs)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',nargs='+')
    run(**vars(cli.parse_args()))
