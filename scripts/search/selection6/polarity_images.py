"""Photometry in physical detector units at the times of the sign retest.

Use original and extra standard TESS stamps with a measured reference
sign. Keep all temporal checks from the reanalysis in their own tables.
The catalog WCS and an unregistered difference PRF provide an independent
check of the sign at the star. Sky-grid peaks are approximate diagnostics.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, dump, load, sha
from . import differential, six_visits
from .catalog import write
from .census import BATCH, source
from .epoch_checks import pin
from .inverted import grid
from .roster import BATCHES

MODES=('native','pc4','pc8')


def queries(base,pins):
    out={}
    def add(r,kind,p,c,w,sec=None,priority=None):
        sid=r['source_id']
        k=r['event_id'] if kind!='coherent' else sid+'_coherent'
        assert k not in out and float(w)>0 and float(p)>0
        out[k]=dict(event_id=k,tic_id=r['tic_id'],source_id=sid,sample=r['sample'],kind=kind,
                    single_sector=int(sec) if sec else None,no_nss_solution=r['no_nss_solution'],
                    priority=priority,center_btjd=float(c),period_days=float(p),duration_days=float(w))
    for r in source(base/'polarity_events.csv.gz',pins):
        add(r,r['kind'],r['period_days'],r['center_btjd'],r['fit_duration_days'],
            r.get('sector') if r['kind']=='single' else None,r['priority'])
    for r in source(base/'polarity_weak.csv',pins):
        if r['direction']=='up':
            add(r,'weak',r['period_days'],r['center_btjd'],r['duration_days'],r['sector'],'weak')
    for r in source(base/'polarity_coherent.csv',pins):
        add(r,'coherent',r['up_period'],r['up_center'],r['up_width'],
            priority='inspect' if r['inspect']=='True' else 'comparison')
    return out


def tasks(preview,pins):
    base=OUT/'smoke/polarity' if preview else CAT
    table=queries(base,pins)
    signals=defaultdict(list)
    for e in table.values():
        signals[e['source_id']].append(e)
    jobs=[]
    for cat,ledger,_ in BATCH.values():
        stars={r['source_id']:r for r in source(cat/'targets.csv',pins) if r['source_id'] in signals}
        stamps=defaultdict(dict)
        for r in source(ledger/'ledger/sectors.csv.gz',pins):
            sid=r['source_id']
            if sid in stars and r['usable']=='True' and r['provenance']=='TESScut aperture':
                stamps[sid][int(r['sector'])]=r
        for r in source(cat/'field_recovery.csv',pins):
            sid=r['source_id']
            if sid in stars and r['status']=='measured' and r['method']=='standard':
                n=int(r['sector'])
                assert n not in stamps[sid]
                stamps[sid][n]=r
        for sid,star in stars.items():
            jobs.append((star,signals[sid],stamps[sid]))
    assert sum(len(q) for _,q,_ in jobs)==len(table)
    return jobs


def expected(e,r):
    if e['single_sector']:
        if e['single_sector']==int(r['sector']):
            yield 0,e['center_btjd']
        return
    c,p=e['center_btjd'],e['period_days']
    start,stop=float(r['first_btjd']),float(r['last_btjd'])
    for n in range(int(np.ceil((start-c)/p)),int(np.floor((stop-c)/p))+1):
        yield n,c+n*p


def spatial(a):
    offsets=grid(48,6)
    profiles=np.array([a.profile(loc) for loc in a.center+offsets@np.linalg.inv(a.sky).T])
    models=profiles@a.proj.T
    norms=np.linalg.norm(models,axis=1)
    return offsets,models/np.maximum(1.e-12,norms[:,None])


def location(a,scan,c,w,half):
    offsets,models=scan
    m=six_visits.fit(a.times,c,a.cad,w,half)
    contrast=m.w@(a.pixels[m.sl]-a.ref)
    score=models@(a.proj@contrast)
    j=int(np.argmax(score))
    east,north=offsets[j]
    return dict(peak_east=east,peak_north=north,peak_radius=np.hypot(east,north),
                peak_boundary=max(abs(east),abs(north))==48,
                relative_target=score[len(score)//2]/score[j] if score[j]>0 else None)


def inspect(star,r,events,pins):
    s=int(r['sector'])
    jobs=[]
    for e in events:
        rows=list(expected(e,r))
        if rows:
            jobs.append((e,rows))
    if not jobs:
        return
    try:
        a=differential.fit_target(differential.detector(star,r,pins))
    except (ValueError,np.linalg.LinAlgError) as exc:
        failure=str(exc)
        a=None
    scan=None
    for e,epochs in jobs:
        w,p=e['duration_days'],e['period_days']
        half=min(.39*p,max(.75,2.5*w))
        ctrl=None
        if a:
            try:
                ctrl=differential.stats(a,e['center_btjd'],p,w,half)
            except (ValueError,np.linalg.LinAlgError) as exc:
                failure=str(exc)
        for n,c in epochs:
            row=dict(tic_id=e['tic_id'],source_id=e['source_id'],event_id=e['event_id'],kind=e['kind'],
                     sector=s,cycle=n,center_btjd=c,duration_days=w)
            if ctrl is None:
                yield dict(row,status=failure)
                continue
            result=differential.photo(a,c,w,half,ctrl)
            if result['status']=='measured' and (e['single_sector'] or result['pc4_snr']>=4):
                if scan is None:
                    scan=spatial(a)
                result.update(location(a,scan,c,w,half))
            yield dict(row,**result)


def summarize(event,data,tmag):
    """Take at most one observation per cycle, also at sector boundaries."""
    best={}
    for r in data:
        r['selected']=False
        if r['status']=='measured':
            n=r['cycle']
            if n not in best or r['pc4_err']<best[n]['pc4_err']:
                best[n]=r
    visits=list(best.values())
    for q in visits:
        q['selected']=True
    row=dict(event,visits=len(data),measured=len(visits),tmag=tmag)
    if not visits:
        return row
    for name in MODES:
        y=np.array([v[name+'_eps'] for v in visits])
        err=np.array([v[name+'_err'] for v in visits])
        z=y/err
        prec=err**-2
        eps=np.average(y,weights=prec)
        scale=prec.sum()**-.5
        keep=np.arange(len(y))!=np.argmax(z)
        other=np.sum((y*prec)[keep])/np.sqrt(prec[keep].sum()) if np.any(keep) else None
        row.update({name+'_eps':eps,name+'_err':scale,name+'_snr':eps/scale,name+'_positive':(y>0).sum(),
                    name+'_other':other,name+'_best':z.max()})
    if tmag is not None:
        row['pc4_tic_ppm']=1.e6*row['pc4_eps']*10**(.4*(tmag-20.44))
    return row


def process(job):
    star,signals,stamps=job
    sid=star['source_id']
    base=BATCHES[star['sample']] if star['sample'] in BATCHES else BATCH[star['sample']][1]
    path=base/'targets'/(sid+'.json')
    pins={}
    pin(pins,path)
    source=load(path)['match']
    assert source['source_id']==sid
    mag=source.get('tmag')
    mag=float(mag) if mag and np.isfinite(float(mag)) else None
    rows=[]
    for s in sorted(stamps):
        rows.extend(inspect(star,stamps[s],signals,pins))
    summary=[]
    for e in signals:
        data=[v for v in rows if v['event_id']==e['event_id']]
        if e['single_sector'] is not None:
            assert len(data)==1
        summary.append(summarize(e,data,mag))
    return clean(dict(summary=summary,visits=rows,inputs=pins))


def run(smoke,preview,workers,limit):
    assert smoke or not (preview or limit)
    dest=OUT/('smoke/polarity_images' if smoke else 'polarity_images')
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=tasks(preview,pins)
    if limit:
        jobs=jobs[:limit]
    print('Fields',len(jobs),sum(len(v[1]) for v in jobs),flush=True)
    rows=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,out in enumerate(pool.map(process,jobs),1):
            rows.extend(out['summary'])
            visits.extend(out['visits'])
            for k,h in out['inputs'].items():
                assert pins.setdefault(k,h)==h
            if i%50==0:
                print('Checked',i,len(rows),len(visits),flush=True)
    stats=dict(stars=len(jobs),signals=len(rows),kinds=Counter(r['kind'] for r in rows),
               measured=sum(v['measured']>0 for v in rows),visits=len(visits),
               statuses=Counter(r['status'] for r in visits))
    files={}
    for k,x in [('polarity_images.csv',rows),('polarity_visits.csv.gz',visits)]:
        path=(dest if smoke else CAT)/k
        write(path,x)
        files[k]=sha(path)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))
