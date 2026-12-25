"""Check both sides of each positive trigger from the polarity retest.

Use the detector series at its original cadence. For three large
eclipse-adjacent clocks, also keep an empirical eclipse measurement
and two fixed asymmetric windows avoiding the dip. They were chosen
after looking at the light curves and are diagnostics only.
"""
import argparse
from collections import Counter,defaultdict

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, sha, dump
from . import local_contrasts as lc
from .catalog import write
from .census import source
from .epoch_checks import pin


# Bounds in units of the stored positive duration, from the pilot curves.
DIPS={
    ('137200389','stack'):(-1.32,-.19),
    ('319923546','window'):(-1.81,-.49),
    ('446929717','stack'):(-2.62,-.26),
}


def dip(tic,kind,ev,curve,rate):
    a,b=DIPS[tic,kind]
    t,y=curve[:2]
    w=ev['duration_days']
    d=(t-ev['center_btjd'])/w
    f=y/rate*1.e6
    # Bin the time series independently of the pulse template.
    edges=np.arange(-4.,4.001,.05)
    z=[]
    for l,r in zip(edges,edges[1:]):
        use=(d>=l)&(d<r)
        if use.any():
            z.append([np.median(d[use]),np.median(f[use]),use.sum()])
    x,h,n=np.array(z).T
    base=np.median(h[(abs(x)>2.8)&(abs(x)<3.6)])
    loss=base-h
    depth=np.max(loss[(x>=a)&(x<=b)])
    inside=(x>=a)&(x<=b)&(loss>.2*depth)
    center=np.average(x[inside],weights=loss[inside])
    dt=w*center
    first=x[inside].min()
    last=x[inside].max()
    obs=dict(ev,dip_center_btjd=ev['center_btjd']+dt,dip_phase=center,
             dip_depth_ppm=depth,delta_days=dt,dip_start=first,dip_end=last,
             span_days=(last-first+.05)*w,mask_lo=a,mask_hi=b)
    profile=[dict(ev,relative_time=u,delta_ppm=-v,exposures=int(count))
             for u,v,count in zip(x,loss,n)]
    return obs,profile


def check(e,seq,curves,rate):
    k=e['tic_id'],e['kind']
    p,w,c=[float(e[q]) for q in ('period_days','duration_days','center_btjd')]
    modes=dict(near=(lc.NEAR,lc.CORE),far=(lc.FAR,lc.CORE))
    if k in DIPS:
        end=DIPS[k][1]
        for i,extra in enumerate((0.,.15),1):
            modes['clear'+str(i)]=(lc.FAR,(max(lc.CORE[0],end+extra),lc.CORE[1]))
    cols=['event_id','tic_id','source_id','sample','kind','no_nss_solution','priority','single_sector']
    main={q:e[q] for q in cols}
    main.update(period_days=p,duration_days=w,center_btjd=c,image_snr=e['pc4_snr'],
                image_other=e['pc4_other'],image_measured=e['measured'])
    visits=defaultdict(list)
    report,dips,bins=[],[],[]
    for r in seq:
        n,s=int(r['cycle']),int(r['sector'])
        center=float(r['center_btjd'])
        assert abs(center-(c+n*p))<1.e-7
        meta={q:e[q] for q in cols}
        meta.update(cycle=n,sector=s,duration_days=w,center_btjd=center)
        if s in curves and k in DIPS:
            record,profile=dip(*k,meta,curves[s],rate)
            dips.append(record)
            bins+=profile
        for name,(side,core) in modes.items():
            if s in curves:
                result=lc.scan(curves[s],rate,center,p,w,c,side,core)
            else:
                result=dict(status='missing series')
            visits[name].append(dict(meta,mode=name,**result))
    for name in modes:
        report.append(dict(main,mode=name,**lc.combine(visits[name])))
    return report,[r for name in modes for r in visits[name]],dips,bins


def clock(rows):
    assert len(rows)>=2 and len({r['cycle'] for r in rows})==len(rows)
    ns=[v['cycle'] for v in rows]
    times=[v['dip_center_btjd'] for v in rows]
    per,z=np.polyfit(ns,times,1)
    for r in rows:
        dt=r['dip_center_btjd']-(z+per*r['cycle'])
        r.update(empirical_period=per,empirical_epoch=z,residual_min=1440*dt)


def run(smoke):
    dest=OUT/('smoke/polarity_profiles' if smoke else 'polarity_profiles')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    signals=defaultdict(list)
    for r in source(CAT/'polarity_images.csv',pins):
        signals[r['source_id']].append(r)
    visits=defaultdict(list)
    for r in source(CAT/'polarity_visits.csv.gz',pins):
        visits[r['event_id']].append(r)
    stars={r['source_id']:r for r in source(CAT/'detector_series.csv.gz',pins)}
    assert signals.keys()<=stars.keys()
    reports,epochs,dips,profiles=[],[],[],[]
    for sid,events in signals.items():
        meta=stars[sid]
        path=ROOT/meta['file']
        pin(pins,path,meta['sha256'])
        with np.load(path) as series:
            sectors={int(r['sector']) for q in events for r in visits[q['event_id']]}
            data={s:series['s'+str(s)] for s in sectors if 's'+str(s) in series}
        for e in events:
            assert meta['tic_id']==e['tic_id']
            seq=visits[e['event_id']]
            assert int(e['visits'])==len(seq)
            rows,v,d,profile=check(e,seq,data,float(meta['nominal_eps']))
            reports+=rows
            epochs+=v
            if d:
                clock(d)
                dips+=d
                profiles+=profile
                print(e['tic_id'],len(d),round(d[0]['empirical_period'],6),
                      [round(q.get('pc4_mean_snr',-99),2) for q in rows])
    assert len(dips)==7 and {r['tic_id'] for r in dips}=={k[0] for k in DIPS}
    assert sum(r['mode']=='near' for r in epochs)==sum(map(len,visits.values()))
    files={}
    for k,rows in [('polarity_profiles.csv.gz',reports),('polarity_epochs.csv.gz',epochs),
                   ('polarity_dips.csv',dips),('polarity_bins.csv.gz',profiles)]:
        path=(dest if smoke else CAT)/k
        write(path,clean(rows))
        files[k]=sha(path)
    stats=dict(stars=len(signals),signals=sum(map(len,signals.values())),
               visits=sum(map(len,visits.values())),diagnostics=len(reports),
               profiles=len(epochs),dips=len(dips),bins=len(profiles),
               measured=Counter(r['mode'] for r in reports if r['measured']),
               status=Counter(r['status'] for r in epochs))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
