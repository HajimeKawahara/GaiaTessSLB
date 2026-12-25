"""Matched detector tests for every positive clock passing the wider cuts.

The first panel covers the 19 stars without a DR4 NSS solution. The second
covers the complementary panel, including the four references. Group rules
only when they map to one physical clock. Preserve a per-rule key back to
the signed search. Do not replace a passing clock with a different peak in
its image or orbital fit. Apply the existing target and comparison filters
and record every unavailable test.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from astropy.io import fits
import math

import numpy as np

from . import CAT,OUT,ROOT,sha,dump,load,ccd,detector_inputs
from . import held_ensemble as he,held_detector as hd,lead_detector as ld,wide_data
from .catalog import write
from .census import source
from .epoch_checks import ASTEROID,pin


def clocks(pins,wide,preview):
    base=OUT/'smoke/wide_review' if preview else CAT
    lookup={}
    if wide:
        for r in source(CAT/'wide_panel.csv',pins):
            for name in r['clocks'].split():
                assert name not in lookup
                lookup[name]=r
    else:
        panel={q['test_id']:q for q in source(CAT/'pulse_panel.csv',pins)}
        for r in source(CAT/'pulse_links.csv',pins):
            if r['grid']=='dense':
                assert r['original'] not in lookup
                lookup[r['original']]=dict(panel[r['test_id']],route='pulse')
        for r in source(CAT/'pair_panel.csv',pins):
            lookup[r['test_id']]=r
    out={}
    links=[]
    for q in source(base/'wide_clocks.csv.gz',pins):
        if q['sign']!='1' or q['pass_cuts']!='True' or (q['no_nss_solution']=='True')==wide:
            continue
        k=q['test_id']
        r=lookup[k]
        assert q['source_id']==r['source_id'] and q['tic_id']==r['tic_id'] and r['sign']=='1'
        assert r['primary']=='True'
        for label in ('center_btjd','period_days','duration_days','ppm'):
            assert math.isclose(float(q[label]),float(r[label]),rel_tol=1.e-10,abs_tol=1.e-8)
        key=r['test_id']
        assert out.setdefault(key,r)==r
        links.append(dict(source_id=q['source_id'],tic_id=q['tic_id'],trigger=k,method=q['statistic'],
                          clock=key,panel='wide' if wide else 'pair' if q['statistic']=='pair' else 'pulse'))
    return out,links


def observations(pins,clocks,wide):
    data=defaultdict(list)
    for name in (['wide_native'] if wide else ['pulse','pair']):
        for v in source(CAT/(name+'_visits.csv.gz'),pins):
            if v['test_id'] in clocks and v['mode']=='projection' and v['used']=='True' and v['status']=='measured':
                r=clocks[v['test_id']]
                assert r['source_id']==v['source_id']
                c=float(v['center_btjd'])
                assert abs(c-float(r['center_btjd'])-int(v['cycle'])*float(r['period_days']))<1.e-7
                k=r['test_id']
                z=dict(test_id=k+'.'+v['cycle'],clock=k,sign=1,cycle=v['cycle'],
                       center=c,period=float(r['period_days']),width=float(r['duration_days']),
                       mu=math.sqrt(1.-float(r['impact'])**2),ppm=float(v['ppm']),error=float(v['error']))
                data[r['source_id'],v['sector']].append(z)
    return data


def jobs(pins,clocks,windows):
    detector_inputs.grid(pins)
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    paths={}
    cadence={}
    stamps={}
    refs=defaultdict(dict)
    route={r['source_id']:r['route'] for r in clocks.values()}
    for group,(_,stage,stem) in wide_data.PARTS.items():
        if group not in route.values():
            continue
        key='opportunity_images' if group=='opportunity' else stage
        for v in source(CAT/(key+'.csv.gz'),pins):
            k=v['source_id'],v['sector']
            if k in windows and route[k[0]]==group:
                stamps[k]=v
        for v in source(CAT/(stem+'.csv.gz'),pins):
            sid=v['source_id']
            k=sid,v['sector']
            if k in windows and route[sid]==group:
                assert v['status']=='measured'
                paths[sid]=OUT/stage/'series'/(sid+'.npz')
                cadence[k]=float(v['cadence_days'])
    assert stamps.keys()==cadence.keys()==windows.keys()
    for f in paths.values():
        pin(pins,f)
    wanted=set()
    for r in stamps.values():
        key=he.detector(r)
        if key is None:
            file=ROOT/r['file']
            pin(pins,file,r['raw_sha256'])
            hdr=fits.getheader(file,1)
            key=tuple(int(hdr[k]) for k in ('SECTOR','CAMERA','CCD'))
        r['detector']=key
        wanted.add(key)
    stars={r['source_id']:dict(source_id=r['source_id'],tic_id=r['tic_id'],ra=r['ra'],dec=r['dec'],xyz=ccd.vector(r))
           for r in source(CAT/'census.csv.gz',pins)}
    for name in he.TABLES:
        for r in source(CAT/(name+'.csv.gz'),pins):
            if r.get('status','measured')!='measured' or not r.get('file'):
                continue
            key=he.detector(r)
            if key in wanted:
                sid=r['source_id']
                refs[key].setdefault(sid,dict(stars[sid],record=r,group=key))
    for (sid,s),entries in sorted(windows.items()):
        star=stars[sid]
        key=stamps[sid,s]['detector']
        assert key is not None and key[0]==int(s)
        pool=list(refs[key].values())
        others=ccd.choose(star,pool,np.array([q['xyz'] for q in pool]))
        group=[(v,d) for v,d in others if d>=300.][:he.LIMIT]
        for ref,_ in group:
            rec=ref['record']
            assert (ROOT/rec['file']).is_file() and pins.setdefault(rec['file'],rec['raw_sha256'])==rec['raw_sha256']
        yield sid,star['tic_id'],paths[sid],cadence[sid,s],key,entries,group,asteroid


def service(task):
    # The reference algorithm requires 20 off-time comparisons. Explicitly
    # retain a partial or long event when fewer times are covered.
    sid,tic,path,cad,group,checks,refs,asteroid=task
    sparse=[]
    with np.load(path) as f:
        data=f[str(group[0])]
    model,_=ld.lc.make(data,cad)
    checks=list(checks)
    keep=[]
    for q in checks:
        t=np.arange(model.t[0]+q['width']/2,model.t[-1]-q['width']/2,q['width']+cad)
        ok=np.min(abs(t[:,None]-np.array([v['center'] for v in checks])),axis=1)>1.
        _,valid,_=ld.comparison(model,q,np.r_[q['center'],t[ok]])
        assert valid[0]
        if valid.sum()>20:
            keep.append(q)
        else:
            sparse.append(dict(q,source_id=sid,tic_id=tic,sector=group[0],camera=group[1],
                               ccd=group[2],status='few offsets',controls=int(valid.sum()-1),paired=0,nearby=len(refs)))
    if not keep:
        return sparse,[],[],[],{}
    original=ld.comparison
    def excluding_sparse(curve,q,t):
        values,ok,formal=original(curve,q,t)
        for r in sparse:
            ok[1:]&=abs(t[1:]-r['center'])>1.
        return values,ok,formal
    with patch.object(ld,'comparison',excluding_sparse):
        visits,times,peers,results,used=hd.work((sid,tic,path,cad,group,keep,refs,asteroid))
    return visits+sparse,times,peers,results,used


def run(smoke,wide,preview,workers):
    assert not preview or smoke
    name='wide_detector' if wide else 'rise_detector'
    root=(OUT/'smoke' if smoke else OUT)/name
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    tests,links=clocks(pins,wide,preview)
    windows=observations(pins,tests,wide)
    tasks=list(jobs(pins,tests,windows))
    byclock=Counter(v['clock'] for group in windows.values() for v in group)
    print(len(links),'rules',len(tests),'clocks',len(tasks),'fields',sum(byclock.values()),'visits',flush=True)
    tables=defaultdict(list,links=links)
    with ProcessPoolExecutor(workers) as pool:
        for i,(v,t,s,f,inputs) in enumerate(pool.map(service,tasks),1):
            assert all(pins[k]==d for k,d in inputs.items())
            for label,records in [('visits',v),('times',t),('stars',s),('fits',f)]:
                tables[label]+=records
            if i%10==0:
                print(i,len(tables['fits']),flush=True)
    assert Counter(r['clock'] for r in tables['visits'])==byclock
    status=Counter(r['status'] for r in tables['visits'])
    tables['summary']=list(hd.combined(tables['visits']))
    for r in links:
        r['epochs']=byclock[r['clock']]
    files={}
    for key,items in tables.items():
        file=(root if smoke else CAT)/(name+'_'+key+'.csv.gz')
        write(file,items)
        files[file.name]=sha(file)
    n={k:len(v) for k,v in tables.items()}
    info=dict(targets=len({r['source_id'] for r in links}),clocks=len(tests),fields=len(tasks),status=status,
              quiet=sum(v['status']=='measured' and abs(v['common'])<3.*v['common_sigma'] for v in tables['visits']),**n)
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=info))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    for key in ('smoke','preview','wide'):
        cli.add_argument('--'+key,action='store_true')
    run(**vars(cli.parse_args()))
