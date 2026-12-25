"""Rank physically scaled pulse and dip profiles on the native TESS images.

Use Gaia-only timings. Scan size and breadth are set by the propagated
covariance. The full search accounts for all tested widths, lens models
and orbital nodes in each star. Calibrate the total and strongest-visit
checks separately. Record exact-time heights for the selected clocks.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import arc_scan,rank_kernel as rk,clock_ranks,lens_kernel as lk,lens_curve as lc
from .catalog import write
from .epoch_checks import pin

TRIALS=4095
SEED=639482


def prepare(job):
    original,gaia,stamps,path,_,trials=job
    sid=original[1]['source_id']
    meta={k:original[1][k] for k in ('source_id','tic_id','control_tic','no_nss_solution','new_source')}
    rates={}
    info=[]
    with np.load(path) as f:
        for s,v in sorted(stamps.items()):
            basic=dict(meta,sector=s)
            if v['status']!='measured':
                info.append(dict(basic,status=v['status']))
                continue
            raw=f[str(s)]
            assert raw.shape==(int(v['n']),7)
            try:
                rate,scale=lc.make(raw,float(v['cadence_days']))
            except (ValueError,np.linalg.LinAlgError) as exc:
                info.append(dict(basic,status=str(exc)))
            else:
                info.append(dict(basic,status='measured',**scale))
                rates[s]=rate
    return meta,info,rates


def options(gaia,rates):
    if not rates:
        return
    first=min(r.t[0] for r in rates.values())
    last=max(r.t[-1] for r in rates.values())
    for q in gaia:
        tests,meta=rk.ellipse(q,first,last)
        for b,mu,w,amps in lk.predictions(q):
            maps=[g for s,r in rates.items() if (g:=lc.map_times(r,s,w,mu,float(q['period_days']))) is not None]
            if not maps:
                continue
            for tag,amp in amps.items():
                branch=dict(meta,model=tag,impact=b,mu=mu,expected=amp,duration_days=w,
                            prediction=q['prediction'],node=q['node'])
                yield q,tests,branch,maps,lk.contrasts(maps,amp)


def positions(option,index,sign,label):
    _,grid,meta,maps,values=option
    p,c,d2=grid[index]
    data=[]
    for _,n,i,j,length,_ in rk.lookup(maps,grid[index:index+1]):
        g=maps[j]
        t=c+n*p
        assert abs(g.center[i]-t)<=.50001*g.step
        cont=lc.exact(g,t)
        if cont['status']=='measured':
            cont.update(exact_gain=lk.evidence(sign*cont['z'],meta['expected']/cont['error']))
        data.append(dict(test_id=label,cycle=n,sector=g.sector,center_btjd=t,grid_btjd=g.center[i],
                  step=g.step,cells=length,index=i,coverage=g.coverage[i],grid_ppm=g.y[i],
                  grid_error=g.error[i],grid_z=g.scores[i,0],gain=values[j][i,int(sign<0)],
                  offset_z=g.bias,scatter=g.scatter,**cont))
    assert len(data)==len({v['cycle'] for v in data})
    return data


def heights(visits,sign):
    use=[q for q in visits if q['status']=='measured']
    ans=dict(measured=len(use))
    if not use:
        return ans
    a=np.array([q['ppm'] for q in use])
    e=np.array([q['error'] for q in use])
    z=sign*a/e
    w=e**-2
    h=np.average(a,weights=w)
    s=1./np.sqrt(w.sum())
    sectors=np.array([q['sector'] for q in use])
    idx=np.argsort(-z,kind='stable')
    ans.update(ppm=h,error=s,z=sign*h/s,chi2=sum(((a-h)/e)**2),positive=sum(z>0.),
               peak=max(z),best=sectors[idx[0]],sectors=len(set(sectors)))
    for key,take in [('drop1',idx[1:]),('drop2',idx[2:]),('away',np.flatnonzero(sectors!=sectors[idx[0]]))]:
        if len(take):
            ans[key]=sign*(w[take]@a[take])/np.sqrt(w[take].sum())
    return ans


def summarize(peak,branch,info,j,sign,rule,label):
    option=branch[j]
    q,grid,meta,maps,_=option
    col=int(sign<0)
    stat=lk.CRITERIA.index(rule)
    index=int(peak[0,col,stat,1])
    p,c,d2=grid[index]
    v=positions(option,index,sign,label)
    gains=[row['gain'] for row in v]
    total,trim,rest=lk.score(gains,d2)
    series=peak[:,col,stat,0]
    assert math.isclose((total,trim)[stat],series[0],rel_tol=1.e-8,abs_tol=1.e-8)
    row=dict(info,**meta,test_id=label,sign=sign,rule=rule,branch=j,index=index,
             period_days=p,center_btjd=c,mahalanobis2=d2,visits=len(v),score=series[0],
             total=total,trim=trim,other=rest,largest=max(gains),cycles=' '.join(str(n) for n in
                sorted(x['cycle'] for x in v)),trials=len(series)-1,
             **clock_ranks.tail(series),**heights(v,sign))
    return row,v


def measure(task):
    job,library=task
    meta,curves,rates=prepare(job)
    _,gaia,stamps,_,_,trials=job
    sid=meta['source_id']
    rng=np.random.default_rng(np.random.SeedSequence([SEED,int(sid)]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    branches=list(options(gaia,rates))
    selected=lk.winner(library,branches,rolls)
    summary=dict(meta,images=len(stamps),curves=len(rates),predictions=len(gaia),branches=len(branches),
                 tested=selected is not None)
    data=[]
    tests=[]
    if selected is None:
        return clean((summary,curves,tests,data)),None
    for col,(sign,key) in enumerate([(1,'rise'),(-1,'dip')]):
        for k,rule in enumerate(lk.CRITERIA):
            j=int(selected[0,col,k,2])
            name=sid+'.lens.'+key+'.'+rule
            row,epochs=summarize(selected,branches,meta,j,sign,rule,name)
            tests.append(row)
            data+=epochs
            for item in ('score','ge','tail','z','drop1','ppm','error','measured','expected','model'):
                summary[key+'_'+rule+'_'+item]=row.get(item)
    return clean((summary,curves,tests,data)),selected[...,0]


def run(preview,smoke,workers,trials,tic,limit):
    assert trials>2 and (smoke or not (preview or trials!=TRIALS or tic or limit))
    root=(OUT/'smoke' if smoke else OUT)/'lens_search'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,lk.SOURCE)
    lib=lk.build(root)
    tasks=[(job,lib) for job in arc_scan.groups(preview,pins,trials,tic)]
    print('Stars',len(tasks),'trials',trials,flush=True)
    stars=[]
    tests=[]
    noise=[]
    visits=[]
    ids=[]
    draws=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,((s,c,r,e),values) in enumerate(pool.map(measure,tasks[:limit]),1):
            stars.append(s)
            tests+=r
            noise+=c
            visits+=e
            if values is not None:
                ids.append(s['source_id'])
                draws.append(values)
            print(i,s['tic_id'],s['branches'],len(e),s.get('rise_repeat_ge'),flush=True)
    assert len(tests)==4*len(ids) and len(noise)==sum(q['images'] for q in stars)
    assert len(visits)==sum(q['visits'] for q in tests)
    path=root/'controls.npz'
    np.savez_compressed(path,source_id=np.array(ids,dtype=np.int64),maxima=np.stack(draws))
    files={path.name:sha(path),lib.name:sha(lib)}
    for name,data in [('sources',stars),('fits',tests),('visits',visits),('noise',noise)]:
        path=(root if smoke else CAT)/('lens_'+name+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(stars),images=len(noise),tested=len(ids),clocks=len(tests),trials=trials,
               epochs=len(visits),noise=Counter(v['status'] for v in noise),status=Counter(v['status'] for v in visits))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))
