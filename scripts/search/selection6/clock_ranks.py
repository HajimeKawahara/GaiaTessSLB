"""Search clock uncertainty around Gaia-only conjunctions in the follow-up list.

One within-source family includes all retained nodes, the two widths
and the available photometry sets. Each rotation reselects the epoch,
period, width, node and set. Test both signs without sharing maxima.
There is no independence from the choice of target or original search.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import predicted_flux as pf,epoch_contrast
from . import rank_kernel as rk
from .catalog import write
from .epoch_checks import pin

BUDGET=16.
TRIALS=1023


def tail(series):
    count=int(np.sum(series[1:]>=series[0]-1.e-10))
    return dict(ge=count,tail=(count+1)/len(series),q95=np.quantile(series[1:],.95),
                q99=np.quantile(series[1:],.99),median=np.median(series[1:]))


def results(primary,activity,lib,q,kind,curves,rolls,grid,stat,factor,tests,usages):
    w=float(q['central_width_days'])*factor
    p=float(q['period_days'])
    base=dict(primary,prediction=q['prediction'],node=q['node'],series=kind,width_scale=factor,
              duration_days=w,delta=q['delta'],gaia_p=p,gaia_tc=q['center_btjd'],
              expected_k=q['expected_k'],point_ppm=q['uniform_point_ppm'],wd_ppm=q['uniform_wd_ppm'],**stat)
    if w>=.12*p:
        usages['too wide']+=1
        return
    maps=[g for s,k,d in curves if (g:=rk.mapper(s,k,d,w)) is not None]
    maps.sort(key=lambda a:a.sector)
    result,entries,tally=rk.search(lib,maps,grid,rolls)
    if result is None:
        usages['coverage']+=1
        return
    measured=int(sum(tally>=2))
    inputs={s:data for s,_,data in curves}
    usages['measured']+=1
    for i,sign in enumerate([1,-1]):
        peak=result[:,i,0]
        active=int(result[0,i,1])
        period,c,d2=grid[active]
        key='.'.join([q['prediction'],kind,str(factor),str(sign)])
        trials=[dict(test_id=key,**v) for v in rk.epochs(grid,maps,entries,active,sign)]
        assert len(trials)==tally[active]==len({r['cycle'] for r in trials})
        z=np.array([v['rank_z'] for v in trials])
        score,total,leave=rk.score(z,d2)
        assert abs(peak[0]-score)<1.e-9
        best=int(np.argmax(z))
        rest=z[np.arange(len(z))!=best]
        drop2=(rest.sum()-max(rest))/np.sqrt(len(rest)-1) if len(rest)>=2 else None
        remaining=z[[r['sector']!=trials[best]['sector'] for r in trials]]
        other=remaining.sum()/np.sqrt(len(remaining)) if len(remaining) else None
        row=dict(base,test_id=key,sign=sign,grids=len(maps),attempted=measured,index=active,
                 period_days=period,center_btjd=c,mahalanobis2=d2,score=score,full=total,
                 leave=leave,elsewhere=other,drop2=drop2,cycles=len(trials),
                 sectors=len({r['sector'] for r in trials}),dominant=trials[best]['sector'],
                 both=sum(r['side_floor']>0. for r in trials),positive=sum(z>0.),
                 trials=len(peak)-1,**tail(peak))
        # Measure flux at the continuous clock, which can fall slightly
        # outside a gap even when the discrete rank column is available.
        for v in trials:
            h=epoch_contrast.observe(inputs[v['sector']],v['center_btjd'],period,w)
            v.update({'fit_'+k:a for k,a in h.items()})
        phot=[dict(cycle=v['cycle'],product=v['product'],sector=v['sector'],sigma_btjd=0.,nominal_days=w,
                   **{k[4:]:x for k,x in v.items() if k.startswith('fit_')}) for v in trials]
        summ=epoch_contrast.summarize(phot)
        row.update({'fit_'+k:x for k,x in summ.items() if k not in ('worst_ratio','median_ratio')})
        tests.append((row,trials))
        if i not in activity:
            activity[i]=peak.copy()
        else:
            np.maximum(activity[i],peak,out=activity[i])


def measure(job):
    task,lib,trials=job
    star,group,series,chosen,extra,asteroid=task
    info={k:star[k] for k in ('source_id','tic_id','control_tic','no_nss_solution','new_source',
                               'sample','flag_bits','g_mag')}
    sid=star['source_id']
    candidate=[q for q in group if q['velocity_mask']=='valid' and q['geometry']=='central'
               and q['node']!='opposite']
    eligible=[q for q in candidate if q['eligible']=='True' and float(q['delta'])<=BUDGET]
    summary=dict(info,nodes=len(candidate),eligible=len(eligible),sets=1+int(extra is not None))
    if not eligible:
        return summary,[],[],None
    rng=np.random.default_rng(np.random.SeedSequence([rk.SEED,int(sid)]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(series)}
    tests=[]
    activity={}
    counts=Counter()
    inputs=list(pf.instruments(star,series,chosen,extra,asteroid))
    all_curves=[d[0] for k,curves in inputs for s,y,d in curves]
    if not all_curves:
        return summary,[],[],None
    first=min(t[0] for t in all_curves)
    last=max(t[-1] for t in all_curves)
    for q in eligible:
        grid,stat=rk.ellipse(q,first,last)
        for kind,curves in inputs:
            for factor in rk.SCALES:
                results(info,activity,lib,q,kind,curves,rolls,grid,stat,factor,tests,counts)
    assert sum(counts.values())==len(eligible)*len(inputs)*len(rk.SCALES)
    summary.update(tested=counts['measured'],too_wide=counts['too wide'],missing=counts['coverage'])
    if not activity:
        return summary,[],[],None
    for i,side in enumerate(['rise','dip']):
        best=max((r for r,events in tests if r['sign']==1-2*i),key=lambda r:r['score'])
        null=activity[i]
        assert abs(best['score']-null[0])<1.e-9
        family=tail(null)
        for row,_ in tests:
            if row['sign']==best['sign']:
                row['chosen']=row is best
                if row is best:
                    row.update({'family_'+k:v for k,v in family.items()})
        summary.update({side+'_'+k:v for k,v in dict(test_id=best['test_id'],score=best['score'],
                         cycles=best['cycles'],trials=trials,**family).items()})
    return (clean(summary),[clean(r) for r,v in tests],[clean(a) for r,v in tests for a in v],
            np.stack([activity[0],activity[1]]))


def run(smoke,preview,tic,workers,trials,limit):
    assert trials>=3 and (smoke or (not (preview or tic or limit) and trials==TRIALS))
    folder=(OUT/'smoke' if smoke else OUT)/'clock_ranks'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,rk.SOURCE)
    lib=rk.build(folder)
    jobs=list(pf.inputs(pins,preview,tic))
    if limit:
        jobs=jobs[:limit]
    print('Stars',len(jobs),'inputs',len(pins),'rotations',trials,flush=True)
    stars=[]
    tests=[]
    visits=[]
    nulls=[]
    ids=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,data,v,a) in enumerate(pool.map(measure,[(j,lib,trials) for j in jobs]),1):
            stars.append(q)
            tests+=data
            visits+=v
            if a is not None:
                ids.append(q['source_id'])
                nulls.append(a)
            if i<=5 or i%25==0:
                print('Checked',i,len(ids),len(tests),len(visits),flush=True)
    assert len({x['test_id'] for x in tests})==len(tests)
    assert len(visits)==sum(a['cycles'] for a in tests)
    assert len(stars)==len(jobs)
    assert len(ids)==len({r['source_id'] for r in tests})
    assert sum(r['chosen'] for r in tests)==len(ids)*2
    dest=folder if smoke else CAT
    np.savez_compressed(folder/'rotations.npz',source_id=np.array(ids,dtype=np.int64),maxima=np.stack(nulls))
    files={p.name:sha(p) for p in [folder/'rotations.npz',lib]}
    for name,data in [('rank_sources',stars),('rank_peaks',tests),('rank_visits',visits)]:
        file=dest/(name+'.csv.gz')
        write(file,data)
        files[file.name]=sha(file)
    stats=dict(stars=len(jobs),eligible=sum(r['eligible']>0 for r in stars),measured=len(ids),
               tests=len(tests),visits=len(visits),rotations=trials,
               trials=sum(r['attempted'] for r in tests),
               inputs=sum(r['points'] for r in tests),
               limited=sum(r['limited'] for r in tests),
               low_rise=sum(r.get('rise_tail',1.)<=.01 for r in stars),
               low_dip=sum(r.get('dip_tail',1.)<=.01 for r in stars))
    dump(folder/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
