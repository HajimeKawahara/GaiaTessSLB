"""Train a physical pulse on all other seasons, then test a held season.

Take all targets with a valid repeat search. Use the robust repeat score to choose the training clock. Score the omitted
data without selecting again. Do the entire exercise on sector rotations.
TIC 274625582 also has a larger, separate calibration at the same grid
resolution. This is a conditional check on a source already selected.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,arc_scan
from . import lens_search as ls,lens_kernel as lk,rank_kernel as rk,transfer_math as tm,clock_ranks
from .catalog import write
from .census import source
from .epoch_checks import pin

SEED=651007
LEAD='274625582'
TRIALS=4095
EXTRA=65535


def groups(pins,preview,tic,trials,extra):
    head=OUT/'smoke/lens_search' if preview else CAT
    lib=(head if preview else OUT/'lens_search')/'lens_maxima.so'
    pin(pins,lib)
    selected=defaultdict(dict)
    for r in source(head/'lens_fits.csv.gz',pins):
        if r['rule']=='repeat':
            selected[r['source_id']][int(r['sign'])]=r
    for task in arc_scan.groups(preview,pins,trials,tic):
        sid=task[0][1]['source_id']
        if sid not in selected:
            continue
        full=selected[sid]
        yield task,full,lib,(extra if full[1]['tic_id']==LEAD else trials)


def subset(branches,examine):
    result=[]
    for q,grid,meta,maps,values in branches:
        keep=[i for i,g in enumerate(maps) if g.sector in examine]
        result.append((q,grid,meta,[maps[j] for j in keep],[values[j] for j in keep]))
    return result


def evaluate(choices,decision,rolls,col):
    """The omitted data cannot alter the clock chosen on the complement."""
    _,index,which=decision.T
    which=which.astype(int)
    index=index.astype(int)
    sums=np.zeros(len(which))
    count=np.zeros(len(which),int)
    peaks=np.full(len(which),-np.inf)
    for j in np.unique(which):
        group=np.flatnonzero(which==j)
        q,grid,meta,maps,values=choices[j]
        events=rk.lookup(maps,grid[index[group]])
        for m,g in enumerate(maps):
            entries=events[events[:,3]==m]
            if not len(entries):
                continue
            draws=group[entries[:,0]]
            shift=np.floor(rolls[g.sector][draws]*len(g.scores)).astype(int)
            value=values[m][(entries[:,2]+shift)%len(g.scores),col]
            np.add.at(sums,draws,value)
            np.add.at(count,draws,1)
            np.maximum.at(peaks,draws,value)
    return sums,count,peaks


def metric(sums,counts,best,parts):
    out=dict(tested=int(counts[0]),seasons=int(parts[0]),eligible=bool(parts[0]>=2))
    peak=np.where(counts>0,best,0.)
    compare=parts[1:]>=2
    out['comparison']=int(compare.sum())
    if counts[0]:
        out.update(gain=sums[0],strongest=peak[0])
    if counts[0]>1:
        out['remaining']=sums[0]-peak[0]
    if parts[0]>=2:
        for key,values in [('gain',sums),('rest',sums-peak),('normalized',sums/np.sqrt(np.maximum(counts,1)))]:
            ge=int((values[1:][compare]>=values[0]-1.e-10).sum())
            out[key+'_ge']=ge
            out[key+'_tail']=(ge+1)/(1.+compare.sum())
    return out,np.column_stack([sums,counts,peak,parts])


def work(job):
    task,full,lib,trials=job
    info,noise,rates=ls.prepare(task)
    sid=info['source_id']
    parts=tm.seasons([('lens',[(s,'lens',(r.t,)) for s,r in rates.items()])])
    options=list(ls.options(task[1],rates))
    rng=np.random.default_rng(np.random.SeedSequence([SEED,int(sid)]))
    shifts={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    selected=lk.winner(lib,options,shifts)
    assert selected is not None
    stats=[]
    visits=[]
    splits=[]
    draws=[]
    train=[lk.winner(lib,subset(options,set(rates)-part),shifts) for part in parts]
    for col,sign in enumerate((1,-1)):
        original=full[sign]
        key=original['test_id']
        full_draws=selected[:,col,1,0]
        assert math.isclose(full_draws[0],float(original['score']),rel_tol=1.e-9,abs_tol=1.e-9)
        ref=dict(info,test_id=key,sign=sign)
        total=np.zeros(trials+1)
        count=np.zeros(trials+1,int)
        peak=np.full(trials+1,-np.inf)
        seasons=np.zeros(trials+1,int)
        data=[]
        for i,(part,selection) in enumerate(zip(parts,train,strict=True)):
            name=key+'.'+str(i)
            base=dict(ref,split=name,group=i,held=' '.join(str(s) for s in sorted(part)),
                      training=' '.join(str(s) for s in sorted(set(rates)-part)))
            if selection is None:
                splits.append(dict(base,status='insufficient training'))
                continue
            held=subset(options,part)
            decision=selection[:,col,1]
            score,index,j=decision[0]
            branch=held[int(j)]
            p,c,d2=branch[1][int(index)]
            values,n,m=evaluate(held,decision,shifts,col)
            total+=values
            count+=n
            seasons+=n>0
            peak=np.maximum(peak,m)
            events=ls.positions(branch,int(index),sign,name)
            assert n[0]==len(events) and abs(values[0]-sum(v['gain'] for v in events))<1.e-6
            meta=branch[2]
            for v in events:
                t=v['center_btjd']
                v['from_full_days']=math.remainder(t-float(original['center_btjd']),float(original['period_days']))
            data+=events
            splits.append(dict(base,**meta,period_days=p,center_btjd=c,mahalanobis2=d2,
                training_score=score,index=int(index),gain=values[0],visits=len(events),
                status='measured' if events else 'gap',**ls.heights(events,sign)))
        row,draw=metric(total,count,peak,seasons)
        stats.append(dict(ref,groups=len(parts),trials=trials,score=full_draws[0],**clock_ranks.tail(full_draws),
                          **row,**{'held_'+k:v for k,v in ls.heights(data,sign).items()},
                          matching=sum(abs(v['from_full_days'])<=float(original['duration_days'])/2 for v in data)))
        draws.append(np.column_stack((full_draws,draw)))
        visits+=data
    return clean((stats,splits,visits)),np.stack(draws)


def run(preview,smoke,workers,tic,limit,trials,extra):
    assert smoke or not (preview or tic or limit or trials!=TRIALS or extra!=EXTRA)
    pins={}
    jobs=list(groups(pins,preview,tic,trials,extra))
    dest=(OUT/'smoke' if smoke else OUT)/'lens_forecast'
    dest.mkdir(exist_ok=True,parents=True)
    print('Tasks',len(jobs),flush=True)
    tests=[]
    splits=[]
    visits=[]
    controls={}
    with ProcessPoolExecutor(workers) as pool:
        for i,((stats,folds,records),draw) in enumerate(pool.map(work,jobs[:limit]),1):
            tests+=stats
            splits+=folds
            visits+=records
            controls[stats[0]['source_id']]=draw
            print(i,stats[0]['tic_id'],stats[0]['ge'],stats[0].get('gain_ge'),len(records),flush=True)
    assert len(controls)*2==len(tests) and len(visits)==sum(r['tested'] for r in tests)
    file=dest/'controls.npz'
    np.savez_compressed(file,**controls)
    files={file.name:sha(file)}
    for tag,records in [('forecasts',tests),('splits',splits),('predictions',visits)]:
        path=(dest if smoke else CAT)/('lens_'+tag+'.csv.gz')
        write(path,records)
        files[path.name]=sha(path)
    info=dict(stars=len(controls),tests=len(tests),splits=len(splits),visits=len(visits),
              trials=trials,extra=extra,status=Counter(q['status'] for q in splits))
    dump(dest/'checks.json',dict(inputs=pins,summary=info,files=files))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=5)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--extra',type=int,default=EXTRA)
    run(**vars(cli.parse_args()))
