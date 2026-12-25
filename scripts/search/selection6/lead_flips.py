"""Repeat the densely sampled TIC 274625582 test under sector sign reversals.

Every position and duration in a sector receives the same sign change.
Use both signs returned by the compiled kernel to cover complementary
assignments. For a held season the choice depends only on the training
signs. These tests assume sign symmetry and independence between blocks,
and are conditional on the selected source and orbital timing region.
"""
import argparse
from types import SimpleNamespace

import numpy as np
from scripts.search.selection3_review import clean

from . import OUT,CAT,sha,dump
from . import lead_grid as lg,lens_kernel as lk
from .lead_map import SID,TIC
from .catalog import write
from .census import source
from .epoch_checks import pin


def assignments(m):
    return (np.arange(1<<m)[:,None]>>np.arange(m))&1


def lookup(keep):
    """Pack two arrays of length n per sector so a half-turn flips the sign."""
    n=keep.shape[1]
    j,s=np.nonzero(keep.T)
    return np.column_stack((j,j*0,j,s,j*0+2*n,s*2*n))


def choose(lib,timing,gains,keep):
    count,m=keep.shape
    draws=assignments(count)
    cut=len(draws)//2
    matrix=lookup(keep)
    maps=[SimpleNamespace(sector=s,scores=np.empty(2*m)) for s in range(count)]
    shift={s:draws[:cut,s]*.5 for s in range(count)}
    values=[np.vstack((z,z[:,::-1])) for z in gains]
    selected=lk.maxima(lib,maps,timing,matrix,values,shift)
    assert selected is not None
    # Complementing all the independent bits reverses both signs.
    return np.concatenate((selected[:,0,1],selected[::-1,1,1]),axis=0)


def expand(m,mask):
    return assignments(m)[:,mask]@(1<<np.arange(mask.sum()))


def search(lib,tests,gaia,rates,parts,impacts):
    ids=sorted(rates)
    selections=[np.ones(len(ids),bool)]+[np.array([s not in group for s in ids]) for group in parts]
    signs=assignments(len(ids))
    picks=[expand(len(ids),mask) for mask in selections]
    best=np.full((len(selections),len(signs)),-np.inf)
    store=np.zeros((len(selections),len(signs),7))
    for b in impacts:
        mu=np.sqrt(1.-b*b)
        w=mu*float(gaia['central_width_days'])
        observations=[lg.match(rates[s],s,w,mu,tests) for s in ids]
        _,_,_,good,y,e=(np.stack(v) for v in zip(*observations,strict=True))
        for model,tag in enumerate(('wd','point')):
            amplitude=float(gaia['uniform_'+tag+'_ppm'])*(.4+.6*mu)/.8
            delta=amplitude/e
            scores=np.stack([lk.evidence(sign*y/e,delta) for sign in (1,-1)],axis=-1)
            for i,(mask,plan) in enumerate(zip(selections,picks,strict=True)):
                score,j=choose(lib,tests,scores[mask],good[mask])[plan].T
                better=score>best[i]
                if not better.any():
                    continue
                best[i,better]=score[better]
                index=j[better].astype(int)
                s=np.arange(len(ids))[~mask if i else mask]
                use=good[s,index[:,None]]
                bits=signs[better][:,s]
                gain=scores[s,index[:,None],bits]
                z=y[s,index[:,None]]*(1.-2.*bits)
                err=e[s,index[:,None]]
                weights=np.where(use,err**-2,0.)
                store[i,better,0]=index
                store[i,better,1]=b
                store[i,better,2]=model
                store[i,better,3]=np.sum(np.where(use,gain,0.),axis=1)
                store[i,better,4]=np.sum(use,axis=1)
                store[i,better,5]=np.sum(z*weights,axis=1)
                store[i,better,6]=np.sum(weights,axis=1)
        print('Impact',b,len(tests),flush=True)
    assert np.isfinite(best).all() and np.isfinite(store).all()
    return ids,signs,best,store


def records(ids,signs,best,store,parts,tests):
    data=[]
    held=[]
    for i,(x,select,fit) in enumerate(zip(signs,best.T,store.transpose(1,0,2),strict=True)):
        weight=sum(fit[1:,6])
        whole=fit[0]
        label=dict(tic_id=TIC,source_id=SID,mask=i)
        even=all(len({x[ids.index(s)] for s in part})==1 for part in parts)
        row=dict(label,season_flip=even,negative=' '.join(str(s) for s,j in zip(ids,x,strict=True) if j),
                 score=select[0],seasons=int(sum(fit[1:,4]>0)),count=int(sum(fit[1:,4])),
                 gain=sum(fit[1:,3]),weight=weight,weighted_sum=sum(fit[1:,5]),full_z=whole[5]/np.sqrt(whole[6]))
        if weight>0:
            row.update(held_ppm=row['weighted_sum']/weight,held_error=weight**-.5,
                       held_z=row['weighted_sum']*weight**-.5)
        data.append(row)
        for k,(stat,a) in enumerate(zip(select,fit,strict=True)):
            j=int(a[0])
            p,c,d=tests[j]
            test=dict(label,omitted=k,training=stat,index=j,model='point' if a[2] else 'wd',impact=a[1],
                      period_days=p,center_btjd=c,mahalanobis2=d,gain=a[3],coverage=int(a[4]),
                      weighted_sum=a[5],weight=a[6])
            held.append(test)
    return data,held


def evaluate(rows):
    for mode in ('all','season'):
        values=[r for r in rows if mode=='all' or r['season_flip']]
        for sign in (1,-1):
            reference=values[0] if sign==1 else values[-1]
            for metric in ('score','full_z','gain','held_z'):
                group=[r for r in values if metric in ('score','full_z') or r['seasons']>=2]
                assert reference in group
                x=reference[metric]
                ge=sum(r[metric]>=x-1.e-10 for r in group)
                yield dict(tic_id=TIC,source_id=SID,blocks=mode,metric=metric,sign=sign,
                      score=x,patterns=len(values),eligible=len(group),ge=ge,fraction=ge/len(group))


def run(smoke,preview,level):
    assert smoke or (not preview and level==lg.LEVEL)
    root=(OUT/'smoke' if smoke else OUT)/'lead_flips'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    gaia,rates,parts,_=lg.setup(preview,pins)
    base=OUT/'smoke' if preview else OUT
    table=base/'lead_grid' if preview else CAT
    lib=base/'lens_search/lens_maxima.so'
    bank=base/'lead_grid/clocks.npz'
    pin(pins,lib)
    pin(pins,bank)
    tests,group=lg.disks(gaia,rates,level)
    if level==lg.LEVEL:
        with np.load(bank) as f:
            assert np.array_equal(tests,f['grid']) and np.array_equal(group,f['group'])
    original=[r for r in source(table/'lead_grid_choices.csv.gz',pins) if r['method']=='union']
    assert len(rates)==12 and len(parts)==3 and len(original)==8
    ids,signs,best,store=search(lib,tests,gaia,rates,parts,lg.IMPACTS)
    rows,splits=records(ids,signs,best,store,parts,tests)
    comparison=list(evaluate(rows))
    if level==lg.LEVEL:
        for r in original:
            key=0 if r['sign']=='1' else len(signs)-1
            split=0 if r['held']=='all' else parts.index(set(map(int,r['held'].split())))+1
            assert int(r['index'])==int(store[split,key,0])
            assert abs(best[split,key]-float(r['score']))<1.e-7
            assert float(r['impact'])==store[split,key,1]
            assert r['model']==('wd','point')[int(store[split,key,2])]
    files={}
    for stem,data in [('patterns',rows),('choices',splits),('summary',comparison)]:
        path=(root if smoke else CAT)/('lead_flip_'+stem+'.csv.gz')
        write(path,clean(data))
        files[path.name]=sha(path)
    stats=dict(patterns=len(rows),choices=len(splits),results=len(comparison),times=len(tests))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--level',type=int,default=lg.LEVEL)
    run(**vars(cli.parse_args()))
