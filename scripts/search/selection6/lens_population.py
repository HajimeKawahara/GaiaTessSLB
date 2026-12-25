"""Estimate how often an equally strong signal appears anywhere in the image set.

Use matched draw numbers, independent sector offsets per source and the
same offsets for both signs and all hypotheses in one source. Repeat
training and clock maximization in each replicate. Work on fixed groups
and report the observed negative comparison as well. The target list,
available rotations and geometry still depend on the earlier TESS search.
These are conditional diagnostics, not survey false-alarm probabilities.
"""
import argparse
import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from .catalog import write
from .census import source
from .epoch_checks import pin

TRIALS=4095
GROUPS=('nonreference','new','missing_nss')
METRICS=('repeat','forecast','remaining','joint')
SIGNS=('rise','dip','either')


def measure(block,metric):
    full,gain,n,peak,seasons=np.moveaxis(block,-1,0)
    if metric=='repeat':
        return full
    if metric=='forecast':
        x=gain
    elif metric=='remaining':
        x=gain-peak
    else:
        assert metric=='joint'
        # Descriptive after examining both diagnostics.
        x=np.minimum(full,np.minimum(gain,np.sqrt(2.)*(gain-peak)))
    return np.where(seasons>=2,x,-np.inf)


def evaluate(data,meta,stage,metric,matrix,picks,profiles):
    keys=[m['source_id'] for m in meta]
    neg,pos=data[:,1],data[:,0]
    trials=pos.shape[-1]-1
    for name,signed in zip(SIGNS,[pos,neg,np.maximum(neg,pos)],strict=True):
        key=stage+'.'+metric+'.'+name
        i=np.argmax(signed,axis=0)
        best=signed[i,np.arange(trials+1)]
        seen=np.isfinite(signed)
        ok=seen[:,0]
        mask=np.isfinite(best[1:])
        if not mask.any() or not ok.any():
            continue
        x=best[1:][mask]
        matrix[key]=np.stack([best,i,seen.sum(axis=0)])
        common=dict(sample=stage,metric=metric,polarity=name)
        keep=int(np.count_nonzero(mask))
        ge=int(np.count_nonzero(x>=best[0]-1.e-10))
        winner=meta[i[0]]
        picks.append(dict(common,stars=len(keys),eligible=ok.sum(),trials=trials,valid=keep,ge=ge,
                      tail=(1.+ge)/(1.+keep),peak=best[0],tic_id=winner['tic_id'],source_id=winner['source_id'],
                      q50=np.median(x),q95=np.quantile(x,.95),q99=np.quantile(x,.99),
                      selected=int(pos[i[0],0]>=neg[i[0],0])*2-1 if name=='either' else 1 if name=='rise' else -1))
        for j in np.flatnonzero(ok):
            m=meta[j]
            val=signed[j,0]
            local=signed[j,1:]
            local_ge=np.count_nonzero(local>=val-1.e-10)
            eligible=int(np.isfinite(local).sum())
            above=int(np.count_nonzero(x>=val-1.e-10))
            idx=np.count_nonzero(signed[:,0]>val+1.e-10)+1
            profiles.append(dict(common,tic_id=m['tic_id'],source_id=m['source_id'],
                             no_nss_solution=m['no_nss_solution'],new_source=m['new_source'],index=j,rank=idx,
                             eligible=ok.sum(),score=val,local=eligible,local_ge=local_ge,
                             local_tail=(1.+local_ge)/(1.+eligible),
                             group=keep,group_ge=above,group_tail=(1.+above)/(1.+keep),
                             rises=np.count_nonzero(pos[:,0]>=val-1.e-10),dips=np.count_nonzero(neg[:,0]>=val-1.e-10)))


def run(preview,smoke):
    assert smoke or not preview
    pins={}
    base=OUT/'smoke' if preview else OUT
    path=base/'lens_forecast/controls.npz'
    pin(pins,path)
    area=base/'lens_forecast' if preview else CAT
    total=list(source(area/'lens_forecasts.csv.gz',pins))
    ids={r['source_id']:r for r in total if r['sign']=='1'}
    stars=list(source((base/'lens_search' if preview else CAT)/'lens_sources.csv.gz',pins))
    assert {r['source_id'] for r in stars if r['tested']=='True'}==ids.keys()
    with np.load(path) as controls:
        assert len(controls.files)*2==len(total) and set(controls.files)==ids.keys()
        ordered=sorted(ids,key=int)
        cube=np.stack([controls[sid][:,:TRIALS+1] for sid in ordered])
    assert cube.shape==(len(ids),2,TRIALS+1,5) and np.isfinite(cube).all()
    picks=[]
    profiles=[]
    matrix={}
    for group in GROUPS:
        m=[j for j,sid in enumerate(ordered) if not ids[sid]['control_tic']
           and (group=='nonreference' or ids[sid]['new_source' if group=='new' else 'no_nss_solution']=='True')]
        meta=[ids[ordered[j]] for j in m]
        assert len(m)>0
        matrix[group+'_ids']=np.array([int(r['source_id']) for r in meta],np.int64)
        for k in METRICS:
            measure_set=measure(cube[m],k)
            evaluate(measure_set,meta,group,k,matrix,picks,profiles)
    assert len(picks)==len(GROUPS)*len(SIGNS)*len(METRICS)
    out=(OUT/'smoke' if smoke else OUT)/'lens_population'
    out.mkdir(exist_ok=True,parents=True)
    files={}
    records=(('lens_extremes.csv',picks),('lens_population.csv.gz',profiles))
    for name,data in records:
        f=(out if smoke else CAT)/name
        write(f,clean(data))
        files[f.name]=sha(f)
    f=out/'maxima.npz'
    np.savez_compressed(f,**matrix)
    files[f.name]=sha(f)
    result=dict(stars=len(ids),trials=TRIALS,tests=len(picks),profiles=len(profiles),
                groups={g:len(matrix[g+'_ids']) for g in GROUPS})
    dump(out/'checks.json',dict(summary=result,inputs=pins,files=files))
    print(result,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
