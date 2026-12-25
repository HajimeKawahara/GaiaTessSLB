"""A Gaia-only pulse check for DR4 sources outside the TESS coverage.

Use the same 65,536 local orbit draws as the dense TESS search, with both
nodes. Test every admissible positive compact crossing of width below 0.12 P.
Independently retain a second grid of central widths on the 4,096-draw
parent, omitting the impact and mass cuts to show phase coverage even
without support for a lens. The second grid is a timing diagnostic.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,orbits,dense_grid as dense,gaia_phase as phase
from .catalog import write
from .census import source
from .epoch_checks import pin

SOURCE=Path(__file__).with_name('gap_sweep.cpp')
SEED=739238
LABELS=('peak_rise','peak_dip','repeat_rise','repeat_dip')
MASKS=('strict','use')
GRID=('physical','central')
FLOOR=phase.FLOOR


def build(root):
    lib=root/'gap_sweep.so'
    subprocess.run(['g++','-Wall','-Wextra','-O3','-fPIC','-shared','-ffp-contract=off',
                    '-std=c++17',str(SOURCE),'-o',str(lib)],check=True)
    return lib


@lru_cache(maxsize=2)
def kernel(lib):
    fun=ctypes.CDLL(str(lib)).gap_scan
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    n=ctypes.c_int
    fun.argtypes=[n,d,d,n,d,n,d,d,i,i]
    fun.restype=None
    return fun


def scan(lib,t,z,models,offsets):
    assert len(t)==len(z) and models.shape==(len(models),3)
    assert np.isfinite(t).all() and np.isfinite(z).all() and np.isfinite(models).all()
    assert np.all(np.diff(t)>0.) and np.all(models[:,2]>0.)
    assert np.all(models[:,2]<.12*models[:,0])
    assert offsets[0]==0. and np.all((offsets>=0.)&(offsets<1.)) and np.all(offsets[1:]>0.)
    order=np.argsort(offsets)
    contiguous=lambda x:np.ascontiguousarray(x,np.float64)
    out=np.full((4,len(order)),FLOOR)
    which=np.full(4,-1,np.int32)
    counts=np.zeros(2,np.int32)
    kernel(lib)(len(t),contiguous(t),contiguous(z),len(models),contiguous(models),
                len(order),contiguous(offsets[order]),out,which,counts)
    return out[:,np.argsort(order)],which,counts


def visits(data,idx,center,period):
    t,ppm,err,z,ident=data
    bunch=defaultdict(list)
    for i in idx:
        bunch[int(np.rint((t[i]-center)/period))].append(i)
    levels,values=[],[]
    for x in bunch.values():
        levels.append(np.mean(z[x]))
        values.append(np.mean(ppm[x]))
    return bunch,np.array(levels),np.array(values)


def best_event(base,series,grid,z,select,choice,band):
    """Reconstruct zero-shift scores directly and attach the simultaneous colors."""
    t,ppm,err,flux,ids=series
    k=int(select[choice])
    p,c,w=grid[choice]
    seq=(t-c)/p
    i=np.flatnonzero(abs(seq-np.rint(seq))<.5*(w/p))
    groups,levels,values=visits(series,i,c,p)
    sign=base['sign']
    count=len(groups)
    good=sign*levels
    a=float(good.sum())
    high=float(max(good))
    score=high if base['rule']=='peak' else min(a/np.sqrt(count),np.sqrt(2.)*(a-high)/np.sqrt(count-1))
    assert np.isclose(score,base['score'],rtol=1.e-9,atol=1.e-9)
    base.update(draw=k,node=int(z['branch'][k]),period_days=p,center_btjd=c,duration_days=w,
                inside=len(i),visits=count,positive=int(sum(good>0)),mean_ppm=np.mean(values),
                peak_ppm=values[int(np.argmax(good))],sum_z=a,peak_z=high,remaining=a-high)
    if base['grid']=='physical':
        m=float(z['m2'][k])
        b=float(z['impact'][k])
        h=(.4+.6*np.sqrt(1.-b*b))/.8*1.e6
        base.update(mass_msun=m,impact=b,wd=bool(z['usable_wd'][k]),point=bool(z['usable_nsbh'][k]))
        if base['wd']:
            base['wd_ppm']=h*z['amplitude_wd'][k]
        if base['point']:
            base['point_ppm']=h*z['amplitude_point'][k]
    sample=[]
    for cycle,u in groups.items():
        for j in u:
            row=dict(key=base['key'],source_id=base['source_id'],tic_id=base['tic_id'],btjd=t[j],
                     cycle=cycle,offset_days=t[j]-c-cycle*p,transit_ids=ids[j],
                     ppm=ppm[j],sigma=err[j],z=flux[j])
            for name,(ref,lookup) in band.items():
                selected=[lookup[l] for l in ids[j].split() if l in lookup]
                if selected and ref>0:
                    row[name+'_ppm']=1.e6*(np.median(selected)/ref-1.)
                    row[name+'_n']=len(selected)
            sample.append(row)
    return sample


def evaluate(job):
    star,record,stellar,light,trials,lib=job
    sid=star['source_id']
    shifts=np.r_[0.,np.random.default_rng([SEED,int(sid)]).random(trials)]
    raw=sorted(light['g'])
    results=[]
    samples=[]
    maximum={}
    for mode in GRID:
        if mode=='physical':
            z,_=dense.resample(record,stellar)
            ok=z['usable']
            w=z['duration']
        else:
            z=orbits.sample(record,stellar)
            ok=np.ones(len(z['period']),bool)
            w=z['duration_central']
        accept=np.flatnonzero(ok&(w<.12*z['period'])&(w>0))
        grid=np.column_stack([z['period'][accept],z['t0'][accept],w[accept]])
        for mask in MASKS:
            info,data=phase.merged(raw,mask)
            if data is None:
                t=g=np.empty(0)
            else:
                t,_,_,g,_=data
            values,which,n=scan(lib,t,g,grid,shifts)
            colors={}
            for b in ('bp','rp'):
                good={v[4]:v[1] for v in light[b] if mask=='use' or v[3]}
                colors[b]=(np.median(list(good.values())) if len(good)>=10 else 0.,good)
            for j,label in enumerate(LABELS):
                rule,direction=label.split('_')
                scores=values[j]
                maximum[mode,mask,label]=scores
                item={k:star[k] for k in ('source_id','tic_id','control_tic','no_nss_solution','sample',
                                          'flag_bits','g_mag','no_data')}
                item.update(info,grid=mode,rule=rule,sign=1 if direction=='rise' else -1,
                            key='.'.join([sid,mode,mask,label]),usable=data is not None,
                            valid=len(z['period'])//2,models=len(accept),covered=int(n[0]),
                            repeated=int(n[1]),eligible=bool(which[j]>=0),trials=trials,
                            support=int(sum(scores[1:]>FLOOR)))
                assert item['eligible']==(item['covered' if rule=='peak' else 'repeated']>0)
                if item['eligible']:
                    score=scores[0]
                    ge=int(sum(scores[1:]>=score-1.e-10))
                    item.update(score=score,ge=ge,tail=(ge+1.)/(trials+1.),supported_tail=(ge+1.)/(item['support']+1.))
                    samples.extend(best_event(item,data,grid,z,accept,which[j],colors))
                results.append(item)
    return results,samples,maximum


def jobs(pins,preview,lib,trials):
    stars=[s for s in source(CAT/'census.csv.gz',pins)
           if s['control_tic'] or (s['no_nss_solution']=='True' and not int(s['total_sectors']))]
    assert len(stars)==129 and all(s['primary_scale']=='FLAME' for s in stars)
    records,stellar=dense.di.star_inputs(pins,stars)
    ids={s['source_id'] for s in stars}
    raw=defaultdict(lambda:dict(g=[],bp=[],rp=[]))
    origins=['gaia_light'] if preview else ['gaia_light','gap_light']
    for layer in origins:
        for q in source(CAT/(layer+'_samples.csv.gz'),pins):
            sid=q['source_id']
            if sid in ids and q['use']=='True':
                item=(float(q['btjd']),float(q['flux']),float(q['flux_error']),q['strict']=='True',q['transit_id'])
                raw[sid][q['band']].append(item)
    if preview:
        stars=[s for s in stars if s['control_tic']]
    work=[]
    for s in stars:
        sid=s['source_id']
        work.append((s,records[sid],stellar[sid],raw[sid],trials,lib))
    return work


def aggregate(records,values,trials):
    peaks=[]
    maxima={}
    for j,label in enumerate(LABELS):
        for group in ['controls','no_nss']:
            for mode in GRID:
                for mask in MASKS:
                    targets=[q for q in records if q['grid']==mode and q['mask']==mask and
                             q['rule']==label.split('_')[0] and q['sign']==(1 if j%2==0 else -1) and
                             bool(q['control_tic'])==(group=='controls')]
                    if not targets:
                        continue
                    key='.'.join([mode,mask,label,group])
                    x=np.maximum.reduce([values[q['source_id']][mode,mask,label] for q in targets])
                    maxima[key]=x
                    for r in targets:
                        if r['eligible']:
                            bigger=int(sum(x[1:]>=r['score']-1.e-10))
                            r.update(group_ge=bigger,group_tail=(bigger+1.)/(trials+1))
                    available=[r for r in targets if r['eligible']]
                    p=dict(group=group,mask=mask,grid=mode,statistic=label,stars=len(targets),
                           eligible=len(available),support=int(sum(x[1:]>FLOOR)),trials=trials)
                    if available:
                        best=max(available,key=lambda r:r['score'])
                        assert best['score']==x[0]
                        p.update({k:best[k] for k in ['key','tic_id','source_id','score','group_ge','group_tail']})
                    peaks.append(p)
    return peaks,maxima


def run(smoke,preview,workers,trials):
    assert smoke or (not preview and trials==4095)
    dest=(OUT/'smoke' if smoke else OUT)/'gap_scan'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,SOURCE)
    lib=build(dest)
    work=jobs(pins,preview,lib,trials)
    print('Inputs',len(work),len(pins),flush=True)
    data=[]
    visits=[]
    values={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(tests,epochs,v) in enumerate(pool.map(evaluate,work),1):
            data.extend(tests)
            visits.extend(epochs)
            values[tests[0]['source_id']]=v
            if i<=5 or i%10==0:
                print(i,tests[0]['tic_id'],tests[0]['unique'],tests[0]['models'],
                      tests[0]['covered'],tests[0]['repeated'],flush=True)
    levels,arrays=aggregate(data,values,trials)
    assert len(data)==len(work)*16
    files={lib.name:sha(lib)}
    path=dest/'maxima.npz'
    ordered=['.'.join(k) for k in next(iter(values.values())).keys()]
    # Column zero is the original timing in every row. Other columns
    # align independent source shifts before taking population maxima.
    cube=np.array([np.asarray(list(v.values())) for v in values.values()])
    np.savez_compressed(path,sources=np.asarray(list(values)),labels=np.asarray(ordered),
                        scores=cube,**arrays)
    files[path.name]=sha(path)
    for tag,results in [('tests',data),('visits',visits),('extremes',levels)]:
        name='gap_'+tag+'.csv.gz'
        path=(dest if smoke else CAT)/name
        write(path,clean(results))
        files[name]=sha(path)
    info=dict(stars=len(work),tests=len(data),visits=len(visits),trials=trials,extremes=len(levels))
    dump(dest/'checks.json',dict(summary=info,inputs=pins,files=files))
    for r in levels:
        if r['mask']=='strict' and not preview and r['group']=='no_nss':
            print(r['grid'],r['statistic'],r['eligible'],r.get('tic_id'),r.get('score'),r.get('group_ge'))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=4095)
    run(**vars(cli.parse_args()))
