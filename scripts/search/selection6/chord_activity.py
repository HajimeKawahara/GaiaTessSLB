"""Check TIC 382302753 on whole sectors at two trial chord widths.

Use the six sectors with coverage at both widths. Freeze the field fit.
Train the covariance outside a 2.8-day opening covering all tested
shifts and both pulse widths. Remove smooth variations with a Matérn
process, with or without four image components or four additional
sinusoids found in held-out-of-pulse data. Repeat the timing grid at
random anchors elsewhere in each of the same sectors for both signs.

This is a conditional check of shape and timing flexibility. It reuses
the selected data and sectors. It does not repeat the original survey,
population selection, or sampling of the OpenOrbit uncertainties.
"""
import argparse
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky,solve_triangular

from scripts.pixels.tic52869343 import mad
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import red_model as red,chord_field as wide,chord_test as chord,scene_fit as scene
from . import chord_timing as clock,variability
from .catalog import write
from .census import source

GUARD=1.40
STRIDE=clock.STEP/2.
MODELS=('native','pc4','pc4_sine')
SEED=290863
TRIALS=4095
WIDTHS=(0,10)


def series(x,level,c):
    raw=x.times-c
    stride=max(1,round((1./48.)/x.cad))
    step=stride*x.cad
    a=np.rint(raw/step).astype(int)
    starts=np.r_[0,np.flatnonzero(np.diff(a))+1]
    counts=np.diff(np.r_[starts,len(a)])
    vals=np.column_stack([raw,x.flux*1.e6/level,x.components[:,:4]])
    b=np.add.reduceat(vals,starts,axis=0)/counts[:,None]
    t,y=b[:,:2].T
    noise=np.sqrt(stride/counts)
    design=np.vander((t-t.mean())/np.ptp(t),3,increasing=True)
    for i in np.where(np.diff(t)>.45)[0]:
        if min(i+1,len(t)-i-1)>=30:
            design=np.c_[design,t>t[i]]
    times=np.arange(int(np.floor(raw[0]/STRIDE))-120,int(np.ceil(raw[-1]/STRIDE))+121)
    assert len(times)<15000 and times[0]<0<times[-1]
    return SimpleNamespace(raw=raw,t=t,y=y,e=noise,train=abs(t)>GUARD,cad=x.cad,dt=step,
               start=starts,counts=counts,base=design,pc=b[:,2:],steps=times,zero=-times[0])


def templates(a,width,mu):
    # Evaluate just the nonzero part at the native cadence and then bin.
    m=int(np.ceil((width+a.cad)/(2.*STRIDE)))+1
    index=np.rint(a.raw/STRIDE).astype(int)[:,None]+np.arange(-m,m+1)+a.zero
    assert index.min()>=0 and index.max()<len(a.steps)
    dt=a.raw[:,None]-a.steps[index]*STRIDE
    values=chord.chord(dt,0.,width,a.cad,mu)
    dst=np.empty((len(a.t),len(a.steps)))
    dst.fill(0.)
    bins=np.repeat(np.arange(len(a.t)),a.counts)
    np.add.at(dst,(bins[:,None],index),values)
    area=width*(1.-chord.U+chord.U*mu*np.pi/4.)/(1.-chord.U+chord.U*mu)
    coverage=dst.sum(axis=0)*a.cad/area
    valid=(coverage>=.85)&(coverage<=1.15)
    dst/=a.counts[:,None]
    assert valid[a.zero]
    assert not np.max(np.abs(dst[a.train][:,abs(a.steps)*STRIDE<.751]))>1.e-9
    assert np.allclose(dst[:,a.zero],np.add.reduceat(chord.chord(a.raw,0.,width,a.cad,mu),a.start)/a.counts)
    return SimpleNamespace(profiles=dst,valid=valid,coverage=coverage)


def nuisance(a,mode,p):
    X=a.base
    frequencies=[]
    if mode!='native':
        X=np.column_stack((X,a.pc))
    if mode=='pc4_sine':
        y=a.y-X@np.linalg.lstsq(X[a.train],a.y[a.train],rcond=1.e-10)[0]
        found=variability.predict(a.t,y,a.dt,0.,p,GUARD/.8)
        assert found is not None
        frequencies=found[0]['frequencies'][:4]
        X=np.column_stack((X,variability.basis(a.t,frequencies)[:,2:]))
    return X,frequencies


def whiten(a,p,mode,templates):
    X,freq=nuisance(a,mode,p)
    group=SimpleNamespace(X=X,y=a.y,t=a.t,e=a.e,train=a.train,h=templates[0].profiles[:,a.zero])
    k=red.learn(group)
    assert k
    K=np.diag(a.e**2)
    if k['ratio']:
        K+=red.ker(np.subtract.outer(a.t,a.t),k['length'])*k['ratio']**2
    L=cholesky(K,lower=True)*k['noise']
    def scale(z):
        return solve_triangular(L,z,lower=True,check_finite=False)
    u=red.basis(scale(X))
    y=scale(a.y)
    y-=u@(u.T@y)
    fit=red.fit(group,k,trace=True)
    assert fit
    trace=fit.pop('trace')
    stats,measurements={},{}
    for ix,h in templates.items():
        H=scale(h.profiles)
        H-=u@(u.T@H)
        strength=y@H
        info=np.sum(H**2,axis=0)
        if ix==0:
            assert np.isclose(strength[a.zero]/info[a.zero],fit['rate'])
            assert np.isclose(info[a.zero]**-.5,fit['err'])
        ok=h.valid&(info>0)
        signed=strength/np.sqrt(np.maximum(info,1.e-20))
        # Estimate scatter using exactly the same weights but disjoint from
        # the held central interval. Neighboring controls are correlated.
        ctrl=ok&(abs(a.steps)*STRIDE>=GUARD+.6)
        assert ctrl.sum()>400 and ok[a.zero]
        bias=np.median(signed[ctrl])
        dispersion=mad(signed[ctrl])
        mult=max(1.,dispersion)
        den=info/mult**2
        num=(strength-bias*np.sqrt(info))/mult**2
        stats[ix]=dict(k,model=mode,index=ix,bias=bias,scatter=dispersion,places=int(ctrl.sum()),
                       nominal_snr=signed[a.zero],information=den[a.zero],
                       ppm=num[a.zero]/den[a.zero],uncertainty=den[a.zero]**-.5,
                       snr=num[a.zero]/np.sqrt(den[a.zero]),frequencies=' '.join(map(str,freq)),
                       nominal_coverage=h.coverage[a.zero])
        measurements[ix]=SimpleNamespace(valid=ok,num=num,den=den)
    return stats,measurements,trace


def anchors(a,templates,n,rng):
    ok=np.logical_and.reduce([v.valid for v in templates.values()])
    use=ok&(abs(a.steps)*STRIDE>GUARD+.75+.60)
    positions=np.flatnonzero(use)
    assert len(positions)>450
    # Anchor at the selected time first, followed by independent shifts.
    return np.r_[a.zero,rng.choice(positions,size=n,replace=True)]


def maxima(stats,positions,idx):
    # Endpoint pairs range over exactly the original 101 x 101 wide grid.
    # Round interpolated shifts to the closest half step (<=5.4 minutes).
    assert len(stats)==len(positions)
    size=len(next(iter(positions.values())))
    results=[]
    for start in range(0,size,24):
        count=min(24,size-start)
        num=np.zeros((count,len(clock.GRID)))
        den=np.zeros_like(num)
        possible=np.ones_like(num,dtype=bool)
        for cy,q in stats.items():
            step=np.rint(clock.shift(cy)/STRIDE).astype(int)
            assert np.max(abs(step*STRIDE-clock.shift(cy)))<=STRIDE/2+1.e-9
            indices=positions[cy][start:start+count,None]+step
            assert indices.min()>=0 and indices.max()<len(q[idx].valid)
            num+=q[idx].num[indices]
            den+=q[idx].den[indices]
            possible&=q[idx].valid[indices]
        assert np.all(possible[:,clock.ZERO])
        z=num/np.sqrt(np.maximum(den,1.e-30))
        positive=np.where(possible,z,-np.inf).argmax(axis=1)
        negative=np.where(possible,z,np.inf).argmin(axis=1)
        for j,(a,b) in enumerate(zip(positive,negative,strict=True)):
            e=clock.ZERO
            results.append(dict(draw=start+j,index=idx,covered=possible[j].sum(),nominal=z[j,e],
                   nominal_ppm=num[j,e]/den[j,e],nominal_error=den[j,e]**-.5,positive=z[j,a],
                   high_ppm=num[j,a]/den[j,a],high_error=den[j,a]**-.5,early=clock.GRID[a,0]*clock.STEP,
                   late=clock.GRID[a,1]*clock.STEP,negative=-z[j,b],
                   low_early=clock.GRID[b,0]*clock.STEP,low_late=clock.GRID[b,1]*clock.STEP))
    return results


def combine(mode,models,anchors):
    both={i:maxima(models,anchors,i) for i in WIDTHS}
    outputs=[]
    draws=[]
    maxima_all=np.maximum(*[np.array([r['positive'] for r in both[ix]]) for ix in WIDTHS])
    minima_all=np.maximum(*[np.array([r['negative'] for r in both[ix]]) for ix in WIDTHS])
    for ix,table in both.items():
        selected,other=table[0],table[1:]
        fixed=np.array([r['nominal'] for r in other])
        best=np.array([r['positive'] for r in other])
        z=selected['positive']
        outputs.append(dict(selected,model=mode,trials=len(other),fixed_ge=sum(fixed>=selected['nominal']),
               fixed_neg=sum(-fixed>=selected['nominal']),high_ge=sum(best>=z),
               either_ge=sum(maxima_all[1:]>=z),either_neg=sum(minima_all[1:]>=z),
               fixed_q995=np.quantile(fixed,.995),high_q995=np.quantile(best,.995),
               either_q995=np.quantile(maxima_all[1:],.995)))
        draws.extend(dict(r,model=mode) for r in table)
    return outputs,draws


def run(smoke,preview,trials):
    assert smoke or not (preview or trials!=TRIALS)
    assert trials>=16
    dest=(OUT/'smoke' if smoke else OUT)/'chord_activity'
    dest.mkdir(exist_ok=True,parents=True)
    loc=dest if smoke else CAT
    pins={}
    t,=[r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==chord.SID]
    records={int(q['sector']):q for q in source(CAT/'detector_sectors.csv.gz',pins) if q['source_id']==chord.SID}
    table=OUT/'smoke/chord_test' if preview else CAT
    grid=list(source(table/'chord_orbits.csv',pins))
    models={i:min((q for q in grid if int(q['index'])==i),key=lambda r:float(r['chi2'])) for i in WIDTHS}
    table=OUT/'smoke/chord_timing' if preview else CAT
    sectors={int(r['sector']) for r in source(table/'chord_timing_visits.csv',pins) if int(r['index'])==10}
    assert sectors=={3,9,29,36,63,69}
    fields=scene.fields.read(t,pins)
    clockrows=[r for r in source(CAT/'direct_opportunities.csv.gz',pins) if r['test_id']==chord.KEY]
    rng=np.random.default_rng(SEED)
    visits=[]
    traces=[]
    times=[]
    positions={}
    results=defaultdict(dict)
    for row in sorted(clockrows,key=lambda r:int(r['sector'])):
        s=int(row['sector'])
        if s not in sectors:
            continue
        c,p,cy=float(row['center_btjd']),float(row['period_days']),int(row['cycle'])
        cam=wide.detector(t,records[s],pins)
        ref,A,J=wide.field_fit(cam,fields,c)
        cam.proj=wide.project(np.column_stack((wide.sky(cam,6),J)),cam.noise)
        x,_,_,_,_=scene.fit(cam,A[:,:-1])
        a=series(x,ref['ref_eps'],c)
        curves={i:templates(a,float(q['duration_days']),float(q['mu'])) for i,q in models.items()}
        positions[cy]=anchors(a,curves,trials,rng)
        times.extend(dict(sector=s,cycle=cy,draw=j,days=a.steps[v]*STRIDE) for j,v in enumerate(positions[cy]))
        for label in MODELS:
            stats,results[label][cy],curve=whiten(a,p,label,curves)
            visits.extend(dict(v,cycle=cy,sector=s,btjd=c) for v in stats.values())
            for j in np.flatnonzero(curve['held']):
                traces.append(dict(model=label,cycle=cy,sector=s,t=curve['time'][j],rate=curve['rate'][j],
                      prediction=curve['baseline'][j],uncertainty=curve['sigma'][j],
                      residual=curve['rate'][j]-curve['baseline'][j],
                      narrow=curves[0].profiles[j,a.zero],central=curves[10].profiles[j,a.zero]))
            print('Sector',s,label,*[round(stats[j]['snr'],2) for j in WIDTHS],flush=True)
    summary=[]
    trials_table=[]
    for label in MODELS:
        results_table,detail=combine(label,results[label],positions)
        summary+=results_table
        trials_table+=detail
        print('Timing',label,*[round(q['positive'],3) for q in results_table],flush=True)
    files={}
    for suffix,table in [('visits.csv',visits),('curves.csv.gz',traces),('anchors.csv.gz',times),
                         ('summary.csv',summary),('trials.csv.gz',trials_table)]:
        f=loc/('chord_activity_'+suffix)
        write(f,clean(table))
        files[f.name]=sha(f)
    counts=dict(sectors=len(sectors),trials=trials,visits=len(visits),profiles=len(traces),
                models=len(summary),grid=len(clock.GRID),seed=SEED)
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
