"""Search for moving Ca II absorption from a second light source.

The primary spectrum at each calcium line is a free cubic spline in its
own rest frame. Estimate one secondary absorption depth at the predicted
opposite velocity on the same exposures. Control velocities, separate
lines, jackknife and injected-template tests are conditional diagnostics.
The result is a line depth relative to the joint local continuum. It is
not a broadband flux ratio or a new measurement of the primary velocity.
"""
import argparse
from collections import defaultdict
import numpy as np
from scipy.interpolate import BSpline

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import lead_binary as b,gaia_rvs,rvs_score as ca
from .lead_map import TIC,SID
from .gaia_light import btjd
from .catalog import write
from .census import source

# Half-window wide enough to include the artificial offset comparisons.
WINDOW=290.
OFFSETS=np.arange(-150.,151.,5.)
FRACTIONS=(.65,.85,1.,1.15,1.35)
CASES=dict(baseline=(10.,False,True),rigid=(10.,False,False),
           smooth=(14.,False,True),quoted=(10.,True,True))
DENSE='valid.dense.chord'
FREE='valid.free.free_i'


def velocities(ref,t):
    p,c,h,k,ci,K,node,m,r,g,dt=[float(ref[x]) for x in
        'period_days center_btjd h k ci K node primary_mass primary_radius gamma lag_s'.split()]
    model=b.Binary(p,h,k,ci,m,K,node,r)
    d=t-c+dt/86400.
    return g+model.state(d,model.a1)[-1],g+model.state(d,model.a1-model.a)[-1],g


def design(x,step):
    # Guard knots outside the fitted window. The common continuum
    # offset and slope lie in the span of the per-transit polynomials.
    lim=np.ceil(WINDOW/step)+4
    knots=np.arange(-lim,lim+1)*step
    return BSpline.design_matrix(x,knots,3).toarray()


def residual(m,v):
    u,z,_=np.linalg.svd(m,full_matrices=False)
    ok=z>z[0]*1.e-9
    u=u[:,ok]
    return v-u@(u.T@v),int(ok.sum())


def whiten(y,err,velocity,secondary,l,case):
    step,quoted,flexible=CASES[case]
    wave=gaia_rvs.WAVE
    w0=ca.TRIPLET[l]
    ratio=ca.STRENGTH[l]
    datasets=[]
    for j,v in enumerate(velocity):
        # Rest-frame coordinate in km/s. Work in the original bins.
        x=ca.C*(np.log(wave/w0)-np.arctanh(v/ca.C))
        mask=((abs(x)<WINDOW)&np.isfinite(y[j])&np.isfinite(err[j])&(err[j]>0.)
              &(abs(y[j]-1.)<=np.maximum(7.*err[j],1.1)))
        xs,ys,es=map(lambda a:a[mask],(x,y[j],err[j]))
        assert len(xs)>=35
        s=xs/WINDOW
        local=[s**0,s,s**2]
        if flexible:
            # A small per-transit change in primary line depth and
            # velocity calibration can masquerade as weak moving wings.
            local.extend([ca.lines(wave[mask],v,w0),
                          ca.lines(wave[mask],v+1.,w0)-ca.lines(wave[mask],v-1.,w0)])
        noise=(es if quoted else np.full(len(es),np.median(es)))[:,None]
        shapes=ratio*ca.lines(wave[mask],secondary[j],w0).T
        base=design(xs,step)
        array=np.column_stack([base,1.-ys,1.-ys+.01*shapes[:,0],shapes])/noise
        res,rank=residual(np.column_stack(local)/noise,array)
        assert rank==len(local)
        assert np.allclose(np.sum(res[:,:base.shape[1]],axis=1),0.,atol=1.e-9)
        datasets.append((res[:,:base.shape[1]],res[:,base.shape[1]:],rank))
    return datasets


def profile(datasets,use,full=True):
    selected=[d for d,keep in zip(datasets,use,strict=True) if keep]
    base=np.vstack([d[0] for d in selected])
    y=np.vstack([d[1] if full else d[1][:,:3] for d in selected])
    r,rank=residual(base,y)
    dof=len(r)-rank-sum(d[2] for d in selected)
    assert dof>0
    g=r[:,2:]
    obs=r[:,0]
    den=np.sum(g*g,axis=0)
    num=obs@g
    assert den.min()>0.
    injection=r[:,1]@g[:,0]/den[0]
    np.testing.assert_allclose(injection-num[0]/den[0],.01,rtol=0.,atol=1.e-10)
    info=dict(chi2=obs@obs,dof=dof,pixels=len(y),rank=rank,injected=injection)
    return num,den,info


def tasks(ref,t):
    v,u,g=velocities(ref,t)
    paths=[]
    meta=[]
    for factor in FRACTIONS:
        for offset in OFFSETS if factor==1. else (0.,):
            paths.append(g+(u-g)*factor+offset)
            meta.append((factor,offset))
    i=meta.index((1.,0.))
    meta.insert(0,meta.pop(i))
    paths.insert(0,paths.pop(i))
    return meta,v,np.stack(paths,axis=1)


def fit(y,err,t,clean,ref,case,labels):
    grid,primary,vs=tasks(ref,t)
    epochs=[]
    block=ca.groups(t)
    assert len(t)==28 and int(block.max())==20
    for j,(v,u) in enumerate(zip(primary,vs[:,0],strict=True)):
        epochs.append(dict(labels,btjd=t[j],velocity=v,secondary=u,block=block[j],clean=clean[j]))
    data=[whiten(y,err,primary,vs,l,case) for l in range(3)]
    tests=[]
    trials=[]
    terms=[]
    omit=[]
    selections=[('full',np.ones(len(t),bool)),('clean',clean),
                ('first',block<10),('last',block>=10),('separated',abs(primary-vs[:,0])>=45.)]
    for name,keep in selections:
        assert keep.sum()>=5
        info=dict(labels,subset=name,epochs=int(keep.sum()),blocks=len(set(block[keep])))
        curves=[]
        for i,d in enumerate(data):
            num,den,base=profile(d,keep)
            terms.append(dict(info,line=i,**base))
            curves.append((num,den))
        curves.append(np.sum(curves,axis=0))
        for i,(num,den) in enumerate(curves):
            key=dict(info,line=i)
            depth=num/den
            error=den**-.5
            for j,(scale,offset) in enumerate(grid):
                trials.append(dict(key,scale=scale,offset=offset,normal=den[j],numerator=num[j],
                                   depth=depth[j],error=error[j],z=depth[j]/error[j]))
            tests.append(dict(key,depth=depth[0],error=error[0],z=depth[0]/error[0]))
        if name!='full':
            continue
        estimates=[]
        for k in sorted(set(block)):
            nums=[profile(d,block!=k,False)[:2] for d in data]
            a,w=np.sum(nums,axis=0)
            estimates.append(a[0]/w[0])
            omit.append(dict(labels,skip=k,n=int((block==k).sum()),normal=w[0],numerator=a[0],depth=estimates[-1]))
        q=tests[-1]
        emp=np.std(estimates)*np.sqrt(len(estimates)-1)
        q.update(omit_min=min(estimates),omit_max=max(estimates),jackknife=emp,
                 error_floor=max(q['error'],emp),clusters=len(estimates))
    return tests,trials,terms,omit,epochs


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    root=(OUT/'smoke' if smoke else OUT)/'lead_lines'
    root.mkdir(exist_ok=True,parents=True)
    loc=OUT/'smoke/lead_dynamics' if preview else CAT
    models={r['model_id']:r for r in source(loc/'lead_orbits.csv',pins)}
    t=next(table for key,table in gaia_rvs.bundles(pins) if key==SID)
    t.sort('obs_time_rv')
    meta={v['transit_id']:v for v in source(CAT/'ca_epochs.csv.gz',pins) if v['source_id']==SID}
    assert len(meta)==len(t)==29
    use=np.array([meta[str(q)]['usable']=='True' for q in t['transit_id']])
    ids=[str(q) for q in t['transit_id'][use]]
    strict=np.array([meta[k]['clean']=='True' for k in ids])
    assert use.sum()==28 and strict.sum()==26
    times=btjd(t['obs_time_rv'][use])
    y,err=[np.ma.filled(np.ma.asarray(t[k],dtype=float),np.nan)[use] for k in ('flux','flux_error')]
    lines=defaultdict(list)
    for item in [FREE,DENSE,'strict.free.free_i','strict.dense.chord','valid.dense.mass_lo','valid.dense.mass_hi']:
        for case in CASES if item in (FREE,DENSE) else ['baseline']:
            labels=dict(source_id=SID,tic_id=TIC,model_id=item,case=case)
            records=fit(y,err,times,strict,models[item],case,labels)
            for rid,v in zip(ids,records[-1],strict=True):
                v.update(transit_id=rid)
            for which,d in zip(['tests','grid','fits','omissions','velocities'],records,strict=True):
                lines[which]+=d
            report=records[0][3]
            print(item,case,*[round(float(report[k]),6) for k in
                ('depth','error','jackknife','omit_min','omit_max')],flush=True)
    files={}
    for suffix,data in lines.items():
        path=(root if smoke else CAT)/('lead_lines_'+suffix+'.csv.gz')
        write(path,clean(data))
        files[path.name]=sha(path)
    summary={k:len(v) for k,v in lines.items()}
    dump(root/'checks.json',dict(inputs=pins,summary=summary,files=files))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
