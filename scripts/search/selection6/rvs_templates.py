"""Compare orbital motion in Gaia RVS pixels using empirical stellar templates.

Use three high signal-to-noise stars with a free Gaia velocity orbit.
Never use a target as its own template. Evaluate the three fixed waveforms
from ca_orbits and two additional shared solutions for TIC 274625582.
Give the systemic velocity the same search range on either node. A second
measurement masks all three calcium line regions. Fit each transit's smooth
continuum on the original bins. The same Gaia measurements may enter the
velocity solution and both spectral analyses. The resampling measures
leverage, not independent detection significance.
"""
import argparse
from collections import defaultdict

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d

from . import CAT,OUT,dump,sha
from . import ca_panel,gaia_rvs,lead_lines,rvs_score as ca
from .census import source
from .catalog import write
from .gaia_light import btjd

TEMPLATES=('272090787','382044802','274625582')
TARGETS=TEMPLATES+('52869343','63082902','382302753','232617745','425703690')
SEED=226509
N=2047
LAM=ca.LAM
V=np.arange(-440.,441.)
GUARD=1.05


def inputs(pins):
    models=defaultdict(list)
    for q in source(CAT/'ca_orbits.csv.gz',pins):
        tic=q['tic_id']
        if tic in TARGETS:
            if q['mode']=='central' and q['control_tic'] and not q['origin'].endswith('_coherent'):
                continue
            models[tic].append(q)
    assert set(models)==set(TARGETS)
    for tic,rs in models.items():
        assert [q['mode'] for q in rs]==['catalog','free','central']
        assert all(q['status']=='measured' for q in rs)
    for q in source(CAT/'lead_orbits.csv',pins):
        if q['model_id'] in ('valid.free.free_i','valid.dense.chord'):
            models['274625582'].append(dict(q,mode='physical',model=q['model_id'],expected_k=q['K']))
    epochs=defaultdict(list)
    for q in source(CAT/'ca_epochs.csv.gz',pins):
        if q['tic_id'] in TARGETS and q['usable']=='True':
            epochs[q['source_id']].append(q)
    data={}
    for sid,t in gaia_rvs.bundles(pins):
        if sid not in epochs:
            continue
        rs=epochs[sid]
        tic=rs[0]['tic_id']
        idx={str(r['transit_id']):i for i,r in enumerate(t)}
        assert len(idx)==len(t)
        use=t[[idx[q['transit_id']] for q in rs]]
        times=btjd(use['obs_time_rv'])
        assert np.all(np.diff(times)>0.) and len(times)==int(models[tic][0]['used'])
        assert np.allclose(times,[float(q['btjd']) for q in rs],atol=1.e-8,rtol=0.)
        f,e=[np.ma.filled(np.ma.asarray(use[k],float),np.nan) for k in ('flux','flux_error')]
        sig=np.nanmedian(np.where(e>0,e,np.nan),axis=1)
        assert np.all(np.isfinite(sig)&(sig>0))
        ok=np.isfinite(f+e)&(e>0)&(abs(f-1.)<=np.maximum(1.1,7.*sig)[:,None])
        clean=np.array([r['clean']=='True' for r in rs])
        data[tic]=(times,f,sig,ok,clean,rs)
    assert set(data)==set(TARGETS)
    return models,data


def shift(v):
    return np.sqrt((ca.C+v)/(ca.C-v))


def library(model,data):
    t,f,sig,ok,strict,_=data
    velocity=float(model['gamma'])+float(model['velocity_k'])*ca_panel.waveform(model,t)
    assert np.sum(strict)>=24 and np.median(sig[strict])<.08
    rest=[]
    for j in np.flatnonzero(strict):
        take=ok[j]
        x=LAM[take]/shift(velocity[j])
        rest.append(np.interp(LAM,x,1.-f[j,take]))
    rest=np.asarray(rest)
    mu=np.median(rest,axis=0)
    w=np.where(abs(rest-mu)<5.*sig[strict,None],1./sig[strict,None]**2,0.)
    assert np.all(w.sum(0)>0.)
    stack=(rest*w).sum(0)/w.sum(0)
    values=gaussian_filter1d(stack,.65)
    return stack,values,w


def regions(without_ca):
    included=((LAM>847.60)&(LAM<860.85))|((LAM>863.25)&(LAM<868.4))
    if without_ca:
        included&=np.min(abs(LAM[:,None]-ca.TRIPLET),axis=1)>GUARD
    for a,b in ((847.,852.2),(852.2,861.1),(863.,869.)):
        keep=(LAM>=a)&(LAM<b)&included
        x=LAM[keep]
        u=(x-np.mean(x))/np.ptp(x)
        yield keep,np.column_stack((u**0,u,u*u))


def normal(template,data,without_ca):
    t,f,sig,usable,_,_=data
    result=np.zeros((2,len(t),len(V)))
    curve=CubicSpline(LAM,template,extrapolate=False)
    for keep,b in regions(without_ca):
        x=LAM[keep]
        bank=curve(x[None,:]/shift(V[:,None]))
        assert np.isfinite(bank).all()
        y=1.-f[:,keep]
        valid=usable[:,keep]
        w=valid/sig[:,None]**2
        w[valid.sum(axis=1)<.80*len(x)]=0.
        inv=np.linalg.pinv(np.einsum('ij,ki,il->kjl',b,w,b),hermitian=True)
        wy=np.where(valid,y*w,0.)
        fit=np.einsum('ijk,ik->ij',inv,wy@b)
        result[0]+=(wy-w*(fit@b.T))@bank.T
        coeff=np.stack([(w*u)@bank.T for u in b.T],axis=1)
        result[1]+=w@(bank**2).T-(coeff*(inv@coeff)).sum(axis=1)
    assert np.isfinite(result).all() and np.all(result[1]>0.)
    return result


def evaluate(ab,v):
    assert np.max(np.abs(v))<V[-1]
    k=np.floor(v).astype(int)
    h=(v-k)[None,...]
    start=int(V[0])
    j=np.arange(ab.shape[1])
    left=ab[:,j,k-start]
    return left+h*(ab[:,j,k-start+1]-left)


def best(ab,curve,ks,g):
    scores=np.empty((len(ks),len(g)))
    for j in range(0,len(ks),16):
        v=ks[j:j+16,None,None]*curve+g[None,:,None]
        scores[j:j+16]=ca.strength(evaluate(ab,v).sum(-1))
    idx=np.argmax(scores,axis=1)
    return g[idx],scores[np.arange(len(idx)),idx]


def profile(ab,t,curve,k,offset,trials,seed):
    gamma=np.arange(round(offset)-170.,round(offset)+171.,1.)
    limits=np.unique(np.r_[np.arange(-130.,131.),k,-k])
    g,z=best(ab,curve,limits,gamma)
    j=np.argmax(z)
    result=dict(free_k=limits[j],free_gamma=g[j],free_z=z[j],boundary=abs(limits[j])>=130 or g[j] in (gamma[0],gamma[-1]))
    specs={}
    for name,u in [('predicted',k),('reverse',-k),('constant',0.)]:
        j=int(np.where(limits==u)[0][0])
        result.update({name+'_gamma':g[j],name+'_z':z[j],name+'_edge':g[j] in (gamma[0],gamma[-1])})
        specs[name]=evaluate(ab,g[j]+u*curve)
        assert abs(ca.strength(specs[name].sum(-1))-z[j])<1.e-7
        result[name+'_scale']=specs[name][0].sum()/specs[name][1].sum()
    groups=ca.groups(t)
    count=int(groups.max()+1)
    # Refit the systemic velocity separately in every resampled data set.
    weights=np.vstack((ca.block_weights(t,trials,seed),
                       (np.arange(count)[:,None]!=groups).astype(float)))
    fixed={}
    for key,u in [('predicted',k),('reverse',-k),('constant',0.)]:
        y=evaluate(ab,gamma[:,None]+u*curve)
        values=ca.strength(y@weights.T)
        fixed[key]=values.max(0)
    delta=fixed['predicted']-fixed['reverse']
    result.update(trials=trials,blocks=count,above_reverse=int(sum(delta[:trials]>0)),
                  above_zero=int(sum(fixed['predicted'][:trials]>fixed['constant'][:trials])),
                  omit_above=int(sum(delta[trials:]>0)),omit_min=delta[trials:].min(),
                  omit_max=delta[trials:].max())
    return result,specs,zip(limits,g,z)


def run(smoke,trials):
    assert smoke or trials==N
    pins={}
    models,data=inputs(pins)
    lib={}
    templates=[]
    details=[]
    curves=[]
    cases=[]
    for ref in TEMPLATES:
        free=models[ref][1]
        stack,values,weights=library(free,data[ref])
        lib[ref]=values
        for i,x in enumerate(LAM):
            templates.append(dict(tic_id=ref,source_id=free['source_id'],model=free['model'],
                         bin=i,wave=x,absorption=stack[i],smooth=values[i],retained=np.sum(weights[:,i]>0.)))
    for tic in TARGETS:
        t,_,_,_,strict,epochs=data[tic]
        meta=models[tic][0]
        seed=SEED+int(tic)
        for ref in lib:
            if ref==tic:
                continue
            for band in ('full','outside_ca'):
                ab=normal(lib[ref],data[tic],band=='outside_ca')
                for model in models[tic]:
                    key=model['model']
                    k=float(model['expected_k'])
                    if model['mode']=='physical':
                        v,_,g=lead_lines.velocities(model,t)
                        curve=(v-g)/k
                    else:
                        curve=ca_panel.waveform(model,t)
                    for name,keep in [('all',np.ones(len(t),bool)),('clean',strict)]:
                        labels=dict(tic_id=tic,source_id=meta['source_id'],control_tic=meta['control_tic'],
                                    no_nss_solution=meta['no_nss_solution'],reference=ref,band=band,mask=name,
                                    model=key,mode=model['mode'],expected_k=k)
                        out,visits,profile_k=profile(ab[:,keep],t[keep],curve[keep],k,float(meta['catalog_rv']),trials,seed)
                        cases.append(dict(labels,n=int(keep.sum()),**out))
                        for i,j in enumerate(np.flatnonzero(keep)):
                            r=dict(labels,transit_id=epochs[j]['transit_id'],btjd=t[j],velocity=k*curve[j])
                            for tag in visits:
                                r.update({tag+'_num':visits[tag][0,i],tag+'_den':visits[tag][1,i]})
                            details.append(r)
                        for u,g,z in profile_k:
                            curves.append(dict(labels,k=u,gamma=g,score=z))
        print('Templates',tic,len(cases),flush=True)
    root=(OUT/'smoke' if smoke else OUT)/'rvs_templates'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for suffix,records in [('templates',templates),('profiles',cases),('transits',details),('curves',curves)]:
        path=(root if smoke else CAT)/('rvs_'+suffix+'.csv.gz')
        write(path,records)
        files[path.name]=sha(path)
    stats=dict(stars=len(data),templates=len(lib),cases=len(cases),records=len(details),
               curve_rows=len(curves),trials=trials,seed=SEED)
    dump(root/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=N)
    run(**vars(cli.parse_args()))
