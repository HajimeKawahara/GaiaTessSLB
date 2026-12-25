"""Gaia fit sensitivity to removal of each visibility period.

The selected clock and the local OpenOrbit period range already use these
stars' data. This is a stress test of the ephemerides, conditional on the
catalogue solutions. It does not repeat the OpenOrbit jackknife, calibrate
a detection probability, fit RV data or select another photometric clock.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares,minimize

from . import CAT,OUT,FITS,dump,load,sha,rv,dynamics,pair_data,pulse_input,wd_follow,direct_orbits
from .catalog import write
from .census import source,BATCH
from .epoch_checks import pin
from .roster import BATCHES

GAP=4.
MAX_E=.985


def panel(pins):
    reads=lambda name:source(CAT/name,pins)
    rows=[]
    def add(fam,r,key,cycles,route='direct',width='duration_days'):
        nos=sorted(set(map(int,cycles)))
        assert len(nos)>0 and len(nos)==int(r.get('n_epochs',len(nos)))
        entry=dict(source_id=r['source_id'],tic_id=r['tic_id'],family=fam,test_id=key,route=route,
                   period_days=float(r['period_days']),center_btjd=float(r['center_btjd']),
                   duration_days=float(r[width]),cycles=' '.join(map(str,nos)),epochs=len(nos))
        rows.append(entry)

    lookup={q['test_id']:q for t in ('pulse','pair') for q in reads(t+'_panel.csv')}
    links={q['clock']:q['panel'] for q in reads('rise_detector_links.csv.gz')}
    for k,grp in links.items():
        r=lookup[k]
        assert r['primary']==r['no_nss_solution']=='True' and r['sign']=='1'
        add('rise',r,k,r['cycles'].split(),r.get('route',grp))

    wd={q['source_id']:q['route'] for q in wd_follow.sample(pins)}
    choices={r['test_id'] for r in reads('held_aperture_tests.csv.gz') if r['product']=='small'}
    for r in reads('held_location_clocks.csv.gz'):
        if r['test_id'] in choices:
            assert r['sign']=='1'
            choices.remove(r['test_id'])
            add('held',r,r['test_id'],r['cycles'].split(),wd.get(r['source_id'],'opportunity'))
    assert not choices

    m='valid.dense.chord'
    lead=next(r for r in reads('lead_orbits.csv') if r['model_id']==m)
    seq=[v['cycle'] for v in reads('lead_orbit_visits.csv') if v['model_id']==m and v['status']=='measured']
    add('detail',lead,m,seq,width='width')
    stack=next(r for r in reads('direct_clocks.csv') if r['tic_id']=='382302753')
    add('detail',stack,stack['test_id'],stack['cycles'].split())
    visits=[r for r in reads('long_visits.csv') if r['tic_id']=='232617745' and r['mode']=='central']
    assert len(visits)==3 and len({(v['period_days'],v['center_btjd']) for v in visits})==1
    add('detail',visits[0],visits[0]['event_id'],[v['cycle'] for v in visits],width='width')
    assert Counter(r['family'] for r in rows)==dict(detail=3,held=17,rise=19)
    assert len(rows)==len({r['test_id'] for r in rows})==len({r['source_id'] for r in rows})
    return rows


def inputs(pins):
    pin(pins,FITS)
    jobs=[]
    table=panel(pins)
    ids={r['source_id'] for r in table}
    census={s['source_id']:s for s in source(CAT/'census.csv.gz',pins) if s['source_id'] in ids}
    for q in table:
        sid=q['source_id']
        s=dict(census[sid],route=q['route'])
        assert s['tic_id']==q['tic_id']
        if q['route']=='direct':
            folder=direct_orbits.product(s,'epoch_astrometry',False,pins)
        elif q['route']=='pair':
            folder=pair_data.product(s,'epoch_astrometry',False,pins)
        else:
            folder=wd_follow.product(s,'epoch_astrometry',False,pins)
        base=BATCHES[s['sample']] if s['sample'] in BATCHES else BATCH[s['sample']][1]
        path=base/'targets'/(sid+'.json')
        pin(pins,path)
        star=load(path)['match']
        assert star['source_id']==sid
        q.update(control_tic=s['control_tic'],flag_bits=int(s['flag_bits']),sample=s['sample'],
                 no_nss_solution=s['no_nss_solution']=='True',catalogue_days=float(s['period_days']),
                 catalogue_error=float(s['period_error_days']))
        jobs.append((q,rv.starts(star,[])[-2],folder))
    return jobs


def groups(time,gap=GAP):
    order=np.argsort(time,kind='stable')
    index=np.empty(len(time),int)
    index[order]=np.r_[0,np.cumsum(np.diff(time[order])>=gap)]
    return index


def linear(x,y,err,train):
    a=x/err[:,None]
    b=y/err
    coeff,_,rank,sv=np.linalg.lstsq(a[train],b[train],rcond=None)
    residual=a@coeff-b
    return coeff,residual,int(rank),sv[0]/max(sv[-1],1.e-100)


def orbit_design(t,base,p,e,tp):
    x,y=dynamics.axes(t,p,e,0.,tp)
    sky=base[:,:2]
    return np.column_stack([base,sky*x[:,None],sky*y[:,None]])


def orientation(coeff):
    """Return the projected scale, |cos i|, and argument modulo pi."""
    matrix=coeff[5:].reshape(2,2).T
    _,values,vt=np.linalg.svd(matrix)
    return values[0],values[1]/max(values[0],1.e-30),np.arctan2(-vt[0,1],vt[0,0])%np.pi


def offsets(times,p,e,tp,omega):
    curves=[rv.wrap(times-tp-rv.fore(p,e,omega+a),p) for a in (0,np.pi)]
    return min(curves,key=lambda q:np.max(abs(q)))


def problem(r,start,data):
    t,y,err,base,_=data
    p,c,w=[r[k] for k in ['period_days','center_btjd','duration_days']]
    t0=float(np.median(t))
    centre=c+round((t0-c)/p)*p
    times=c+p*np.asarray(list(map(int,r['cycles'].split())))
    p0=start['p']
    radius=min(.25*p0,max(6*start['dp'],.0005*p0,1.1*abs(p-p0)))
    def matrix(kind,z):
        if kind=='line':
            return base,()
        if kind=='fixed':
            e,omega=z
            tp=centre-rv.fore(p,e,omega)
            return dynamics.apparent(t,base,p,e,omega,tp,0.),(p,e,tp,omega)
        pp,e,phase=z
        tp=t0+pp*phase
        return orbit_design(t,base,pp,e,tp),(pp,e,tp)
    def values(kind,z,train,details=False):
        x,params=matrix(kind,z)
        coeff,res,rank,cond=linear(x,y,err,train)
        if not details:
            return res[train]
        record=dict(model=kind,train_chi2=res[train]@res[train],held_chi2=res[~train]@res[~train],
                    rank=rank,columns=x.shape[1],condition=cond,parallax=coeff[4])
        if params:
            pp,e,tp=params[:3]
            if kind=='fixed':
                axis,ci,omega=np.hypot(*coeff[5:]),0.,params[3]
            else:
                axis,ci,omega=orientation(coeff)
            phase=offsets(times,pp,e,tp,omega)
            record.update(period=pp,tp=tp,e=e,omega=omega,axis=axis,abs_cos_i=ci,
                          first=phase[0],last=phase[-1],worst=max(abs(phase)),widths=max(abs(phase))/w)
        return record,res
    def fit(kind,train,seeds,low,high):
        low,high=np.asarray(low),np.asarray(high)
        outputs=[]
        for guess in seeds:
            initial=np.clip(guess,low+1.e-8,high-1.e-8)
            result=least_squares(lambda z:values(kind,z,train),initial,x_scale='jac',
                                 bounds=(low,high),max_nfev=350)
            outputs.append(result)
        best=min(outputs,key=lambda f:f.cost)
        final=best.x
        ok=best.success
        # A very eccentric solution can run along an almost flat valley.
        # Refine only stalled optima, with a bounded simplex on local scales.
        if not ok:
            def cost(q):
                z=values(kind,q,train)
                return z@z
            scale=np.maximum(.0005*(high-low),1.e-6)
            simplex=np.vstack([final,final+np.diag(np.where(final+scale<=high,scale,-scale))])
            second=minimize(cost,final,method='Nelder-Mead',bounds=list(zip(low,high)),
                            options=dict(maxiter=2500,initial_simplex=simplex,xatol=1.e-9,fatol=1.e-8))
            if second.fun<=2*best.cost+1.e-8:
                final=second.x
                ok=second.success
        edge=np.minimum(high-final,final-low)/(high-low)
        entry,res=values(kind,final,train,True)
        entry.update(converged=bool(ok),on_bound=bool(min(edge)<1.e-6),refined=not best.success)
        return entry,res
    def evaluate(train):
        ref,ref_res=values('line',[],train,True)
        ref.update(converged=True,on_bound=False,refined=False)
        e,w=start['e'],start['omega']
        angles=[w%(2*np.pi),(w+np.pi)%(2*np.pi),0.,np.pi/2,np.pi,1.5*np.pi]
        fixed,locked=fit('fixed',train,[[e,u] for u in angles],[1.e-7,-6*np.pi],[MAX_E,6*np.pi])
        phase=rv.wrap(start['tp']-t0,p0)/p0
        points=[[p0,e,phase],[p0,.05,phase],[p0,e,phase+.25],[p0,e,phase-.25],
                [p,fixed['e'],rv.wrap(fixed['tp']-t0,p)/p]]
        free,orbit=fit('free',train,points,[p0-radius,1.e-7,-1.3],[p0+radius,MAX_E,1.3])
        for entry in [free,fixed]:
            entry['outside']=abs(p-p0)>radius
        assert free['outside'] or free['train_chi2']<=fixed['train_chi2']+1.e-4
        return [(ref,ref_res),(free,orbit),(fixed,locked)]
    return evaluate


def compare(r,start,data):
    t,y,err,base,n=data
    grp=groups(t)
    labels=np.unique(grp)
    info=dict(r,transits=len(t),ccds=n,groups=len(labels),largest=int(np.bincount(grp).max()))
    if min(len(t)-np.bincount(grp))<15:
        return dict(info,status='insufficient retained transits'),[],[]
    solve=problem(r,start,data)
    predicted=[]
    detail=[]
    global_fits=solve(np.ones(len(t),bool))
    for k,(fit,_) in enumerate(global_fits):
        detail.append(dict(source_id=r['source_id'],tic_id=r['tic_id'],test_id=r['test_id'],
                           omit=-1,held=0,**fit))
        name=fit['model']
        for v in ['train_chi2','period','e','axis','parallax','abs_cos_i','worst','widths','outside']:
            if v in fit:
                info[name+'_'+v]=fit[v]
    for i in labels:
        use=grp!=i
        fits=solve(use)
        for f,res in fits:
            detail.append(dict(source_id=r['source_id'],tic_id=r['tic_id'],test_id=r['test_id'],
                               omit=int(i),held=int(sum(~use)),**f))
        for j in np.where(~use)[0]:
            z=dict(source_id=r['source_id'],tic_id=r['tic_id'],test_id=r['test_id'],group=int(i),
                   index=int(j),btjd=t[j],al=y[j],sigma=err[j])
            for (f,a),(_,b) in zip(fits,global_fits):
                name=f['model']
                z[name+'_in']=b[j]
                z[name+'_out']=a[j]
                z[name+'_prediction']=y[j]+err[j]*a[j]
            predicted.append(z)
    for kind in ['line','free','fixed']:
        a=[row for row in detail if row['model']==kind and row['omit']>=0]
        base=np.array([row['held_chi2'] for row in detail if row['model']=='line' and row['omit']>=0])
        chi=np.array([row['held_chi2'] for row in a])
        info[kind+'_held']=chi.sum()
        info[kind+'_improved']=int(sum(chi<base))
        info[kind+'_gain']=sum(base-chi)
        info[kind+'_gain_drop1']=sum(base-chi)-max(base-chi)
        if kind=='line':
            continue
        for key in ('period','axis','parallax','e','abs_cos_i'):
            field=[row[key] for row in a]
            info[kind+'_'+key+'_lo']=min(field)
            info[kind+'_'+key+'_hi']=max(field)
        info[kind+'_within']=sum(float(row['widths'])<.5 for row in a)
        info[kind+'_p90_widths']=np.percentile([row['widths'] for row in a],90)
    nos=list(map(int,r['cycles'].split()))
    span=max(nos)-min(nos)
    info.update(span=span,drift_widths=span*(info['free_period_hi']-info['free_period_lo'])/r['duration_days'],
                refined=sum(row['refined'] for row in detail))
    info.update(status='measured',delta=info['fixed_train_chi2']-info['free_train_chi2'],
                held_delta=info['fixed_held']-info['free_held'],
                convergence_failures=sum(not row['converged'] for row in detail),
                bound_hits=sum(row['on_bound'] for row in detail),
                rank_failures=sum(row['rank']!=row['columns'] for row in detail))
    return info,detail,predicted


def run_case(task):
    r,start,folder=task
    if folder is None:
        return dict(r,status='absent'),[],[]
    with patch.object(dynamics,'FOLDER',folder):
        return compare(r,start,dynamics.astrometric_epochs(r['source_id']))


def run(smoke,limit,workers):
    assert smoke or not limit
    dest=(OUT/'smoke' if smoke else OUT)/'sky_stability'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=inputs(pins)
    priority='56033923 274625582 441804342 140968070 382302753 232617745 272090787 382044802 52869343 63082902'.split()
    jobs.sort(key=lambda job:priority.index(job[0]['tic_id']) if job[0]['tic_id'] in priority else 100)
    out,folds,al=[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for r,d,a in pool.map(run_case,jobs[:limit]):
            out.append(r)
            folds.extend(d)
            al.extend(a)
            print(len(out),r['tic_id'],r['status'],r.get('groups'),*[round(r[k],3) for k in
                  ['line_held','free_held','fixed_held','delta','free_within','free_p90_widths',
                   'convergence_failures','bound_hits','rank_failures'] if k in r],flush=True)
    files={}
    for name,rows in [('sky_stability.csv',out),('sky_folds.csv.gz',folds),('sky_predictions.csv.gz',al)]:
        path=(dest if smoke else CAT)/name
        write(path,rows)
        files[name]=sha(path)
    summary=dict(stars=len(out),status=Counter(r['status'] for r in out),predictions=len(al),fits=len(folds),
                 invalid=sum(bool(r.get('convergence_failures') or r.get('rank_failures')) for r in out))
    dump(dest/'checks.json',dict(summary=summary,inputs=pins,files=files))
    print(summary,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))
