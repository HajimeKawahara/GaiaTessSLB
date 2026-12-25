"""Light in the Gaia photocentre for the TIC 274625582 orbit.

The reference spectroscopic model traces the primary velocity. Two
centroid prescriptions illustrate what happens if a secondary spectrum
contributes. Neither prescription is a model of the RVS pipeline.
Profile the G flux fraction on a bounded interval, with and without
the selected TESS clock. Retard both orbits before flux weighting.
No priors, detection probability or companion class are inferred.
"""
import argparse
from math import sin,cos
import numpy as np
from scipy.optimize import least_squares,brentq

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import direct_orbits,dynamics,rv,lead_binary as binary
from .lead_map import SID,TIC
from .catalog import write
from .census import source

LIMIT=.06
GRID=np.linspace(0.,LIMIT,25)
SCALE=.85,1.15
CASES={'primary':(0.,1.,1.),'inflated':(0.,1.4,1.),'low_mass':(0.,1.,SCALE[0]),
       'high_mass':(0.,1.,SCALE[1]),'half':(.5,1.,1.),'centroid':(1.,1.,1.)}


def mixture(orbit,t,light):
    x,y,_,_,v=orbit.state(t,orbit.a1)
    if light==0.:
        return x,y,v
    u,w,_,_,r=orbit.state(t,orbit.a1-orbit.a)
    return x+light*(u-x),y+light*(w-y),v+light*(r-v)


class Problem(binary.Fit):
    def __init__(self,al,velocity,ref,case):
        self.alpha,self.scatter,f=CASES[case]
        super().__init__(al,velocity,float(ref['plx_bias']),f*float(ref['primary_mass']),
                         float(ref['primary_radius']))
        self.seed=np.array([float(ref[k]) for k in 'period_days center_btjd h k ci K node'.split()])
        self.free=ref['clock']=='free'
        assert self.free or (ref['clock']=='dense' and self.seed[4]==0.)
        self.index=np.arange(7) if self.free else np.array([2,3,5,6])

    def evaluate(self,z,beta,detail=False):
        model=self.unpack(z)
        lag=model.nearest()
        x,y,_=mixture(model,self.t-z[1]+lag,beta)
        s,c=self.base[:,:2].T
        axis=(sin(z[6])*s+cos(z[6])*c)*x+(cos(z[6])*s-sin(z[6])*c)*z[4]*y
        matrix=self.base.copy()
        matrix[:,4]+=axis
        matrix/=self.err[:,None]
        lx=np.linalg.lstsq(matrix,self.rhs,rcond=None)[0]
        a=(matrix@lx-self.rhs)/self.scatter
        v=mixture(model,self.tr-z[1]+lag,self.alpha*beta)[-1]
        gamma=np.average(self.yr-v,weights=self.sr**-2)
        b=(v+gamma-self.yr)/self.sr
        if not detail:
            return np.r_[a,b]
        count=len(a)+len(b)
        ratio=model.m2/(model.mass+model.m2)
        return dict(beta=beta,velocity_fraction=self.alpha*beta,al_scale=self.scatter,
                    period_days=model.p,center_btjd=z[1],h=model.h,k=model.k,ci=model.ci,
                    K=model.K,node=model.node,lag_s=lag*86400.,periastron_btjd=z[1]-lag-model.dt,
                    primary_mass=model.mass,companion_mass=model.m2,fraction=ratio,
                    angular_primary=model.a1*lx[4],angular_photo=model.a1*lx[4]*(1.-beta/ratio),
                    apparent_k=model.K*(1.-self.alpha*beta/ratio),offset_ra=lx[0],offset_dec=lx[1],
                    pmra=lx[2],pmdec=lx[3],plx=lx[4],plx_bias=self.bias,gamma=gamma,al=len(a),
                    rv=len(b),chi2_al=a@a,chi2_rv=b@b,chi2=a@a+b@b,dof=count-len(self.index)-6)

    def fit(self,beta=None):
        p,c,_,_,_,K,node=self.seed
        lo=np.array([p-.06,c-1.,-.16,-.16,-.17,18.,node-.6])[self.index]
        hi=np.array([p+.06,c+1.,.16,.16,.17,45.,node+.6])[self.index]
        initial=self.seed.copy()
        if beta is not None:
            initial[5]=K/(1.-self.alpha*beta/.38)
        guess=initial[self.index]
        if beta is None:
            guess=np.r_[guess,0.]
            lo=np.r_[lo,-LIMIT]
            hi=np.r_[hi,LIMIT]
        def full(x):
            u=self.seed.copy()
            u[self.index]=x[:len(self.index)]
            return u,float(x[-1] if beta is None else beta)
        result=least_squares(lambda x:self.evaluate(*full(x)),guess,x_scale='jac',bounds=(lo,hi),
                             ftol=1.e-10,xtol=1.e-10,max_nfev=100)
        assert result.success and not result.active_mask[:len(self.index)].any(),result.message
        rec=self.evaluate(*full(result.x),detail=True)
        if beta is None:
            rec['dof']-=1
        rec.update(evaluations=result.nfev,at_bound=bool(result.active_mask.any()))
        return rec


def scan(problem,grid):
    rows=[dict(problem.fit(float(x)),at='grid') for x in grid]
    zero=rows[0]
    # The signed extension is solely a scale residual for a primary-only
    # velocity. Do not extrapolate a physical secondary to negative flux.
    summary=dict(zero=zero['chi2'])
    if problem.alpha<1.:
        signed=dict(problem.fit(),at='signed')
        rows.append(signed)
        summary.update(signed_beta=signed['beta'],signed_chi2=signed['chi2'])
        best=signed if signed['beta']>0. else zero
        assert best['chi2']<=min(d['chi2'] for d in rows[:len(grid)])+1.e-5
    else:
        # With matching centroids, near-degeneracy can leave the minimum at
        # either boundary. Report the grid minimum without extrapolation.
        best=min(rows,key=lambda r:r['chi2'])
    ref=best['chi2']
    summary.update(best=ref,best_beta=best['beta'])
    for d in (1,4,9):
        above=[r for r in rows[:len(grid)] if r['beta']>best['beta'] and r['chi2']>=ref+d]
        if not above:
            continue
        top=above[0]
        assert all(r['chi2']>=ref+d for r in rows[:len(grid)] if r['beta']>=top['beta'])
        def value(f):
            return problem.fit(f)['chi2']-ref-d
        boundary=brentq(value,best['beta'],top['beta'],xtol=1.e-10)
        key='cross_'+str(d)
        cut=dict(problem.fit(boundary),at=key)
        assert abs(cut['chi2']-ref-d)<2.e-5
        summary[key]=boundary
        rows.append(cut)
    for r in rows:
        r['delta']=r['chi2']-ref
    return summary,rows


def jackknife(al,velocity,ref):
    seq=np.sort(np.r_[al[0],velocity[0]])
    edges=np.flatnonzero(np.diff(seq)>2.)+1
    for j,times in enumerate(np.split(seq,edges)):
        def take(series):
            keep=~np.isin(series[0],times)
            return [v[keep] if isinstance(v,np.ndarray) and len(v)==len(keep) else v for v in series]
        p=Problem(take(al),take(velocity),ref,'primary')
        yield dict(p.fit(),at='omit',block=j,first=times.min(),last=times.max())


def run(smoke,preview,short):
    assert smoke or not (preview or short)
    pins={}
    cat=OUT/'smoke/lead_dynamics' if preview else CAT
    stars=next(r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==SID)
    dynamics.FOLDER=direct_orbits.product(stars,'epoch_astrometry',False,pins)
    rv.FOLDER=direct_orbits.product(stars,'epoch_rv',False,pins)
    al=dynamics.astrometric_epochs(SID)
    *velocity,good=rv.read_velocity(SID)
    assert len(al[0])==73 and len(velocity[0])==29 and good.sum()==26
    models={r['model_id']:r for r in source(cat/'lead_orbits.csv',pins)}
    summary=[]
    results=[]
    blocks=[]
    for mask in ('valid','strict'):
        vel=velocity if mask=='valid' else [v[good] for v in velocity]
        for trial in ('free.free_i','dense.chord'):
            label=mask+'.'+trial
            ref=models[label]
            for case in CASES:
                if short and case not in ('primary','centroid'):
                    continue
                tag=dict(tic_id=TIC,source_id=SID,model_id=label,case=case)
                p=Problem(al,vel,ref,case)
                stats,group=scan(p,GRID[::4] if short else GRID)
                if case=='primary':
                    np.testing.assert_allclose(stats['zero'],float(ref['chi2']),atol=2.e-6,rtol=0.)
                    if trial.startswith('free'):
                        items=list(jackknife(al,vel,ref))
                        assert sum(73+len(vel[0])-r['al']-r['rv'] for r in items)==73+len(vel[0])
                        blocks.extend(dict(tag,**r) for r in items)
                        beta=[r['beta'] for r in items]
                        stats.update(blocks=len(items),min_omit=min(beta),max_omit=max(beta))
                results.extend(dict(tag,**r) for r in group)
                summary.append(dict(tag,**stats))
                print(label,case,*[round(stats[k],6) if k in stats else '-' for k in
                      ['signed_beta','zero','best_beta','cross_4','min_omit','max_omit']],flush=True)
    root=(OUT/'smoke' if smoke else OUT)/'lead_blend'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for key,data in [('summary',summary),('profiles',results),('blocks',blocks)]:
        path=(root if smoke else CAT)/('lead_blend_'+key+'.csv')
        write(path,clean(data))
        files[path.name]=sha(path)
    counts=dict(variants=len(summary),profiles=len(results),blocks=len(blocks))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ('smoke','preview','short'):
        cli.add_argument('--'+k,action='store_true')
    run(**vars(cli.parse_args()))
