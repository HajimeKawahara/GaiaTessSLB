"""Conditional Gaia along-scan tests for scanning-pattern aliases.

Astrometric positions already span the first scan-angle harmonic. A
projection changing sign under reversal can also include higher odd
harmonics. Test the third and fifth as nuisance terms. Also try an
unrestricted circular half-year motion. These are sensitivity tests,
not calibrated false-positive rates. See Holl et al. (2023),
https://arxiv.org/abs/2212.11971 for the general alias mechanism.
"""
from types import SimpleNamespace

import numpy as np
from . import dynamics as dyn

HALF_YEAR=365.25/2.
GAP=2.


def matrices(t,base):
    angle=np.arctan2(base[:,0],base[:,1])
    assert np.allclose(np.sin(angle),base[:,0]) and np.allclose(np.cos(angle),base[:,1])
    harmonics=np.column_stack([f(k*angle) for k in (3,5) for f in (np.sin,np.cos)])
    year=t*2.*np.pi/HALF_YEAR
    annual=np.column_stack([base[:,j]*f(year) for f in (np.cos,np.sin) for j in (0,1)])
    return angle,{'base':base,'third':np.c_[base,harmonics[:,:2]],
                  'odd':np.c_[base,harmonics],'half_year':np.c_[base,annual]}


def grouping(t):
    ind=np.argsort(t)
    blocks=np.r_[0,np.cumsum(np.diff(t[ind])>GAP)]
    result=np.zeros(len(t),dtype=int)
    result[ind]=blocks
    return result


def regress(A,b):
    x,_,rank,s=np.linalg.lstsq(A,b,rcond=1.e-10)
    err=b-A@x
    return SimpleNamespace(x=x,residual=err,chi2=err@err,full=rank==A.shape[1],rank=rank)


def trial(X,orbit,y,sigma,blocks,details):
    Z=np.c_[X,orbit]
    A=X/sigma[:,None]
    B=Z/sigma[:,None]
    v=y/sigma
    before=regress(A,v)
    after=regress(B,v)
    gain=before.chi2-after.chi2
    assert gain>=-1.e-5
    axis=np.linalg.norm(after.x[-2:])
    # Fraction of the fitted AL modulation orthogonal to the nuisance basis.
    signal=B[:,-2:]@after.x[-2:]
    full=signal@signal
    if full>0:
        fraction=regress(A,signal).chi2/full
        assert np.isclose(gain,full*fraction,rtol=1.e-5,atol=1.e-5)
    else:
        fraction=0.
    result=dict(transits=len(y),rank=before.rank,full_rank=before.full and after.full,
                blocks=1+blocks.max(),nuisance_chi2=before.chi2,plus_orbit_chi2=after.chi2,
                orbit_gain=gain,px=after.x[4],axis_mas=axis,identifiable=fraction)
    out=[]
    fits=[]
    visited=0
    for j in range(1+blocks.max()):
        skip=blocks==j
        if len(y)-skip.sum()<B.shape[1]+2:
            continue
        left=regress(A[~skip],v[~skip])
        right=regress(B[~skip],v[~skip])
        if not (left.full and right.full):
            continue
        a=v[skip]-A[skip]@left.x
        b=v[skip]-B[skip]@right.x
        fits.append([a@a,b@b,np.linalg.norm(right.x[-2:]),left.chi2-right.chi2])
        visited+=int(skip.sum())
        if details:
            for i,r,u in zip(np.flatnonzero(skip),a,b,strict=True):
                out.append(dict(index=i,group=j,resid_before=before.residual[i]*sigma[i],
                    orbital_part=signal[i]*sigma[i],resid_after=after.residual[i]*sigma[i],
                    test_before=r*sigma[i],test_after=u*sigma[i]))
    result.update(tested=visited,omissions=len(fits))
    if fits:
        a,b,k,g=np.asarray(fits).T
        result.update(held_gain=(a-b).sum(),held_improve=sum(a>b),held_nuisance=a.sum(),
                      held_orbit=b.sum(),axis_min=k.min(),axis_max=k.max(),train_min=g.min())
    return result,out


def parameters(d):
    if 'theta' in d:
        p,k,e,w,t0,gamma=d['theta']
        ci=np.cos(np.radians(d['i_deg']))
        chi=d['astrometry_chi2']
    elif 'period' in d:
        p,e,w,t0,ci,chi=[d[k] for k in ('period','eccentricity','omega','tp','cos_i','al_chi2')]
    else:
        p,e,w,t0,ci,chi=[d[k] for k in ('p','e','omega','tp','ci','chi2')]
    return dict(period=p,e=e,omega=w,tp=t0,ci=ci,chi2=chi)


def test(al,record):
    t,y,err,X,n_ccd=al
    main=(record['joint']['valid'] if 'joint' in record else record['gaia'])['fits']
    constrained=record.get('fixed_clock',main)
    center=constrained.get('edge_on') or constrained['central']
    angle,models=matrices(t,X)
    blocks=grouping(t)
    for name,source in [('free',main['free']),('central',center)]:
        model=parameters(source)
        orbit=dyn.apparent(t,X,*[model[k] for k in ('period','e','omega','tp','ci')])[:,-2:]
        for kind,nuisance in models.items():
            q,obs=trial(nuisance,orbit,y,err,blocks,kind in ('base','odd') and name=='central')
            if kind=='base':
                assert np.isclose(q['plus_orbit_chi2'],model['chi2'],rtol=1.e-5,atol=1.e-4)
                assert np.isclose(q['axis_mas'],source['axis_mas'],rtol=1.e-4,atol=1.e-6)
            q.update(model,nuisance=kind,clock=name,converged=source['converged'])
            for r in obs:
                i=r['index']
                r.update(nuisance=kind,btjd=t[i],angle=np.degrees(angle[i]),sigma=err[i])
            yield q,obs
