"""Velocity, tide and conditional robust-error calculations for the panel."""
import math
import numpy as np

C=299792.458
TUNE=2.5


def normalize(values,errors,groups):
    """Use an off-pulse median by object and never down-weight by flux sign."""
    y=np.zeros_like(values,dtype=float)
    noise=np.zeros_like(y)
    columns=[]
    for code in np.unique(groups):
        ix=groups==code
        med=np.median(values[ix])
        if not med>0:
            return
        scale=1.e6/med
        y[ix]=(values[ix]-med)*scale
        sig=1.482602218505602*np.median(abs(y[ix]))
        noise[ix]=np.maximum(errors[ix]*scale,sig)
        columns.append(ix)
    return y,noise,np.column_stack(columns).astype(float)


def project(base,design,weight):
    u=np.sqrt(weight)[:,None]
    a=np.linalg.lstsq(base*u,design*u,rcond=1.e-10)[0]
    return design-base@a


def solve(t,values,err,objects,beam,tide=None,extra=None):
    """Fit common modulation plus one offset per light curve.

    Regressors use the line-of-sight velocity, with optional K95+ tide.
    Compare a conditional inverse-variance error and a day-cluster sandwich
    error with the robust weights fixed. Retain the larger of the two.
    """
    if len(t)<16 or len(np.unique(np.floor(t)))<8:
        return dict(status='sampling'),None
    data=normalize(values,err,objects)
    if not data:
        return dict(status='baseline'),None
    y,sigma,base=data
    if tide is not None:
        base=np.column_stack((base,tide/np.std(tide))) if np.std(tide)>0. else base
    if extra is not None:
        base=np.column_stack((base,extra))
    design=np.column_stack((beam,base))
    n,p=design.shape
    if p>=n-5:
        return dict(status='rank'),None
    factor=np.ones(n)
    for step in range(40):
        weight=factor/sigma**2
        u=np.sqrt(weight)
        par,_,rank,_=np.linalg.lstsq(u[:,None]*design,u*y,rcond=1.e-10)
        if rank!=p:
            return dict(status='rank'),None
        residual=y-design@par
        new=np.minimum(1.,TUNE/np.maximum(abs(residual/sigma),1.e-6))
        if np.max(abs(new-factor))<1.e-7:
            break
        factor=new
    xr,yr=project(base,np.column_stack((beam,y)),weight).T
    precision=weight*xr*xr
    total=precision.sum()
    if total<=1.e-12:
        return dict(status='rank'),None
    influence=weight*xr*residual/total
    groups,index=np.unique(np.floor(t).astype(int),return_inverse=True)
    sums=np.bincount(index,weights=influence)
    m=len(groups)
    cluster=np.linalg.norm(sums)*math.sqrt(m/(m-1.)*(n-1.)/(n-p))
    formal=total**-.5
    scale=max(formal,cluster)
    np.testing.assert_allclose((xr*yr*weight).sum()/total,par[0],atol=1.e-6)
    info=dict(status='measured',n=n,blocks=m,parameters=p,iterations=step+1,
              median_error=np.median(sigma),downweighted=np.sum(factor<.999),max_day=max(abs(sums)),
              clipped_ratio=np.sum(residual**2*weight)/(n-p),
              beta=par[0],formal=formal,cluster=cluster,uncertainty=scale,snr=par[0]/scale)
    if tide is not None and np.std(tide)>0.:
        info['tidal_ppm']=par[len(np.unique(objects))+1]/np.std(tide)
    return info,dict(sigma=sigma,residual=residual,xr=xr,yr=yr,weight=weight,beam=beam,y=y)
