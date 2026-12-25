"""Linear image estimates for a fixed continuous-time template.

Apply the entire temporal precision to all the pixels, then multiply
by sparse integrated profiles. The same nuisance fit, cadence weights
and covariance are applied at every source location. Spatial alternatives
keep the temporal operation fixed. Injection tests use the fixed filters.
"""
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from . import lens_curve as lc
from .difference_map import robust
from .chord_test import chord


def operator(curve,grid,t,images):
    p=curve.t
    chol,_=lc.precision(p,curve.tau,curve.ratio)
    v=lc.apply(chol,curve.ratio,images)
    v-=curve.a@(curve.inv@(curve.a.T@images))
    mid=np.r_[t,grid.center]
    half=.5*(grid.width+curve.cad)
    i,j=np.searchsorted(p,mid-half),np.searchsorted(p,mid+half)
    ptr=np.r_[0,np.cumsum(j-i)]
    slots=np.arange(ptr[-1])+np.repeat(i-ptr[:-1],j-i)
    weights=chord(p[slots],np.repeat(mid,j-i),grid.width,curve.cad,grid.mu)
    shapes=csr_matrix((weights,slots,ptr),shape=(len(mid),len(p)))
    height,formal,coverage,ok=lc.parts(curve,[t],grid.width,grid.mu)[0]
    assert ok
    norm=np.r_[formal,grid.formal]
    amplitude=(shapes@v)*((norm/curve.white)**2)[:,None]
    return amplitude,norm,np.r_[height,grid.raw]


def flat(a):
    y,x=np.indices(a.shape).reshape(2,-1)
    cols=np.column_stack([np.ones(len(x)),x-np.mean(x),y-np.mean(y)])
    u,_=np.linalg.qr(cols/a.noise[:,None])
    return (np.eye(len(y))-u@u.T)/a.noise[None,:]


def regularized(data,project,keep,shrink):
    # Estimate the second moment at off-epoch positions, cap the
    # leverage of extreme visits and shrink toward a diagonal matrix.
    x=data[keep]@project.T
    x-=np.median(x,axis=0)
    norms=np.linalg.norm(x,axis=1)
    x*=np.minimum(1.,2.5*np.median(norms)/np.maximum(1.e-15,norms))[:,None]
    sample=x.T@x/len(x)
    floor=np.trace(sample)/len(sample)
    u,h=np.linalg.eigh((1.-shrink)*sample+shrink*floor*np.eye(len(sample)))
    return (h.T@project)/np.sqrt(u[:,None])


def calibrate(data,formal,profiles,level,project,keep,baseline=None,local=False):
    # The nominal errors are in ppm at the target using the search
    # projection. Recalibrate the alternative projections at the target.
    v=profiles@project.T
    norm=np.linalg.norm(v[0])
    d=(data@project.T)*(1.e6/(level*norm*formal))[:,None]
    projected=d@(v[0]/norm)
    comparison=keep if local else np.arange(1,len(projected))
    scale=max(1.,float(robust(projected[comparison])))
    if baseline is not None:
        assert np.allclose(projected*formal,baseline,atol=1.e-5,rtol=1.e-7)
    d/=scale
    h=v/(norm*formal[0]*scale)
    score=d@h.T
    center=np.median(score[comparison],axis=0)
    pick=np.r_[0,keep]
    info=SimpleNamespace(h=h,d=d[pick],numerator=score[pick]-center,
                         denominator=np.sum(h*h,axis=1),expected=h@h[:3].T,
                         k=pick,scale=scale)
    return info


def terms(info):
    norm=info.denominator[0]
    y=info.numerator[0,0]/norm
    e=1./np.sqrt(norm)
    return dict(ppm=y,error=e,z=y/e,scatter=info.scale,off=len(info.k)-1)
