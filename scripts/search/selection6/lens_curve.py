"""Matched-filter statistics for unevenly sampled TESS detector series.

Use the sum of white and exponential noise. The latter is a sampled
stationary Ornstein-Uhlenbeck process. Its Markov precision is tridiagonal.
A banded factorization gives the covariance solve. A short recurrence
evaluates the projected precision of an exposure-integrated pulse for
thousands of trial times without making a dense covariance matrix.
"""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky_banded,cho_solve_banded
from scipy.sparse import csr_matrix
from scripts.pixels.tic52869343 import mad
from .chord_test import chord,U

RATIOS=(.05,.125,.32,.8,2.,5.,13.,32.)
TIMES=(.03,.1,.4,1.6,5.)
MAX_PIECE=512


def precision(t,tau,ratio):
    """Factor Q + ratio^2 I for the OU precision Q."""
    assert np.all(np.diff(t)>0.)
    if ratio==0.:
        return None,0.
    a=np.diff(t)/tau
    phi=np.exp(-a)
    var=-np.expm1(-2.*a)
    ab=np.zeros((2,len(t)))
    ab[0]=np.r_[1.,1./var]+ratio**2
    ab[0,:-1]+=phi**2/var
    ab[1,:-1]=-phi/var
    chol=cholesky_banded(ab,lower=True,check_finite=False)
    return chol,2.*np.log(chol[0]).sum()+np.log(var).sum()


def apply(chol,ratio,data):
    if chol is None:
        return data
    return data-ratio**2*cho_solve_banded((chol,True),data,check_finite=False)


def reverse(chol,n):
    """Return the diagonal and backwards coefficients of the inverse."""
    var=np.zeros(n)
    coef=np.zeros(n)
    if chol is not None:
        coef[:-1]=-chol[1,:-1]/chol[0,:-1]
        var=chol[0]**-2
        for k in range(n-2,-1,-1):
            var[k]+=coef[k]**2*var[k+1]
    return var,coef


def basis(a):
    scale=np.linalg.norm(a,axis=0)
    u,s,_=np.linalg.svd(a/np.maximum(scale,1.e-12),full_matrices=False)
    return u[:,s>1.e-9*s[0]]


def residual(x,chol,ratio,y):
    k=apply(chol,ratio,np.column_stack((x,y)))
    a=k[:,:-1]
    gram=a.T@x
    inv=np.linalg.inv(gram)
    b=a.T@y
    v=k[:,-1]-a@(inv@b)
    return a,inv,v,np.linalg.slogdet(gram)[1]


def train(t,x,y):
    """Trim extreme residuals solely to estimate the noise and its scale."""
    use=np.ones(len(t),bool)
    for _ in range(2):
        design=basis(x[use])
        d=y[use]-design@(design.T@y[use])
        sigma=mad(d)
        if not sigma>0:
            raise ValueError('zero dispersion')
        use[use]=abs(d-np.median(d))<=7.*sigma
    sub=basis(x[use])
    n=use.sum()-sub.shape[1]
    if n<40:
        raise ValueError('training')
    best=None
    epochs=t[use]
    rate=y[use]
    for tau,h in [(0.,0.)]+[(tau,h) for tau in TIMES for h in RATIOS]:
        l,det=precision(epochs,tau,h)
        _,_,v,loggram=residual(sub,l,h,rate)
        variance=rate@v/n
        if variance>0.:
            choice=n*np.log(variance)+det+loggram
            if best is None or choice<best[0]:
                best=(choice,tau,h,np.sqrt(variance))
    if best is None:
        raise ValueError('scale')
    return (*best[1:],int(len(t)-use.sum()))


def design(data):
    t=data[:,0]
    s=(t-np.mean(t))/np.ptp(t)
    offsets=np.flatnonzero(np.diff(t)>.35)
    # Allow offsets at the main gaps when both sides have actual support.
    edges=np.r_[-1,offsets,len(t)-1]
    jumps=[(np.arange(len(t))>j) for i,j in enumerate(offsets,1)
           if min(j-edges[i-1],edges[i+1]-j)>=20]
    return basis(np.column_stack([s**0,s,s*s,data[:,3:],*jumps]))


def make(data,cad,override=None):
    t,y=data[:,0],data[:,1]
    assert np.isfinite(data).all() and np.all(np.diff(t)>0.)
    x=design(data)
    tau,h,sigma,trim=train(t,x,y) if override is None else (*override,0)
    l,_=precision(t,tau,h)
    a,inv,v,_=residual(x,l,h,y)
    var,coef=reverse(l,len(t))
    info=dict(tau=tau,ratio=h,white=sigma,trim=trim,samples=len(t),rank=x.shape[1])
    return SimpleNamespace(t=t,cad=cad,var=var,coef=coef,a=a,inv=inv,v=v,**info),info


def quadratic(weights,idx,var,coef):
    """At column j the accumulator is sum_{i<j} w_i prod_{u=i}^{j-1} coef_u."""
    result=np.zeros(len(weights))
    agg=np.zeros(len(weights))
    for i in range(weights.shape[1]):
        w=weights[:,i]
        j=idx[:,i]
        result+=w*var[j]*(w+2*agg)
        agg=(agg+w)*coef[j]
    return result


def parts(curve,times,width,mu):
    """One physical height and precision for each trial time in the sector."""
    t=curve.t
    cad=curve.cad
    times=np.asarray(times,float)
    a,b=np.searchsorted(t,times[:,None]+np.array([-.5,.5])*(width+cad)).T
    size=int(max(max(b-a),1))
    idx=a[:,None]+np.arange(size)
    mask=idx<b[:,None]
    idx=np.minimum(idx,len(t)-1)
    weights=chord(t[idx],times[:,None],width,cad,mu)
    weights[~mask]=0.
    energy=np.square(weights).sum(axis=1)
    coverage=weights.sum(axis=1)*cad*(1.-U+U*mu)/((1.-U+.25*np.pi*U*mu)*width)
    rows=csr_matrix((weights[mask],idx[mask],np.r_[0,np.cumsum(b-a)]),shape=(len(a),len(t)))
    if curve.ratio:
        energy=energy-curve.ratio**2*quadratic(weights,idx,curve.var,curve.coef)
    # Profile the polynomial, gap levels and detector components from both
    # flux and shape. Do not filter the flux alone.
    cross=rows@curve.a
    information=energy-np.sum((cross@curve.inv)*cross,axis=1)
    floor=np.maximum(1.e-11,energy*.002)
    keep=(information>floor)&(coverage>=.78)&(coverage<=1.22)&((weights>.05).sum(axis=1)>=2)
    rate=rows@curve.v
    norm=np.maximum(information,1.e-30)
    return np.column_stack((rate/norm,curve.white/np.sqrt(norm),coverage,keep.astype(float)))


def map_times(curve,sector,width,mu,period):
    if width<1.5*curve.cad or width>=.12*period:
        return
    step=max(curve.cad*.33,min(width/16.,.033))
    t=curve.t
    centers=np.arange(t[0],t[-1],step)
    if len(centers)<80:
        return
    cells=np.vstack([parts(curve,centers[j:j+MAX_PIECE],width,mu) for j in range(0,len(centers),MAX_PIECE)])
    valid=cells[:,3]>0
    if valid.sum()<80:
        return
    amp,err,cover,_=cells[valid].T
    z=amp/err
    med=np.median(z)
    scatter=max(1.,mad(z))
    y=(z-med)*err
    se=err*scatter
    return SimpleNamespace(sector=sector,step=step,start=t[0],valid=valid,index=np.cumsum(valid)-1,
                 center=centers[valid],raw=amp,formal=err,coverage=cover,y=y,error=se,
                 scores=np.column_stack((y/se,-y/se)),bias=med,scatter=scatter,
                 mu=mu,width=width,curve=curve)


def exact(grid,when):
    h,e,c,valid=parts(grid.curve,[when],grid.width,grid.mu)[0]
    if not valid:
        return dict(status='gap',continuous_coverage=c)
    y=h-grid.bias*e
    se=e*grid.scatter
    return dict(status='measured',raw_ppm=h,formal_ppm=e,continuous_coverage=c,ppm=y,error=se,z=y/se)
