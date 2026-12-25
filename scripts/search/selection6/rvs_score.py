"""Coherent Ca II triplet contrasts at a prescribed orbital waveform.

The normalized profiles vary between transits and between lines. We fit
a common nonnegative depth for each co-add, with a separate quadratic
continuum in each line window and transit. This score is descriptive.
The pipeline re-sampling correlates adjacent bins, several trial clocks
can share one star, and some clocks were fitted to the same spectra.
"""
from functools import lru_cache
import numpy as np

# Vacuum wavelengths in the Gaia RVS system (Sartoretti et al. 2023).
TRIPLET=np.array([850.035,854.444,866.452])
STRENGTH=np.array([.55,1.,.85])
C=299792.458
MAXV=1120
V=np.arange(-MAXV,MAXV+1,dtype=float)
LAM=846.+.025*np.arange(961)


def lines(x,velocity,center):
    """Convolved narrow core and weak wings. Returned values are positive."""
    v=np.asarray(velocity,float)/C
    wavelength=center*np.sqrt((1.+v)/(1.-v))
    dx=x-wavelength[...,None]
    return .80*np.exp(-.5*(dx/.046)**2)+.20*np.exp(-.5*(dx/.135)**2)


@lru_cache(maxsize=3)
def templates(index):
    # One non-overlapping region per line. Exclude the DIB near 862 nm.
    first,last=((846.3,852.2),(852.2,861.0),(863.3,869.6))[index]
    ok=(LAM>=first)&(LAM<last)
    x=LAM[ok]
    s=2.*(x-np.mean(x))/np.ptp(x)
    return ok,np.column_stack((s**0,s,s**2)),lines(x,V,TRIPLET[index])*STRENGTH[index]


def line_stats(index,y,error):
    ok,base,profile=templates(index)
    y=y[:,ok]
    er=error[:,ok]
    assert y.ndim==er.ndim==2 and y.shape==er.shape
    finite=np.isfinite(y)&np.isfinite(er)&(er>0.)
    n=finite.sum(axis=1)
    # Keep the Ca lines at high signal. Clip only extreme artifacts.
    finite&=(abs(y-1.)<=np.maximum(7.*er,1.1))
    w=np.zeros_like(y)
    w[finite]=1./er[finite]**2
    n2=finite.sum(axis=1)
    w[n2<len(base)*.65,:]=0.
    m=np.einsum('ki,nk,kj->nij',base,w,base)
    inv=np.linalg.pinv(m,rcond=1.e-10,hermitian=True)
    z=np.where(finite,1.-y,0.)
    coef=np.einsum('nij,nj->ni',inv,(z*w)@base)
    num=((z-coef@base.T)*w)@profile.T
    proj=np.stack([(w*x)@profile.T for x in base.T],axis=1)
    den=w@(profile*profile).T-np.sum(proj*(inv@proj),axis=1)
    return num,np.maximum(den,0.),n,n2


def prepare(y,error):
    result=[line_stats(i,y,error) for i in range(3)]
    a,b,n,n2=[np.stack(v) for v in zip(*result,strict=True)]
    return np.stack([a,b],axis=0),n,n2


def values(ab,velocity):
    """Interpolate the two normal equations, preserving transit as last axis."""
    v=np.asarray(velocity,float)
    assert ab.ndim==3 and ab.shape[0]==2 and ab.shape[2]==len(V)
    assert v.shape[-1]==ab.shape[1] and np.all(abs(v)<MAXV)
    p=v+MAXV
    k=np.floor(p).astype(int)
    frac=p-k
    idx=np.arange(ab.shape[1])
    return ab[:,idx,k]*(1.-frac)+ab[:,idx,k+1]*frac


def strength(ab):
    a,b=ab
    return a/np.sqrt(np.maximum(b,1.e-12))


def fit_grid(ab,curve,amps,gamma):
    """Signed template strength as a function of semi-amplitude and systemic RV.

    Split into small batches to keep the waveform scan memory bounded.
    """
    k=np.atleast_1d(amps).astype(float)
    g=np.atleast_1d(gamma).astype(float)
    f=np.asarray(curve,float)
    out=np.empty((len(k),len(g)))
    for j in range(0,len(k),8):
        b=k[j:j+8]
        v=g[None,:,None]+b[:,None,None]*f
        out[j:j+len(b)]=strength(values(ab,v).sum(axis=-1))
    return out


def refined(ab,curve,k,g,dk=4,dg=4):
    a=np.arange(k-dk,k+dk+.1,.5)
    b=np.arange(g-dg,g+dg+.1,.5)
    z=fit_grid(ab,curve,a,b)
    j,i=np.unravel_index(np.argmax(z),z.shape)
    return a[j],b[i],z[j,i]


def optimize(ab,curve,expected):
    """Profile the velocity offset at zero, both predictions, and the best K."""
    c=np.asarray(curve,float)
    ks=np.arange(-360.,361.,4.)
    gamma=np.arange(-298.,299.,4.)
    maxk=min(360.,max(112.,np.ceil(1.2*expected/4.)*4.))
    ks=ks[abs(ks)<=maxk]
    grid=fit_grid(ab,c,ks,gamma)
    j,i=np.unravel_index(np.argmax(grid),grid.shape)
    best=refined(ab,c,ks[j],gamma[i])
    trials=fit_grid(ab,c,[0.,expected,-expected],gamma)
    fixed=[refined(ab,c,k,gamma[int(np.argmax(t))],dk=0) for k,t in zip(
        [0.,expected,-expected],trials,strict=True)]
    near={k:np.max(z) for k,z in zip(ks,grid,strict=True)}
    best=max([best]+fixed,key=lambda v:v[2])
    return dict(zip(('constant','predicted','reversed','free'),fixed+[best],strict=True)),near


def one_score(ab,curve,k,g):
    block=values(ab,g+k*curve)
    return float(strength(block.sum(axis=1)))


def profiles(ab,curve,expected):
    """Local, conditional profile around the grid optimum.

    Save the complete per-K profile on the original systemic-velocity grid.
    Block checks and independent line scores carry the same systemic velocity.
    """
    total=ab.sum(axis=1)
    cases,grid=optimize(total,curve,expected)
    k,g,z=cases['free']
    line=np.array([one_score(x,curve,k,g) for x in ab.transpose(1,0,2,3)])
    return cases,grid,line



def groups(t):
    """Gaia field crossings within two days stay in the same sampling block."""
    a=np.asarray(t,float)
    assert a.ndim==1 and len(a) and np.all(np.diff(a)>=0.)
    return np.cumsum(np.r_[0,np.diff(a)>2.]).astype(int)


def block_weights(t,n,seed):
    block=groups(t)
    nb=int(block.max())+1
    rng=np.random.default_rng(seed)
    return rng.multinomial(nb,np.full(nb,1./nb),size=n)[:,block]


def resample(ab,curve,expected,weight,near):
    """Re-profile gamma and K for each time-block resampling.

    Use the same K grid as in optimize, the same fixed predictions and
    four-km/s gamma steps, plus local refinements around the data peaks.
    The distribution describes leverage. It is not a false-alarm test.
    """
    gamma=np.arange(-298.,299.,4.)
    maxk=min(360.,max(112.,np.ceil(1.2*expected/4.)*4.))
    ks=np.arange(-maxk,maxk+.5,4.)
    # Local nodes are included without replacing the wide search.
    ks=np.unique(np.r_[ks,expected,-expected,near['free'][0]+np.arange(-4.,4.5,1.)])
    g=np.unique(np.r_[gamma,[v[1] for v in near.values()]])
    n=len(weight)
    high=np.full(n,-np.inf)
    kfit=np.zeros(n)
    gf=np.zeros(n)
    scores={}
    for j in range(0,len(ks),12):
        k=ks[j:j+12]
        v=g[None,:,None]+k[:,None,None]*curve
        both=values(ab,v)
        num,den=[weight@b.reshape(-1,len(curve)).T for b in both]
        z=(num/np.sqrt(np.maximum(1.e-12,den))).reshape(n,len(k),len(g))
        for name,b in [('constant',0.),('predicted',expected),('reversed',-expected)]:
            match=np.flatnonzero(k==b)
            if len(match):
                scores[name]=z[:,match[0],:].max(axis=1)
        index=z.reshape(n,-1).argmax(axis=1)
        best=z.reshape(n,-1)[np.arange(n),index]
        use=best>high
        kfit[use]=k[index[use]//len(g)]
        gf[use]=g[index[use]%len(g)]
        high[use]=best[use]
    return kfit,gf,high,scores
