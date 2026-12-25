"""Local pulse amplitude with correlated residuals at a fixed ephemeris.

At the target time, estimate the noise only outside the entire pulse
support and an additional guard band. The noise is white plus a
Matérn-3/2 covariance. Select the length and amplitude ratio on a grid
by restricted maximum likelihood. Retain both the nominal uncertainty
and a scatter check at other times in the same sector. This check uses
the target-window kernel and conditions on the trial being selected.
"""
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky,solve_triangular

from scripts.pixels.tic52869343 import mad,pulse
from . import prf,dip_masks

LENGTHS=(.04,.1,.25,.6,1.5,3.)
RATIO=np.array([.2,.5,1.,2.,4.,8.,16.,32.,64.])
MIN_CONTROLS=16
MAX_BINS=310


def ker(delta,length):
    d=abs(delta)*(np.sqrt(3.)/length)
    return (1.+d)*np.exp(-d)


def basis(X):
    u,s,_=np.linalg.svd(X/np.maximum(1.e-12,np.linalg.norm(X,axis=0)),full_matrices=False)
    m=int((s>1.e-9*s[0]).sum())
    return u[:,:m]


def learn(data):
    """Profile the common scale after projecting a fixed mean space out."""
    m=data.train
    t,y,e,X=(v[m] for v in (data.t,data.y,data.e,data.X))
    fit=basis(X/e[:,None])
    if len(y)-fit.shape[1]<18:
        return
    q=np.linalg.qr(fit,mode='complete')[0][:,fit.shape[1]:]
    transform=q/e[:,None]
    r=transform.T@y
    n=len(r)
    if not r@r>0.:
        return
    white=(r@r)/n
    initial=n*np.log(white)
    # Additive constants for the fixed contrasts cancel for each window.
    best=(initial,0.,0.,white)
    dist=np.subtract.outer(t,t)
    for length in LENGTHS:
        cov=transform.T@ker(dist,length)@transform
        values,vectors=np.linalg.eigh(cov)
        assert values.min()>-1.e-7
        diag=1.+RATIO[:,None]**2*np.maximum(values,0.)
        variance=np.mean((r@vectors)**2/diag,axis=1)
        obj=n*np.log(variance)+np.log(diag).sum(axis=1)
        j=int(np.argmin(obj))
        if obj[j]<best[0]:
            best=(obj[j],length,RATIO[j],variance[j])
    value,length,ratio,var=best
    return dict(noise=np.sqrt(var),ratio=ratio,length=length,improvement=initial-value,
                white_only=np.sqrt(white),training=len(y),dof=n)


def fit(data,kernel,trace=False):
    """Whiten the signal, nuisance columns and rate in the same operation."""
    obs=np.column_stack([data.h,data.y,data.X])
    if kernel['ratio']:
        K=ker(np.subtract.outer(data.t,data.t),kernel['length'])*kernel['ratio']**2
        K.flat[::len(K)+1]+=data.e**2
        L=cholesky(K,lower=True,check_finite=False)
        r=solve_triangular(L,obs,lower=True,check_finite=False)
    else:
        r=obs/data.e[:,None]
    h,y=r[:,0],r[:,1]
    u=basis(r[:,2:])
    s=h-u@(u.T@h)
    norm=np.linalg.norm(s)
    if norm**2<max(.002*(h@h),1.e-8):
        return
    amp=s@y/norm**2
    result=dict(rate=amp,err=kernel['noise']/norm,score=amp*norm/kernel['noise'],
                efficiency=norm**2/(h@h),samples=len(y))
    if trace:
        # Hold the central measurements out of both the mean and GP baseline.
        m=data.train
        E=np.diag(data.e**2)
        if kernel['ratio']:
            E+=ker(np.subtract.outer(data.t,data.t),kernel['length'])*kernel['ratio']**2
        T=E[m][:,m]
        V=E[:,m]
        A=data.X[m]
        F=data.X
        # Use a fixed basis from the observed training rows.
        norms=np.maximum(1.e-10,np.linalg.norm(A,axis=0))
        _,eig,vt=np.linalg.svd(A/norms,full_matrices=False)
        columns=vt[eig>eig[0]*1.e-9].T/norms[:,None]
        A=A@columns
        F=F@columns
        W=solve_triangular(cholesky(T,lower=True),np.column_stack((A,data.y[m],V.T)),lower=True)
        M=W[:,:A.shape[1]]
        b=W[:,A.shape[1]]
        C=W[:,A.shape[1]+1:]
        beta=np.linalg.lstsq(M,b,rcond=1.e-10)[0]
        predicted=F@beta+C.T@(b-M@beta)
        B=F-C.T@M
        conditional=E-C.T@C+B@np.linalg.solve(M.T@M,B.T)
        verify=~m
        hq=data.h[verify]
        if len(hq) and len(columns.T)==u.shape[1]:
            template=np.linalg.solve(conditional[verify][:,verify],hq)
            err=kernel['noise']/np.sqrt(template@hq)
            compare=template@(data.y-predicted)[verify]/(template@hq)
            assert np.isclose(compare,amp,rtol=2.e-6,atol=1.e-6)
            assert np.isclose(err,result['err'],rtol=2.e-6,atol=1.e-6)
        result['trace']=dict(time=data.t,rate=data.y,signal=data.h,baseline=predicted,held=verify,
                             sigma=np.sqrt(np.maximum(0.,conditional.diagonal()))*kernel['noise'])
    return result


def sampling(a,period,width):
    half=min(.39*period,max(.89,3.*width))
    goal=max(half*2/MAX_BINS,min(width/8,1./48.))
    stride=max(1,int(np.ceil(goal/a.cad-1.e-6)))
    return half,stride


def local(a,center,w,half,stride,mask=None):
    """Average the exposure-integrated template over the same bins as the pixels."""
    start,end=np.searchsorted(a.times,[center-half,center+half])
    d=a.times[start:end]-center
    if not len(d) or min(np.count_nonzero(d*s>w/2) for s in (-1,1))<max(6,.20/a.cad):
        return
    h=pulse(d,w,a.cad)
    if (h>.02).sum()<2 or not (.85<=h.sum()*a.cad/((.4+.15*np.pi)*w)<=1.15):
        return
    y=a.flux[start:end]
    u=a.components[start:end,:4]
    # Group exposures relative to the center, handling gaps inside a bin.
    dt=stride*a.cad
    j=np.rint(d/dt).astype(int)
    if mask and mask.get('masked'):
        use=~dip_masks.exclusion(d,w,mask['offset'],mask['span'])
        assert use[abs(d)<=w/2].all()
        j,d,y,u,h=(v[use] for v in (j,d,y,u,h))
    data=np.column_stack((d,y,h,(d/half)**2,u))
    i=np.r_[0,np.flatnonzero(np.diff(j))+1]
    m=np.diff(np.r_[i,len(j)])
    b=np.add.reduceat(data,i,axis=0)/m[:,None]
    # Include partially covered bins with an explicitly larger noise.
    t,flux,shape=b[:,:3].T
    e=np.sqrt(stride/m)
    X=np.column_stack([np.ones(len(t)),t/half,b[:,3:]])
    guard=(abs(t)>max(.8*w,.5*w+dt))&(shape==0.)
    if (shape>.02).sum()<2 or min(np.sum(guard&(s*t>0.)) for s in (-1,1))<5:
        return
    return SimpleNamespace(t=t,y=flux,X=X,h=shape,e=e,train=guard,coverage=h.sum()*a.cad/((.4+.15*np.pi)*w))


def check(a,c,p,w,origin,mask,trace=False):
    half,stride=sampling(a,p,w)
    info=dict(half=half,stride=stride,cadence=a.cad)
    obs=local(a,c,w,half,stride,mask)
    if obs is None:
        return dict(info,status='sampling'),None
    k=learn(obs)
    if not k:
        return dict(info,status='training'),None
    fit0=fit(obs,k,trace=trace)
    if fit0 is None:
        return dict(info,status='rank'),None
    display=fit0.pop('trace',None)
    info.update(**fit0,**k,coverage=obs.coverage)
    step=max(.04,2*a.cad,w/4,np.ptp(a.times)/80.)
    refs=[]
    for t in np.arange(a.times[0],a.times[-1],step):
        if abs(prf.offset(t,origin,p))<min(.45*p,half+w/2):
            continue
        aux=local(a,t,w,half,stride,mask)
        if aux is None:
            continue
        other=fit(aux,k)
        if other is not None:
            refs.append(other['score'])
    info['comparisons']=len(refs)
    if len(refs)<MIN_CONTROLS:
        return dict(info,status='controls'),display
    refs=np.asarray(refs)
    bias=np.median(refs)
    scatter=mad(refs)
    if not (scatter>0. and np.isfinite(scatter)):
        return dict(info,status='dispersion'),display
    info.update(bias=bias,scatter=scatter,count_ge=sum(refs>=fit0['score']),
                eps=(fit0['score']-bias)*fit0['err'],uncertainty=max(1.,scatter)*fit0['err'],
                snr=(fit0['score']-bias)/max(1.,scatter))
    return dict(info,status='measured'),display
