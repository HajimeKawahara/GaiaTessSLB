"""Search the timing covariance of a Gaia-only orbit with equal-cycle ranks.

Compare each potential pulse to two earlier and two later windows.
The weakest side sets the within-sector rank. Normalize the ranks, so a
single strong eclipse flank cannot outweigh many unaffected visits.
Reselect the maximum independently on cyclic shifts of the rank arrays.
"""
import ctypes
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc,rankdata
from scripts.common.pulse_search import robust_sigma

SOURCE=Path(__file__).with_name('rank_peaks.cpp')
RADIUS=3.
COST=1./8.
SCALES=(1.,.65)
SEED=249561
MAX_EXPONENT=13


def build(dest):
    target=dest/'rank_peaks.so'
    subprocess.run(['g++','-shared','-fPIC','-std=c++17','-O3','-ffp-contract=off',
                    str(SOURCE),'-o',str(target)],check=True)
    return target


@lru_cache(maxsize=1)
def kernel(path):
    func=ctypes.CDLL(str(path)).rank_peaks
    f=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    func.argtypes=[f,i,i,f,i,ctypes.c_int,ctypes.c_int,f]
    func.restype=None
    return func


def ellipse(q,first,last):
    """Map an area-uniform disk into the covariance of (period, epoch)."""
    p,c,a,b,cov,ratio,w=[float(q[k]) for k in ('period_days','center_btjd','sigma_period',
        'sigma_tc','covariance_pt','chi2dof','central_width_days')]
    scale=max(1.,ratio)
    matrix=np.array([[a*a,cov],[cov,b*b]])*scale
    factor=np.linalg.cholesky(matrix)
    projection=np.array([[(t-c)/p,1.] for t in (first,last)])@factor
    longest=np.linalg.norm(projection,axis=1).max()/w
    area=abs(np.linalg.det(projection))/w**2
    size=max(512.,100.*longest,475.*area)
    level=min(MAX_EXPONENT,int(math.ceil(math.log2(size))))
    # Scrambled Sobol samples use the same seed for both instruments.
    seq=qmc.Sobol(2,scramble=True,seed=SEED+int(q['source_id'])%1000000)
    u,v=seq.random_base2(level).T
    ang=math.tau*u
    xy=RADIUS*np.sqrt(v)*np.array([np.sin(ang),np.cos(ang)])
    dp,dt=factor@xy
    dist2=np.sum(xy**2,axis=0)
    keep=np.abs(dp)<=.06*p
    center=np.array([[p,c,0.]])
    tests=np.vstack([center,np.column_stack([p+dp[keep],c+dt[keep],dist2[keep]])])
    return tests,dict(sigma_max=longest,area=area,points=len(tests),off_range=int(sum(~keep)),
                       limited=size>2**MAX_EXPONENT)


@dataclass
class Grid:
    sector:int
    product:str
    start:float
    step:float
    valid:np.ndarray
    index:np.ndarray
    center:np.ndarray
    scores:np.ndarray
    contrasts:np.ndarray
    calibrated:np.ndarray
    near:np.ndarray
    far:np.ndarray
    coverage:np.ndarray


def mapper(s,kind,curve,w):
    """Use four local means and their own empirical scales on this sector."""
    t,y,u,cad,sig=curve
    if w<3.*cad or not np.isfinite(sig) or sig<=0. or np.ptp(t)<6.*w:
        return None
    step=max(.5*cad,w/16.)
    centers=np.arange(t[0],t[-1],step)
    limits=np.array([-3.30,-1.85,-1.55,-.65,-.5,.5,.65,1.55,1.85,3.30])
    indices=np.searchsorted(t,centers[:,None]+w*limits)
    lo,hi=indices[:,::2],indices[:,1::2]
    n=hi-lo
    required=np.maximum([5.,4.,3.,4.,5.],w*np.array([.75,.45,.70,.45,.75])/cad)
    ok=np.all(n>=required,axis=1)
    if sum(ok)<80:
        return None
    lo,hi,n=lo[ok],hi[ok],n[ok]
    means=(y[hi]-y[lo])/n
    times=(u[hi]-u[lo])/n
    contrast=means[:,2,None]-means[:,[0,1,3,4]]
    scale=np.array([robust_sigma(x) for x in contrast.T])
    err=sig*np.sqrt(1./n[:,2,None]+1./n[:,[0,1,3,4]])
    z=(contrast-np.median(contrast,axis=0))/np.maximum(err,scale)
    def both(sign):
        ranks=rankdata(np.min(sign*z,axis=1),method='average')
        return ndtri((ranks-.5)/len(ranks))
    def fitted(l,r):
        weight=(times[:,2]-times[:,l])/(times[:,r]-times[:,l])
        return means[:,2]-((1.-weight)*means[:,l]+weight*means[:,r])
    scores=np.column_stack([both(1.),both(-1.)])
    assert np.all(np.isfinite(scores))
    return Grid(s,kind,centers[0],step,ok,np.cumsum(ok)-1,centers[ok],scores,contrast,z,
                fitted(1,3),fitted(0,4),n[:,2]*cad/w)


def lookup(grids,tests):
    """Select the closest grid column without moving a trial into a gap."""
    p,c=tests[:,:2].T
    taken={}
    offset=0
    entries=[]
    for h,g in enumerate(grids):
        end=g.start+(len(g.valid)-1)*g.step
        first=np.ceil((g.start-c)/p).astype(int)
        last=np.floor((end-c)/p).astype(int)
        for k in range(first.min(),last.max()+1):
            ok=np.flatnonzero((first<=k)&(last>=k))
            if not len(ok):
                continue
            where=np.rint((c[ok]+k*p[ok]-g.start)/g.step).astype(int)
            prev=taken.setdefault(k,np.zeros(len(tests),bool))
            keep=g.valid[where]&~prev[ok]
            if not keep.any():
                continue
            m=ok[keep]
            i=g.index[where[keep]]
            prev[m]=True
            entries.append(np.column_stack([m,np.full(len(m),k),i,np.full(len(m),h),
                           np.full(len(m),len(g.scores)),np.full(len(m),offset)]))
        offset+=len(g.scores)
    if not entries:
        return np.empty((0,6),np.int32)
    e=np.vstack(entries)
    assert np.max(np.abs(e))<2**29
    return np.ascontiguousarray(e[np.argsort(e[:,0],kind='stable')],np.int32)


def score(x,d2):
    total=np.sum(x)/np.sqrt(len(x))
    other=(np.sum(x)-np.max(x))/np.sqrt(len(x)-1)
    return min(total,np.sqrt(2.)*other)-d2*COST,total,other


def search(lib,grids,tests,rolls):
    """Return both signed maxima for identity and every sector rotation."""
    e=lookup(grids,tests)
    tally=np.bincount(e[:,0],minlength=len(tests))
    if not np.any(tally>=2):
        return None,e,tally
    vals=np.ascontiguousarray(np.vstack([g.scores for g in grids]),dtype=np.float64)
    pos=np.ascontiguousarray(e[:,2:],dtype=np.int32)
    head=np.ascontiguousarray(np.r_[0,np.cumsum(tally)],dtype=np.int32)
    offsets=np.ascontiguousarray([np.floor(rolls[g.sector]*len(g.scores)) for g in grids],dtype=np.int32)
    costs=np.ascontiguousarray(tests[:,2]*COST,dtype=np.float64)
    assert vals.shape[1]==2 and head[-1]==len(e)<2**29 and len(vals)<2**29
    assert np.all((pos[:,0]>=0)&(pos[:,0]<pos[:,2])) and np.all((pos[:,1]>=0)&(pos[:,1]<len(grids)))
    assert np.all(pos[:,3]+pos[:,2]<=len(vals)) and np.all(offsets[:,0]==0)
    assert all(np.all((row>=0)&(row<len(g.scores))) for g,row in zip(grids,offsets,strict=True))
    result=np.empty((offsets.shape[1],2,2),dtype=np.float64)
    kernel(lib)(vals,pos,head,costs,offsets,len(result),len(tests),result)
    assert np.isfinite(result).all() and np.all((result[:,:,1]>=0)&(result[:,:,1]<len(tests)))
    return result,e,tally


def epochs(tests,grids,entries,j,sign):
    p,c,d2=tests[j]
    for _,cycle,i,h,size,off in entries[entries[:,0]==j]:
        g=grids[h]
        assert len(g.scores)==size
        center=c+p*cycle
        exact=g.center[i]
        assert abs(exact-center)<=.50001*g.step
        yield dict(sector=g.sector,product=g.product,cycle=int(cycle),center_btjd=center,
                   sampled_btjd=exact,coverage=g.coverage[i],samples=int(size),index=int(i),
                   near_ppm=g.near[i],far_ppm=g.far[i],rank_z=g.scores[i,0 if sign>0 else 1],
                   opposite_z=g.scores[i,1 if sign>0 else 0],
                   side_floor=min(sign*g.calibrated[i]),
                   **dict(zip(('far_left','near_left','near_right','far_right'),g.contrasts[i],strict=True)))
