"""Scan variable-epoch clocks implied by pairs of signed peaks.

Transport the peak indices and their full filter series together. Require
two same-sign anchors even after imposing the allowed period and measuring
every covered cycle. No orbital-draw coincidences are required.
"""
import ctypes
from functools import lru_cache
import math
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import find_peaks

SOURCE=Path(__file__).with_name('pair_scan.cpp')
HEIGHT=2.5
CLIP=12.
PER_SECTION=6
LIMIT=32
FLOOR=-10000.
WIDTHS=(.0625,.10,.16,.25,.4,.63,1.,1.6)
MU=math.sqrt(.75)


def build(dest):
    path=dest/'pair_scan.so'
    subprocess.run(['g++','-Wall','-Wextra','-O3','-fPIC','-shared','-ffp-contract=off',
                    '-std=c++17',str(SOURCE),'-o',str(path)],check=True)
    return path


@lru_cache(maxsize=2)
def kernel(path):
    f=ctypes.CDLL(str(path)).pair_scan
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    f.argtypes=[d,i,i,d,d,i,i,ctypes.c_int,ctypes.c_int,ctypes.c_int,
                ctypes.c_double,ctypes.c_double,ctypes.c_double,d]
    f.restype=None
    return f


def peaks(grids,direction):
    chosen=[]
    for i,g in enumerate(grids):
        a=np.full(len(g.valid),-np.inf)
        a[g.valid]=direction*g.scores[:,0]
        # Keep a valid endpoint next to a gap. Compute the height
        # order on the original measurements, prior to limiting scores.
        inds=find_peaks(np.r_[-np.inf,a,-np.inf],height=HEIGHT,distance=max(1.,.5*g.width/g.step))[0]-1
        order=np.argsort(-a[inds],kind='stable')[:PER_SECTION]
        chosen.extend((a[j],i,g.index[j]) for j in inds[order])
    chosen.sort(key=lambda x:-x[0])
    return np.asarray([p[1:] for p in chosen[:LIMIT]],dtype=np.int32).reshape((-1,2)),len(chosen)


def prepare(grids,target,sign,shifts,seeds):
    mx=0
    n=0
    index=[]
    valid=[]
    timing=[]
    times=[]
    scores=[]
    rolls=[]
    for g in grids:
        size=len(g.center)
        assert size and g.width==grids[0].width and 0.<g.step<1.
        assert g.valid.dtype==bool and g.valid.ndim==1 and g.index.shape==g.valid.shape
        assert np.array_equal(g.index[g.valid],np.arange(size))
        assert np.allclose(g.start+np.flatnonzero(g.valid)*g.step,g.center,atol=1.e-9,rtol=0.)
        assert len(g.scores)==size and np.isfinite(g.scores).all()
        r=np.asarray(shifts[g.sector])
        assert r.ndim==1 and r[0]==0. and np.all((r>=0.)&(r<1.))
        rolls.append(np.floor(size*r))
        timing.append((g.start,g.step))
        index.append((mx,len(g.valid),n,size))
        valid.append(np.where(g.valid,g.index,-1))
        mx+=len(g.valid)
        n+=size
        times.append(g.center)
        scores.append(np.clip(sign*g.scores[:,0],-CLIP,CLIP))
    assert max(n,mx,len(grids),len(rolls)*len(rolls[0]))<2**28
    assert seeds.dtype==np.int32 and seeds.shape==(len(seeds),2) and len(seeds)<=LIMIT
    assert all(0<=s<len(grids) and 0<=i<len(grids[s].center) for s,i in seeds)
    p,sigma=target
    assert .1<p<100000. and .0<sigma<100000. and sign in (1,-1)
    d=lambda v:np.ascontiguousarray(v,dtype=np.float64)
    i=lambda v:np.ascontiguousarray(v,dtype=np.int32)
    return (d(timing),i(index),i(np.concatenate(valid)),d(np.concatenate(times)),
            d(np.concatenate(scores)),i(seeds),i(np.asarray(rolls).T))


def search(lib,grids,target,sign,shifts,seeds):
    arrays=prepare(grids,target,sign,shifts,seeds)
    n=len(arrays[-1])
    result=np.empty((n,8))
    kernel(lib)(*arrays,len(grids),len(seeds),n,*target,grids[0].width,result)
    assert np.isfinite(result).all() and np.all((result[:,7]>0)==(result[:,0]>FLOOR))
    return result


def visits(grids,c,p):
    """Direct evaluation of the unrotated winning clock across all sections."""
    selected={}
    for g in grids:
        first=math.ceil((g.start-c-1.e-9)/p)
        last=math.floor((g.start+g.step*(len(g.valid)-1)-c+1.e-9)/p)
        for n in range(first,last+1):
            i=math.floor((c+n*p-g.start+1.e-9)/g.step+.5)
            if g.valid[i] and n not in selected:
                selected[n]=(g,g.index[i])
    return selected


def score(z,distance):
    a=np.clip(z,-CLIP,CLIP)
    return min(a.sum()/math.sqrt(len(a)),math.sqrt(2./(len(a)-1.))*(a.sum()-a.max()))-.125*distance**2
