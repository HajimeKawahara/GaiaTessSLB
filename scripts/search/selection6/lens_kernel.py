"""Explore a finite grid of physically scaled trial pulses.

For each nominal impact parameter fix both the duration and mid-height.
At each clock score a normal density with a broad contamination component
against the same density centered at zero, then sum the log ratios. This
is a descriptive statistic: the covariance and stellar scales are
estimated and residuals at different cycles may be correlated. Repeat
the full signed selection on shared circular shifts within each sector.
"""
import ctypes
from functools import lru_cache
import math
from pathlib import Path
import subprocess

import numpy as np

from . import rank_kernel as rk
from .chord_test import U

SOURCE=Path(__file__).with_name('lens_maxima.cpp')
IMPACTS=(0.,.5,.8)
FRACTION=.01
BROAD=5.
MODELS=('wd','point')
CRITERIA=('total','repeat')


def build(folder):
    lib=folder/'lens_maxima.so'
    subprocess.run(['g++','-O3','-shared','-fPIC','-ffp-contract=off','-std=c++17',
                    str(SOURCE),'-o',str(lib)],check=True)
    return lib


@lru_cache(maxsize=1)
def library(path):
    call=ctypes.CDLL(str(path)).lens_maxima
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    call.argtypes=[d,i,i,d,i,ctypes.c_int,ctypes.c_int,d]
    call.restype=None
    return call


def predictions(row):
    for b in IMPACTS:
        mu=math.sqrt(1.-b*b)
        width=float(row['central_width_days'])*mu
        amplitudes={}
        for tag in MODELS:
            h=float(row['uniform_'+tag+'_ppm'] or -1.)
            if np.isfinite(h) and h>0.:
                amplitudes[tag]=h*(1.-U+U*mu)/(1.-U/3.)
        if amplitudes:
            yield b,mu,width,amplitudes


def evidence(z,h):
    """Log ratio, including an unshifted Cauchy component in both densities."""
    z=np.array(z,float)
    core=np.log((1.-FRACTION)/np.sqrt(2.*math.pi))
    broad=np.log(FRACTION/(math.pi*BROAD))-np.log1p((z/BROAD)**2)
    return np.logaddexp(core-.5*(z-h)**2,broad)-np.logaddexp(core-.5*z**2,broad)


def contrasts(grids,amp):
    return [np.column_stack([evidence(sign*g.y/g.error,amp/g.error) for sign in (1,-1)]) for g in grids]


def score(values,d2):
    total=float(sum(values))
    other=total-float(max(values))
    return total-.5*d2,min(total,math.sqrt(2.)*other)-.5*d2,other


def maxima(path,maps,tests,entries,values,rolls):
    tally=np.bincount(entries[:,0],minlength=len(tests))
    if not np.any(tally>=2):
        return
    vals=np.ascontiguousarray(np.vstack(values),dtype=np.float64)
    idx=np.ascontiguousarray(entries[:,2:],np.int32)
    head=np.ascontiguousarray(np.r_[0,np.cumsum(tally)],np.int32)
    penalty=np.ascontiguousarray(.5*tests[:,2],np.float64)
    offsets=np.ascontiguousarray([np.floor(rolls[g.sector]*len(g.scores)) for g in maps],np.int32)
    assert np.isfinite(vals).all() and all(len(g.scores)==len(v) for g,v in zip(maps,values,strict=True))
    assert vals.shape[1]==2 and len(vals)<2**29 and head[-1]==len(idx)<2**29
    assert idx.shape[1]==4 and np.all(idx>=0) and np.all(idx[:,0]<idx[:,2])
    assert np.all(idx[:,1]<len(maps)) and np.all(idx[:,2]+idx[:,3]<=len(vals))
    assert offsets.shape[0]==len(maps) and np.all(offsets[:,0]==0)
    assert all(np.all((d>=0)&(d<len(g.scores))) for d,g in zip(offsets,maps,strict=True))
    result=np.empty((offsets.shape[1],2,2,2))
    library(path)(vals,idx,head,penalty,offsets,len(result),len(tests),result)
    assert np.isfinite(result).all() and np.all((result[...,1]>=0)&(result[...,1]<len(tests)))
    return result


def winner(path,options,rolls):
    out=None
    for j,(q,tests,meta,maps,values) in enumerate(options):
        entries=rk.lookup(maps,tests)
        best=maxima(path,maps,tests,entries,values,rolls)
        if best is None:
            continue
        if out is None:
            out=np.full((*best.shape[:-1],3),-np.inf)
        take=best[...,0]>out[...,0]
        out[take,:2]=best[take]
        out[take,2]=j
    return out
