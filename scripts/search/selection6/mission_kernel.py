"""Coincidence of TESS and Kepler/K2 pulse clocks with independent rotations."""
import ctypes
from functools import lru_cache
import math
from pathlib import Path
import subprocess

import numpy as np
from . import pair_kernel as pk

SOURCE=Path(__file__).with_name('mission_scan.cpp')
LIMIT=16


def build(dest):
    path=dest/'mission_scan.so'
    subprocess.run(['g++','-Wall','-Wextra','-O3','-fPIC','-shared','-ffp-contract=off',
                    '-std=c++17',str(SOURCE),'-o',str(path)],check=True)
    return path


@lru_cache(maxsize=2)
def kernel(path):
    f=ctypes.CDLL(str(path)).mission_scan
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    f.argtypes=[d,i,i,d,d,i,i,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,
                ctypes.c_double,ctypes.c_double,ctypes.c_double,d]
    f.restype=None
    return f


def peaks(grids,direction):
    split=sum(g.sector<0 for g in grids)
    assert all((k<split)==(g.sector<0) for k,g in enumerate(grids))
    a,m=pk.peaks(grids[:split],direction)
    b,n=pk.peaks(grids[split:],direction)
    b[:,0]+=split
    seeds=np.vstack((a[:LIMIT],b[:LIMIT]))
    return seeds,split,m,n


def search(lib,grids,target,sign,shifts,seeds,split):
    assert 0<split<len(grids) and len(seeds)<=2*LIMIT
    assert all((g.sector<0)==(k<split) for k,g in enumerate(grids))
    assert np.array_equal(seeds[:,0]>=split,np.sort(seeds[:,0]>=split))
    arrays=pk.prepare(grids,target,sign,shifts,seeds)
    n=len(arrays[-1])
    result=np.empty((n,8))
    kernel(lib)(*arrays,len(grids),len(seeds),n,split,*target,grids[0].width,result)
    assert np.isfinite(result).all() and np.all((result[:,7]>0)==(result[:,0]>pk.FLOOR))
    return result


def score(early,late,distance):
    a=np.clip(early,-pk.CLIP,pk.CLIP)
    b=np.clip(late,-pk.CLIP,pk.CLIP)
    return min(pk.score([*a,*b],0.),math.sqrt(2./len(a))*sum(a),
               math.sqrt(2./len(b))*sum(b))-.125*distance**2
