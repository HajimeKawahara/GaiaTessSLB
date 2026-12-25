"""Profile the two signs on a bank of exposure-averaged pulse filters.

The disk opacity, mass, impact parameter and limb-darkened peak are those
of each draw. Only the shape during the search uses a rounded width and
a common chord. Exact parameters are evaluated at every winning draw.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from . import lens_kernel as lk, lens_curve as lc, rank_kernel as rk
from .chord_test import U

SOURCE=Path(__file__).with_name('draw_peaks.cpp')
UNIT=.2
FACTOR=1.20
MU=np.sqrt(.75)
CRITERIA=('all','repeat')


def build(folder):
    lib=folder/'draw_peaks.so'
    subprocess.run(['g++','-O3','-Wall','-Wextra','-shared','-fPIC','-ffp-contract=off',
                    '-std=c++17',str(SOURCE),'-o',str(lib)],check=True)
    return lib


@lru_cache(maxsize=2)
def library(path):
    call=ctypes.CDLL(str(path)).draw_peaks
    d=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    i=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    call.argtypes=[d,i,i,d,i,ctypes.c_int,ctypes.c_int,d]
    call.restype=None
    return call


def bank(z):
    """Use both compact models in their common mass interval."""
    a=np.flatnonzero(z['usable_wd'])
    b=np.flatnonzero(z['usable_nsbh'])
    idx=np.r_[a,b]
    model=np.r_[np.zeros(len(a),int),np.ones(len(b),int)]
    w=z['duration'][idx]
    mu=np.sqrt(1.-z['impact'][idx]**2)
    h=1.e6*np.r_[z['amplitude_wd'][a],z['amplitude_point'][b]]*(1.-U+U*mu)/(1.-U/3.)
    p=z['period'][idx]
    c=z['t0'][idx]
    keep=(w>0)&(w<.12*p)
    iw=np.rint(np.log(w[keep]/UNIT)/np.log(FACTOR)).astype(int)
    widths=UNIT*FACTOR**iw
    choose=np.flatnonzero(keep)
    valid=widths<.12*p[choose]
    selected=choose[valid]
    assert np.all(h>0.) and np.all(mu>0.)
    return SimpleNamespace(all=len(idx),draw=idx[selected],width=w[selected],shape=widths[valid],
                           amp=h[selected],mu=mu[selected],model=model[selected],
                           period=p[selected],center=c[selected])


def prepare(bank,rates):
    """Discard impossible sectors using time bounds before building a grid."""
    for w in np.unique(bank.shape):
        choice=np.flatnonzero(bank.shape==w)
        p=bank.period[choice]
        c=bank.center[choice]
        active=np.zeros(len(p),bool)
        maps=[]
        for s,v in sorted(rates.items()):
            if w<1.5*v.cad:
                continue
            first=np.ceil((v.t[0]-c)/p)
            last=np.floor((v.t[-1]-c)/p)
            here=first<=last
            if not here.any():
                continue
            g=lc.map_times(v,s,w,MU,float(p.min()))
            if g is not None:
                maps.append(g)
                active|=here
        if not maps:
            continue
        tests=np.column_stack([p[active],c[active]])
        entries=rk.lookup(maps,tests)
        if len(entries):
            yield SimpleNamespace(width=float(w),idx=choice[active],grids=maps,entries=entries)


def density(g):
    z=g.y/g.error
    broad=lk.FRACTION*np.sqrt(2.*np.pi)/((1.-lk.FRACTION)*np.pi*lk.BROAD)
    ratio=broad/(1.+(z/lk.BROAD)**2)
    return np.column_stack((z,1./g.error,ratio,np.log(np.exp(-.5*z**2)+ratio)))


def evaluate(path,option,bank,rolls):
    g=option.grids
    entries=option.entries
    pulse=bank.amp[option.idx]
    assert len(entries)>0 and len(pulse)>0 and len(g)>0
    assert np.all(np.diff(entries[:,0])>=0)
    count=np.bincount(entries[:,0],minlength=len(pulse))
    vals=np.ascontiguousarray(np.vstack([density(m) for m in g]),dtype=np.float64)
    pos=np.ascontiguousarray(entries[:,2:],np.int32)
    head=np.ascontiguousarray(np.r_[0,np.cumsum(count)],np.int32)
    par=np.ascontiguousarray(pulse,np.float64)
    offsets=np.ascontiguousarray([np.floor(rolls[m.sector]*len(m.scores)) for m in g],np.int32)
    assert np.all(np.isfinite(vals)) and np.all(np.isfinite(par)) and np.all(par>0.)
    assert len(head)==len(pulse)+1 and head[-1]==len(pos)<2**28 and len(pulse)<2**28
    assert vals.shape==(sum(len(m.scores) for m in g),4) and len(vals)<2**28
    assert pos.shape[1]==4 and np.all(pos>=0) and np.all(pos[:,0]<pos[:,2]) and np.all(pos[:,1]<len(g))
    sizes=[len(m.scores) for m in g]
    assert np.array_equal(pos[:,2:],np.column_stack((sizes,np.r_[0,np.cumsum(sizes)[:-1]]))[pos[:,1]])
    assert offsets.size<2**28 and np.all(offsets[:,0]==0)
    assert all(np.all((v>=0)&(v<len(m.scores))) for m,v in zip(g,offsets,strict=True))
    out=np.empty((offsets.shape[1],2,2,2))
    library(path)(vals,pos,head,par,offsets,len(out),len(par),out)
    assert np.isfinite(out).all() and np.all(out[...,1]<len(par)) and np.all(out[:,:,0,1]>=0.)
    assert np.all((out[:,:,1,1]>=0.)==np.any(count>=2))
    return out,count


def select(path,options,bank,rolls):
    result=None
    n=np.zeros(len(bank.amp),int)
    for j,option in enumerate(options):
        out,count=evaluate(path,option,bank,rolls)
        n[option.idx]=count
        if result is None:
            result=np.full((*out.shape[:-1],3),-np.inf)
        use=(out[...,1]>=0.)&(out[...,0]>result[...,0])
        result[use,:2]=out[use]
        result[use,2]=j
    return result,n
