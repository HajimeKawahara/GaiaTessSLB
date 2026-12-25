"""Fit the target and Gaia DR4 neighbors simultaneously at frozen epochs.

Positions include the listed proper motions (zero when absent). Fit a
separate rate on every image, in electrons per second. Only the nominal
target magnitude converts an excess to approximate relative units. The
joint fit and its components must preserve the response to all the
selected PSFs, including a signed change at the target.
"""
from types import SimpleNamespace

import numpy as np
from astropy.time import Time
from scripts.pixels.tic52869343 import catalog_positions
from . import direct_fields as fields

MODELS={'solo':(0,0.,0.),'bright':(5,18.,8.),'close':(8,20.5,1.5)}


def magnitude(r):
    return float(r['phot_rp_mean_mag'] or r['phot_g_mean_mag'] or 99.)


def design(a,rows,model):
    epoch=Time(2457000.,np.median(a.times),format='jd',scale='tdb').tcb.jyear
    positions=catalog_positions(rows,epoch,a.wcs)
    delta=(positions-positions[0])@a.sky.T
    separation=np.linalg.norm(delta,axis=1)
    limit,cut,clear=MODELS[model]
    n=min(limit,max(0,a.pixels.shape[1]-16))
    # Pick sources by expected flux and distance before evaluating a contrast.
    candidates=[j for j,r in enumerate(rows) if j>0 and separation[j]<=85 and magnitude(r)<=cut]
    candidates.sort(key=lambda j:(magnitude(rows[j])+.055*separation[j],separation[j]))
    if model=='close':
        # Test the nearest even if it is much fainter than the bright neighbors.
        near=[j for j in candidates if separation[j]<=16]
        if near:
            j=min(near,key=separation.__getitem__)
            candidates.remove(j)
            candidates.insert(0,j)
    chosen=[0]
    X=np.asarray([a.profile(positions[0])]).T
    norm=np.linalg.norm(a.proj@X)
    if norm<1.e-9:
        raise ValueError('degenerate PRF')
    for j in candidates:
        if len(chosen)>n:
            break
        if np.linalg.norm(delta[chosen]-delta[j],axis=1).min()<clear:
            continue
        x=np.column_stack((X,a.profile(positions[j])))
        s=np.linalg.svd(a.proj@x,compute_uv=False)
        if s[-1]<=max(norm,s[0])*.012:
            continue
        X=x
        chosen.append(j)
    positions=[]
    for i,j in enumerate(chosen):
        q=rows[j]
        positions.append(dict(member=q['source_id'],ordinal=i,mag=magnitude(q),
                         east=delta[j,0],north=delta[j,1],radius=separation[j]))
    return X,positions,separation


def operators(a,X):
    M=a.proj@X
    op=np.linalg.pinv(M,rcond=1.e-8)@a.proj
    error=np.max(abs(op@X-np.eye(X.shape[1])))
    assert error<1.e-7
    # Components in the whitened complement of all fitted source profiles.
    h=X/a.noise[:,None]
    q,_=np.linalg.qr(h)
    complement=(np.eye(len(q))-q@q.T)/a.noise[None,:]
    assert np.max(abs(complement@X))<1.e-8*max(1.,np.linalg.norm(h))
    return op,complement,error


def fit(a,X):
    op,complement,error=operators(a,X)
    pixels=a.pixels-a.ref
    rates=pixels@op.T
    residual=pixels@complement.T
    residual-=residual.mean(axis=0)
    v,h=np.linalg.eigh(residual.T@residual)
    if v[-8]<1.e-12*v[-1] or v[-8]<=0:
        raise ValueError('rank of projected pixels')
    components=(residual@h[:,-8:]/np.sqrt(v[-8:]))[:,::-1]
    x=SimpleNamespace(times=a.times,cad=a.cad,flux=rates[:,0],components=components)
    single=a.proj@X[:,0]
    leverage=np.linalg.norm(op[0]*a.noise)*np.linalg.norm(single)
    coupling=single@(a.proj@X)/(single@single)
    return x,rates,coupling,leverage,error
