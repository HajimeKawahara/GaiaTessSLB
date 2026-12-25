"""Fixed-time, multi-sector difference images with an explicit PRF response.

The origin is the propagated Gaia position. All detector projections, even
the time filters, are common to the grid and the comparison stars. The
conditional test removes a specified second emitter separately at each
visit. Controls use whole images at off-epoch times within each sector.
"""
from types import SimpleNamespace
import numpy as np
from scripts.pixels.tic52869343 import mad


def op(m,components):
    """Return temporal weights of unit response and inverse white-noise gain."""
    if not components.shape[1]:
        w=m.w
    else:
        s=components[m.sl]
        z=np.column_stack((m.base,s/np.maximum(1.e-15,np.linalg.norm(s,axis=0))))
        h=m.h-z@np.linalg.lstsq(z,m.h,rcond=1.e-10)[0]
        if h@h<.002*(m.h@m.h):
            return None
        w=h/(h@h)
        assert np.max(abs(w@z))<1.e-7
    assert abs(w@m.h-1.)<1.e-7
    return w,1./np.linalg.norm(w)


def filtered(a,models,components):
    images=[]
    ks=[]
    for j,m in enumerate(models):
        v=op(m,components)
        if v is None:
            assert j
            continue
        w,k=v
        images.append((w@(a.pixels[m.sl]-a.ref))*k)
        ks.append(k)
    # Every component used in the three-star fits is orthogonal to their
    # PRFs. For a general position this remains a fixed-filter approximation.
    return np.array(images),np.array(ks)


def information(a,models,components,profiles,level,project):
    """Projected profile products, with off-time calibration at the origin.

    Per-pixel whitening need not make the covariance isotropic. Trial
    coordinates therefore include their own empirical off-time scatter.
    """
    y,k=filtered(a,models,components)
    assert len(k)>30
    z=y@project.T
    v=profiles@project.T
    norm=np.linalg.norm(v[0])
    x=z@(v[0]/norm)
    scale=mad(x[1:])
    assert scale>0.
    h=v*(k[0]*level*1.e-6/scale)
    d=z/scale
    # Center the scores of the individual profiles by their off-time
    # medians, not the pixels. This recovers the frozen solo statistic.
    j=h@h.T[:,:3]
    score=d@h.T
    center=np.median(score[1:],axis=0)
    return SimpleNamespace(h=h,d=d,numerator=score-center,denominator=np.sum(h*h,axis=1),
                           k=k,expected=j,scale=scale)


def residual(j,source,other):
    """An exactly nulled profile at one other sky position."""
    s,n=j.h[source],j.h[other]
    assert s@s>0 and n@n>0
    a=float((s@n)/(n@n))
    w=s-a*n
    assert np.isclose(w@n,0.,atol=1.e-10) and w@s>0.
    x=j.d@w
    scale=mad(x[1:])
    assert scale>0.
    vals=(x-np.median(x[1:]))/(w@s)
    err=scale/(w@s)
    return vals,err,a,(s@n)/np.sqrt((s@s)*(n@n))


def combine(slices,choices):
    num=sum(j.numerator[index] for j,index in zip(slices,choices,strict=True))
    den=sum(j.denominator for j in slices)
    z=num/np.sqrt(den)
    gain=sum(j.expected for j in slices)/np.sqrt(den)[:,None]
    assert np.allclose(np.diag(gain[:3]),np.sqrt(den[:3]))
    return z,den,gain


def locate(z,xy):
    best=np.argmax(z,axis=1)
    val=np.max(z,axis=1)
    return best,val,np.linalg.norm(xy[best],axis=1)


def inject(z,xy,gain,amplitude):
    """At fixed clock, add the predicted response to each off-time draw."""
    best,peak,radius=locate(z+gain[None,:]*amplitude,xy)
    return best,peak,radius


def robust(x):
    med=np.median(x,axis=0)
    return 1.4826*np.median(abs(x-med),axis=0)


def pair(slices,choices,source,other):
    terms=[residual(j,source,other) for j in slices]
    w=np.array([v[1]**-2 for v in terms])
    y=np.stack([t[0][idx] for t,idx in zip(terms,choices,strict=True)])
    flux=np.average(y,axis=0,weights=w)
    err=1./np.sqrt(sum(w))
    single=np.array([v[0][0]/v[1] for v in terms])
    top=np.argmax(single)
    a=np.delete(w,top)
    return dict(source=source,removed=other,ppm=flux[0],error=err,z=flux[0]/err,
                positive=int(sum(single>0)),best=single[top],
                drop_z=(np.average(np.delete(y[:,0],top),weights=a)*np.sqrt(sum(a)) if len(a) else None),
                off_ge=int(sum(flux[1:]>=flux[0])),off_mad=mad(flux[1:]),
                min_corr=min(v[3] for v in terms),max_corr=max(v[3] for v in terms))
