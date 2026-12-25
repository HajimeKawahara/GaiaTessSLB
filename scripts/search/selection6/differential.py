"""Differential TESS photometry without an absolute reference flux.

Project the interpolated TESS PRF at the catalog WCS position against
a sloping sky and two image derivatives. Curve amplitudes are electron
rates, not fractions of a possibly negative net reference.
"""
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.pixels.tic52869343 import get_prf, mad, sky_matrix
from . import ROOT
from .aperture_levels import images
from .epoch_checks import pin
from . import prf, repeat_images, six_visits


def projector(ref, noise, center):
    """Whiten by the pixel errors before removing the nuisance subspace."""
    yy,xx=np.indices(ref.shape)
    x,y=center
    b=np.stack([np.ones_like(xx),xx-x,yy-y,*np.gradient(ref)],axis=-1).reshape(len(noise),-1)
    u,s,_=np.linalg.svd(b/noise[:,None],full_matrices=False)
    q=u[:,s>s[0]*1.e-10]
    return (np.eye(len(noise))-q@q.T)/noise[None,:]


def detector(star, record, pins):
    sector=int(record['sector'])
    file=ROOT/record['file']
    data=images(file,float(star['ra']),float(star['dec']),record['raw_sha256'])
    t,frames,x,y=data
    with fits.open(file) as h:
        hdr=h[1].header
        assert int(hdr['SECTOR'])==sector and hdr['TIMESYS']=='TDB'
        cam,ccd=int(hdr['CAMERA']),int(hdr['CCD'])
        cadence=hdr['TIMEDEL']
        wcs=WCS(h[2].header)
        col,row=hdr['1CRV4P']+x,hdr['2CRV4P']+y
    model,refs,epoch=get_prf(cam,ccd,sector,col,row)
    pin(pins,ROOT/f'data/raw/prf/{epoch}_cam{cam}_ccd{ccd}.html')
    for v in refs:
        pin(pins,ROOT/v['path'],v['sha256'])
    xy=np.array([x,y])
    sky=sky_matrix(wcs,xy)
    shape=frames.shape[1:]
    def profile(loc):
        return model.locate(*loc,shape).ravel()
    pixels=frames.reshape(len(t),-1)
    ref=np.median(frames,axis=0)
    noise=np.median(abs(np.diff(pixels,axis=0)),axis=0)*1.4826/np.sqrt(2)
    if not np.all(np.isfinite(noise)) or np.median(noise)<=0:
        raise ValueError('unusable pixel noise')
    noise=np.maximum(noise,np.median(noise)*.05)
    proj=projector(ref,noise,xy)
    return SimpleNamespace(times=t,pixels=pixels,cad=cadence,shape=shape,center=xy,sky=sky,wcs=wcs,
                           profile=profile,proj=proj,noise=noise,ref=ref.ravel(),sector=sector)


def fit_target(a):
    """Four/eight nuisance components use only the complement of a target pulse."""
    f=a.profile(a.center)
    g=a.proj@f
    if g@g<1.e-14:
        raise ValueError('degenerate target profile')
    op=(g@a.proj)/(g@g)
    assert np.isclose(op@f,1.)
    a.flux=(a.pixels-a.ref)@op
    im=repeat_images.orthogonal(a.pixels-a.ref,f,a.noise)
    v,h=np.linalg.eigh(im.T@im)
    if v[-8]<=1.e-14*v[-1]:
        raise ValueError('degenerate image components')
    a.components=((im@h[:,-8:])/np.sqrt(v[-8:]))[:,::-1]
    return a


def stats(a,center,period,width,half):
    """Calibration at off-event times on the same FFI exposure sequence."""
    grid=np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,width/5,np.ptp(a.times)/160))
    res=[]
    for c in grid:
        if abs(prf.offset(c,center,period/2))<min(.18*period,half+width/2):
            continue
        m=six_visits.fit(a.times,c,a.cad,width,half)
        if m is not None:
            q=repeat_images.regression(m,a.flux,a.components)
            if q is not None:
                res.append(q[:,0]*q[:,1])
    if len(res)<20:
        raise ValueError('fewer than 20 comparison windows')
    bias=np.median(res,axis=0)
    scale=np.array([mad(v) for v in np.array(res).T])
    if not (np.all(np.isfinite(bias+scale)) and np.all(scale>0)):
        raise ValueError('invalid comparison noise')
    return bias,scale,np.array(res)


def photo(a,c,w,half,ctrl):
    m=six_visits.fit(a.times,c,a.cad,w,half)
    if m is None:
        return dict(status='sparse')
    q=repeat_images.regression(m,a.flux,a.components)
    if q is None:
        return dict(status='rank loss')
    bias,scale,refs=ctrl
    row=dict(status='measured',core=int(m.n),illuminated=int(m.support),
             coverage=m.coverage,controls=len(refs))
    for j,name in enumerate(repeat_images.MODES):
        y,k=q[j]
        value=y-bias[j]/k
        err=scale[j]/k
        row.update({name+'_eps':value,name+'_err':err,name+'_snr':value/err,
                    name+'_ge':int((refs[:,j]>=y*k).sum()),name+'_info':(k/q[0,1])**2})
    return row
