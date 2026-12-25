"""Estimate the flux of the two nearest Gaia sources in individual ZTF frames.

Fit a common pixel-integrated elliptical Moffat PSF and small translation
to field stars only. Hold their shape fixed in the bright-star halo.
Keep the response to a change of flux at the tested position equal to
one, including when masking saturated columns. A Gaia position predicts
the center of each measurement even when no catalog photometry exists.
"""
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.optimize import least_squares

from scripts.pixels.tic52869343 import catalog_positions

YY,XX=np.indices((13,13),dtype=float)-6.
SHIFT=np.arange(-1,2)/3.
GLY,GLX=np.meshgrid(SHIFT,SHIFT)
MODES=('halo','quadratic','core','wing','shift')


def profile(x,y,par):
    dx,dy,width,e,tilt,b=par
    a=width*.5/np.sqrt(np.expm1(np.log(2.)/b))
    # The area of this ellipse is independent of e and tilt.
    xx=(x[...,None]-dx+GLX.ravel())/a
    yy=(y[...,None]-dy+GLY.ravel())/a
    rr=(xx*np.exp(-e)+tilt*yy)**2+(yy*np.exp(e))**2
    return np.mean((1.+rr)**-b,axis=-1)*((b-1.)/(np.pi*a*a))


def field(data,rows,header):
    image=np.array(data,float)
    mid=float(header['OBSJD'])+float(header['EXPTIME'])/172800.
    xy=catalog_positions(rows,2000.+(mid-2451545.)/365.25,WCS(header))
    level=np.nanmedian(image)
    sigma=1.4826*np.nanmedian(abs(image-level))
    assert sigma>0. and np.isfinite(xy).all()
    shape=np.array(image.shape[::-1])
    mag=np.array([float(q['phot_g_mean_mag'] or '99') for q in rows])
    patches={}
    for j,pos in enumerate(xy):
        if mag[j]>18.7 or min(np.r_[pos,shape-1-pos])<7:
            continue
        c,r=np.rint(pos).astype(int)
        z=image[r-6:r+7,c-6:c+7]
        x,y=XX+c-pos[0],YY+r-pos[1]
        unsat=np.isfinite(z)&(z<float(header['SATURATE'])*.9)
        a=SimpleNamespace(z=z-level,x=x,y=y,usable=unsat,r=np.hypot(x,y),j=j)
        patches[j]=a
    return SimpleNamespace(patches=patches,xy=xy,noise=sigma,sky=level,mag=mag,gain=float(header['GAIN']),
                           seeing=float(header['SEEING']),zp=float(header['MAGZP']))


def ref_mask(stamp,j):
    d=np.linalg.norm(stamp.xy-stamp.xy[j],axis=1)
    neighbors=(d>0.)&(d<7.)&(stamp.mag<stamp.mag[j]+3.5)
    if neighbors.any() or d[0]<30. or not 12.5<stamp.mag[j]<17.6:
        return False
    a=stamp.patches[j]
    k=a.r<4.8
    if not a.usable[k].all():
        return False
    return np.nanmax(a.z[a.r<1.6])-np.nanmedian(a.z[k])>12.*stamp.noise


def calibrate(stamp):
    selected=[v for j,v in stamp.patches.items() if ref_mask(stamp,j)]
    if len(selected)<3:
        raise ValueError('too few reference stars')
    x,y,z=np.array([[p.x.ravel(),p.y.ravel(),p.z.ravel()] for p in selected]).transpose(1,0,2)
    use=np.hypot(x,y)<4.8
    z=np.where(use,z,0.)
    noise=np.sqrt(stamp.noise**2+np.maximum(z,0.)/stamp.gain+(.033*z)**2)
    weights=use/noise
    def obj(q):
        psf=profile(x,y,q)
        model=np.stack([psf,np.ones_like(x),x,y],axis=2)
        B=model*weights[:,:,None]
        yz=z*weights
        coef=np.linalg.solve(B.transpose(0,2,1)@B,B.transpose(0,2,1)@yz[:,:,None])
        return ((B@coef)[:,:,0]-yz)[use]
    init=[0.,0.,np.clip(stamp.seeing*.9,1.1,3.9),0.,0.,3.]
    fit=least_squares(obj,init,bounds=([-.7,-.7,.72,-.30,-.50,1.45],[.7,.7,5.,.30,.50,9.]),
                      loss='soft_l1',xtol=2.e-6,ftol=2.e-6,max_nfev=50)
    if not fit.success:
        raise ValueError('psf did not converge')
    return fit.x,[p.j for p in selected],np.median(abs(fit.fun)),np.mean(abs(fit.fun)>4.)


def measure(stamp,j,par,mode):
    a=stamp.patches[j]
    x,y=a.x,a.y
    # Relative location of the saturated primary in the detector.
    east,north=stamp.xy[0]-stamp.xy[j]+par[:2]
    ax,ay=x-east,y-north
    rad=np.maximum(np.hypot(ax,ay),2.)
    close=j in (1,2)
    mask=1.5 if mode=='halo' else {'core':1.8,'wing':.8,'quadratic':1.5,'shift':1.5}[mode]
    limit=4.1 if mode=='core' else 5.4
    ok=a.usable&(a.r<limit)
    if close:
        ok&=(abs(ax)>mask)&(rad>6.0)&(abs(ay)>.9)
    if ok.sum()<26 or (ok&(a.r<1.6)).sum()<3:
        return None
    # Nuisances account for sloping and curved halo light, including
    # the steepest radial change of the saturated source.
    terms=[np.ones_like(x),x,y,x*x,y*y,x*y]
    if mode!='quadratic' and close:
        terms.append((10./rad)**3)
    p=profile(x,y,par)
    if mode=='shift':
        for i in (0,1):
            change=np.eye(6)[i]*.02
            terms.append((profile(x,y,par+change)-profile(x,y,par-change))/.04)
    # Fit the local flux with fixed weights, including the image-level
    # background noise. No clip on the central brightness or residual.
    E=np.sqrt(stamp.noise**2+np.maximum(a.z[ok],0.)/stamp.gain)
    k=np.stack([t[ok] for t in terms],axis=1)
    Q=np.linalg.qr(k/E[:,None],mode='reduced')[0]
    h=p[ok]/E
    res=h-Q@(Q.T@h)
    beta=res/(res@res)
    op=beta/E
    assert np.isclose(op@p[ok],1.) and np.max(abs(op@k))<1.e-7
    rate=op@a.z[ok]
    errors=np.linalg.norm(beta)
    v=a.z[ok]/E-h*rate
    scatter=(v-Q@(Q.T@v))
    assert np.isclose(op@(a.z[ok]+500.*p[ok])-rate,500.,atol=1.e-6,rtol=0.)
    return dict(rate=rate,error=errors,retained=(res@res)/(h@h),efficiency=p[ok].sum(),
                pixels=int(ok.sum()),mad=1.4826*np.median(abs(scatter)),maxres=np.max(abs(scatter)),
                star_x=stamp.xy[j,0]+par[0],star_y=stamp.xy[j,1]+par[1],
                primary_dx=east,primary_dy=north,primary_distance=np.hypot(east,north))


def analyze(path,obs,stars):
    with fits.open(path) as h:
        hd=h[0].header
        assert int(hd['DBPID'])==obs['pid']
        assert int(hd['FIELDID'])==obs['field']
        assert str(hd['FILTER'])=='ZTF_'+obs['filter'][-1]
        assert abs(hd['EXPTIME']-obs['exptime'])<.01
        data=field(h[0].data,stars,hd)
    meta=dict(pid=obs['pid'],filter=obs['filter'],zp=data.zp,noise=data.noise,
              sky=data.sky,seeing=data.seeing)
    try:
        par,selected,mad,frac=calibrate(data)
    except ValueError as exc:
        return dict(meta,status=str(exc)),[]
    meta.update(zip(('dx','dy','fwhm','ellipticity','tilt','power'),par,strict=True))
    meta.update(comparison=len(selected),error_median=mad,large=frac,status='measured')
    out=[]
    for j in [1,2,*selected]:
        if j not in data.patches:
            continue
        for mode in MODES:
            if j>2 and mode!='halo':
                continue
            row=measure(data,j,par,mode)
            if row is not None:
                factor=10.**(.4*(26.-data.zp))
                out.append(dict(pid=obs['pid'],member=stars[j]['source_id'],position=j,mode=mode,
                           filter=obs['filter'],standard=row['rate']*factor,uncertainty=row['error']*factor,**row))
    return meta,out
