"""Measure the star at a known position in the public SPHEREx cutouts."""
import sys,tarfile,io,json,hashlib,warnings
from pathlib import Path
import pandas as pd
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.table import Table
from astropy.time import Time
from astropy import log
from astropy.utils.exceptions import AstropyWarning
from scipy.ndimage import map_coordinates
from scipy.interpolate import RegularGridInterpolator
from uvflux import extinction,C,RAW,HERE,R,SOURCE
warnings.filterwarnings('ignore',category=AstropyWarning)
log.setLevel('ERROR')
def spectrum(model):
    f=[]
    for m in ['ckm05','ckp00']:
        rows=[]
        for temp in [5750,6000]:
            t=fits.getdata((SOURCE/'raw' if temp<6000 else RAW)/f'{m}_{temp}.fits',1)
            rows.append([t[g] for g in ['g40','g45']])
        f.append(rows)
    w=t['WAVELENGTH'].astype(float)
    interp=RegularGridInterpolator(([-.5,0],[5750,6000],[4,4.5]),np.array(f,float))
    v=interp([[-.045,model['teff_K'],4.4363]])[0]
    flux=v*w*w/C*1e26*10**(model['log10_scale']-.4*model['Av']*extinction(w))
    def band(lam,width):
        u=lam+np.linspace(-.5,.5,41)*width
        return np.average(np.interp(u*1e4,w,flux),weights=1/u)
    return band
def fit(f,meta,stars,predict):
    img=f['IMAGE'].data.astype(float)
    h=f['IMAGE'].header
    assert 'MJy' in h['BUNIT']
    obs=h['OBSID']
    variant=meta['url'].split('/spherex/')[1].split('/')[0]
    wt=1./f['VARIANCE'].data.astype(float)
    flags=f['FLAGS'].data
    time=Time(h['MJD-AVG'],format='mjd')
    yr=time.jyear-2017.5
    ra=(stars.ra+yr*stars.pmra.fillna(0)/3.6e6/np.cos(np.deg2rad(stars.dec))).to_numpy()
    dec=(stars.dec+yr*stars.pmdec.fillna(0)/3.6e6).to_numpy()
    wcs=WCS(h,fobj=f).celestial
    xx,yy=wcs.world_to_pixel_values(ra,dec)
    x=xx[0];y=yy[0]
    ix,iy=np.rint([x,y]).astype(int)
    result=dict(obsid=obs,detector=int(h['DETECTOR']),release=variant,mjd=h['MJD-AVG'],x=x,y=y,
                nx=img.shape[1],ny=img.shape[0],url=meta['url'],sha256=meta['sha256'])
    def skip(reason):return dict(**result,status=reason)
    if min(x,y,img.shape[1]-1-x,img.shape[0]-1-y)<4:return skip('edge')
    flag=np.bitwise_or.reduce(flags[iy-1:iy+2,ix-1:ix+2].ravel())
    result.update(center_flags=int(flag))
    if flag&~(1<<21):return skip('flags')
    dx=x+1-h['CRPIX1A']
    dy=y+1-h['CRPIX2A']
    a=f['WCS-WAVE'].data[0]
    interp=RegularGridInterpolator((a['Y'],a['X']),a['VALUES'])
    lam,width=interp([[dy+1,dx+1]])[0]
    # Solid angle from the local sky Jacobian, including the SIP distortion.
    ar,dr=wcs.pixel_to_world_values(np.array([x,x+1,x]),np.array([y,y,y+1]))
    area=abs(np.linalg.det(np.deg2rad([ar[1:]-ar[0],dr[1:]-dr[0]])))*np.cos(np.deg2rad(dec[0]))
    result.update(wavelength_um=lam,width_um=width,area_sr=area,predicted_mJy=predict(lam,width))
    psfs=f['EPSF'].data
    j=np.argmin((psfs['XCENTER']-dx)**2+(psfs['YCENTER']-dy)**2)
    epsf=psfs['EPSF'][j].astype(float)
    over=f['EPSF'].header['OVSMPX']
    assert epsf.shape==(33,33) and over==5 and np.isfinite(epsf).all()
    yn,xn=np.indices(img.shape)
    good=((flags&~(1<<21))==0)&np.isfinite(img+wt)&(wt>0)
    d=np.hypot(xn-x,yn-y)
    core=good&(d<5.5)
    if np.sum(core)<60:return skip('masked')
    def shape(x0,y0):
        k=map_coordinates(epsf,[16+over*(yn-y0),16+over*(xn-x0)],order=3)
        return k/k.sum()
    cat=[shape(a,b) for a,b in zip(xx,yy) if np.hypot(a-x,b-y)<5.2]
    result['n_fit']=len(cat)
    def solve(psf,other=True,weighted=True):
        profiles=[psf]+(cat[1:] if other else [])
        X=np.column_stack([a[core] for a in [*profiles,xn-x,yn-y,np.ones_like(img)]])
        s=np.sqrt(wt[core]) if weighted else np.ones(core.sum())
        cov=np.linalg.inv((X*s[:,None]).T@(X*s[:,None]))
        v=cov@(X.T@(s*s*img[core]))
        return v[0]*area*1e9,np.sqrt(cov[0,0])*area*1e9,np.sum(((img[core]-X@v)*s)**2)/(len(X)-len(v))
    flux,err,chi=solve(cat[0])
    inner=good&(d<2.5)
    bg=np.median(img[good&(d>=3)&(d<5.5)])
    aperture=(img[inner]-bg).sum()/cat[0][inner].sum()*area*1.e9
    # Check positional sensitivity with a first-order fit to the PSF derivatives.
    shift=[(shape(x+.01,y)-shape(x-.01,y))/.02,(shape(x,y+.01)-shape(x,y-.01))/.02]
    X=np.column_stack([p[core] for p in [cat[0],*shift,*cat[1:],xn-x,yn-y,np.ones_like(img)]])
    v=np.linalg.lstsq(X,img[core],rcond=None)[0]
    result.update(mJy=flux,sigma_mJy=err,chi2=chi,aperture_mJy=aperture,
                  single_mJy=solve(cat[0],False)[0],equal_mJy=solve(cat[0],True,False)[0],
                  shift_x=v[1]/v[0],shift_y=v[2]/v[0],center_wave_um=psfs['CWAVE'][j])
    return dict(**result,status='clean')
def rows(tar):
    if tar:
        with tarfile.open(R/'spx.tar','r:') as f:
            for p in f:
                if not p.name.endswith('.fits'):continue
                data=f.extractfile(p).read()
                meta=json.loads(f.extractfile(f.getmember(p.name+'.req')).read())
                yield data,meta
    else:
        for p in sorted((R/'spx').glob('*.fits.req')):
            yield p.with_suffix('').read_bytes(),json.loads(p.read_text())
def run(out,partial=False):
    g=pd.read_csv(R/'gclose.csv').sort_values('phot_g_mean_mag')
    stars=g[g.phot_g_mean_mag<19.8].reset_index(drop=True)
    assert stars.source_id[0]==5583084926455785728
    model=spectrum(json.load(open(out/'uv.json'))['primary'])
    data=[]
    for buf,meta in rows(not partial):
        assert meta['http_status']=='200' and not meta['curl_exit'] and hashlib.sha256(buf).hexdigest()==meta['sha256']
        with fits.open(io.BytesIO(buf)) as f:
            data.append(fit(f,meta,stars,model))
    a=pd.DataFrame(data)
    assert not a.duplicated(['obsid','detector']).any()
    if not partial:assert len(a)==506
    b=a[a.status=='clean'].copy()
    print('statuses',a.status.value_counts().to_dict())
    for k in ['mJy','equal_mJy','single_mJy','aperture_mJy']:b[k+'_ratio']=b[k]/b.predicted_mJy
    rowsout=[]
    for tag,groups in [('all',b),('dr1',b[b.release=='dr1']),('qr3',b[b.release=='qr3'])]:
        for det,t in groups.groupby('detector'):
            r=t.mJy_ratio
            ans=dict(release=tag,detector=det,n=len(r),lo=t.wavelength_um.min(),hi=t.wavelength_um.max(),
                  ratio=r.median(),robust_sigma=1.4826*(r-r.median()).abs().median(),median_snr=(t.mJy/t.sigma_mJy).median(),
                  equal=t.equal_mJy_ratio.median(),single=t.single_mJy_ratio.median(),aperture=t.aperture_mJy_ratio.median(),
                  shift_pixels=np.median(np.hypot(t.shift_x,t.shift_y)),median_chi2=t.chi2.median())
            rowsout.append(ans)
    a.to_csv(out/'spx.csv',index=False,float_format='%.10g')
    pd.DataFrame(rowsout).to_csv(out/'spx_bands.csv',index=False,float_format='%.8g')
if __name__=='__main__':
    with np.errstate(divide='ignore',invalid='ignore'):
        run(Path(sys.argv[1]),'--partial' in sys.argv)
