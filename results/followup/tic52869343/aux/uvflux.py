"""Forecast ultraviolet light without adding an unobserved band to the fit."""
from pathlib import Path
import sys, json
import numpy as np
from astropy.io import fits
from astropy.io.votable import parse_single_table
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares
from scripts.followup.inspect_382044802_sed import RAW, extinction, Photosphere
from slb5_epochs.atmosphere import spectra
import pandas as pd

HERE=Path(__file__).resolve().parent
R=HERE/'raw'
SOURCE=HERE.parent
BANDS=['FUV','NUV','u','v','g','r','i','z']
C=2.99792458e18
PC=3.085677581491367e18
RS=6.957e10
def dust(w):
    """CCM89 with R_V=3.1 extended across both GALEX bands."""
    x=1e4/w
    assert x.max()<=8
    y=np.maximum(x-5.9,0.)
    a=1.752-.316*x-.104/((x-4.67)**2+.341)-.04473*y*y-.009779*y**3
    b=-3.09+1.825*x+1.206/((x-4.62)**2+.263)+.213*y*y+.1207*y**3
    return np.where(x<=3.3,extinction(w),a+b/3.1)

def bands():
    return [parse_single_table(R/f'svo_{b}.xml').to_table() for b in BANDS]
def widths(w):
    z=np.diff(w)*.5
    return np.r_[z,0]+np.r_[0,z]
def photometry(w,filters):
    """Map incident F_nu in Jy to band mean F_nu using photon counting."""
    rows=[]; pivots=[]
    for f in filters:
        fw,ft=np.array(f['Wavelength'],float),np.array(f['Transmission'],float)
        assert w[0]<=fw[0] and w[-1]>=fw[-1]
        u=np.union1d(w[(w>=fw[0])&(w<=fw[-1])],fw)
        t=np.interp(u,fw,ft)/u*widths(u)
        t/=t.sum()
        j=np.searchsorted(w,u)
        a=(u-w[j-1])/(w[j]-w[j-1])
        row=np.bincount(j-1,weights=t*(1-a),minlength=len(w))+np.bincount(j,weights=t*a,minlength=len(w))
        rows.append(row)
        pivots.append(np.sqrt(t@(u*u)))
    np.testing.assert_allclose(np.array(rows).sum(1),1.,rtol=1e-10)
    return np.array(rows),pivots

def smag(jy):
    return -2.5*np.log10(jy/3631.)

def primary(extras=None):
    phot=pd.read_csv(SOURCE/'sed.csv').iloc[:8]
    ph=Photosphere()
    ck=[]
    temps=np.arange(5000,7251,250)
    for m in ['ckm05','ckp00']:
        row=[]
        for t in temps:
            tb=fits.getdata((SOURCE/'raw' if t<6000 else RAW)/f'{m}_{t}.fits',1)
            np.testing.assert_array_equal(ph.wave,tb['WAVELENGTH'])
            row.append([tb[g] for g in ['g35','g40','g45']])
        ck.append(row)
    ph.interpolator=RegularGridInterpolator(([-.5,0.],temps,[3.5,4.,4.5]),np.array(ck,float))
    obs=phot.observed.to_numpy()
    err=obs*np.hypot(.02,.4*np.log(10)*phot.error.to_numpy())
    def solve(g,m):
        def res(p):
            return np.r_[(ph.predict(p,g,m)[:8]-obs)/err,(p[1]-5.821)/.2,(p[2]-.22)/.1]
        fit=least_squares(res,[-20.55,5.82,.22],bounds=([-23,5.,0.],[-18,7.25,.7]),x_scale='jac')
        assert fit.success
        return fit.x,np.linalg.inv(fit.jac.T@fit.jac)
    q,cov=solve(4.4363,-.045)
    mask=(ph.wave>=(1200 if extras else 1250))&(ph.wave<=11000)
    w=ph.wave[mask]
    weight,piv=photometry(w,bands())
    k=dust(np.maximum(w,1250.))
    def project(p,g,m):
        f=ph.interpolator([[m,p[1]*1000,g]])[0,mask]*w*w/C*1.e23
        return weight@(10**(p[0]-.4*p[2]*k)*f)
    ref=project(q,4.4363,-.045)
    deriv=np.array([(smag(project(q+d,4.4363,-.045))-smag(project(q-d,4.4363,-.045)))/2e-5 for d in np.eye(3)*1e-5])
    sig=np.sqrt(np.diag(deriv.T@cov@deriv))
    cases=[]
    for g,m in [(4.4363,-.045),(4.44,-.25),(4.44,0.),(4.2,-.045),(4.5,-.045)]:
        p,_=solve(g,m)
        cases.append(dict(logg=g,mh=m,temperature_K=p[1]*1.e3,Av=p[2],AB=smag(project(p,g,m))))
    # Normalize a calibrated solar spectrum independently at the optical G band.
    sun=fits.getdata(R/'solar.fits',1)
    sw=np.array(sun['WAVELENGTH'],float)
    sf=np.array(sun['FLUX'],float)
    sweight,_=photometry(sw,bands())
    known=pd.read_csv(R/'SMstd.csv',skipinitialspace=True)
    refsun=known[known.object.str.contains('sun_reference')].iloc[0]
    solar_check=smag(sweight@(sf*sw**2/C*1e23))
    tab=np.array([refsun[b] for b in ['FUV_galex','NUV_galex']+[b.upper()+'_SM' for b in 'uvgriz']],float)
    grid,response,refG,zp=ph.filters[2]
    def solar(Av):
        red=sf*10**(-.4*Av*dust(np.maximum(sw,1250.)))
        norm=obs[2]/(zp*np.trapezoid(np.interp(grid,sw,red)*response,grid)/refG)
        return sweight@(norm*red*sw**2/C*1e23)
    sol=solar(q[2])
    if extras is not None:
        weight,extra_pivot=photometry(w,extras)
        sweight,_=photometry(sw,extras)
        extra_solar=solar(q[2])
        extra_ck=project(q,4.4363,-.045)
        weight=weight*(w>=3000)[None,:]
        sweight=sweight*(sw>=3000)[None,:]
        return extra_pivot,extra_ck,extra_solar,project(q,4.4363,-.045)/extra_ck,solar(q[2])/extra_solar
    sky=pd.read_csv(R/'sky.csv').iloc[0]
    meas=np.array([sky[b+'_psf'] for b in 'uvgriz'])
    data=dict(passbands=BANDS,pivot_A=piv,log10_scale=q[0],teff_K=q[1]*1000,Av=q[2],fit_covariance=cov,
              ck04_AB=smag(ref),ck04_local_sigma_mag=sig,ck04_sensitivity=cases,solar_AB=smag(sol),
              solar_check=dict(synthetic=solar_check,tabulated=tab,difference=solar_check-tab),
              sky_ab=meas,sky_uncertainty=[sky['e_'+b+'_psf'] for b in 'uvgriz'],
              sky_minus_ck04=meas-smag(ref)[2:],sky_minus_solar=meas-smag(sol)[2:])
    return data,ref,sol

def model_grid(kind,extras=None):
    rows=spectra(kind)
    g=np.array([a[0] for a in rows])
    t=np.array(sorted(set.intersection(*(set(r[2]) for r in rows))))
    t=t[(t>=3000)&(t<=40000)]
    w=rows[0][1]*1e10
    for _,ww,_ in rows:
        np.testing.assert_allclose(w,ww*1e10)
    mask=(w>=(1200 if extras else 1250))&(w<=12000)
    w=w[mask]
    matrix,_=photometry(w,extras or bands())
    # H_nu in erg s^-1 cm^-2 Hz^-1 sr^-1. Multiply by 4 pi exactly once.
    flux=4*np.pi*1e23*np.array([[models[T][mask] for T in t] for _,_,models in rows])
    av=np.linspace(0.,.7,15)
    fnu=np.array([(flux*(10**(-.4*a*dust(np.maximum(w,1250.)))))@matrix.T for a in av])
    return RegularGridInterpolator((av,g,t),np.log(np.maximum(fnu,1.e-100)))

def percentile(x):
    return np.percentile(x,[5,16,50,84,95],axis=0)
def atmospheres(o,ck,sun):
    d=np.load(SOURCE/'wd_samples.npz')
    N=len(d['period'])
    g=d['logg_wd'];t=d['t2'];radius=d['rwd_solar']
    scale=(radius*RS/PC*d['parallax']/1000)**2
    DA=model_grid('DA')
    av=np.full(N,o['Av'])
    q=np.array([av,g,t]).T
    f=np.exp(DA(q))*scale[:,None]
    x=pd.DataFrame()
    x['temperature_K']=[5000.,6676.,8000.,10000.,12000.,13729.,15000.,18000.,20000.,25000.,30000.,40000.]
    # Fixed radius examples isolate the temperature dependence.
    m=len(x)
    point=np.array([np.full(m,o['Av']),np.full(m,np.median(g)),x.temperature_K]).T
    flux=np.exp(DA(point))*np.median(scale)
    def colors(v):
        mag=smag(ck+v)
        return np.c_[mag[:,2]-mag[:,4],mag[:,3]-mag[:,4]]
    for b in range(4):
        x[BANDS[b]+'_wd_ab']=smag(flux[:,b])
        x[BANDS[b]+'_system_ab']=smag(flux[:,b]+ck[b])
        x[BANDS[b]+'_eclipse_fraction']=flux[:,b]/(ck[b]+flux[:,b])
    x['delta_u_minus_g'],x['delta_v_minus_g']=(colors(flux)-colors(np.zeros_like(flux))).T
    diffs=colors(f)-colors(np.zeros_like(f))
    examples={}
    for T in [8000,10000,12000,15000,20000]:
        msk=np.abs(t-T)<500
        examples[str(T)]=dict(draws=msk.sum(),wd_ab=percentile(smag(f[msk,:4])),
            system_ab=percentile(smag(ck[:4]+f[msk,:4])),
            uv_fraction=percentile((f/(ck+f))[msk,:4]))
    sens={}
    for label,primary_flux in [('ck04',ck),('solar',sun)]:
        total=primary_flux+f
        sens[label]=dict(system_ab=percentile(smag(total)[:,:5]),wd_fraction=percentile((f/total)[:,:5]),
                fraction_wd_dominates=np.mean(f>primary_flux,axis=0),
                fraction_wd_over_ten_percent=np.mean(f/total>.1,axis=0),
                fraction_brighter_than_fuv={str(limit):np.mean(smag(total[:,0])<limit) for limit in [20,21,22,23,24,25]})
    # Preserve the joint mass, radius, gravity and distance dependence.
    ts=[8000,10000,12000,15000,20000,25000]
    tt=np.array(ts)
    test=np.array([np.full(len(tt),o['Av']),np.full(len(tt),9.),tt]).T
    he=model_grid('He')
    check=smag(np.exp(he(test)))-smag(np.exp(DA(test)))
    av_err=np.sqrt(o['fit_covariance'][2,2])
    p=point.copy()
    p[:,0]+=av_err
    slope=smag(np.exp(DA(p)))-smag(np.exp(DA(point)))
    z=dict(quantile_levels=[5,16,50,84,95],conditional_examples=examples,distance_pc=percentile(1000/d['parallax']),
           reference_radius_Rsun=np.median(radius),reference_logg=np.median(g),
           reference_scale=np.median(scale),N=N,wd_ab=percentile(smag(f)[:,:5]),
           delta_u_g_v_g=percentile(diffs),primary_models=sens,
           helium_sensitivity=dict(temperatures_K=ts,logg=9.,He_minus_DA_ab=check[:,:4]),
           extinction_sensitivity=dict(delta_Av=av_err,temperatures_K=x.temperature_K.values,delta_wd_ab=slope[:,:4]))
    return x,z

def field():
    from astropy.coordinates import SkyCoord
    u=pd.read_csv(R/'master.csv')
    g=pd.read_csv(R/'twins.csv')
    a=g.merge(u,left_on='source_id',right_on='gaia_dr3_id1')
    sid=5583084926455785728
    target=a[a.source_id==sid].iloc[0]
    assert len(a[a.source_id==sid])==1 and target.object_id==32356292
    ctrl=a[(a.source_id!=sid)&(a['flags']==0)&(a.blended==0)&(a.class_star>.9)&
           (a.teff-5821).abs().lt(250)&(a.logg-4.44).abs().lt(.25)&
           (a.mh+.045).abs().lt(.25)&(a.bp_rp-.898).abs().lt(.06)&(a.ag-.233).abs().lt(.16)&
           (a.ruwe<1.3)&(a.phot_variable_flag=='NON_VARIABLE')&(a.e_u_psf<.03)&(a.e_v_psf<.03)&
           (a.e_g_psf<.02)&(a.e_r_psf<.02)&(a.parallax/a.parallax_error>20)].copy()
    assert ctrl.source_id.nunique()==len(ctrl)
    def inputs(x):
        return np.array([x.bp_rp, x.teff/1000, x.logg, x.mh, x.ag,x.g_psf-x.r_psf,x.r_psf-x.i_psf]).T
    def colors(x):
        return np.array([x.u_psf-x.g_psf,x.v_psf-x.g_psf]).T
    truth=colors(target)
    distances=np.abs(inputs(ctrl)-inputs(target))
    close=np.all(distances[:,:5]<[.03,.12,.15,.15,.08],axis=1)
    comparisons={}
    for mode,keep in [('gaia',[0,1,2,3,4]),('ground',[5,6])]:
        X=inputs(ctrl)[:,keep]-inputs(target)[keep]
        X=np.c_[np.ones(len(X)),X]
        Y=colors(ctrl)
        best=[]
        for y,y0 in zip(Y.T,truth):
            fit=least_squares(lambda b:X@b-y,np.linalg.lstsq(X,y,rcond=None)[0],loss='soft_l1',f_scale=.03)
            res=y-X@fit.x
            offset=y0-fit.x[0]
            best.append(dict(predicted=fit.x[0],residual=offset,control_MAD_sigma=1.4826*np.median(np.abs(res-np.median(res))),
                             bluer_fraction=np.mean(res<offset)))
        comparisons[mode]=best
    # Check against nearby AIS detections. This is a magnitude-truncated control.
    uv=parse_single_table(R/'gal_uv.xml').to_table(use_names_over_ids=True)
    star=SkyCoord(ctrl.ra.to_numpy(),ctrl.dec.to_numpy(),unit='deg')
    coord=SkyCoord(np.array(uv['RAJ2000']),np.array(uv['DEJ2000']),unit='deg')
    j,sep,_=star.match_to_catalog_sky(coord)
    ok=(sep.arcsec<3)&(uv['Nafl'][j]==0)&(uv['e_NUVmag'][j]<.3)
    nuv=np.asarray(uv['NUVmag'][j[ok]])-ctrl.phot_g_mean_mag.to_numpy()[ok]+target.phot_g_mean_mag
    return dict(match_rows=len(a),n_controls=len(ctrl),n_close=int(close.sum()),target_u_g_v_g=truth,linear_controls=comparisons,
                controls=percentile(colors(ctrl)),close=percentile(colors(ctrl)[close]),ais_matched=len(nuv),
                ais_scaled_nuv_ab=percentile(nuv) if len(nuv) else None)
def write_json(path,record):
    path.write_text(json.dumps(record,indent=2,default=lambda v:v.tolist(),allow_nan=False)+'\n')
if __name__=='__main__':
    out=Path(sys.argv[1])
    main,ck,sun=primary()
    grid,result=atmospheres(main,ck,sun)
    grid.to_csv(out/'uv_grid.csv',index=False,float_format='%.9g')
    write_json(out/'uv.json',dict(primary=main,field=field(),DA=result))
