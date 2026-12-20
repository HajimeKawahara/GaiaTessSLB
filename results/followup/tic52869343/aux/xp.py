"""Compare the blue edge of the DR3 and DR4 XP spectra with field analogues."""
from xpgrab import candidates,sid
from gaialight import R,H,sys,Path,json,np,pd,Table
from scipy.optimize import least_squares

def measure(flux,w,X):
    norm=flux[:,(w>=510)&(w<610)].mean(axis=1)
    bands=[]
    for lo,hi in [(336,360),(340,370),(360,380),(380,404),(404,440),(440,500),(700,800),(850,950),(970,1022)]:
        f=flux[:,(w>=lo)&(w<hi)].mean(1)/norm
        y=-2.5*np.log10(f[1:])
        fit=least_squares(lambda b:X@b-y,np.linalg.lstsq(X,y,rcond=None)[0],loss='soft_l1',f_scale=.015)
        residual=y-X@fit.x
        delt=-2.5*np.log10(f[0])-fit.x[0]
        bands.append(dict(n=len(X),lo_nm=lo,hi_excl_nm=hi,observed_ratio=f[0],median_ratio=np.median(f[1:]),
                          fit_ratio=10**(-.4*fit.x[0]),excess_fraction=10**(-.4*delt)-1,residual_mag=delt,
                          robust_scatter_mag=1.4826*np.median(abs(residual-np.median(residual))),
                          bluer_count=int((residual<delt).sum())))
    return pd.DataFrame(bands)

def run(out):
    c=candidates().set_index('source_id')
    target=pd.read_csv(R/'twins.csv').set_index('source_id').loc[int(sid)]
    pars=['teff','mh','logg','ag','bp_rp']
    setx=np.array(c[pars],float)-np.array(target[pars],float)
    X=np.c_[np.ones(len(setx)),setx/np.std(setx,axis=0)]
    data={}
    for k in ['xp3.vot']+[f'xp_control_{i:02}.vot' for i in range(0,len(c),10)]:
        t=Table.read(R/k,format='votable')
        for x in t:
            assert not x['flux'].mask.any() and len(x['flux'])==343
            data[int(x['source_id'])]=np.asarray(x['flux'],float)
    assert set(data)==set(c.index)|{int(sid)}
    w=np.arange(336,1022,2)
    flux=np.array([data[int(sid)],*[data[a] for a in c.index]])
    measure(flux,w,X).to_csv(out/'xp.csv',index=False,float_format='%.9g')
    xp4=np.load(out/'xp4.npz')
    order=pd.Index(xp4['source_id']).get_indexer([int(sid),*c.index])
    assert (order>=0).all()
    tables=[]
    for basis in ['basic','value_added','smooth']:
        for use_bp_rp in [True,False]:
            check=measure(xp4[basis][order],xp4['nm'],X if use_bp_rp else X[:,:-1])
            check.insert(0,'use_bp_rp',use_bp_rp)
            check.insert(0,'basis',basis)
            tables.append(check)
    pd.concat(tables).to_csv(out/'xp4.csv',index=False,float_format='%.9g')
    phot=pd.read_csv(R/'skyphot.csv')
    master=pd.read_csv(R/'sky.csv').iloc[0]
    assert int(master.gaia_dr3_id1)==int(sid)
    sm={}
    for b in ['u','v']:
        keep=phot[(phot['filter']==b)&(phot.use_in_clipped==1)]
        assert len(keep)==master[b+'_ngood']
        best=keep.loc[keep.mag_psf.idxmin()]
        ok=keep[(keep.chi2_psf<10)&(keep.e_mag_psf<.05)]
        sm[b]=dict(count=len(keep),reliable=len(ok),median=ok.mag_psf.median(),rms=ok.mag_psf.std(),
                   full_range=float(ok.mag_psf.max()-ok.mag_psf.min()),
                   brightest={k:best[k] for k in ['image_id','mag_psf','e_mag_psf','mag_petro','e_mag_petro','mag_kron','chi2_psf']})
    cat=Table.read(R/'dr3ap.xml',format='votable')[0]
    assert int(cat['Source'])==int(sid)
    e=dict(DR3={k:float(cat[k]) for k in ['Teff','logg','__Fe_H_','A0']},sm=sm)
    for name,cols in [('nss_masses','m1 m1_lower m1_upper m2 m2_lower m2_upper fluxratio fluxratio_lower fluxratio_upper combination_method m1_ref'),
                      ('ap_emission','activityindex activityindex_uncertainty activityindex_input teff_espcs massaccrrate_espcs'),
                      ('ap_rvs','teff_gspspec_calib mh_gspspec_calib logg_gspspec_calib flags_gspspec'),
                      ('ap_xp','age_flame age_flame_lower age_flame_upper flags_flame mass_flame radius_flame lum_flame av_gspphot'),
                      ('gaia_source','ra dec parallax tentative_parallax_bias pmra pmdec ag mh logg teff phot_variable_flag phot_g_mean_mag')]:
        base=H.parent/'raw' if name in ['ap_xp','gaia_source'] else R
        t=pd.read_csv(base/(name+'.csv')).iloc[0]
        assert int(t.source_id)==int(sid)
        e[name]={k:t[k] for k in cols.split()}
    (out/'catalogs.json').write_text(json.dumps(e,indent=2,default=lambda x:x.tolist(),allow_nan=False)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]))
