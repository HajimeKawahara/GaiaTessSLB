"""Look for large, repeating G-band pulses in resolved Gaia sources at conjunction."""
from gaialight import *
from astropy.table import vstack
def run(out):
    cat=pd.read_csv(R/'gclose.csv').set_index('source_id')
    blends=pd.read_csv(out/'blends.csv').query("anchor=='reference'").set_index('gaia')
    near=vstack([Table.read(R/f'near_{i}.vot',format='votable') for i in [0,4,8]])
    assert set(near['source_id'])==set(cat.index)-{5583084926455785728}
    times=pd.read_csv(out/'gaia_phot.csv')
    target=times[(times.in_primary>.5)&times.g_use]
    with ZipFile(R/'renorm.zip') as z:
        errors=pd.read_csv(z.open(next(k for k in z.namelist() if k.endswith('AdditionalErrorsGfov.csv'))))
    samples=[]
    for star in blends.index[1:]:
        a=near[near['source_id']==star]
        tm=Time(2455197.5,np.asarray(a['g_obs_time']),format='jd',scale='tcb').tdb.jd-2457000.
        mag=cat.loc[star,'phot_g_mean_mag']
        add=errors.loc[(errors.iloc[:,2]<=mag)&(mag<errors.iloc[:,3]),'AdditionalFluxError']
        flags=np.array(list(a['phot_ccd_proc_flags']))[:,1:10]&192
        good=np.all(flags==0,axis=1)
        f=np.asarray(a['g_flux'],float)
        sd=np.asarray(a['g_flux_error'],float)
        keep=np.isfinite(f+sd)&(sd>0)
        med=np.median(f[keep])
        robust=1.4826*np.median(abs(f[keep]-med))/med
        for row in target.itertuples():
            ix=np.flatnonzero(keep&(np.abs(tm-row.btjd)<.001))
            fields=['tic','sep_arcsec','flux_ratio','required_fractional_rise']
            res={k:blends.at[star,k] for k in fields}
            res.update(source_id=str(star),G=mag,n=len(a),target_btjd=row.btjd,in_primary=row.in_primary,
                       robust_scatter=robust,maximum_rise=np.max(f[keep]/med-1))
            if len(ix):
                j,=ix
                corr=np.hypot(sd[j],add.iloc[0])/med if len(add) else np.nan
                res.update(offset_seconds=(tm[j]-row.btjd)*86400,n_af=a['g_n_obs'][j],clear_af=good[j],
                    fractional_change=f[j]/med-1,formal=sd[j]/med,corrected=corr,
                    target_ppm_if_gray=(f[j]/med-1)*1.e6*res['flux_ratio'])
            samples.append(res)
    pd.DataFrame(samples).to_csv(out/'neighbors.csv',index=False,float_format='%.11g')
if __name__=='__main__':run(Path(sys.argv[1]))
