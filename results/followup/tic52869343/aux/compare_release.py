"""Check time, pixel, ephemeris and result overlap with a public candidate release."""
from read_release import *
from checks import T,P,t0,p as gaia_period,sectors,curves,avg,forced
from astropy.io import fits
import numpy as np,sys
def pixels():
    out=[]
    for sector in sectors:
        key=next(k[len(p):] for k in z.namelist() if 'inputs/ffis_tic52869343/' in k and f's{sector:04}' in k)
        with zipfile.ZipFile(f'raw/s{sector}.zip') as our, fits.open(io.BytesIO(our.read(our.namelist()[0]))) as x, fits.open(io.BytesIO(read(key))) as y:
            a,b=x[1].data,y[1].data
            assert x[1].header['SECTOR']==y[1].header['SECTOR']==sector
            dx,dy=[int(y[1].header[k]-x[1].header[k]) for k in ['1CRV4P','2CRV4P']]
            # The FFI names can include different path prefixes.
            assert len(a)==len(b) and np.array_equal(a['CADENCENO'],b['CADENCENO'])
            assert np.array_equal(a['QUALITY'],b['QUALITY'])
            ny,nx=b['FLUX'].shape[1:]
            def different(col):
                v=a[col][:,dy:dy+ny,dx:dx+nx]
                w=b[col]
                return int(np.sum(~((v==w)|(np.isnan(v)&np.isnan(w)))))
            out.append(dict(sector=sector,frames=len(a),nx=nx,ny=ny,dx=dx,dy=dy,
                time_max_s=np.nanmax(abs(a['TIME']-b['TIME']))*86400,
                different_flux=different('FLUX'),different_err=different('FLUX_ERR')))
    return out
def stack(x,err):
    weight=err**-2
    height=weight@x/weight.sum()
    sd=1/np.sqrt(weight.sum())
    return dict(n=len(x),positive=int((x>0).sum()),ppm=height,err=sd,snr=height/sd)
def main(out):
    nblobs=verify()
    published=json.loads((base/'skydex-release.json').read_text())
    release=json.loads(read('results/p2_verification_results.json'))['candidate_B_tic52869343']
    eph=release['ephemeris_and_chronology']
    assert str(release['metadata']['gaia_dr4_source_id'])=='5583084926455785728'
    checks=pixels()
    assert all(row['time_max_s']==row['different_flux']==row['different_err']==0 for row in checks)
    yr=tab('results/cand_b_2027_ephemeris.csv')
    cmp=tab('results/tic52869343_per_cycle_prf.csv')
    cmp['j']=cmp.cycle_k+133
    assert list(cmp.j)==[0,1,2,45,46,47,133,170,171,172,173,174]
    assert (np.abs(cmp.t_center_btjd-(eph['refined_t0_btjd']+cmp.cycle_k*eph['refined_p_d']))<1./86400).all()
    other=release['self_lensing_extractions_all12']
    tests={}
    for pre,field in [('', 'local_linear_9h'),('quad_','local_quadratic_12h')]:
        q=stack(cmp[pre+'mean_ppm'],cmp[pre+'err_ppm'])
        tests[field]=q
        assert abs(q['ppm']-other[field]['mean_ppm'])<.06 and abs(q['err']-other[field]['err_ppm'])<.06
    lc={s:curves(s,'weighted') for s in sectors}
    def calc(clock,p0,tbase,span=1,cut=False):
        selection=lc.copy()
        if cut:
            time,f,cad,s=lc[110]
            m=(time<4360.05)|(time>4360.60)
            selection[110]=(time[m],f[m],cad,s)
        d=pd.DataFrame(forced(selection,epoch=tbase,period=p0,span=span))
        vals=stack(d.amp,d.err)
        tests[clock]=vals
        return d.rename(columns={'amp':clock,'err':clock+'_err','c':clock+'_center','s':'sector'})
    w=np.load('wd_samples.npz')
    epochs=w['epoch_btjd'];periods=w['period']
    opt=[('original',P,T),('gaia',gaia_period,t0+np.round((T-t0)/gaia_period)*gaia_period),
         ('published_gaia',eph['gaia_p_d'],eph['gaia_t0_btjd']-133*eph['gaia_p_d']),
         ('published_fit',eph['refined_p_d'],eph['refined_t0_btjd']-133*eph['refined_p_d']),
         ('joint',np.median(periods),np.median(epochs))]
    for name,p0,tbase in opt:
        cmp=cmp.merge(calc(name,p0,tbase),how='left',on=['j','sector'])
    cmp=cmp.merge(calc('published_half',*opt[3][1:],span=.5),how='left',on=['j','sector'])
    calc('original_gap_mask',P,T,cut=True)
    calc('published_gap_mask',*opt[3][1:],cut=True)
    cmp['joint_q025'],cmp['joint_q50'],cmp['joint_q975']=np.quantile(epochs[:,None]+periods[:,None]*cmp.j.values,[.025,.5,.975],axis=0)
    cmp['published_minus_joint_min']=(cmp.t_center_btjd-cmp.joint_q50)*1440
    assert cmp.loc[cmp.original.isna(),'sector'].tolist()==[7]
    assert np.allclose(cmp.original.dropna(),pd.read_csv('amplitudes.csv').amp)
    # Compare a fixed grid maximum and posterior predictions separately.
    cmp['grid_in_joint_95']=(cmp.t_center_btjd>cmp.joint_q025)&(cmp.t_center_btjd<cmp.joint_q975)
    ref=tab('results/tic52869343_joint_posterior_samples.csv').query('cut=="all_2018_2026"')
    assert len(ref)==1000 and np.allclose(ref.resampled_uniform_weight,.001)
    yref=ref.Tconj_S87_btjd.to_numpy()[:,None]+ref.P_d.to_numpy()[:,None]*cmp.cycle_k.values
    cmp['ref_q025'],cmp['ref_q50'],cmp['ref_q975']=np.quantile(yref,[.025,.5,.975],axis=0)
    cmp['posterior_delta_min']=1440*(cmp.ref_q50-cmp.joint_q50)
    cmp['intervals_overlap']=(cmp.ref_q025<cmp.joint_q975)&(cmp.joint_q025<cmp.ref_q975)
    def posterior(param):return np.percentile(param,[2.5,16,50,84,97.5]).tolist()
    empirical_posterior={key:posterior(ref[key]) for key in ['P_d','e','M1_msun','M2_msun','R1_rsun','abs_b']}
    empirical_posterior['predict_20261219']=posterior(ref.Tconj_S87_btjd+ref.P_d*43)
    empirical_posterior['local_20261219']=posterior(epochs+periods*176)
    empirical_posterior['local_P']=posterior(periods)
    cmp.to_csv(out/'comparison.csv',index=False,float_format='%.11g')
    yr['cycle']=yr.cycle_k+133
    cc=yr.merge(pd.read_csv('predictions.csv'),on='cycle')
    cc['global_minus_joint_min']=(cc.btjd_tdb-cc['median'])*1440
    cc['center_within_joint_95']=(cc.btjd_tdb>=cc.q025)&(cc.btjd_tdb<=cc.q975)
    cc.to_csv(out/'forecast_comparison.csv',index=False,float_format='%.12g')
    high=tab('results/competing_models_bic.csv')
    models=high[high.target=='TIC_52869343']
    empirical=dict(external_strict_gaia=eph['zero_tuning_gaia_ephem_quad'],
                   external_refined=other['local_quadratic_12h'],model_scores=models.set_index('model')['dbic_vs_null'].to_dict())
    output=dict(tag=published['tag_name'],published_at=published['published_at'],source=published['html_url'],
        commit=json.loads((base/'skydex-tree.json').read_text())['sha'],checked_blobs=nblobs,
        gaia_clock=dict(days=eph['gaia_p_d'],btjd=eph['gaia_t0_btjd']),
        refined_clock=dict(days=eph['refined_p_d'],btjd=eph['refined_t0_btjd']),
        external=empirical,overlap=checks,means=tests,cycles=len(cmp),
        grid_inside_local_95=int(cmp.grid_in_joint_95.sum()),posterior_intervals_overlap=int(cmp.intervals_overlap.sum()),
        posterior_delta_min=cmp.posterior_delta_min.to_list(),published_posterior=empirical_posterior,max_timing_difference_min=float(abs(cmp.published_minus_joint_min).max()),
        forecast=cc[cc.center_type=='global'][['cycle','btjd_tdb','median','global_minus_joint_min','center_within_joint_95']].to_dict('records'))
    (out/'release.json').write_text(json.dumps(output,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
