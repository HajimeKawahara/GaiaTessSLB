"""Resolve the effect of orbital smearing in Gaia DR4 RVS spectra."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from astropy.table import Table
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize_scalar

H=Path(__file__).resolve().parent
R=H/'raw'
wave=np.linspace(846.,870.,961)
c=299792.458
def vot(name):
    return Table.read(R/(name+'.vot'),format='votable')
def factor(rv):
    return np.sqrt((1+rv/c)/(1-rv/c))
def main(out):
    full=vot('rvsepoch')
    mean=vot('meanrvs')[0]
    cat=pd.read_csv(R/'allrv.csv').iloc[0]
    flags=pd.read_csv(H.parent/'raw/epoch_rv.csv')
    rv=pd.read_csv(H.parent/'raw/epoch_rv_valid.csv').sort_values('btjd_tdb')
    assert len(full)==len(flags)==53 and len(rv)==52
    assert set(full['source_id'])=={5583084926455785728} and int(mean['combination_method'])==2
    idx={k:i for i,k in enumerate(full['transit_id'])}
    tr=full[[idx[k] for k in rv.transit_id]]
    np.testing.assert_allclose(tr['obs_time_rv'].value,rv.obs_time_rv_tcb_offset_days,atol=1.e-8,rtol=0)
    y=np.stack([f.filled(np.nan) for f in tr['flux']]).astype(float)
    s=np.stack([f.filled(np.nan) for f in tr['flux_error']]).astype(float)
    wt=np.where(np.isfinite(y+s)&(s>0),1/s**2,0.)
    y=np.nan_to_num(y)
    q=pd.read_csv(H.parent/'wd_summary.csv').set_index('parameter')['median']
    b=np.load(H.parent/'bands.npz')
    v1=np.interp(((rv.btjd_tdb.to_numpy()-b['t0'])/b['P'])%1,b['phase'],b['RV'][2])
    vbar=cat.radial_velocity_single
    v2=q.gamma-(v1-q.gamma)*q.m1/q.m2
    groups={'solar':[],'lateK':[],'cool':[]}
    refs=[]
    for key in ['reference','coolref']:
        for row in pd.read_csv(R/(key+'.csv')).itertuples():
            name=('cool_' if key=='coolref' else 'ref_')+str(row.source_id)
            if not (R/(name+'.vot')).exists():continue
            rec=vot(name)[0]
            assert int(rec['source_id'])==row.source_id and rec['combination_method']==1
            f=rec['flux'].filled(np.nan)
            model='cool' if key=='coolref' else ('lateK' if row.teff<5200 else 'solar')
            good=np.isfinite(f)
            groups[model].append(np.interp(wave,wave[good],f[good]))
            refs.append(dict(model=model,source_id=str(row.source_id),teff_K=row.teff,logg=row.logg,mh=row.mh,
                SNR=row.rvs_spec_sig_to_noise))
    assert [len(v) for v in groups.values()]==[5,3,3]
    tmpl={k:np.median(v,axis=0) for k,v in groups.items()}
    def align(v):
        knots=wave*factor(v)[:,None]
        def samp(f):return np.array([np.interp(x,wave,a,left=0,right=0) for x,a in zip(knots,f)])
        weights=samp(wt).sum(0)
        return np.divide(samp(wt*y).sum(0),weights,where=weights>0,out=np.full_like(wave,np.nan))
    def shift(f,v):
        return np.interp(wave/factor(v)[:,None],wave,f)-1.
    const=align(np.full(len(y),vbar))
    empirical=align(rv.radial_velocity_kms.to_numpy())
    orbit=align(v1)
    avg=mean['flux'].filled(np.nan)
    table=pd.DataFrame(dict(wavelength_nm=wave,mean=avg,constant=const,aligned=orbit,measured=empirical,**tmpl))
    table.to_csv(out/'rvs.csv',float_format='%.9g',index=False)
    centers=[850.035,854.445,866.452]
    delta=np.min(abs(wave[:,None]-centers),axis=1)
    depth={}
    for name,f in list(table.items())[1:]:
        depth[name]=[np.mean(f[abs(wave-w)<.05]) for w in centers]
    def solve(vfirst,source='solar',second=None,selection=None,sw=wt,broaden=0.,vel=v2,spectrum=y):
        # The affine continuum in each epoch is projected out of both templates.
        W=sw*(abs(wave-858)<11.6)
        if selection is not None:W=W*selection
        assert np.isfinite(W).all()
        prof=[shift(tmpl[source],vfirst)]
        if second is not None:
            cool=tmpl[second]
            if broaden>0:cool=gaussian_filter1d(cool,broaden*858/c/.025)
            prof.append(shift(cool,vel))
        B=np.column_stack([np.ones_like(wave),(wave-858)/12])
        raw=np.stack([spectrum-1.,*prof],axis=-1)
        BW=B.T[None,:,:]*W[:,None,:]
        proj=(raw-B@np.linalg.pinv(BW@B)@(BW@raw))*np.sqrt(W)[:,:,None]
        T=proj[:,:,1:]
        Y=proj[:,:,:1]
        M=T.transpose(0,2,1)@T
        bvec=T.transpose(0,2,1)@Y
        inv=np.linalg.inv(M.sum(0))
        coef=inv@bvec.sum(0)
        residual=(Y-T@coef)[:,:,0]
        influence=(inv@(bvec-M@coef))[:,:,0]
        groups=np.cumsum(np.r_[0,np.diff(rv.btjd_tdb)>1])
        grouped=np.eye(groups.max()+1)[groups].T@influence
        cov=grouped.T@grouped*len(grouped)/(len(grouped)-1)
        sym=np.sqrt(np.diag(cov))
        result=dict(coef=coef[:,0],formal=np.sqrt(np.diag(inv)),cluster=sym,
                    chi2=np.sum(residual**2),n=int((W>0).sum()),blocks=len(grouped))
        return result
    values=dict(constant=solve(np.full(len(y),vbar)),orbital=solve(v1),measured=solve(rv.radial_velocity_kms.to_numpy()),
         lateK=solve(v1,'lateK'),cool=solve(v1,'cool'),reversed=solve(2*q.gamma-v1),
         clean=solve(v1,selection=(np.asarray(tr['deblended_ccds'])[:,None]==0)),
         outside_Ca=solve(v1,selection=(delta>.55)))
    secondaries={k:solve(v1,second=k) for k in tmpl}
    secondaries.update(broad=solve(v1,second='cool',broaden=50.),
        no_Ca=solve(v1,second='cool',selection=(delta>.55)),clean=solve(v1,second='cool',
        selection=(np.asarray(tr['deblended_ccds'])[:,None]==0)),equal_weight=solve(v1,second='cool',sw=(wt>0).astype(float)))
    # Replace ten percent of primary light with a cooler spectrum at the
    # predicted opposite velocity. Keep the actual pixel noise and missing data.
    injections={}
    for j,sec in enumerate(groups['cool']):
        clean=y+.10*(shift(sec,v2)-shift(tmpl['solar'],v1))
        test=solve(v1,second='cool',spectrum=clean)
        injections[refs[-3+j]['source_id']]=dict(recovered=test['coef'][1],increment=test['coef'][1]-secondaries['cool']['coef'][1])
    ktest=minimize_scalar(lambda k:solve(q.gamma+(v1-q.gamma)*k/q.K_kms)['chi2'],bounds=(5,130),method='bounded')
    result=dict(n=len(y),mean_combination_method=int(mean['combination_method']),deblended_transits=int(sum(tr['deblended_ccds']>0)),
        common_velocity_kms=float(vbar),gamma_kms=q.gamma,K_fit_kms=ktest.x,K2_kms=q.K_kms*q.m1/q.m2,
        sb2_flags=int(sum(flags.rv_assumed_sb2)),emission_flags=int(sum(flags.emission_lines)),
        core_flux=depth,line_centers_nm=centers,refs=refs,primary=values,companion=secondaries,injections_10pct=injections)
    (out/'rvs.json').write_text(json.dumps(result,indent=2,allow_nan=False,default=lambda x:x.tolist())+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
