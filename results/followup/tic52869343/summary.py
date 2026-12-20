"""Physical posterior summaries, timing predictions and ensemble diagnostics."""
from joint import *
from scripts.followup.wd_cooling_age import CoolingGrid
from scipy.stats import norm,rankdata
import sys
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.utils import iers
iers.conf.auto_download=False

def posterior(case,steps=4000,burn=1000):
    name='dark_null' if case=='null' else case+'_weighted'
    d=np.load(f'{name}_{steps}.npz')
    z=d['chain'][burn//5:]
    y=d['stats'][burn//5:]
    q={k:v for k,v in zip(d['names'],np.moveaxis(z,-1,0))}
    extras=dict(tc_offset=q.pop('lambda0'),K=q.pop('m2'))
    q.update(m2=y[...,6],lambda0=y[...,7])
    extras.update(**dict(zip(['logpost','logAL','logRV','logPhot','logprior_jac','retrograde_prob'],np.moveaxis(y,-1,0)[:6])))
    return q,extras

def summarize(case,steps,burn):
    params,extra=posterior(case,steps,burn)
    shape=extra['K'].shape
    q={k:v.ravel() for k,v in params.items()}
    ds={k:v.ravel() for k,v in extra.items()}
    dark=case!='wd'
    d=jax.jit(jax.vmap(ns.derived if dark else da.derived))(q)
    d={k:np.asarray(v) for k,v in d.items()}
    np.testing.assert_allclose(d['K_kms'],ds['K'],atol=1e-9,rtol=0)
    assert all(np.isfinite(x).all() for x in d.values())
    x=T+90*P+ds['tc_offset']-90*q['period']
    def refine(t,q,d):
        def sep(t):
            a,b=da.phot_positions(t,q,d)
            return jnp.sum((a-b)[...,:2]**2,axis=-1)
        def step(i,c):
            a,b,h=sep(c+jnp.array([-.0001,0.,.0001]))
            return c+jnp.clip(.00005*(a-h)/(a-2*b+h),-.25,.25)
        c=jax.lax.fori_loop(0,5,step,t)
        unit=q['r1']*RSUN_AU
        return c,jnp.sqrt(sep(c))/unit
    fn=jax.jit(jax.vmap(refine))
    tc,b=map(np.asarray,fn(x,q,d))
    ts,bs=map(np.asarray,fn(x+.5*q['period'],q,d))
    def peak(t,q):
        if dark:return (ns.primary_curve(t,q,1/144,15)-1)*1e6
        return (da.light_curve(t,q,1/144,15)-1)*1e6
    eval_peak=jax.jit(jax.vmap(peak))
    v=2*np.pi*d['a_au']/q['period']*(1+q['k'])/np.sqrt(1-d['e']**2)
    dur=2*q['r1']*RSUN_AU*np.sqrt(np.maximum(0,1-b*b))/v
    ds.update(epoch_btjd=tc,secondary_btjd=ts,secondary_shift_days=ts-tc-.5*q['period'],impact=b,secondary_impact=bs,
              duration_hours=dur*24,peak_ppm=np.asarray(eval_peak(tc,q)),inclination_offset_deg=np.rad2deg(np.arcsin(q['cosi'])),
              f_mass=q['m2']**3*(1-q['cosi']**2)**1.5/(q['m1']+q['m2'])**2,
              ellip_ppm=1.e6*1.3*q['m2']/q['m1']*(q['r1']*RSUN_AU/d['a_au'])**3*(1-q['cosi']**2))
    if not dark:
        ds.update(cooling_Gyr=CoolingGrid().age(q['m2'],q['t2'])/1e9)
    values=q|ds|d
    out=[]
    for key,v in values.items():
        pcts=np.percentile(v,[2.5,16,50,84,95,97.5])
        # Means over all 32 interacting walkers within each independent ensemble.
        a=v.reshape(shape[0],2,4,16).mean(axis=(1,3)).T
        halves=np.vstack([a[:,:a.shape[1]//2],a[:,-(a.shape[1]//2):]])
        def splitr(vals):
            z=norm.ppf((rankdata(vals)-.375)/(vals.size+.25)).reshape(vals.shape)
            return np.sqrt(1-1/z.shape[1]+np.var(z.mean(axis=1),ddof=1)/np.var(z,axis=1,ddof=1).mean())
        rhat=max(splitr(halves),splitr(abs(halves-np.median(halves)))) if np.std(v)>0 else np.nan
        mcse=np.std(a.mean(axis=1),ddof=1)/2
        out.append([key,*pcts,mcse,rhat,*a.mean(axis=1)])
    frame=pd.DataFrame(out,columns=['parameter','q025','q16','median','q84','q95','q975','mcse_mean','ensemble_mean_split_rhat','ens1','ens2','ens3','ens4'])
    frame.to_csv(case+'_summary.csv',index=False)
    np.savez(case+'_samples.npz',**values,shape=shape)
    result=dict(steps=steps,burn=burn,n=len(tc),transiting_fraction=float(np.mean(b<1)),secondary_fraction=float(np.mean(bs<1)),
                negative_cosi=float(np.mean(ds['retrograde_prob'])),above_1p30=float(np.mean(q['m2']>1.30)),above_1p28=float(np.mean(q['m2']>1.28)),
                mass_mean_mcse=float(np.std(q['m2'].reshape(shape[0],2,4,16).mean(axis=(0,1,3)),ddof=1)/2),
                max_ensemble_mean_rhat=float(frame.ensemble_mean_split_rhat.max()))
    Path(case+'_diagnostics.json').write_text(json.dumps(result,indent=2))
    print(case,result,flush=True)
    if case=='wd':
        times=[]
        for j in range(175,199):
            ep=tc+j*q['period']
            v=np.percentile(ep,[2.5,16,50,84,97.5])
            times.append([j,*v,Time(v[2]+2457000,format='jd',scale='tdb').isot])
        tab=pd.DataFrame(times,columns=['cycle','q025','q16','median','q84','q975','bjd_tdb_calendar'])
        from astropy.coordinates import get_body_barycentric
        from astropy.constants import c
        direction=SkyCoord(float(nss['ra'])*u.deg,float(nss['dec'])*u.deg).cartesian
        for k in ['q025','q16','median','q84','q975']:
            bary=Time(tab[k].values+2457000,format='jd',scale='tdb')
            earth=bary
            for _ in range(3):
                earth=bary-(get_body_barycentric('earth',earth).dot(direction)/c).to(u.s)
            tab[k+'_utc']=earth.utc.isot
        tab.to_csv('predictions.csv',index=False)
if __name__=='__main__':summarize(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
