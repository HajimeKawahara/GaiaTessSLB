"""Held-out Gaia epoch photometry at the pre-existing DA ephemeris."""
from pathlib import Path
from zipfile import ZipFile
import json,sys
import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.table import Table
from astropy.utils import iers
iers.conf.auto_download=False
H=Path(__file__).resolve().parent
R=H/'raw'
D=dict(np.load(H.parent/'wd_samples.npz'))
def exposure(t,secondary=False):
    p=D['period']
    tc=D['secondary_btjd' if secondary else 'epoch_btjd']
    half=D['duration_hours']/48
    if secondary:
        half=half*np.sqrt(np.maximum(0.,1-D['secondary_impact']**2)/(1-D['impact']**2))*(1+D['k'])/(1-D['k'])
    shift=np.array([time-tc-np.round((time-tc)/p)*p for time in t])
    return np.mean(abs(shift)<half,axis=1),np.median(shift,axis=1),np.mean((abs(shift)<half)*D['peak_ppm'],axis=1)
def read():
    phot=Table.read(R/'phot.vot',format='votable')
    ccd=Table.read(R/'ccdg.vot',format='votable')
    assert set(phot['source_id'])==set(ccd['source_id'])=={5583084926455785728}
    obs=pd.read_csv(H.parent/'raw/gaia_source.csv').iloc[0]
    flags=np.array(list(phot['phot_ccd_proc_flags']))
    af={int(r['transit_id']):r for r in ccd}
    good=np.array([np.isfinite(af[i]['af_flux'].filled(np.nan)) for i in phot['transit_id']])
    used=good&((flags[:,1:10]&192)==0)
    assert used.sum()==obs.phot_g_n_obs
    t=Time(2455197.5,np.array(phot['g_obs_time']),format='jd',scale='tcb').tdb.jd-2457000
    q,dt,pred=exposure(t)
    s,st,_=exposure(t,True)
    theta=2*np.pi*(t-np.median(D['epoch_btjd']))/np.median(D['period'])
    out=pd.DataFrame(dict(transit=phot['transit_id'],btjd=t,primary_time_days=dt,secondary_time_days=st,
            in_primary=q,in_secondary=s,box_ppm=pred,angle=theta,n_g=phot['g_n_obs'],n_good=used.sum(axis=1)))
    z=ZipFile(R/'renorm.zip')
    errors={}
    for band,name,j in [('g','Gfov',1),('bp','Bp',10),('rp','Rp',11)]:
        f=obs['phot_'+band+'_mean_flux']
        mag=obs['phot_'+band+'_mean_mag']
        a=pd.read_csv(z.open(next(k for k in z.namelist() if k.endswith('AdditionalErrors'+name+'.csv'))))
        # Use the bin containing the mean catalog magnitude.
        add=float(a.loc[(a.iloc[:,2]<=mag)&(mag<a.iloc[:,3]),'AdditionalFluxError'].iloc[0])
        y=np.array(phot[band+'_flux'].filled(np.nan),float)
        dy=np.array(phot[band+'_flux_error'].filled(np.nan),float)
        m=np.isfinite(y+dy)&(dy>0)
        if band=='g':
            m&=(out.n_g.to_numpy()>=8)&(out.n_good.to_numpy()==out.n_g.to_numpy())
        else:
            m&=(flags[:,j]&192)==0
            assert m.sum()==obs['phot_'+band+'_n_obs']
        out[band+'_use']=m
        out[band]=(y/f-1)*1e6
        out[band+'_sd']=np.hypot(dy,add)/f*1e6
        errors[band]=dict(extra_electron_s=add,median_formal_ppm=np.median(dy[m])*1e6/f,
                          median_corrected_ppm=np.median(out.loc[m,band+'_sd']))
    return out.sort_values('btjd'),errors
def estimate(t,b,mode):
    used=t[b+'_use'] if mode!='loose' else (t.n_g>=8)
    if mode=='exact':used=(t.n_g==9)&(t.n_good==9)
    x=t[used]
    phase=x.angle.to_numpy()
    y=x[b].to_numpy()
    sd=x[b+'_sd'].to_numpy()
    dt=x.btjd.to_numpy()
    # Block correlation check uses successive visits within one day.
    groups=np.cumsum(np.r_[0,np.diff(dt)>1])
    h=np.array([np.ones(len(y)),np.sin(phase),-np.cos(2*phase),np.cos(phase),np.sin(2*phase)]).T
    p=x.in_primary.to_numpy()
    eclipse=-x.in_secondary.to_numpy()
    X=np.column_stack([h,p,eclipse])/sd[:,None]
    A=np.linalg.pinv(X)
    fit=A@(y/sd)
    err=np.linalg.norm(A,axis=1)
    res=y/sd-X@fit
    meat=np.array([A[:,groups==g]@res[groups==g] for g in np.unique(groups)])
    block=np.sqrt((meat**2).sum(0)*len(y)/(len(y)-X.shape[1]))
    # The two closest primary points define the center test, fixed by time only.
    use=(p>.9)
    base=(p<.01)&(np.abs(eclipse)<.01)
    pairs=np.triu_indices(len(y),k=1)
    i,j=pairs
    accept=base[i]&base[j]&(groups[i]!=groups[j])
    stat=np.mean(y[use]) if use.sum() else None
    sample=.5*(y[i[accept]]+y[j[accept]])
    # Residualize against a sinusoid and its first harmonic for a pulse control.
    H=h/sd[:,None]
    Q=np.linalg.qr(H)[0]
    proj=np.eye(len(y))-Q@Q.T
    yp=proj@(y/sd)
    zp=proj@(p/sd)
    score=float(zp@yp/np.linalg.norm(zp)) if np.linalg.norm(zp)>0 else None
    shifts=2*np.pi*np.arange(1,8193)/8193
    dist=((phase[None,:]-shifts[:,None]+np.pi)%(2*np.pi)-np.pi)*np.median(D['period'])/(2*np.pi)
    sigma=np.std(D['epoch_btjd'][:,None]+np.round((dt-np.median(D['epoch_btjd']))/np.median(D['period']))*D['period'][:,None],axis=0)
    from scipy.special import ndtr
    hw=np.median(D['duration_hours'])/48
    prob=ndtr((hw-dist)/sigma)-ndtr((-hw-dist)/sigma)
    x0=(prob/sd)@proj
    norm=np.linalg.norm(x0,axis=1)
    keep=(norm>=.5*np.linalg.norm(zp))&(norm>1e-12)&(np.minimum(shifts,2*np.pi-shifts)>.10)
    s=(x0[keep]@yp)/norm[keep]
    return dict(n=len(x),blocks=int(groups.max()+1),rms_ppm=np.std(y),
        estimates_ppm=fit,formal_errors_ppm=err,block_errors_ppm=block,
        chi2=res@res,dof=len(x)-len(fit),n_center=int(use.sum()),mean_center_ppm=stat if use.sum() else None,
        center_pairs=len(sample),brighter_pairs=np.sum(sample>=stat) if use.sum() else None,
        pulse_score=score,phase_comparison=int(len(s)),larger_score=int(np.sum(s>=score)) if score is not None else None)
def run(out):
    t,sd=read()
    t.to_csv(out/'gaia_phot.csv',index=False,float_format='%.12g')
    fit={b:estimate(t,b,'default') for b in ['g','bp','rp']}
    fit.update(g_loose=estimate(t,'g','loose'),g_full=estimate(t,'g','exact'))
    record=dict(errors=sd,columns=['offset','beaming','ellipsoidal','cos_phi','sin_2phi','primary','secondary'],measurements=fit)
    (out/'gaia_phot.json').write_text(json.dumps(record,default=lambda a:a.tolist(),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':
    run(Path(sys.argv[1]))
