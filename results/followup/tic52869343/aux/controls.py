"""Evaluate the same signed orbital sine in a local sample and subtract visit medians."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.table import Table
from astropy.time import Time
from zipfile import ZipFile
from gaialight import H,R,D
from getcontrols import select,sid

def fit(t,y,s):
    phi=2*np.pi*(t-np.median(D['epoch_btjd']))/np.median(D['period'])
    X=np.column_stack([np.sin(phi),np.ones(len(t)),np.cos(phi),-np.cos(2*phi),np.sin(2*phi)])/s[:,None]
    A=np.linalg.pinv(X)
    v=y/s
    est=A@v
    resid=v-X@est
    groups=np.cumsum(np.r_[0,np.diff(t)>1])
    score=np.bincount(groups,weights=resid*A[0])
    block=np.linalg.norm(score)*np.sqrt(len(t)/(len(t)-X.shape[1]))
    formal=np.linalg.norm(A[0])
    return dict(n=len(t),blocks=len(score),amplitude=est[0],formal=formal,block=block,
                z=est[0]/formal,block_z=est[0]/block,red_chi2=resid@resid/(len(t)-5))
def curves(t,mag,errors):
    src=np.asarray(t['source_id'])
    flags=np.array(list(t['phot_ccd_proc_flags']))
    obs=Time(2455197.5,np.array(t['g_obs_time'].filled(0.)),format='jd',scale='tcb').tdb.jd-2457000
    y=np.array(t['g_flux'].filled(np.nan))
    s=np.array(t['g_flux_error'].filled(np.nan))
    clean=(~t['g_obs_time'].mask)&(np.asarray(t['g_n_obs'])>=8)&np.all((flags[:,1:10]&192)==0,axis=1)&(s>0)&np.isfinite(y+s+obs)
    mask=clean.copy()
    # The same fixed conjunction masks in all fields.
    for name in ['epoch_btjd','secondary_btjd']:
        delta=obs-np.median(D[name])
        p=np.median(D['period'])
        mask&=abs(delta-np.round(delta/p)*p)>.45
    for star in np.unique(src):
        i=np.where(mask&(src==star))[0]
        k=i[np.argsort(obs[i])]
        full=np.flatnonzero(clean&(src==star))
        m=mag.loc[star]
        add=float(errors.loc[(errors.iloc[:,2]<=m)&(m<errors.iloc[:,3]),'AdditionalFluxError'].iloc[0])
        norm=np.median(y[clean&(src==star)])
        yield int(star),obs[k],1e6*(y[k]/norm-1),1e6*np.hypot(s[k],add)/norm,np.c_[obs[full],1e6*(y[full]/norm-1)]
def run(out,partial=False):
    stars=select()
    source=int(sid)
    mag=stars.set_index('source_id').phot_g_mean_mag.copy()
    mag.loc[source]=pd.read_csv(H.parent/'raw/gaia_source.csv').phot_g_mean_mag[0]
    with ZipFile(R/'renorm.zip') as z:
        errors=pd.read_csv(z.open(next(k for k in z.namelist() if k.endswith('AdditionalErrorsGfov.csv'))))
    paths=[R/'phot.vot',R/'testcontrols.dat']+[R/f'field_{i:03}.vot' for i in range(5,len(stars),10)]
    result,allpts,full=[],[],[]
    for path in paths:
        if partial and (not path.exists() or (path.name.startswith('field_') and not Path(str(path)+'.req').exists())):continue
        for star,t,y,s,ref in curves(Table.read(path,format='votable'),mag,errors):
            assert len(y)>15
            result.append(dict(source_id=star,**fit(t,y,s)))
            if star==source:
                target=(t,y,s)
            else:
                allpts.append(np.c_[t,y])
                full.append(ref)
    tab=pd.DataFrame(result).set_index('source_id')
    assert tab.index.is_unique and (partial or set(tab.index)==set(mag.index))
    tab.to_csv(out/'field.csv',float_format='%.9g')
    m=tab.loc[source]
    controls=tab.drop(index=source)
    check=dict(selection=len(stars),available=len(controls),target=m.to_dict(),comparisons={},differential={})
    for name in ['amplitude','z','block_z','red_chi2']:
        x=controls[name]
        check['comparisons'][name]=dict(median=np.median(x),mad_scale=1.4826*np.median(abs(x-np.median(x))),
            low=min(x),high=max(x),at_least_as_large=int(np.sum(x>=m[name])),absolute_tail=int(np.sum(abs(x)>=abs(m[name]))))
    t,y,s=target
    for count in [len(allpts),min(len(allpts),70)]:
        # Source files are in distance-ordered batches of ten.
        pool=np.vstack(allpts[:count])
        for window in [.012,.003]:
            use=[pool[np.abs(pool[:,0]-a)<window,1] for a in t]
            n=np.array([len(a) for a in use])
            ref=np.array([np.median(a) if len(a) else np.nan for a in use])
            k=n>=5
            if k.sum()<10:continue
            check['differential'][f'n{count}_dt{window}']=dict(median_matches=np.median(n[k]),
                reference_rms=np.std(ref[k]),raw=fit(t[k],y[k],s[k]),reference=fit(t[k],ref[k],s[k]),
                difference=fit(t[k],y[k]-ref[k],s[k]))
    # Apply the same correction to the entire target time series for the
    # sparse pulse check, preserving controls previously masked near conjunction.
    pool=np.vstack(full)
    from gaialight import estimate
    current=pd.read_csv(out/'gaia_phot.csv')
    comparison=[pool[abs(pool[:,0]-btjd)<.003,1] for btjd in current.btjd]
    assert min(len(q) for q,k in zip(comparison,current.g_use) if k)>=5
    current['comparison_ppm']=[np.median(q) if len(q) else np.nan for q in comparison]
    current['comparison_count']=[len(q) for q in comparison]
    current['g']-=current.comparison_ppm
    check['differential_pulse']=estimate(current,'g','default')
    check['centers']=current.loc[current.in_primary>.5,['btjd','g','comparison_ppm','comparison_count']].to_dict('records')
    (out/'control.json').write_text(json.dumps(check,default=lambda a:a.tolist(),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run(Path(sys.argv[1]),'--partial' in sys.argv)
