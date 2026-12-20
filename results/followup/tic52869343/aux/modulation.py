"""Test fixed orbital phase and simple beaming predictions on withheld Gaia fluxes."""
import json,sys
from zipfile import ZipFile
import numpy as np
from astropy.table import Table
from gaialight import R,H,D,Path
import pandas as pd

def checks(tab):
    p=Table.read(R/'phot.vot',format='votable')
    t=Table.read(H.parent/'raw/epoch_astrometry.vot',format='votable')
    angs={r['transit_id']:float(np.ma.median(r['scan_pos_angle'])) if r['scan_pos_angle'].count() else np.nan for r in t}
    gates={r['transit_id']:r['transit_acq_flags'] for r in p}
    tab['scan']=np.deg2rad([angs[i] for i in tab.transit])
    tab['flag']=[gates[i] for i in tab.transit]
    rv=pd.read_csv(H.parent/'raw/epoch_rv_valid.csv')
    phase=(rv.btjd_tdb-np.median(D['epoch_btjd']))*(2*np.pi/np.median(D['period']))
    test=np.polyfit(np.sin(phase),rv.radial_velocity_kms,1)
    tab=tab.merge(rv[['transit_id','radial_velocity_kms']],how='left',left_on='transit',right_on='transit_id')
    def one(b,case):
        mask=tab[b+'_use']
        if case=='loose':mask=tab.n_g>=8
        if case=='full':mask=(tab.n_g==9)&(tab.n_good==9)
        if case=='scan':mask=mask&tab.scan.notna()
        if case=='pair':mask=mask&tab.radial_velocity_kms.notna()
        mask=mask&(tab.primary_time_days.abs()>.45)&(tab.secondary_time_days.abs()>.45)
        if case=='trim':mask=mask&(tab[b].abs()<3*tab[b+'_sd'])
        if case=='first':mask=mask&(tab.btjd<900)
        if case=='last':mask=mask&(tab.btjd>=900)
        if case=='drop1631':mask=mask&((tab.btjd-1631).abs()>1)
        data=tab[mask]
        time=data.btjd.to_numpy()
        a=data.angle.to_numpy()
        phi=data.scan.to_numpy()
        y=data[b].to_numpy()
        err=data[b+'_sd'].to_numpy()
        fixed=np.sin(a)
        if case=='pair':fixed=(np.median(D['gamma'])-data.radial_velocity_kms.to_numpy())/np.median(D['K_kms'])
        X=np.column_stack([fixed,np.ones(len(y)),np.cos(a),-np.cos(2*a),np.sin(2*a)])
        if case=='scan':X=np.c_[X,np.sin(phi),np.cos(phi),np.sin(2*phi),np.cos(2*phi),np.sin(4*phi),np.cos(4*phi),time/1000]
        if case=='windows':
            flags=np.unique(data.flag)
            X=np.c_[X,np.array([data.flag==f for f in flags[1:]]).T]
        if case=='simple':X=X[:,:2]
        if case=='season':
            group=np.cumsum(np.r_[0,np.diff(time)>100])
            X=np.c_[X,np.array([group==i for i in range(1,group.max()+1)]).T]
        A=X/err[:,None]
        v=y/err
        c=np.linalg.pinv(A)
        w=c[0]
        beta=c@v
        residual=v-A@beta
        group=np.cumsum(np.r_[0,np.diff(time)>(7 if case=='week' else 1)])
        I=np.eye(group.max()+1)[group]
        block=np.linalg.norm((w*residual)@I)*np.sqrt(len(y)/(len(y)-X.shape[1]))
        influence=[]
        for col in I.T:
            k=col==0
            influence.append(np.linalg.lstsq(A[k],v[k],rcond=None)[0][0])
        # Sign symmetry test under zero sine, holding the other harmonics as nuisance.
        r0=v-A[:,1:]@np.linalg.lstsq(A[:,1:],v,rcond=None)[0]
        score=(w*r0)@I
        rng=np.random.default_rng(52869343)
        z=rng.choice([-1.,1.],size=(65536,len(score)))@score
        return dict(n=len(y),blocks=I.shape[1],sin=beta[0],formal=np.linalg.norm(w),block=block,
                    omission=[min(influence),max(influence)],coef=beta[:5],uncertainty=np.linalg.norm(c,axis=1)[:5],
                    chi2=float(residual@residual),dof=len(y)-A.shape[1],upper_count=(z>=beta[0]).sum(),trials=len(z))
    return dict(RV_sine_intercept=test,measurements={b:{k:one(b,k) for k in
                   (['base','simple','scan','windows','season','trim','week','drop1631','pair','first','last']+
                   (['loose','full'] if b=='g' else []))} for b in ['g','bp','rp']})
if __name__=='__main__':
    out=Path(sys.argv[1])
    x=checks(pd.read_csv(out/'gaia_phot.csv'))
    (out/'modulation.json').write_text(json.dumps(x,default=lambda v:v.tolist(),indent=2,allow_nan=False)+'\n')
