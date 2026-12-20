"""TIC 52869343 native event windows with the SLB6 epoch likelihood."""
from photo import *
from joint_slb.data import _bin
from slc6 import secondary as da, ns, model, likelihood, data as epochs
from slc6.parallel_ou import parallel_ou
import jax
import jax.numpy as jnp
import pandas as pd
from astropy.table import Table
from joint_slb.model import RSUN_AU, GM, AU_KMS
from joint_slb import jax_fit

def photometry(col='weighted'):
    phot=[]
    for s in sectors:
        d=np.load(f'lc{s}.npz')
        t,y=d['t'],d[col]*1.e-6
        cad=np.median(np.diff(t))
        sigma=robust_sigma(np.diff(y))/np.sqrt(2)
        ok=(abs(y-np.median(y))<8*robust_sigma(y))&(d['err']>0)
        error=d['err']*sigma/np.median(d['err'])
        for kind,ref in [('primary',T),('secondary',T+P/2)]:
            for j,c in events(t,ref):
                i=ok&(abs(t-c)<1)
                x=t[i]-c
                core=x[abs(x)<.14]
                if (len(core)<.6*.28/cad or np.diff(core).max(initial=0)>max(.04,2.5*cad)
                        or min(sum(x<-.25),sum(x>.25))<10):continue
                tt,ff,ee,ex,_=_bin(t[i],y[i],error[i],cad,10.)
                if len(tt)<20:continue
                phot.append(dict(time=tt,flux=ff,error=ee,exposure=ex,sector=s,cycle=j,kind=kind,center=c,
                                 rejected=int(sum(~ok&(abs(t-c)<1)))))
    return phot

def load(col='weighted'):
    rv=pd.read_csv('raw/epoch_rv_valid.csv')
    af=pd.read_csv('raw/epoch_astrometry_af.csv')
    assert not af.duplicated(['transit_id','ccd']).any() and not rv.transit_id.duplicated().any()
    assert (af.source_id==int(nss['source_id'])).all() and (rv.source_id==int(nss['source_id'])).all()
    ids,idx=np.unique(af.transit_id,return_inverse=True)
    ast=dict(time=af.btjd_tdb.values,al=af.centroid_pos_al_mas.values,error=af.centroid_pos_error_al_mas.values,
             theta_deg=af.scan_pos_angle_deg.values,parallax_factor=af.parallax_factor_al.values,colour_factor=af.colour_factor_al.values,
             transit_ids=ids,transit_index=idx,years_from_ref=(Time(af.btjd_tdb.values+2457000,format='jd',scale='tdb').tcb.jd-epochs.ASTRO_REF_TCB_JD)/365.25,
             nu_eff_sigma=float(Table.read('raw/epoch_astrometry.ecsv')['nu_eff_error'][0]))
    rv=dict(time=rv.btjd_tdb.values,velocity=rv.radial_velocity_kms.values,error=rv.radial_velocity_error_kms.values)
    cat=read('gaia_source')
    ap=read('ap_xp')
    star=dict(mass=float(ap['mass_flame']),radius=float(ap['radius_flame']),teff=float(cat['teff']))
    return dict(phot=photometry(col),rv=rv,ast=ast,star=star,catalogue=cat)

# Use the retained model reference time. The angle corresponding to a
# foreground conjunction at Tc is independent of the choice of time origin.
def longitude(h,k):
    ecc=jnp.hypot(h,k)
    omega=jnp.arctan2(k,h)
    v=np.pi/2-omega
    E=2*jnp.arctan2(jnp.sqrt(1-ecc)*jnp.sin(v/2),jnp.sqrt(1+ecc)*jnp.cos(v/2))
    return E-ecc*jnp.sin(E)+omega

def initial():
    q=likelihood.initial()
    q.update(period=P,lambda0=0.,h=e*np.cos(w),k=e*np.sin(w),cosi=.01,node=np.deg2rad(float(nss['pos_ascending_node'])-360),
             m1=.94,r1=.94,t1=5821.,m2=1.27,t2=9000.,parallax=2.37,gamma=-14.,log_astrom_white=-4.,log_astrom_transit=-4.,
             log_phot_jitter=-9.,log_red_amp=-8.,log_rv_jitter=-.3)
    q['lambda0']=float(longitude(q['h'],q['k'])+2*np.pi*(epochs.TREF-T)/P)%(2*np.pi)
    return q

if __name__=='__main__':
    data=load()
    print(data['star'])
    pd.DataFrame([dict(sector=a['sector'],cycle=a['cycle'],kind=a['kind'],center=a['center'],n=len(a['time']),rejected=a['rejected'],ppm=1e6*np.median(a['error'])) for a in data['phot']]).to_csv('windows.csv',index=False)
    L=da.Likelihood(data)
    a=initial()
    print(a,da.derived(a))
    print(L.components(a))
    print('AL',L.astrometry_loglikes(a))
    rn=(L.rv['velocity']-model.radial_velocity(L.rv['time'],a))/L.rv['error']
    print('rv',np.round(rn,2))
