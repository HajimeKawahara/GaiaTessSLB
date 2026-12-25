"""Independent Gaia epoch diagnostics at the phase of a repeated brightening.

Use a transit mean for each Gaia field crossing and a separate radial-velocity
amplitude. The photocentre is unconstrained relative to the primary. Formal
local errors omit correlated calibration errors and model uncertainty.
"""
import argparse

import numpy as np
from scipy.optimize import least_squares, brentq
from astropy.table import Table
from astropy.time import Time

from . import OUT, dump, load, sha
from .rv import FOLDER, read_velocity, rv, fore, wrap
from scripts.search.selection3_review import clean
from scripts.search.selection3_orbits import RSUN_AU


def astrometric_epochs(sid):
    filename=FOLDER/sid/'epoch_astrometry.vot'
    record=load(filename.with_suffix('.request.json'))
    assert record['complete'] and record['source_id']==sid and record['sha256']==sha(filename)
    table=Table.read(filename,format='votable')
    assert len(table)==record['rows']
    data=[]
    for row in table:
        assert str(row['source_id'])==sid
        transit=[]
        for j in range(1,10):
            values=[row[k][j] for k in ('obs_time_tcb','scan_pos_angle','centroid_pos_al','centroid_pos_error_al')]
            if row['used_by_agis_al'][j] and np.isfinite(values).all() and values[-1]>0:
                t=(int(values[0])+int(row['obs_time_bary_corr']))/86400e9
                transit.append([t,*values[1:]])
        if len(transit)<4 or not np.isfinite(row['parallax_factor_al']):
            continue
        d=np.array(transit)
        w=d[:,3]**-2
        epoch,angle,y=np.average(d[:,:3],weights=w,axis=0)
        data.append([epoch,angle,y,w.sum()**-.5,float(row['parallax_factor_al']),len(w)])
    assert len(data)>=15
    t,angle,y,err,pf,n=np.array(data).T
    t=Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000.
    s,c=np.sin(np.radians(angle)),np.cos(np.radians(angle))
    dt=(t-900)/365.25
    return t,y,err,np.column_stack([s,c,dt*s,dt*c,pf]),int(sum(n))


def axes(t,p,e,omega,tp):
    mean=wrap(t-tp,p)*(2*np.pi/p)
    E=mean+.8*e*np.sign(mean)
    for _ in range(13):
        E-=(E-e*np.sin(E)-mean)/(1-e*np.cos(E))
    x=np.cos(E)-e
    y=np.sqrt(1-e*e)*np.sin(E)
    return x*np.cos(omega)-y*np.sin(omega),x*np.sin(omega)+y*np.cos(omega)


def apparent(t,base,p,e,omega,tp,ci):
    """Along-scan basis in the order (east, north, proper motion, parallax, sky orbit)."""
    f,g=axes(t,p,e,omega,tp)
    s,c=base[:,:2].T
    return np.column_stack([base,s*f-c*g*ci,c*f+s*g*ci])


def scales(t,theta,ci):
    p,k,e,omega,tp,gamma=theta
    m=float(t['primary_mass_msun'])
    r=float(t['primary_radius_rsun'])
    f=1.036149e-7*p*k**3*(1-e*e)**1.5
    m2=brentq(lambda x:x**3/(m+x)**2-f/(1-ci*ci)**1.5,0.,f/(1-ci*ci)**1.5+2*m+1)
    a=((m+m2)*(p/365.25)**2)**(1/3)
    los=a*(1-e*e)/(1+e*np.sin(omega))
    tau=p/np.pi*RSUN_AU*r/a*np.sqrt(1-e*e)/(1+e*np.sin(omega))
    b=abs(ci)*los/(r*RSUN_AU)
    mu=np.sqrt(max(0.,1.-b*b))
    point=3650.5*m2*los/r**2
    out=dict(companion_mass_msun=m2,separation_au=los,uniform_point_ppm=point,
             b=b,central_width_days=tau,duration_days=tau*mu,
             grazing_half_angle_deg=np.degrees(np.arcsin(min(1,r*RSUN_AU/los))))
    if .3<=m2<=1.4:
        z=(m2/1.44)**(2/3)
        r2=.0112*np.sqrt(1/z-z)
        wd=point-1.e6*(r2/r)**2
        out.update(cold_wd_rsun=r2,uniform_wd_ppm=wd,
                   crossing_wd_peak_ppm=wd*(.4+.6*mu)/.8 if b<1 else None)
    return out


def solve(star,v,astrom,velocity,strict=False):
    t,y,err,base,nccds=astrom
    tr,yr,sigma,mask=velocity
    if strict:
        tr,yr,sigma=tr[mask],yr[mask],sigma[mask]
    assert len(tr)>=9
    c0=min(v['centers'])
    c1=max(v['centers'])
    p0=v['period']
    w=v['duration']
    n=int(round((c1-c0)/p0))
    assert n>0
    pcat=float(star['period_days'])
    delta=max(6*float(star['period_error_days']),1.1*abs(pcat-p0),pcat*.0003)
    delta=min(delta,.06*pcat)
    ci0=np.cos(np.radians(float(star['inclination_deg'])))
    max_e=.97
    def seed(z):
        e,om=z['e'],z['omega']
        q=e/np.sqrt(max(max_e**2-e**2,.01))
        center=z['tp']+fore(z['p'],e,om)
        shift=wrap(center-c0,z['p'])
        return [z['p'],shift,q*np.cos(om),q*np.sin(om),ci0]
    seeds=[seed(z) for z in v['starts']]
    for label in ['free','foreground']:
        pp,k,e,om,tp,gamma=v['valid'][label]['theta']
        seeds.append(seed(dict(p=pp,e=e,omega=om,tp=tp)))
    def elements(z,kind):
        u,h,x,y,ci=z
        e=max_e*np.hypot(x,y)/np.sqrt(1+x*x+y*y)
        omega=np.arctan2(y,x)
        if kind=='free':
            p,tc=u,c0+h
        else:
            p,tc=p0+(h-u)/n,c0+u
        tp=tc-fore(p,e,omega)
        return p,e,omega,tp,ci,tc
    def evaluate(z,kind,full=False):
        p,e,omega,tp,ci,tc=elements(z,kind)
        curve=rv([p,1.,e,omega,tp,0.],tr)
        mat=np.column_stack([curve,np.ones(len(curve))])/sigma[:,None]
        k,g=np.linalg.lstsq(mat,yr/sigma,rcond=None)[0]
        # Only positive K in this foreground convention.
        if k<.001:
            k=.001
            g=np.average(yr-k*curve,weights=sigma**-2)
        dr=(k*curve+g-yr)/sigma
        design=apparent(t,base,p,e,omega,tp,ci)/err[:,None]
        fit=np.linalg.lstsq(design,y/err,rcond=None)[0]
        da=design@fit-y/err
        if full:
            theta=[p,k,e,omega,tp,g]
            return dict(theta=theta,t0_btjd=tc,i_deg=np.degrees(np.arccos(ci)),
                        chi2=dr@dr+da@da,rv_chi2=dr@dr,astrometry_chi2=da@da,
                        axis_mas=np.hypot(*fit[5:]),parallax_mas=fit[4],
                        projected_primary_mas=k*p*86400/(2*np.pi*149597870.7)*np.sqrt(1-e*e)*fit[4],
                        first_offset_days=tc-c0,last_offset_days=tc+n*p-c1,linear=fit.tolist(),
                        **scales(star,theta,ci))
        return np.r_[dr,da]
    fits={}
    for kind in ['free','within','exact','edge_on']:
        pad=w/2 if kind=='within' else 1.e-8
        inclination=.5 if kind!='edge_on' else 1.e-8
        low=np.array([pcat-delta if kind=='free' else -pad,-.52*pcat if kind=='free' else -pad,
                      -4.,-4.,-inclination])
        high=np.array([pcat+delta if kind=='free' else pad,.52*pcat if kind=='free' else pad,
                       4.,4.,inclination])
        points=seeds if kind=='free' else [[0.,0.,*z[2:]] for z in seeds[-3:]]
        attempts=[least_squares(evaluate,np.clip(s,low+.00001*(high-low),high-.00001*(high-low)),
                      args=(kind,),x_scale='jac',bounds=(low,high),max_nfev=400) for s in points]
        best=min(attempts,key=lambda f:f.cost)
        rec=evaluate(best.x,kind,True)
        rec.update(converged=best.success,delta=rec['chi2']-fits.get('free',rec)['chi2'])
        if kind=='free':
            cov=np.linalg.pinv(best.jac.T@best.jac)
            rec.update(period_error=np.sqrt(cov[0,0]),t0_error=np.sqrt(cov[1,1]),
                       epoch_period_covariance=cov[:2,:2].tolist(),
                       i_error=np.rad2deg(np.sqrt(cov[4,4]/(1-best.x[-1]**2))),
                       last_error=np.sqrt(np.array([n,1])@cov[:2,:2]@np.array([n,1])))
            seeds.append(best.x)
        fits[kind]=rec
    return dict(spectra=len(tr),transits=len(t),ccds=nccds,endpoints=[c0,c1],
                openorbit_period=pcat,period=p0,width=w,cycles=n,
                dof_free=len(tr)+len(t)-14,fits=fits)


def check(key):
    record=load(OUT/'velocity/events'/(key+'.json'))
    sid=record['source_id']
    assert record['outcome']=='measured'
    source=load(OUT/'targets'/(sid+'.json'))['match']
    assert source['primary_scale']=='FLAME'
    v=record['fit']
    a=astrometric_epochs(sid)
    b=read_velocity(sid)
    z=dict(source_id=sid,tic_id=record['tic_id'],event_id=key)
    for label in ['valid','status_zero']:
        if v[label]['n']<9:
            continue
        result=solve(source,v,a,b,label=='status_zero')
        for name,q in result['fits'].items():
            print(record['tic_id'],label,name,
                  *(round(q[k],5) for k in ['delta','i_deg','axis_mas','projected_primary_mas','first_offset_days','last_offset_days','b','duration_days']),flush=True)
        z[label]=result
    return clean(z)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('event_id',nargs='+')
    args=parser.parse_args()
    for event in args.event_id:
        dump(OUT/'gaia_checks'/(event+'.json'),check(event))
