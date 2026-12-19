"""SB1-only predictions. An isotropic orientation is a prior, never a measurement."""
import numpy as np
from scripts.search.selection3_orbits import (
    RV_NAMES, TCB_RATE, RSUN_AU, covariance, mass_root, conjunction, gaussian_primary,
)


def sample(row, n=4096):
    rng = np.random.default_rng(int(row['source_id']))
    mean, factor, info = covariance(row,'sb1_',RV_NAMES)
    p,k,e,omega,tp = (mean+rng.normal(size=(n,len(mean)))@factor.T).T
    m1 = gaussian_primary(row,'mass_flame',rng,n)
    r = gaussian_primary(row,'radius_flame',rng,n)
    # Stratified isotropic orientations, independent of the RV draws.
    cosine = (np.arange(n)+rng.random(n))/n
    valid = (p>0)&(k>0)&(e>=0)&(e<.99)&(m1>0)&(r>0)
    assert valid.sum()>=32
    p,k,e,omega,tp,m1,r,cosine = [x[valid] for x in (p,k,e,omega,tp,m1,r,cosine)]
    inc = np.degrees(np.arccos(cosine))
    f = 1.036149e-7*k**3*p*(1-e**2)**1.5
    m2 = mass_root(f/(1-cosine**2)**1.5,m1)
    a = ((m1+m2)*(p/365.25)**2)**(1/3)
    q = (m1/m2)**(1/3)
    detached = r*RSUN_AU < .9*a*(1-e)*.49*q*q/(.6*q*q+np.log1p(q))
    epoch = float(row['ref_epoch'])
    assert epoch==2017.5
    ref = 2451545.+(epoch-2000)*365.25
    # For the timing test evaluate the hypothetical edge-on conjunction
    # for every RV draw, including draws outside any adopted mass range.
    edge = np.full_like(p,90.)
    t0,_,_,central,sep,_ = conjunction(p,e,edge,omega,tp,a,r,ref)
    b = sep*cosine/(r*RSUN_AU)
    # Refine the projected minimum for possible transits. At any phase
    # the projected separation is at least the periastron distance * cos(i).
    near = detached & (a*(1-e)*cosine<r*RSUN_AU)
    los = sep*np.sqrt(1-cosine**2)
    dur = np.zeros_like(p)
    if near.any():
        t0[near],b[near],dur[near],central[near],_,los[near] = conjunction(
            p[near],e[near],inc[near],omega[near],tp[near],a[near],r[near],ref)
    geom = detached & (b<1)
    point = .0036505*m2*los/r**2
    ratio = np.clip(m2/1.44,1.e-4,.99999)
    wd = point - (.0112/r)**2*(ratio**(-2/3)-ratio**(2/3))
    wd_ok = geom & (m2>=.3)&(m2<=1.4)&(wd>0)
    nsbh = geom & (m2>=1.2)&(m2<=100)&(point>0)
    usable = wd_ok|nsbh
    amp = np.where(nsbh,point,wd)
    estimate = float(np.median(amp[usable])) if usable.any() else 0.
    width = float(np.median(dur[usable])) if usable.any() else float(np.median(central))
    assert width>0 and np.isfinite(width) and np.isfinite(t0).all()
    per = mean[0]*TCB_RATE
    fn = 1.036149e-7*mean[1]**3*mean[0]*(1-mean[2]**2)**1.5
    mmin = float(mass_root(np.array([fn]),np.array([float(row['mass_flame'])]))[0])
    snr = estimate/(.0004*10**(.2*(float(row['phot_g_mean_mag'])-10.5)))*np.sqrt(width*48*max(1,50/per))
    arrays=dict(period=p*TCB_RATE,t0=t0,duration=dur,impact=b,detached=detached,
                amplitude=amp,amplitude_point=point,amplitude_wd=wd,usable=usable,
                usable_wd=wd_ok,usable_nsbh=nsbh,duration_central=central,m2=m2,inclination=inc)
    values=dict(period_days=per,period_error_days=float(row['sb1_period_error'])*TCB_RATE,
            eccentricity=mean[2],k1_kms=mean[1],rv_mass_function_msun=fn,m2_min_msun=mmin,
            gaia_geometry_fraction=geom.mean(),transit_positive_fraction=usable.mean(),
            wd_positive_fraction=wd_ok.mean(),nsbh_positive_fraction=nsbh.mean(),
            physical_draws=len(p),duration_days=width,pulse_ppm=estimate*1e6,
            duration_fallback_used=not usable.any(),rough_repeated_snr=snr,
            preliminary_score=usable.mean()*min(1.,50/per)*min(1.,(snr/8)**2),
            covariance_min_eigenvalue=info['minimum_correlation_eigenvalue'])
    return values,arrays
