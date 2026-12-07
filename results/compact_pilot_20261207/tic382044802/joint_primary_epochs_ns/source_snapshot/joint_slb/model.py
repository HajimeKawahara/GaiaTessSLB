"""Shared primary-orbit convention; lengths in AU, days, solar units.

Photometry uses the small-Einstein-radius inverted-transit approximation of
Kawahara et al. (2018), not exact finite-source ray tracing. Positive z and RV
point away from the observer. Optional first-order binary light travel is
included via retarded apparent component positions, in addition to BJD(TDB).
"""
from functools import lru_cache
import numpy as np
from astropy import constants as c
from .wd import radius_solar, flux_ratio

EPOCH = 1488.7621670007884
RSUN_AU = c.R_sun.value / c.au.value
AU_KMS = c.au.value / 86400 / 1000
C_AUDAY = c.c.value * 86400 / c.au.value
GM = c.G.value * c.M_sun.value * 86400**2 / c.au.value**3


def derived(p):
    e = np.hypot(p['h'], p['k'])
    a = (GM * (p['m1'] + p['m2']) * (p['period'] / (2*np.pi))**2)**(1/3)
    B = p['m2'] / (p['m1'] + p['m2'])
    rw = float(radius_solar(p['m2'], p['t2']))
    ft = float(flux_ratio(p['m1'], p['r1'], p['t1'], p['m2'], p['t2'], band='TESS'))
    fg = float(flux_ratio(p['m1'], p['r1'], p['t1'], p['m2'], p['t2'], band='G'))
    return dict(e=e, omega=np.arctan2(p['k'],p['h']), a_au=a, B=B, rwd_solar=rw,
                f_tess=ft, f_g=fg, beta_g=fg/(1+fg),
                K_kms=2*np.pi*a*B*np.sqrt(1-p['cosi']**2)/p['period']/np.sqrt(1-e*e)*AU_KMS,
                photocenter_mas=a*abs(B-fg/(1+fg))*p['parallax'])


def orbit(time, p):
    """Primary direction [North, East, away] at unit relative semimajor axis."""
    t=np.asarray(time,dtype=float);e=np.hypot(p['h'],p['k']);w=np.arctan2(p['k'],p['h'])
    if not 0<=e<1:raise ValueError('Eccentricity outside [0,1)')
    M=(p['lambda0']+2*np.pi*(t-EPOCH)/p['period']-w+np.pi)%(2*np.pi)-np.pi
    E=M.copy()
    for _ in range(15):
        step=(E-e*np.sin(E)-M)/(1-e*np.cos(E));E-=step
        if np.max(abs(step),initial=0)<1e-12:break
    X=np.cos(E)-e;Y=np.sqrt(1-e*e)*np.sin(E)
    x=np.cos(w)*X-np.sin(w)*Y;y=np.sin(w)*X+np.cos(w)*Y
    co=np.cos(p['node']);so=np.sin(p['node']);ci=p['cosi'];si=np.sqrt(1-ci*ci)
    nu=np.arctan2(np.sqrt(1-e*e)*np.sin(E),np.cos(E)-e)
    return np.stack([co*x-so*y*ci,so*x+co*y*ci,y*si],axis=-1),nu


def apparent_positions(time,p,d=None,light_time=True):
    d=derived(p) if d is None else d;t=np.asarray(time,dtype=float)
    out=[]
    for scale in [d['a_au']*d['B'],-d['a_au']*(1-d['B'])]:
        emitted=t.copy()
        if light_time:
            for _ in range(3):emitted=t-scale*orbit(emitted,p)[0][...,2]/C_AUDAY
        out.append(scale*orbit(emitted,p)[0])
    return out


def radial_velocity(time,p,light_time=True):
    e=np.hypot(p['h'],p['k']);w=np.arctan2(p['k'],p['h'])
    a=(GM*(p['m1']+p['m2'])*(p['period']/(2*np.pi))**2)**(1/3)
    a1=a*p['m2']/(p['m1']+p['m2']);t=np.asarray(time,dtype=float);emitted=t.copy()
    if light_time:
        for _ in range(3):emitted=t-a1*orbit(emitted,p)[0][...,2]/C_AUDAY
    nu=orbit(emitted,p)[1]
    K=2*np.pi*a1*np.sqrt(1-p['cosi']**2)/p['period']/np.sqrt(1-e*e)*AU_KMS
    return p['gamma']+K*(np.cos(nu+w)+p['h'])


@lru_cache(None)
def quadrature(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (x+1)/2,w/2


def blocked_flux(z,k,u1=0.,u2=0.,n=48):
    """Fraction of a quadratic limb-darkened unit disk hidden by radius k.

    Annular quadrature resolves a small occultor without a full disk pixel grid.
    Complete inner annuli are analytic; partial annuli use Gauss-Legendre.
    """
    z,k=np.broadcast_arrays(np.abs(np.asarray(z,float)),np.asarray(k,float))
    shape=z.shape;z=z.ravel();k=k.ravel();out=np.zeros_like(z)
    m=(k>0)&(z<1+k)
    if not m.any():return out.reshape(shape)
    zz=z[m];kk=k[m];full=np.clip(kk-zz,0,1)
    def integral(r):
        return ((1-u1-u2)*r*r/2+(u1+2*u2)*(1-np.maximum(0,1-r*r)**1.5)/3-u2*(r*r/2-r**4/4))
    result=2*integral(full)/(1-u1/3-u2/6)
    lo=np.maximum(full,np.maximum(0,zz-kk));hi=np.minimum(1,zz+kk)
    x,w=quadrature(n);rr=lo[:,None]+np.maximum(0,hi-lo)[:,None]*x
    den=2*zz[:,None]*rr
    arg=np.divide(rr*rr+zz[:,None]**2-kk[:,None]**2,den,out=np.ones_like(rr),where=den>0)
    angle=2*np.arccos(np.clip(arg,-1,1));mu=np.sqrt(np.maximum(0,1-rr*rr))
    intensity=1-u1*(1-mu)-u2*(1-mu)**2
    result+=np.maximum(0,hi-lo)*np.sum(w*angle*rr*intensity,axis=1)/(np.pi*(1-u1/3-u2/6))
    out[m]=result
    return out.reshape(shape)


def light_curve(time,p,exposure=0.,oversample=31,nrad=48,light_time=True):
    """Relative binary flux including dilution, primary lens/transit and secondary."""
    t=np.asarray(time,float);ex=np.broadcast_to(exposure,t.shape)
    q,w=quadrature(oversample);ts=t[...,None]+ex[...,None]*(q-.5)
    d=derived(p);r1,r2=apparent_positions(ts,p,d,light_time)
    rel=r1-r2;z=np.linalg.norm(rel[...,:2],axis=-1)/(p['r1']*RSUN_AU)
    front=rel[...,2]>0
    re=np.sqrt(4*c.G.value*c.M_sun.value*p['m2']*np.abs(rel[...,2])*c.au.value/c.c.value**2)/c.R_sun.value
    sq=np.sqrt(p['q1']);u1=2*sq*p['q2'];u2=sq*(1-2*p['q2'])
    ratio=d['rwd_solar']/p['r1']
    primary=2*blocked_flux(z,re/p['r1'],u1,u2,nrad)-blocked_flux(z,ratio,u1,u2,nrad)
    secondary=-d['f_tess']*np.clip(blocked_flux(z,ratio,0,0,nrad)/ratio**2,0,1)
    signal=np.where(front,primary,secondary)/(1+d['f_tess'])/(1+p.get('third_light',0.))
    return 1+np.sum(w*signal,axis=-1)
