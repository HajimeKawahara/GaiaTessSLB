"""JAX forward model, using jaxoplanet's polynomial limb-darkening kernel.

Host-side cached grids and constants are loaded on import. All parameter-
dependent evaluation is pure JAX, with float64 enabled for orbital phase and
small flux deficits. The WD interpolation is the original piecewise log-linear
rule: differentiable inside cells, with one-sided derivatives at grid knots.
The inverted-transit lens approximation and blackbody spectra are unchanged.
"""
from functools import lru_cache, partial
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jaxoplanet.core.limb_dark import light_curve as _transit
from astropy import constants as const
from . import wd as host_wd
from .model import EPOCH, RSUN_AU, AU_KMS, C_AUDAY, GM

# Pad only beyond each track's hottest point: no supported evaluation uses it.
_host_tracks = host_wd._tracks()
_max_track = max(len(t) for _, t, _ in _host_tracks)
_MASS = jnp.asarray([m for m, _, _ in _host_tracks])
_LOGT = jnp.asarray(np.stack([np.r_[t, t[-1]+np.arange(1, _max_track-len(t)+1)]
                              for _, t, _ in _host_tracks]))
_LOGR = jnp.asarray(np.stack([np.pad(r, (0, _max_track-len(r)), mode='edge')
                              for _, _, r in _host_tracks]))
_BANDS = {}
for _band in ('TESS', 'G'):
    _wave, _through = host_wd._bandpass(_band)
    _weight = np.r_[np.diff(_wave)[0], _wave[2:]-_wave[:-2], np.diff(_wave)[-1]]/2
    _BANDS[_band] = (jnp.asarray(_wave), jnp.asarray(_through*_weight))
_HC_K = const.h.value*const.c.value/const.k_B.value
_LENS_COEFF = 4*const.G.value*const.M_sun.value*const.au.value/(const.c.value**2*const.R_sun.value**2)


def _sqrt_zero(x):
    """Exact sqrt for x>0 and finite zero tangent at the symmetric zero limit."""
    positive=x>0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive,x,1.)),0.)


@partial(jnp.vectorize,signature='(),()->()')
def radius_solar(mass_msun,teff_K):
    """Original WD grid interpolation; unsupported inputs return NaN, never extrapolate."""
    mass=jnp.asarray(mass_msun);temp=jnp.asarray(teff_K)
    hi=jnp.clip(jnp.searchsorted(_MASS,mass,side='right'),1,len(_host_tracks)-1)
    lo=hi-1;lt=jnp.log(jnp.clip(temp,*host_wd.TEMPERATURE_BOUNDS))
    a=jnp.interp(lt,_LOGT[lo],_LOGR[lo]);b=jnp.interp(lt,_LOGT[hi],_LOGR[hi])
    fraction=(mass-_MASS[lo])/(_MASS[hi]-_MASS[lo])
    valid=(mass>=.4)&(mass<=1.2)&(temp>=3000.)&(temp<=40000.)&jnp.isfinite(mass)&jnp.isfinite(temp)
    return jnp.where(valid,jnp.exp(a+(b-a)*fraction),jnp.nan)


def surface_photon_flux(teff_K,band='TESS'):
    wave,weight=_BANDS[band];temp=jnp.asarray(teff_K)
    photons=2*jnp.pi*const.c.value/(wave**4*jnp.expm1(_HC_K/(wave*temp[...,None])))
    return jnp.sum(photons*weight,axis=-1)


def flux_ratio(m1,r1,t1,m2,t2,band='TESS'):
    return (radius_solar(m2,t2)/r1)**2*surface_photon_flux(t2,band)/surface_photon_flux(t1,band)


def derived(p):
    e2=p['h']**2+p['k']**2
    a=(GM*(p['m1']+p['m2'])*(p['period']/(2*jnp.pi))**2)**(1/3)
    B=p['m2']/(p['m1']+p['m2']);rw=radius_solar(p['m2'],p['t2'])
    ft=flux_ratio(p['m1'],p['r1'],p['t1'],p['m2'],p['t2'],'TESS')
    fg=flux_ratio(p['m1'],p['r1'],p['t1'],p['m2'],p['t2'],'G')
    # e and omega are reporting diagnostics. Physical predictions avoid both.
    omega=jnp.arctan2(jnp.where(e2>0,p['k'],0.),jnp.where(e2>0,p['h'],1.))
    return dict(e=_sqrt_zero(e2),omega=omega,a_au=a,B=B,rwd_solar=rw,
                f_tess=ft,f_g=fg,beta_g=fg/(1+fg),
                K_kms=2*jnp.pi*a*B*jnp.sqrt(1-p['cosi']**2)/p['period']/jnp.sqrt(1-e2)*AU_KMS,
                photocenter_mas=a*jnp.abs(B-fg/(1+fg))*p['parallax'])


def orbit(time,p):
    """Nonsingular primary direction and its time derivative [North, East, away].

    Solve F - h sin(F) + k cos(F) = lambda, with F=E+omega. The position
    expressions avoid atan2(k,h), so h=k=0 has regular physical derivatives.
    Position is in units of relative semimajor axis; velocity is per day.
    """
    t=jnp.asarray(time);h=p['h'];k=p['k'];n=2*jnp.pi/p['period']
    lam=p['lambda0']+n*(t-EPOCH)
    lam=(lam+jnp.pi)%(2*jnp.pi)-jnp.pi
    def newton(_,F):return F-(F-h*jnp.sin(F)+k*jnp.cos(F)-lam)/(1-h*jnp.cos(F)-k*jnp.sin(F))
    F=jax.lax.fori_loop(0,10,newton,lam)
    beta=1/(1+jnp.sqrt(1-h*h-k*k));cf=jnp.cos(F);sf=jnp.sin(F)
    x=(1-beta*k*k)*cf+beta*h*k*sf-h
    y=(1-beta*h*h)*sf+beta*h*k*cf-k
    fdot=n/(1-h*cf-k*sf)
    dx=(-(1-beta*k*k)*sf+beta*h*k*cf)*fdot
    dy=((1-beta*h*h)*cf-beta*h*k*sf)*fdot
    co=jnp.cos(p['node']);so=jnp.sin(p['node']);ci=p['cosi'];si=jnp.sqrt(1-ci*ci)
    def rotate(x,y):return jnp.stack([co*x-so*y*ci,so*x+co*y*ci,y*si],axis=-1)
    return rotate(x,y),rotate(dx,dy)


def apparent_positions(time,p,d=None,light_time=True):
    if d is None:d=derived(p)
    t=jnp.asarray(time);out=[]
    for scale in (d['a_au']*d['B'],-d['a_au']*(1-d['B'])):
        emitted=t
        if light_time:
            for _ in range(3):emitted=t-scale*orbit(emitted,p)[0][...,2]/C_AUDAY
        out.append(scale*orbit(emitted,p)[0])
    return tuple(out)


def radial_velocity(time,p,light_time=True):
    a=(GM*(p['m1']+p['m2'])*(p['period']/(2*jnp.pi))**2)**(1/3)
    a1=a*p['m2']/(p['m1']+p['m2']);t=jnp.asarray(time);emitted=t
    if light_time:
        for _ in range(3):emitted=t-a1*orbit(emitted,p)[0][...,2]/C_AUDAY
    return p['gamma']+a1*orbit(emitted,p)[1][...,2]*AU_KMS


@lru_cache(None)
def quadrature(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return (x+1)/2,w/2


def blocked_flux(z,k,u1=0.,u2=0.,order=40):
    """Positive blocked-light fraction from the jaxoplanet transit kernel."""
    return -_transit(jnp.stack([jnp.asarray(u1),jnp.asarray(u2)]),z,k,order=order)


def light_curve(time,p,exposure=0.,oversample=31,order=40,light_time=True):
    """Relative binary flux; Gauss exposure average of jaxoplanet occultations.

    oversample, order and light_time must be static when passed through jax.jit.
    Both original physical occultation and inverted-transit lens use the same
    package kernel; no host callback or numerical derivative is used.
    """
    t=jnp.asarray(time);ex=jnp.broadcast_to(jnp.asarray(exposure),t.shape)
    q,w=quadrature(oversample);ts=t[...,None]+ex[...,None]*(q-.5)
    d=derived(p);r1,r2=apparent_positions(ts,p,d,light_time);rel=r1-r2
    z=_sqrt_zero(jnp.sum(rel[...,:2]**2,axis=-1))/(p['r1']*RSUN_AU)
    front=rel[...,2]>0
    re=_sqrt_zero(_LENS_COEFF*p['m2']*jnp.abs(rel[...,2]))
    sq=jnp.sqrt(p['q1']);u1=2*sq*p['q2'];u2=sq*(1-2*p['q2']);ratio=d['rwd_solar']/p['r1']
    primary=2*blocked_flux(z,re/p['r1'],u1,u2,order)-blocked_flux(z,ratio,u1,u2,order)
    uniform_blocked=-_transit(jnp.zeros(0),z,ratio,order=order)
    secondary=-d['f_tess']*jnp.clip(uniform_blocked/ratio**2,0,1)
    signal=jnp.where(front,primary,secondary)/(1+d['f_tess'])/(1+p.get('third_light',0.))
    return 1+jnp.sum(w*signal,axis=-1)
