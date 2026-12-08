"""SLB5 shared orbit with optional DA, blackbody or pure-He companion spectra."""
import numpy as np
import jax
jax.config.update('jax_enable_x64',True)
import jax.numpy as jnp
from astropy.constants import G,M_sun,R_sun
from jaxoplanet.core.limb_dark import light_curve as transit
from joint_slb import jax_model as core
from joint_slb.model import EPOCH,GM,AU_KMS,RSUN_AU
from .data import OUT,TREF

with np.load(OUT/'atmosphere_band_grid.npz') as _archive:
    GRID={k:jnp.asarray(_archive[k]) for k in _archive.files}


def surface_flux(temp,logg,band='TESS',atmosphere='DA'):
    if atmosphere=='BB':return core.surface_photon_flux(temp,band)
    tg,gg=GRID[atmosphere+'_temp'],GRID[atmosphere+'_logg']
    values=GRID[atmosphere+'_'+band]
    hi=jnp.clip(jnp.searchsorted(gg,logg,side='right'),1,len(gg)-1);lo=hi-1
    a=jnp.interp(temp,tg,values[lo]);b=jnp.interp(temp,tg,values[hi])
    result=jnp.exp(a+(logg-gg[lo])/(gg[hi]-gg[lo])*(b-a))
    valid=(temp>=tg[0])&(temp<=tg[-1])&(logg>=gg[0])&(logg<=gg[-1])
    return jnp.where(valid,result,jnp.nan)


def derived(p,atmosphere='DA'):
    a=(GM*(p['m1']+p['m2'])*(p['period']/(2*jnp.pi))**2)**(1/3)
    B=p['m2']/(p['m1']+p['m2']);rw=core.radius_solar(p['m2'],p['t2'])
    logg=jnp.log10((G*M_sun/R_sun**2).cgs.value*p['m2']/rw**2)
    ft=(rw/p['r1'])**2*surface_flux(p['t2'],logg,'TESS',atmosphere)/core.surface_photon_flux(p['t1'],'TESS')
    fg=(rw/p['r1'])**2*surface_flux(p['t2'],logg,'G',atmosphere)/core.surface_photon_flux(p['t1'],'G')
    e2=p['h']**2+p['k']**2
    return dict(a_au=a,B=B,rwd_solar=rw,logg_wd=logg,f_tess=ft,f_g=fg,beta_g=fg/(1+fg),
        e=core._sqrt_zero(e2),K_kms=2*jnp.pi*a*B*jnp.sqrt(1-p['cosi']**2)/p['period']/jnp.sqrt(1-e2)*AU_KMS,
        photocenter_mas=a*(B-fg/(1+fg))*p['parallax'],
        secondary_depth_ppm=1e6*ft/(1+ft)/(1+p['third_light']))


def positions(time,p,d=None,atmosphere='DA'):
    if d is None:d=derived(p,atmosphere)
    return core.apparent_positions(jnp.asarray(time)-TREF+EPOCH,p,d,light_time=True)


def radial_velocity(time,p):
    return core.radial_velocity(jnp.asarray(time)-TREF+EPOCH,p,light_time=True)


def light_curve(time,p,exposure=0.,oversample=15,order=40,atmosphere='DA',components=False):
    t=jnp.asarray(time);ex=jnp.broadcast_to(jnp.asarray(exposure),t.shape);q,w=core.quadrature(oversample)
    d=derived(p,atmosphere);r1,r2=positions(t[...,None]+ex[...,None]*(q-.5),p,d,atmosphere)
    rel=r1-r2;z=core._sqrt_zero(jnp.sum(rel[...,:2]**2,axis=-1))/(p['r1']*RSUN_AU)
    re=core._sqrt_zero(core._LENS_COEFF*p['m2']*jnp.abs(rel[...,2]))
    sq=jnp.sqrt(p['q1']);u1=2*sq*p['q2'];u2=sq*(1-2*p['q2']);ratio=d['rwd_solar']/p['r1']
    lens=2*core.blocked_flux(z,re/p['r1'],u1,u2,order)
    shadow=-core.blocked_flux(z,ratio,u1,u2,order)
    secondary=d['f_tess']*jnp.clip(transit(jnp.zeros(0),z,ratio,order=order)/ratio**2,-1,0)
    denominator=(1+d['f_tess'])*(1+p['third_light'])
    front=rel[...,2]>0
    parts=[jnp.sum(w*jnp.where(front,x,0.)/denominator,axis=-1) for x in [lens,shadow]]
    parts.append(jnp.sum(w*jnp.where(front,0.,secondary)/denominator,axis=-1))
    return tuple(parts) if components else 1+sum(parts)


def photocentre_al(time,theta,p,atmosphere='DA'):
    d=derived(p,atmosphere);r1,r2=positions(time,p,d,atmosphere)
    center=((1-d['beta_g'])*r1+d['beta_g']*r2)*p['parallax']
    return center[...,0]*jnp.cos(theta)+center[...,1]*jnp.sin(theta)
