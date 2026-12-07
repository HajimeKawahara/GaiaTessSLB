"""Primary self-lensing, RV and luminous photocentre with one shared orbit."""
from pathlib import Path
from functools import partial
import numpy as np
import jax
jax.config.update("jax_enable_x64",True)
import jax.numpy as jnp
from astropy.constants import R_sun
from joint_slb import jax_model as core
from joint_slb.model import EPOCH,RSUN_AU,GM,AU_KMS
from .data import ROOT,TREF

_tracks = list(core._host_tracks)
for path in sorted((ROOT/"data/raw/slc6_wd_extension").glob("seq_*_thick.txt")):
    mass = int(path.name.split("_")[1])/100
    rows = np.array([[float(x) for x in line.split()] for line in path.read_text().splitlines()[5::3]])
    assert rows.shape[1] == 6 and np.all(np.diff(rows[:,1]) < 0)
    assert rows[:,1].min() <= 3000 and rows[:,1].max() >= 40000
    _tracks.append((mass,np.log(rows[::-1,1]),np.log(rows[::-1,3]/R_sun.cgs.value)))
assert len(_tracks)==19 and _tracks[-1][0]==1.3
_size = max(len(t) for _,t,_ in _tracks)
_mass = jnp.array([m for m,_,_ in _tracks])
_logt = jnp.array(np.stack([np.r_[t,t[-1]+np.arange(1,_size-len(t)+1)] for _,t,_ in _tracks]))
_logr = jnp.array(np.stack([np.pad(r,(0,_size-len(r)),mode="edge") for _,_,r in _tracks]))


def radius_solar(mass,temp):
    hi = jnp.clip(jnp.searchsorted(_mass,mass,side="right"),1,len(_tracks)-1)
    lo = hi-1; lt = jnp.log(temp)
    a,b = jnp.interp(lt,_logt[lo],_logr[lo]),jnp.interp(lt,_logt[hi],_logr[hi])
    return jnp.exp(a+(mass-_mass[lo])/(_mass[hi]-_mass[lo])*(b-a))


def derived(p):
    a = (GM*(p["m1"]+p["m2"])*(p["period"]/(2*jnp.pi))**2)**(1/3)
    B = p["m2"]/(p["m1"]+p["m2"])
    rw = radius_solar(p["m2"],p["t2"])
    ft = (rw/p["r1"])**2*core.surface_photon_flux(p["t2"],"TESS")/core.surface_photon_flux(p["t1"],"TESS")
    fg = (rw/p["r1"])**2*core.surface_photon_flux(p["t2"],"G")/core.surface_photon_flux(p["t1"],"G")
    e2 = p["h"]**2+p["k"]**2
    return dict(a_au=a,B=B,rwd_solar=rw,f_tess=ft,f_g=fg,beta_g=fg/(1+fg),
                e=core._sqrt_zero(e2),K_kms=2*jnp.pi*a*B*jnp.sqrt(1-p["cosi"]**2)/p["period"]/jnp.sqrt(1-e2)*AU_KMS,
                photocenter_mas=a*(B-fg/(1+fg))*p["parallax"])


def positions(time,p,d=None):
    if d is None:d=derived(p)
    return core.apparent_positions(jnp.asarray(time)-TREF+EPOCH,p,d,light_time=True)


def radial_velocity(time,p):
    return core.radial_velocity(jnp.asarray(time)-TREF+EPOCH,p,light_time=True)


def primary_curve(time,p,exposure=0.,oversample=15,order=40):
    t = jnp.asarray(time); ex = jnp.broadcast_to(jnp.asarray(exposure),t.shape)
    q,w = core.quadrature(oversample)
    d = derived(p); r1,r2 = positions(t[...,None]+ex[...,None]*(q-.5),p,d)
    rel = r1-r2
    z = core._sqrt_zero(jnp.sum(rel[...,:2]**2,axis=-1))/(p["r1"]*RSUN_AU)
    re = core._sqrt_zero(core._LENS_COEFF*p["m2"]*jnp.abs(rel[...,2]))
    sq = jnp.sqrt(p["q1"]); u1=2*sq*p["q2"]; u2=sq*(1-2*p["q2"])
    primary = 2*core.blocked_flux(z,re/p["r1"],u1,u2,order)-core.blocked_flux(z,d["rwd_solar"]/p["r1"],u1,u2,order)
    signal = jnp.where(rel[...,2]>0,primary,0.)/((1+d["f_tess"])*(1+p["third_light"]))
    return 1+jnp.sum(w*signal,axis=-1)


def photocentre_al(time,theta,p):
    d=derived(p);r1,r2=positions(time,p,d)
    center=((1-d["beta_g"])*r1+d["beta_g"]*r2)*p["parallax"]
    return center[...,0]*jnp.cos(theta)+center[...,1]*jnp.sin(theta)
