"""Existing Kepler solution with its implicit derivative for long light curves."""
import jax
import jax.numpy as jnp
from joint_slb import jax_model as core
from .data import TREF


@jax.custom_jvp
def eccentric_longitude(lam,h,k):
    def newton(_,F):
        return F-(F-h*jnp.sin(F)+k*jnp.cos(F)-lam)/(1-h*jnp.cos(F)-k*jnp.sin(F))
    return jax.lax.fori_loop(0,10,newton,lam)


@eccentric_longitude.defjvp
def eccentric_longitude_jvp(primals,tangents):
    lam,h,k=primals;dl,dh,dk=tangents
    F=eccentric_longitude(lam,h,k)
    return F,(dl+jnp.sin(F)*dh-jnp.cos(F)*dk)/(1-h*jnp.cos(F)-k*jnp.sin(F))


def position(time,p):
    # Same coordinates and ten-step solution as joint_slb.jax_model.orbit.
    h=p['h'];k=p['k'];n=2*jnp.pi/p['period']
    lam=p['lambda0']+n*(time-core.EPOCH)
    lam=(lam+jnp.pi)%(2*jnp.pi)-jnp.pi
    F=eccentric_longitude(lam,h,k)
    beta=1/(1+jnp.sqrt(1-h*h-k*k));cf=jnp.cos(F);sf=jnp.sin(F)
    x=(1-beta*k*k)*cf+beta*h*k*sf-h
    y=(1-beta*h*h)*sf+beta*h*k*cf-k
    co=jnp.cos(p['node']);so=jnp.sin(p['node']);ci=p['cosi'];si=jnp.sqrt(1-ci*ci)
    return jnp.stack([co*x-so*y*ci,so*x+co*y*ci,y*si],axis=-1)


def positions(time,p,d):
    t=jnp.asarray(time)-TREF+core.EPOCH;out=[]
    for scale in (d['a_au']*d['B'],-d['a_au']*(1-d['B'])):
        emitted=t
        for _ in range(3):emitted=t-scale*position(emitted,p)[...,2]/core.C_AUDAY
        out.append(scale*position(emitted,p))
    return tuple(out)
