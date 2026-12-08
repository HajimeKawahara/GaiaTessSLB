"""Independent orbit/RV cross-check against the installed jaxoplanet API.

This is a validation calculation only. It never changes the running sampler,
its likelihood, or its input manifest. Units and the line-of-sight sign are
converted explicitly; light travel is applied to each component separately.
"""
import importlib.metadata
import inspect
import json
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jaxoplanet.orbits import keplerian
from slc6.data import OUT, ROOT, TREF, load_data, sha
from slc6.likelihood import to_unconstrained, to_physical
from slc6.model import positions, radial_velocity, photocentre_al, derived
from slc6.run import save_json, source_hashes
from joint_slb.model import RSUN_AU, AU_KMS, C_AUDAY


def reference(time, theta, p):
    eccentricity=jnp.sqrt(p["h"]**2+p["k"]**2)
    omega=jnp.arctan2(p["k"],p["h"])
    # Package omega is the primary's argument, the same as our convention.
    # Package z points towards the observer; our z points away.
    obj=keplerian.OrbitalBody(
        keplerian.Central(mass=p["m1"],radius=p["r1"]),
        keplerian.Body(mass=p["m2"],period=p["period"],eccentricity=eccentricity,
                       omega_peri=omega,asc_node=p["node"],inclination=jnp.arccos(p["cosi"]),
                       time_peri=-(p["lambda0"]-omega)*p["period"]/(2*jnp.pi)))
    times=jnp.asarray(time)-TREF
    scale=jnp.array([RSUN_AU,RSUN_AU,-RSUN_AU])
    out=[];emissions=[]
    for function in (obj.central_position,obj.position):
        emitted=times
        for _ in range(3):
            away=jnp.asarray(function(emitted)[2])*(-RSUN_AU)
            emitted=times-away/C_AUDAY
        out.append(jnp.stack(function(emitted),axis=-1)*scale)
        emissions.append(emitted)
    rv=obj.radial_velocity(emissions[0])*RSUN_AU*AU_KMS+p["gamma"]
    beta=derived(p)["beta_g"]
    photocentre=((1-beta)*out[0]+beta*out[1])*p["parallax"]
    al=photocentre[...,0]*jnp.cos(theta)+photocentre[...,1]*jnp.sin(theta)
    return out[0],out[1],rv,al


def current(time,theta,p):
    one,two=positions(time,p)
    return one,two,radial_velocity(time,p),photocentre_al(time,theta,p)


def main():
    data=load_data(write=False)
    p=json.loads((OUT/"nuts_gpu_primary_epochs_parallel_initialization.json").read_text())["parameters"]
    t=np.unique(np.r_[data["ast"]["time"],data["rv"]["time"],np.linspace(TREF-1500,TREF+1500,257)])
    rng=np.random.default_rng(382044802)
    theta=rng.uniform(-np.pi,np.pi,len(t))
    f=jax.jit(lambda p:current(jnp.array(t),jnp.array(theta),p))
    g=jax.jit(lambda p:reference(jnp.array(t),jnp.array(theta),p))
    cases=[("initializer",p)]
    for index in range(12):
        q=dict(p);e=rng.uniform(0,.12);omega=rng.uniform(-np.pi,np.pi)
        q.update(period=rng.uniform(21.69,21.72),lambda0=rng.uniform(1.3,1.85),
                 h=e*np.cos(omega),k=e*np.sin(omega),cosi=rng.uniform(-.06,.06),
                 node=rng.uniform(-np.pi,np.pi),m1=rng.uniform(.9,1.9),m2=rng.uniform(.8,1.2))
        cases.append((f"random_{index}",q))
    for e in (0.,1e-8):
        for sign in (-1.,1.):
            q=dict(p);q.update(h=e,k=0.,cosi=sign*p["cosi"])
            cases.append((f"ecc_{e}_sign_{sign}",q))
    rows=[]
    for label,q in cases:
        first,second=f(q),g(q)
        differences=[float(jnp.max(jnp.abs(a-b))) for a,b in zip(first,second)]
        for a,b,tolerance in zip(first,second,[1e-10,1e-10,1e-7,1e-9]):
            np.testing.assert_allclose(a,b,rtol=0,atol=tolerance)
        rows.append(dict(case=label,max_position_primary_au=differences[0],
                         max_position_secondary_au=differences[1],max_rv_kms=differences[2],
                         max_photocentre_al_mas=differences[3]))
    # Compare full-coordinate Jacobians away from the polar singularity of
    # the package's (eccentricity, omega) parameterization.
    times=jnp.array(t[::50]);angles=jnp.array(theta[::50])
    def flattened(z,implementation):
        q,_=to_physical(z)
        return jnp.concatenate([a.ravel() for a in implementation(times,angles,q)])
    z=to_unconstrained(p)
    jac1=jax.jit(jax.jacfwd(lambda z:flattened(z,current)))(z)
    jac2=jax.jit(jax.jacfwd(lambda z:flattened(z,reference)))(z)
    np.testing.assert_allclose(jac1,jac2,rtol=2e-6,atol=2e-7)
    result=dict(all_passed=True,backend=jax.default_backend(),jaxoplanet_version=importlib.metadata.version("jaxoplanet"),
                cases=rows,times_per_case=len(t),jacobian_max_abs_difference=float(jnp.max(jnp.abs(jac1-jac2))),
                conventions=dict(position="North, East, away; package z reversed; R_sun converted to AU",rv="Positive receding, R_sun/day converted to km/s",
                                 epoch="Package times relative to TREF, time_peri=-(lambda0-omega)P/(2*pi)",
                                 light_travel="Separate retarded emission times for the two bodies, three fixed-point iterations"),
                source_sha256=source_hashes(),check_code_sha256=sha(__file__),
                reference_keplerian_source_sha256=sha(inspect.getfile(keplerian)),
                notes=["Validates the orbital positions, RVs, photocentre AL projection and their parameter derivatives, not an independent validation of the stellar/WD assumptions or Gaia noise model.",
                       "Uses the installed jaxoplanet; harv is not installed or used here.",
                       "Exact circular values are compared; our nonsingular circular gradients were checked in preflight, not against the polar package parameterization."])
    save_json(OUT/"jaxoplanet_orbit_crosscheck.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ["source_sha256","conventions","notes","cases"]},indent=2))
    print("Largest discrepancies:",{key:max(row[key] for row in rows) for key in rows[0] if key!="case"})


if __name__=="__main__":main()
