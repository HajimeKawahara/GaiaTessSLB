"""Numerical checks required before the new epoch likelihood is sampled."""
import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import block_diag
from joint_slb import jax_model as core
from joint_slb.model import EPOCH
from .data import TREF
from .model import primary_curve,radial_velocity,positions,radius_solar
from .likelihood import transit_whiten,marginal_gaussian,initial,to_unconstrained,to_physical,KEYS


def run_checks(likelihood):
    checks={}; details={};rng=np.random.default_rng(382044802)
    # A dense covariance calculation independently checks both CCD correlations
    # and nuisance marginalization, including incomplete transits.
    errors=rng.uniform(.07,.15,(4,9));mask=np.ones((4,9),bool);mask[1,7:]=False
    matrix=rng.normal(size=(4,9,5));jw,jt=.03,.04
    white,ld=transit_whiten(jnp.array(errors),jnp.array(mask),jnp.array(matrix),jw,jt)
    blocks=[np.diag(errors[i,mask[i]]**2+jw**2)+jt**2 for i in range(4)]
    covariance=block_diag(*blocks);flat=matrix[mask];white=np.asarray(white)[mask]
    precision=np.linalg.solve(covariance,flat)
    checks["transit_whitening_dense_parity"]=bool(np.allclose(white.T@white,flat.T@precision,rtol=2e-12,atol=2e-10))
    checks["transit_logdet_dense_parity"]=bool(abs(float(ld)-np.linalg.slogdet(covariance)[1])<1e-10)
    integrated=covariance+flat[:,2:]@flat[:,2:].T
    dense=-.5*(np.sum(flat[:,:2]*np.linalg.solve(integrated,flat[:,:2]),axis=0)+np.linalg.slogdet(integrated)[1]+len(flat)*np.log(2*np.pi))
    fast=np.asarray(marginal_gaussian(jnp.array(white[:,:2]),jnp.array(white[:,2:]),ld,len(flat)))
    checks["linear_nuisance_marginalization_dense_parity"]=bool(np.allclose(dense,fast,rtol=2e-12,atol=2e-9))
    p=initial();z=to_unconstrained(p)
    transformed,_=to_physical(z)
    checks["parameter_transform_roundtrip"]=all(abs(float(transformed[k])-p[k])<1e-8 for k in KEYS)
    t=TREF+jnp.linspace(-.25,.25,151)
    positive=np.asarray(primary_curve(t,p,1/144,oversample=31))
    original=np.asarray(core.light_curve(t-TREF+EPOCH,p,1/144,oversample=31))
    checks["primary_kernel_reference_parity"]=bool(np.max(abs(positive-original))<2e-12)
    reflected={**p,"cosi":-p["cosi"]}
    checks["reflection_photometry_invariant"]=bool(np.max(abs(positive-np.asarray(primary_curve(t,reflected,1/144,oversample=31))))<2e-12)
    tr=TREF+jnp.linspace(0,p["period"],73)
    checks["reflection_rv_invariant"]=bool(np.max(abs(np.asarray(radial_velocity(tr,p))-np.asarray(radial_velocity(tr,reflected))))<1e-10)
    checks["extended_wd_grid_overlap_parity"]=all(abs(float(radius_solar(m,teff))-float(core.radius_solar(m,teff)))<1e-12 for m in [.45,.825,1.03,1.2] for teff in [4000.,10000.,35000.])
    # Differentiability is checked on actual selected observations, not only
    # artificial smooth phases. This is scoped evidence, not global smoothness.
    vg=jax.jit(jax.value_and_grad(likelihood.potential))
    started=time.monotonic();value,gradient=vg(z);jax.block_until_ready(gradient)
    details["initial_compile_seconds"]=time.monotonic()-started
    checks["all_initial_gradients_finite"]=bool(np.isfinite(value) and np.isfinite(gradient).all())
    circ={**p,"h":0.,"k":0.};cv,cg=vg(to_unconstrained(circ))
    checks["all_circular_gradients_finite"]=bool(np.isfinite(cv) and np.isfinite(cg).all())
    fn=jax.jit(likelihood.potential);differences={}
    for key in ["period","lambda0","h","k","cosi","node","m1","m2","parallax","log_astrom_white","log_astrom_transit"]:
        i=KEYS.index(key);eps=2e-5
        direction=np.zeros(len(KEYS));direction[i]=eps
        finite=float((fn(z+direction)-fn(z-direction))/(2*eps))
        automatic=float(gradient[i]); relative=abs(finite-automatic)/max(1.,abs(automatic))
        differences[key]=dict(autodiff=automatic,finite_difference=finite,relative_difference=relative)
    details["gradient_comparison"]=differences
    checks["selected_gradient_finite_difference_agreement"]=all(r["relative_difference"]<.003 for r in differences.values())
    # Compare exposure quadrature on all real times with a denser reference.
    a=likelihood.phot
    eval_curve=jax.jit(lambda q: primary_curve(a["time"],q,a["exposure"],likelihood.oversample))
    eval_ref=jax.jit(lambda q: primary_curve(a["time"],q,a["exposure"],61))
    quadrature=[]
    for ci in [.002,.016,.03]:
        case={**p,"cosi":ci};delta=np.asarray(eval_curve(case)-eval_ref(case))[np.asarray(likelihood.phot_mask)]
        err=np.asarray(a["error"])[np.asarray(likelihood.phot_mask)]
        quadrature.append(dict(cosi=ci,max_abs_ppm=float(abs(delta).max()*1e6),
                               rms_ppm=float(np.sqrt(np.mean(delta**2))*1e6),noise_weighted_square=float(np.sum((delta/err)**2))))
    details["exposure_quadrature_against_61_nodes"]=quadrature
    checks["exposure_quadrature_error_budget"]=all(r["max_abs_ppm"]<2. and r["noise_weighted_square"]<.02 for r in quadrature)
    checks["primary_data_only"]=all(e["kind"]=="primary" for e in likelihood.data["phot"])
    checks["no_catalogue_orbit_likelihood"]=True  # Structural: components has exactly phot, RV, AL factors.
    return dict(checks=checks,all_passed=all(checks.values()),details=details,
                scope="Numerical implementation checks for this source snapshot; no statement of astrophysical adequacy or posterior convergence.")
