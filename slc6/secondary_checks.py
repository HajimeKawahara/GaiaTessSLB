"""Actual-data checks for the SLB6 secondary-eclipse likelihood."""
import numpy as np
import jax
import jax.numpy as jnp
from joint_slb import jax_fit
from slb5_epochs import model as slb5_model
from slb5_epochs.data import TREF as SLB5_TREF
from . import secondary as model, data as primary_data, model as primary_model
from .validate import run_checks


def preflight(like, p, vg):
    receipt = run_checks(like)
    checks, details = receipt['checks'], receipt['details']
    del checks['primary_data_only']
    original = primary_data.load_data(write=False)
    retained = [e for e in like.data['phot'] if e['kind']=='primary']
    checks['primary_arrays_unchanged'] = len(retained)==len(original['phot']) and all(
        np.array_equal(a[k],b[k]) for a,b in zip(retained,original['phot'])
        for k in ['time','flux','error','exposure','native_count'])
    checks['secondary_windows_added'] = like.data['manifest']['secondary_count'] > 0
    orbit_errors=[];gradient_errors=[]
    times=model.TREF+jnp.linspace(-1.,2*p['period'],31)
    for h,k in [(p['h'],p['k']),(0.,0.),(.095,-.095),(-.095,.095)]:
        pp={**p,'h':h,'k':k};zz=like.transform.unconstrained(pp)
        def coordinates(q,fast):
            parameters,_=like.transform.physical(q);d=model.derived(parameters,like.atmosphere)
            fn=model.phot_positions if fast else primary_model.positions
            return jnp.stack(fn(times,parameters,d))
        fast=jax.jit(lambda q:coordinates(q,True));reference=jax.jit(lambda q:coordinates(q,False))
        orbit_errors.append(float(jnp.max(abs(fast(zz)-reference(zz)))))
        gradient_errors.append(float(jnp.max(abs(jax.jacfwd(fast)(zz)-jax.jacfwd(reference)(zz)))))
    details['implicit_kepler_position_max_errors_au']=orbit_errors
    details['implicit_kepler_jacobian_max_errors']=gradient_errors
    checks['implicit_kepler_positions_unchanged']=max(orbit_errors)<1e-12
    checks['implicit_kepler_jacobian_agreement']=max(gradient_errors)<1e-10
    checks['epoch_data_counts'] = like.ast_n==681 and len(like.rv['time'])==31
    z = like.transform.unconstrained(p)
    _, grad = vg(z)
    fn = jax.jit(like.potential)
    comparisons = {}
    for i,key in enumerate(like.transform.keys):
        delta = np.zeros(len(z)); delta[i] = 1e-5
        fd = float((fn(z+delta)-fn(z-delta))/2e-5)
        ad = float(grad[i])
        comparisons[key] = abs(fd-ad)/max(1.,abs(ad))
    details['all_parameter_gradient_scaled_errors'] = comparisons
    details['gradient_initial_temperature_K'] = p['t2']
    checks['all_parameter_gradient_agreement'] = max(comparisons.values()) < .006
    t = model.TREF+jnp.linspace(-.3,p['period']+.3,3001)
    bb = model.light_curve(t,p,1/144,atmosphere='BB')
    da = model.light_curve(t,p,1/144,atmosphere='DA')
    reference = slb5_model.light_curve(t-model.TREF+SLB5_TREF,p,1/144,atmosphere='DA')
    checks['slb5_da_model_recovered_after_rephase'] = bool(jnp.max(jnp.abs(da-reference)) < 1e-11)
    tt = model.TREF+jnp.linspace(-.3,.3,301)
    checks['primary_bb_model_unchanged'] = bool(jnp.max(jnp.abs(
        model.light_curve(tt,p,1/144,atmosphere='BB')-primary_model.primary_curve(tt,p,1/144))) < 1e-12)
    checks['secondary_dimming_present'] = bool(jnp.min(bb)<1 and jnp.min(da)<1)
    checks['secondary_reflection_invariant'] = bool(jnp.max(jnp.abs(
        da-model.light_curve(t,{**p,'cosi':-p['cosi']},1/144))) < 1e-12)
    checks['high_mass_da_model_finite'] = bool(jnp.all(jnp.isfinite(
        model.light_curve(t,{**p,'m2':1.29,'t2':35000.},1/144))))
    a = like.phot; mask = np.asarray(like.phot_mask)
    curve = jax.jit(lambda pp:model.light_curve(a['time'],pp,a['exposure'],like.oversample,40,like.atmosphere))
    fine = jax.jit(lambda pp:model.light_curve(a['time'],pp,a['exposure'],121,40,like.atmosphere))
    comparisons = []
    for ci in [.002,p['cosi'],.03]:
        pp = {**p,'cosi':ci}
        delta = np.asarray(curve(pp)-fine(pp))[mask]
        weighted = float(np.sum((delta/np.asarray(a['error'])[mask])**2))
        comparisons.append(dict(cosi=ci,max_ppm=float(max(abs(delta))*1e6),weighted_square=weighted))
    details['both_events_exposure_quadrature'] = comparisons
    checks['secondary_exposure_quadrature'] = all(r['max_ppm']<3 and r['weighted_square']<.03 for r in comparisons)
    # Independent dense OU covariance and analytic baseline integration, using
    # actual primary and secondary observations, including native cadence gaps.
    dense_errors = []
    selected = [0]+list(np.flatnonzero(np.asarray(like.secondary))[:3])
    for i in selected:
        e = like.data['phot'][i]; time=np.asarray(e['time']); err=np.asarray(e['error'])
        y = np.asarray(model.light_curve(time,p,e['exposure'],like.oversample,40,like.atmosphere))
        x = time-e['center']; X=.02*y[:,None]*np.column_stack([np.ones(len(x)),x,x*x])
        C = (np.diag(err**2+np.exp(2*p['log_phot_jitter']))+
             np.exp(2*p['log_red_amp'])*np.exp(-abs(time[:,None]-time[None,:])/np.exp(p['log_red_tau']))+X@X.T)
        residual = 1+e['flux']-y
        dense = -.5*(residual@np.linalg.solve(C,residual)+np.linalg.slogdet(C)[1]+len(x)*np.log(2*np.pi))
        fast = float(jax_fit._event_likelihood(jnp.array(time),jnp.array(e['flux']),jnp.array(err),
                     e['center'],jnp.ones(len(time),dtype=bool),jnp.array(y),p))
        dense_errors.append(abs(dense-fast))
    details['dense_event_loglike_absolute_errors'] = dense_errors
    checks['dense_event_covariance_and_baselines'] = max(dense_errors)<1e-5
    receipt['all_passed'] = all(checks.values())
    return receipt
