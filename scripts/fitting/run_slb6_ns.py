"""Validate and sample the independent SLB6 dark-companion case on a GPU."""
import argparse
import importlib.metadata
import json
import pickle
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
import arviz as az
from numpyro.infer import MCMC, NUTS

from slc6 import ns
from slc6.run import save_json as _save_json
from slc6.model import derived as wd_derived, primary_curve as wd_curve, positions as wd_positions
from slc6.likelihood import Likelihood as WDLikelihood
from joint_slb import jax_fit
from slc6.parallel_ou import parallel_ou
from scripts.common.source_layout import verify_recorded_source, verify_sources


def save_json(path, value):
    """Serialize device arrays through the frozen writer's NumPy handling."""
    host = jax.tree.map(lambda x:np.asarray(x) if isinstance(x,jax.Array) else x,value)
    _save_json(path,host)


def preflight(like, p, vg):
    checks, details = {}, {}
    z = ns.to_unconstrained(p)
    recovered, jac = ns.to_physical(z)
    checks['transform_roundtrip'] = all(abs(float(recovered[k])-p[k])<1e-8 for k in ns.KEYS)
    J = jax.jacfwd(lambda q:jnp.array(list(ns.to_physical(q)[0].values())))(z)
    checks['transform_jacobian_once'] = bool(abs(float(jnp.linalg.slogdet(J)[1]-jac))<1e-9)
    # The pulse-only expression must equal the WD curve with its blocked light
    # restored and its companion-light dilution removed, at identical geometry.
    t = ns.TREF+jnp.linspace(-.4,.4,301)
    q, w = ns.core.quadrature(15)
    wp = {**p, 't1':6630.0854, 't2':10000.}
    a, b = wd_positions(t[:,None]+(q-.5)/144, wp)
    rel = a-b
    zz = ns.core._sqrt_zero(jnp.sum(rel[...,:2]**2,axis=-1))/(p['r1']*ns.RSUN_AU)
    sq = jnp.sqrt(p['q1']); u1, u2 = 2*sq*p['q2'],sq*(1-2*p['q2'])
    wd = wd_derived(wp)
    occult = jnp.sum(w*jnp.where(rel[...,2]>0,ns.core.blocked_flux(zz,wd['rwd_solar']/p['r1'],u1,u2,40),0.),axis=-1)/(1+p['third_light'])
    reference = 1+(wd_curve(t,wp,1/144,15)-1)*(1+wd['f_tess'])+occult
    dark = ns.primary_curve(t,p,1/144,15)
    details['pulse_removal_max_error_ppm'] = float(jnp.max(jnp.abs(dark-reference))*1e6)
    checks['independent_wd_shadow_and_dilution_removal'] = details['pulse_removal_max_error_ppm']<1e-5
    checks['same_kepler_positions'] = all(np.allclose(x,y,atol=1e-13,rtol=0) for x,y in zip(ns.positions(t,p),wd_positions(t,wp)))
    primary,_ = ns.positions(like.ast_time,p)
    expected = p['parallax']*(primary[:,0]*jnp.cos(like.theta)+primary[:,1]*jnp.sin(like.theta))
    checks['dark_photocentre_is_primary'] = bool(jnp.max(jnp.abs(ns.photocentre_al(like.ast_time,like.theta,p)-expected))<1e-12)
    reflection = {**p, 'cosi':-p['cosi']}
    checks['reflection_invariants'] = bool(jnp.max(jnp.abs(dark-ns.primary_curve(t,reflection,1/144,15)))<1e-12 and
        jnp.max(jnp.abs(ns.radial_velocity(t,p)-ns.radial_velocity(t,reflection)))<1e-10)
    value, grad = vg(z); jax.block_until_ready(grad)
    checks['finite_actual_data_gradients'] = bool(np.isfinite(value) and np.isfinite(grad).all())
    vc,gc = vg(ns.to_unconstrained({**p,'h':0.,'k':0.}))
    checks['finite_circular_gradients'] = bool(np.isfinite(vc) and np.isfinite(gc).all())
    fn = jax.jit(like.potential)
    comparisons = {}
    for key in ns.KEYS:
        direction = np.zeros(len(ns.KEYS)); direction[ns.KEYS.index(key)] = 2e-5
        fd = float((fn(z+direction)-fn(z-direction))/(4e-5))
        ad = float(grad[ns.KEYS.index(key)])
        comparisons[key] = dict(autodiff=ad, finite_difference=fd, relative_error=abs(fd-ad)/max(1.,abs(ad)))
    details['gradients'] = comparisons
    checks['finite_difference_gradients'] = all(x['relative_error']<.004 for x in comparisons.values())
    a = like.phot
    curve = jax.jit(lambda p:ns.primary_curve(a['time'],p,a['exposure'],15))
    finer = jax.jit(lambda p:ns.primary_curve(a['time'],p,a['exposure'],61))
    quad = []
    for cosi in [.002,p['cosi'],.03]:
        case = {**p, 'cosi':cosi}
        delta = np.asarray(curve(case)-finer(case))[np.asarray(like.phot_mask)]
        error = np.asarray(a['error'])[np.asarray(like.phot_mask)]
        quad.append(dict(cosi=cosi,max_ppm=float(np.max(abs(delta))*1e6),weighted_square=float(np.sum((delta/error)**2))))
    details['exposure_quadrature'] = quad
    checks['exposure_quadrature_budget'] = all(x['max_ppm']<2. and x['weighted_square']<.02 for x in quad)
    checks['primary_only_same_data'] = all(e['kind']=='primary' for e in like.data['phot'])
    checks['ns_mass_above_wd_grid_supported'] = bool(np.isfinite(fn(ns.to_unconstrained({**p,'m2':1.6}))))
    # A 12-km radius is an illustrative NS size, not an inferred EOS radius.
    # Maximum central occultation for the fitted limb darkening; it is negligible.
    details['12km_radius_central_shadow_bound_ppm'] = float((12/(p['r1']*695700.))**2/(1-u1/3-u2/6)*1e6)
    checks['12km_shadow_negligible'] = details['12km_radius_central_shadow_bound_ppm']<.001
    return dict(checks=checks,all_passed=all(checks.values()),details=details)


def diagnostics(payload):
    posterior = az.from_dict(posterior={k:payload[k] for k in ns.KEYS})
    rhat = az.rhat(posterior,method='rank')
    bulk = az.ess(posterior,method='bulk'); tail = az.ess(posterior,method='tail')
    energy = payload['diagnostic_energy']
    bfmi = np.mean(np.diff(energy,axis=1)**2,axis=1)/np.var(energy,axis=1)
    d = dict(max_rank_rhat=max(float(rhat[k]) for k in ns.KEYS),
             min_bulk_ess=min(float(bulk[k]) for k in ns.KEYS),min_tail_ess=min(float(tail[k]) for k in ns.KEYS),
             e_bfmi_by_chain=bfmi.tolist(),divergences=int(payload['diagnostic_diverging'].sum()),
             tree_depth_limit_hits=int((payload['diagnostic_num_steps']>=1023).sum()),
             mean_accept_probability=float(payload['diagnostic_accept_prob'].mean()),
             mean_num_steps=float(payload['diagnostic_num_steps'].mean()))
    d['passes_scoped_thresholds'] = bool(d['divergences']==0 and d['tree_depth_limit_hits']==0 and
        d['max_rank_rhat']<1.01 and d['min_bulk_ess']>400 and d['min_tail_ess']>400 and min(bfmi)>.3)
    return d


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup',type=int,default=1000)
    parser.add_argument('--max-samples',type=int,default=5000)
    parser.add_argument('--chunk',type=int,default=250)
    parser.add_argument('--seed',type=int,default=382044803)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if jax.default_backend()!='gpu':
        raise RuntimeError('GPU required; no CPU fallback')
    assert args.max_samples%args.chunk==0 and args.chunk>=100
    ns.OUT.mkdir(parents=True,exist_ok=True)
    prefix = ns.OUT/'nuts_gpu_ns'
    if Path(str(prefix)+'_samples.npz').exists() and not args.resume:
        raise FileExistsError('Preserve existing run: use --resume for continuation')
    data, wd_run = ns.checked_data()
    benchmark = json.loads((ns.WD_OUT/'parallel_ou_benchmark.json').read_text())
    for name,digest in benchmark['source_sha256'].items():
        if name!='slc6/run.py': verify_recorded_source(name,digest)
    jax_fit.ou_whiten = parallel_ou
    like = ns.Likelihood(data,15,40)
    hashes = {**ns.source_hashes(),str(Path(__file__).resolve().relative_to(ns.ROOT)):ns.sha(__file__)}
    runtime = dict(backend=jax.default_backend(),devices=[str(d) for d in jax.devices()],
                   device_kinds=[d.device_kind for d in jax.devices()],
                   versions={k:importlib.metadata.version(k) for k in ['jax','jaxlib','numpyro','jaxoplanet','numpy','scipy','arviz']})
    print('RUNTIME',runtime,flush=True)
    vg = jax.jit(jax.value_and_grad(like.potential))
    config = dict(warmup=args.warmup,chains=4,chain_method='vectorized',oversample=15,order=40,
                  target_accept=.93,max_tree_depth=10,chunk=args.chunk,max_samples=args.max_samples,
                  seed=args.seed,fixed_metric=True,parallel_ou=True)
    started = time.monotonic()
    previous_elapsed = 0.
    streak = 0
    if args.resume:
        run = json.loads(Path(str(prefix)+'_summary.json').read_text())
        verify_sources(run['source_sha256'], current=hashes)
        assert run['runtime']==runtime
        with np.load(str(prefix)+'_samples.npz') as archive:
            payload = {k:archive[k].copy() for k in archive.files}
        with Path(str(prefix)+'_state.pkl').open('rb') as stream:
            state = jax.device_put(pickle.load(stream))
        value,gradient = jax.jit(jax.vmap(jax.value_and_grad(like.potential)))(state.z)
        np.testing.assert_allclose(value,state.potential_energy,atol=1e-6,rtol=0)
        np.testing.assert_allclose(gradient,state.z_grad,atol=2e-6,rtol=2e-6)
        previous_elapsed = run['elapsed_seconds']
        config = {**run['configuration'],'max_samples':args.max_samples}
        kernel = NUTS(potential_fn=like.potential,dense_mass=True,adapt_mass_matrix=False,
                      adapt_step_size=False,max_tree_depth=10,target_accept_prob=.93)
        sampler = MCMC(kernel,num_warmup=0,num_samples=args.chunk,num_chains=4,
                       chain_method='vectorized',progress_bar=False)
        sampler.post_warmup_state = state
        rng = state.rng_key
        starts = state.z
    else:
        original = json.loads((ns.WD_OUT/'nuts_gpu_primary_epochs_final_analysis/joint_fit_pulsedip.json').read_text())
        wp = original['representative_draw']['parameters']
        p = {k:abs(wp[k]) if k=='cosi' else wp[k] for k in ns.KEYS}
        print('PREFLIGHT_START',flush=True)
        checked = preflight(like,p,vg)
        checked.update(source_sha256=hashes,input_manifest_sha256=wd_run['input_manifest_sha256'],runtime=runtime)
        save_json(ns.OUT/'preflight.json',checked)
        print('PREFLIGHT',checked['checks'],flush=True)
        if not checked['all_passed']:
            raise RuntimeError('NS preflight failed')
        z = np.asarray(ns.to_unconstrained(p))
        iterations = []
        def objective(q):
            v,g = vg(jnp.asarray(q))
            if not np.isfinite(v) or not np.isfinite(g).all(): raise RuntimeError('Nonfinite mode search')
            return float(v),np.asarray(g)
        def callback(q):
            if len(iterations)%50==0: print('INITIALIZING',len(iterations),objective(q)[0],flush=True)
            iterations.append(1)
        opt = minimize(objective,z,jac=True,method='L-BFGS-B',callback=callback,
                       options=dict(maxiter=600,ftol=1e-12,gtol=1e-4,maxls=30))
        z = opt.x
        p,_ = ns.to_physical(z)
        p = {k:float(v) for k,v in p.items()}
        cols = []
        for i in range(len(ns.KEYS)):
            step = np.zeros(len(ns.KEYS));step[i]=1e-5
            cols.append((objective(z+step)[1]-objective(z-step)[1])/(2e-5))
        H = np.column_stack(cols);H=(H+H.T)/2
        eigen,vectors = np.linalg.eigh(H)
        floor = max(.2,float(eigen.max())*1e-6)
        metric = (vectors/np.maximum(eigen,floor))@vectors.T
        np.linalg.cholesky(metric)
        np.savez_compressed(ns.OUT/'initial_metric.npz',inverse_mass_matrix=metric,hessian=H)
        init = dict(parameters=p,unconstrained=z,potential=float(opt.fun),success=bool(opt.success),
                    message=str(opt.message),iterations=opt.nit,components=like.components(p),
                    hessian_eigenvalues=eigen,regularization_floor=floor,
                    note='Initialization in transformed coordinates, not a posterior approximation.')
        save_json(ns.OUT/'initialization.json',init)
        save_json(ns.OUT/'input_manifest.json',data['manifest'])
        save_json(ns.OUT/'fit_definition.json',dict(target='TIC 382044802 / SLB6',case='NS / dark pointlike companion',
            likelihood_factors=['TESS primary','Gaia epoch RV','Gaia epoch AL astrometry'],
            excluded=['secondary','SED','catalogue orbit/parallax likelihood'],
            parameter_specifications={k:dict(initial=v[0],sampling_scale=v[1],lower=v[2],upper=v[3]) for k,v in ns.SPECS.items()},
            differences_from_wd=['No geometric shadow; companion radius set to zero.','No companion TESS or Gaia light; photocentre equals luminous primary.',
                                 'No WD cooling grid or companion-temperature parameter. Primary temperature integrates out because it has no likelihood dependence.',
                                 'Uniform companion mass bounds extended from 0.400001--1.299999 to 0.400001--3 solar masses. No NS population or EOS prior.'],
            unchanged='Same selected observations, primary mass/radius priors, limb darkening, third-light prior, shared orbit, light travel, noise and exact baseline/nuisance/inclination-sign marginalization.',
            input_manifest_sha256=wd_run['input_manifest_sha256'],wd_run_summary_sha256=ns.sha(ns.WD_OUT/'nuts_gpu_primary_epochs_final_summary.json'),
            source_sha256=hashes,runtime=runtime,
            interpretation='Conditional dark-companion fit compatible with the NS optical limit; it does not identify the object as a neutron star. The broad mass bounds are not an astrophysical NS mass distribution.'))
        print('INITIALIZED',init,flush=True)
        if args.prepare: return
        kernel = NUTS(potential_fn=like.potential,dense_mass=True,inverse_mass_matrix=jnp.asarray(metric),
                      adapt_mass_matrix=False,step_size=.2,target_accept_prob=.93,max_tree_depth=10)
        sampler = MCMC(kernel,num_warmup=args.warmup,num_samples=args.chunk,num_chains=4,
                       chain_method='vectorized',progress_bar=False)
        rng = jax.random.key(args.seed)
        # Finite displacements along the metric's correlated directions.
        starts = jnp.asarray(z)+.5*jax.random.normal(jax.random.fold_in(rng,1),(4,len(ns.KEYS)))@jnp.linalg.cholesky(jnp.asarray(metric)).T
        payload = None
    count = 0 if payload is None else payload['m2'].shape[1]
    while count<args.max_samples:
        print('CHUNK_START',count+args.chunk,'seconds',round(previous_elapsed+time.monotonic()-started,1),flush=True)
        sampler.run(rng,init_params=starts,extra_fields=('diverging','accept_prob','num_steps','potential_energy','energy'))
        draws = sampler.get_samples(group_by_chain=True)
        extras = sampler.get_extra_fields(group_by_chain=True)
        physical,_ = jax.vmap(jax.vmap(ns.to_physical))(draws)
        new = {k:np.asarray(v) for k,v in physical.items()}
        new.update(unconstrained=np.asarray(draws),**{'diagnostic_'+k:np.asarray(v) for k,v in extras.items()})
        assert all(np.isfinite(v).all() for v in new.values())
        payload = new if payload is None else {k:np.concatenate([payload[k],v],axis=1) for k,v in new.items()}
        count = payload['m2'].shape[1]
        temp = Path(str(prefix)+'_samples.tmp.npz')
        np.savez_compressed(temp,**payload);temp.replace(Path(str(prefix)+'_samples.npz'))
        state = sampler.last_state
        with Path(str(prefix)+'_state.pkl').open('wb') as stream:
            pickle.dump(jax.device_get(state),stream)
        check = diagnostics(payload)
        streak = streak+1 if check['passes_scoped_thresholds'] and count>=1000 else 0
        check['consecutive_passing_checkpoints'] = streak
        complete = streak>=2
        status = dict(status='complete' if complete else 'needs_extension' if count==args.max_samples else 'sampling',
                      retained_per_chain=count,elapsed_seconds=previous_elapsed+time.monotonic()-started,
                      configuration=config,runtime=runtime,source_sha256=hashes,
                      input_manifest_sha256=wd_run['input_manifest_sha256'],diagnostics=check,
                      stopping_rule='At least 1000 retained draws/chain and two successive checkpoints: Rhat<1.01, all bulk/tail ESS>400, BFMI>0.3, zero divergences/depth limits.')
        save_json(str(prefix)+'_summary.json',status)
        print('CHUNK_DONE',status,flush=True)
        if complete: break
        sampler.post_warmup_state = state
        rng = state.rng_key
        starts = state.z


if __name__=='__main__':
    main()
