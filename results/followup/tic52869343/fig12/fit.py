"""Local DA fit using the manuscript NUTS settings and checks."""
import argparse,hashlib,importlib.metadata,json,pickle,time
from pathlib import Path
from target import *
from numpyro.infer import NUTS,MCMC
from slb5_epochs.run import diagnostics,write

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def run(args):
    out=args.folder
    check=json.loads(Path('fig12/preflight51.json').read_text())
    assert check['all_passed'] and check['quadrature']==51
    assert jax.default_backend()=='gpu' and jax.config.x64_enabled
    assert 0.<args.accept<1
    target=Target(51)
    runtime=dict(device=str(jax.devices()[0].device_kind),versions={
        key:importlib.metadata.version(key) for key in ['jax','jaxlib','numpyro','arviz','jaxoplanet','numpy','scipy']})
    config=dict(tic=52869343,source_id='5583084926455785728',seed=args.seed,chains=4,
        chain_method='vectorized',warmup=1000,chunk=250,max_samples=5000,minimum_saved_per_chain=2000,
        exposure_nodes=51,order=40,target_accept=args.accept,max_tree_depth=10,atmosphere='DA',
        bounds=BOUNDS,time_coordinate='offset of true longitude pi/2 at cycle 90, in days',
        temperature_coordinate='natural logarithm of T2',m1_logit_tilt=target.tilt,
        prior='Local epoch fit priors. Both signs of cos(i) receive equal prior weight. The centre to mean-longitude Jacobian and all coordinate determinants enter once.',
        metric='Pilot covariance in the new coordinates, then dense adaptation in warm-up.',
        pilot_sha256=digest('wd_samples.npz'),code={name:digest('fig12/'+name) for name in
            ['target.py','fit.py','preflight51.json']})
    prefix=out/'nuts_gpu'
    draws=out/'nuts_gpu_samples.npz'
    receipt=out/'nuts_gpu_summary.json'
    statefile=out/'nuts_gpu_state.pkl'
    start=time.monotonic()
    elapsed=0.
    payload=None
    history=[]
    streak=0
    print(runtime,config,flush=True)
    if args.resume:
        prev=json.loads(receipt.read_text())
        assert prev['configuration']==json.loads(json.dumps(config)) and prev['runtime']==runtime
        assert prev['samples_sha256']==digest(draws) and prev['checkpoint_sha256']==digest(statefile)
        with np.load(draws) as sample:payload=dict(sample)
        state=jax.device_put(pickle.loads(statefile.read_bytes()))
        val,grad=jax.jit(jax.vmap(jax.value_and_grad(target.potential)))(state.z)
        np.testing.assert_allclose(val,state.potential_energy,rtol=0,atol=1e-6)
        np.testing.assert_allclose(grad,state.z_grad,rtol=3e-6,atol=3e-6)
        elapsed=prev['elapsed_seconds']
        history=prev['history']
        streak=prev['streak']
        key,starts=state.rng_key,state.z
    else:
        out.mkdir()
        # Dispersed, finite starting values in the pilot neighbourhood.
        key=jax.random.key(args.seed)
        starts=.68*jax.random.normal(jax.random.fold_in(key,1),(4,len(KEYS)))
        write(out/'definition.json',dict(configuration=config,runtime=runtime,starts=starts,mean=target.mu,
              cholesky=target.chol,T90=T90,reference_btjd=epochs.TREF))
    kernel=NUTS(potential_fn=target.potential,dense_mass=True,step_size=.15,
                target_accept_prob=args.accept,max_tree_depth=10,
                adapt_step_size=not args.resume,adapt_mass_matrix=not args.resume)
    sampler=MCMC(kernel,num_warmup=0 if args.resume else 1000,num_samples=250,num_chains=4,
                 chain_method='vectorized',progress_bar=True)
    if args.resume:sampler.post_warmup_state=state
    count=0 if payload is None else payload['m2'].shape[1]
    convert=jax.jit(jax.vmap(jax.vmap(target.physical)))
    while count<5000:
        sampler.run(key,init_params=starts,extra_fields=('energy','potential_energy','num_steps','accept_prob','diverging'))
        z=sampler.get_samples(group_by_chain=True)
        physical,lj=convert(z)
        new={k:np.asarray(v) for k,v in physical.items()}
        new.update(unconstrained=np.asarray(z),logjac=np.asarray(lj),
            **{'diagnostic_'+k:np.asarray(v) for k,v in sampler.get_extra_fields(group_by_chain=True).items()})
        assert all(np.isfinite(v).all() for v in new.values())
        payload=new if payload is None else {k:np.concatenate([payload[k],v],axis=1) for k,v in new.items()}
        count=payload['m2'].shape[1]
        tmp=out/'partial.npz'
        np.savez_compressed(tmp,**payload)
        tmp.replace(draws)
        state=sampler.last_state
        tmp=out/'partial.pkl'
        tmp.write_bytes(pickle.dumps(jax.device_get(state)))
        tmp.replace(statefile)
        diag=diagnostics(payload,KEYS)
        streak=streak+1 if count>=1000 and diag['passes_scoped_thresholds'] else 0
        done=count>=2000 and streak>=2
        history.append(dict(n=count,elapsed=elapsed+time.monotonic()-start,
             **{k:v for k,v in diag.items() if k!='by_parameter'}))
        status='complete' if done else ('needs_extension' if count==5000 else 'sampling')
        write(receipt,dict(status=status,retained_per_chain=count,configuration=config,
              diagnostics=diag,runtime=runtime,history=history,elapsed_seconds=history[-1]['elapsed'],
              streak=streak,samples_sha256=digest(draws),checkpoint_sha256=digest(statefile),
              rule='At least 2000 per chain with two consecutive passes. Rank Rhat < 1.01, bulk and tail ESS > 400, E-BFMI > 0.3, no divergences or depth hits.'))
        print('CHECKPOINT',history[-1],flush=True)
        if done:break
        if diag['divergences'] or diag['tree_depth_limit_hits']:
            print('Review run before extending',flush=True)
            break
        sampler.post_warmup_state=state
        key,starts=state.rng_key,state.z

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--accept',type=float,default=.95)
    p.add_argument('--seed',type=int,default=52869347)
    run(p.parse_args())
