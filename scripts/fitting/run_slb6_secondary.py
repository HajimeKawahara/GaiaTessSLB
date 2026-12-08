"""Fit SLB6 primary + secondary PDCSAP and Gaia epochs with checkpointed GPU NUTS.

Sampler lengths and stopping diagnostics follow slb5_epochs.run. The dense
metric adapts during warmup. Existing SLB6 fits are not overwritten; the
likelihood retains SLB6 stellar priors.
"""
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
from numpyro.infer import MCMC, NUTS
from slb5_epochs.run import diagnostics, write, source_hashes as shared_hashes
from slc6.secondary import ROOT, TREF, load_data, Likelihood
from slc6.secondary_checks import preflight
from slc6.data import sha
from slc6.parallel_ou import parallel_ou
from joint_slb import jax_fit
from scripts.common.source_layout import verify_recorded_source, verify_sources


def source_hashes():
    files = [Path(__file__), ROOT/'slc6/secondary.py', ROOT/'slc6/secondary_checks.py', ROOT/'slc6/kepler.py']
    return {**shared_hashes(), **{str(p.relative_to(ROOT)):sha(p) for p in files}}


jax_fit.ou_whiten = parallel_ou


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--atmosphere',choices=['BB','DA'],default='DA')
    parser.add_argument('--outdir',type=Path,required=True)
    parser.add_argument('--warmup',type=int,default=1000);parser.add_argument('--max-samples',type=int,default=5000)
    parser.add_argument('--chunk',type=int,default=250);parser.add_argument('--seed',type=int,default=382044803)
    parser.add_argument('--oversample',type=int,default=15);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--initialized',action='store_true');args=parser.parse_args()
    if jax.default_backend()!='gpu':raise RuntimeError('GPU required, no silent CPU fallback')
    atm=args.atmosphere;out=args.outdir.resolve()
    if not out.is_relative_to(ROOT/'results/runs') or out==ROOT/'results/runs':
        parser.error('Choose an isolated directory under results/runs')
    if out.exists() and not (args.resume or args.initialized):
        parser.error('Output exists; use --resume or --initialized only for matching saved runs')
    out.mkdir(parents=True,exist_ok=True)
    prefix=out/'nuts_gpu';data=load_data(out);like=Likelihood(data,atm,args.oversample);tr=like.transform
    hashes=source_hashes();inputhash=sha(out/'input_manifest.json')
    runtime=dict(backend=jax.default_backend(),device_kinds=[d.device_kind for d in jax.devices()],
        versions={k:importlib.metadata.version(k) for k in ['jax','jaxlib','numpyro','jaxoplanet','numpy','scipy','arviz']})
    config=dict(case='slb6_primary_secondary_'+atm,chains=4,chain_method='vectorized',warmup=args.warmup,chunk=args.chunk,
        max_samples=args.max_samples,oversample=args.oversample,order=40,seed=args.seed,target_accept=.95,max_tree_depth=10,
        kepler_derivative='implicit; unchanged ten-step forward solution',adapt_mass_matrix_during_warmup=True)
    print('RUNTIME',runtime,flush=True);vg=jax.jit(jax.value_and_grad(like.potential));started=time.monotonic();previous=0.;streak=0
    if args.resume:
        run=json.loads(Path(str(prefix)+'_summary.json').read_text());verify_sources(run['source_sha256'], current=hashes)
        assert run['input_manifest_sha256']==inputhash
        assert run['configuration']['case']==config['case']
        assert run['configuration']['oversample']==args.oversample
        with np.load(str(prefix)+'_samples.npz') as a:payload={k:a[k].copy() for k in a.files}
        with Path(str(prefix)+'_state.pkl').open('rb') as f:state=jax.device_put(pickle.load(f))
        value,gradient=jax.jit(jax.vmap(jax.value_and_grad(like.potential)))(state.z)
        np.testing.assert_allclose(value,state.potential_energy,atol=1e-6,rtol=0)
        np.testing.assert_allclose(gradient,state.z_grad,atol=3e-6,rtol=3e-6)
        streak=run.get('consecutive_passing_checkpoints',0)
        previous=run['elapsed_seconds'];config={**run['configuration'],'max_samples':args.max_samples}
        kernel=NUTS(potential_fn=like.potential,dense_mass=True,adapt_mass_matrix=False,adapt_step_size=False,
                    max_tree_depth=10,target_accept_prob=.95)
        sampler=MCMC(kernel,num_warmup=0,num_samples=args.chunk,num_chains=4,chain_method='vectorized',progress_bar=True)
        sampler.post_warmup_state=state;rng=state.rng_key;starts=state.z
    elif args.initialized:
        if Path(str(prefix)+'_samples.npz').exists():raise FileExistsError('Existing samples; use --resume')
        definition=json.loads((out/'fit_definition.json').read_text())
        for name,digest in definition['source_sha256'].items():
            verify_recorded_source(name,digest)
        assert definition['input_manifest_sha256']==inputhash
        assert definition['configuration']['oversample']==args.oversample
        assert definition['configuration']['case']==config['case']
        assert json.loads((out/'preflight.json').read_text())['all_passed']
        init=json.loads((out/'initialization.json').read_text());z=jnp.array(init['unconstrained'])
        with np.load(out/'initial_metric.npz') as a:metric=a['inverse_mass_matrix'].copy()
        definition.update(configuration=config,source_sha256=hashes,
            reused_initialization_sha256=sha(out/'initialization.json'),validated_physics_unchanged=True)
        write(out/'fit_definition.json',definition)
        kernel=NUTS(potential_fn=like.potential,dense_mass=True,inverse_mass_matrix=jnp.asarray(metric),adapt_mass_matrix=True,
            step_size=.15,target_accept_prob=.95,max_tree_depth=10)
        sampler=MCMC(kernel,num_warmup=args.warmup,num_samples=args.chunk,num_chains=4,chain_method='vectorized',progress_bar=True)
        rng=jax.random.key(args.seed)
        starts=z+.5*jax.random.normal(jax.random.fold_in(rng,1),(4,len(tr.keys)))@jnp.linalg.cholesky(jnp.asarray(metric)).T
        payload=None
    else:
        if Path(str(prefix)+'_samples.npz').exists():raise FileExistsError('Existing samples; use --resume')
        p=tr.initial();print('PREFLIGHT_START',flush=True);check=preflight(like,p,vg)
        write(out/'preflight.json',check);print('PREFLIGHT',check['checks'],flush=True)
        if not check['all_passed']:raise RuntimeError('Preflight failed')
        z=np.asarray(tr.unconstrained(p));iterations=[]
        def objective(q):
            v,g=vg(jnp.asarray(q));return float(v),np.asarray(g)
        def callback(q):
            if len(iterations)%50==0:print('INITIALIZING',len(iterations),objective(q)[0],flush=True)
            iterations.append(1)
        opt=minimize(objective,z,jac=True,method='L-BFGS-B',callback=callback,options=dict(maxiter=900,ftol=1e-12,gtol=1e-4,maxls=30))
        z=opt.x;p,_=tr.physical(z);cols=[]
        for i in range(len(tr.keys)):
            step=np.zeros(len(tr.keys));step[i]=1e-5
            cols.append((objective(z+step)[1]-objective(z-step)[1])/2e-5)
        H=np.column_stack(cols);H=(H+H.T)/2;eigen,vectors=np.linalg.eigh(H)
        floor=max(.15,float(eigen.max())*1e-6);metric=(vectors/np.maximum(eigen,floor))@vectors.T
        np.linalg.cholesky(metric)
        np.savez_compressed(out/'initial_metric.npz',inverse_mass_matrix=metric,hessian=H)
        write(out/'initialization.json',dict(parameters=p,unconstrained=z,potential=float(opt.fun),success=bool(opt.success),
            message=str(opt.message),iterations=opt.nit,components=like.components(p),hessian_eigenvalues=eigen,regularization_floor=floor))
        write(out/'fit_definition.json',dict(configuration=config,specifications=tr.specs,source_sha256=hashes,
            input_manifest_sha256=inputhash,runtime=runtime,atmosphere=atm,
            prior_note='SLB6 FLAME mass/radius priors with 15% widths and 200 K temperature width; log-uniform WD temperature; extended CO thick-H radius grid; no SED. Half-normal noise-amplitude priors include log-coordinate Jacobians. Equal inclination signs marginalized exactly.',
            secondary='Uniform WD disc during occultation, atmosphere band-integrated flux; exposure averaged.'))
        print('INITIALIZED',float(opt.fun),like.components(p),flush=True)
        if args.prepare:return
        kernel=NUTS(potential_fn=like.potential,dense_mass=True,inverse_mass_matrix=jnp.asarray(metric),adapt_mass_matrix=True,
            step_size=.15,target_accept_prob=.95,max_tree_depth=10)
        sampler=MCMC(kernel,num_warmup=args.warmup,num_samples=args.chunk,num_chains=4,chain_method='vectorized',progress_bar=True)
        rng=jax.random.key(args.seed)
        starts=jnp.asarray(z)+.5*jax.random.normal(jax.random.fold_in(rng,1),(4,len(tr.keys)))@jnp.linalg.cholesky(jnp.asarray(metric)).T
        payload=None
    count=0 if payload is None else payload['m2'].shape[1]
    while count<args.max_samples:
        print('CHUNK_START',count+args.chunk,'seconds',round(previous+time.monotonic()-started,1),flush=True)
        sampler.run(rng,init_params=starts,extra_fields=('diverging','accept_prob','num_steps','potential_energy','energy'))
        draws=sampler.get_samples(group_by_chain=True);physical,_=jax.vmap(jax.vmap(tr.physical))(draws)
        new={k:np.asarray(v) for k,v in physical.items()}
        new.update(unconstrained=np.asarray(draws),**{'diagnostic_'+k:np.asarray(v) for k,v in sampler.get_extra_fields(group_by_chain=True).items()})
        assert all(np.isfinite(v).all() for v in new.values())
        payload=new if payload is None else {k:np.concatenate([payload[k],v],axis=1) for k,v in new.items()}
        count=payload['m2'].shape[1];temp=Path(str(prefix)+'_samples.tmp.npz')
        np.savez_compressed(temp,**payload);temp.replace(Path(str(prefix)+'_samples.npz'))
        state=sampler.last_state
        with Path(str(prefix)+'_state.pkl').open('wb') as f:pickle.dump(jax.device_get(state),f)
        d=diagnostics(payload,tr.keys);streak=streak+1 if d['passes_scoped_thresholds'] and count>=1000 else 0
        done=streak>=2
        status=dict(status='complete' if done else 'needs_extension' if count==args.max_samples else 'sampling',
            retained_per_chain=count,elapsed_seconds=previous+time.monotonic()-started,configuration=config,runtime=runtime,
            source_sha256=hashes,input_manifest_sha256=inputhash,diagnostics=d,consecutive_passing_checkpoints=streak,
            stopping_rule='At least 1000/chain, two consecutive checkpoints Rhat<1.01, bulk/tail ESS>400, BFMI>0.3, zero divergences/depth hits.')
        write(str(prefix)+'_summary.json',status)
        print('CHUNK_DONE',count,{k:v for k,v in d.items() if k!='by_parameter'},'seconds',round(status['elapsed_seconds'],1),flush=True)
        if done:break
        sampler.post_warmup_state=state;rng=state.rng_key;starts=state.z


if __name__=='__main__':main()
