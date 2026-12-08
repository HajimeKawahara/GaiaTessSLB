"""GPU NUTS with saved checkpoints, actual-data validation and convergence checks."""
import argparse
import importlib.metadata
import json
import pickle
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import arviz as az
from numpyro.infer import MCMC,NUTS
from scipy.optimize import minimize
from .data import ROOT,OUT,load_data,save,sha,TREF
from .likelihood import Likelihood,transit_whiten
from . import model
from joint_slb import jax_model as original
from joint_slb.jax_fit import JaxJointLikelihood
from joint_slb.model import EPOCH
from slc6.run import source_hashes as wd_source_hashes
from scripts.common.source_layout import verify_recorded_source, verify_sources


def write(path,value):
    save(path,jax.tree.map(lambda v:np.asarray(v) if isinstance(v,jax.Array) else v,value))


def source_hashes():
    paths=[*[ROOT/'slb5_epochs'/n for n in ['__init__.py','data.py','atmosphere.py','model.py','likelihood.py','run.py']],*sorted((ROOT/'joint_slb').glob('*.py'))]
    return {**wd_source_hashes(), **{str(p.relative_to(ROOT)):sha(p) for p in paths}}


def preflight(like,p,vg):
    checks={};details={};tr=like.transform;z=tr.unconstrained(p)
    back,jac=tr.physical(z)
    checks['transform_roundtrip']=all(abs(float(back[k])-p[k])<1e-8 for k in tr.keys)
    J=jax.jacfwd(lambda q:jnp.array(list(tr.physical(q)[0].values())))(z)
    checks['jacobian_once']=bool(abs(float(jnp.linalg.slogdet(J)[1]-jac))<1e-9)
    value,gradient=vg(z);jax.block_until_ready(gradient)
    checks['finite_actual_data_gradient']=bool(np.isfinite(value)&np.isfinite(gradient).all())
    vc,gc=vg(tr.unconstrained({**p,'h':0.,'k':0.}))
    checks['finite_circular_gradient']=bool(np.isfinite(vc)&np.isfinite(gc).all())
    fn=jax.jit(like.potential);errors={}
    for i,k in enumerate(tr.keys):
        step=np.zeros(len(tr.keys));step[i]=1e-5
        fd=float((fn(z+step)-fn(z-step))/2e-5);ad=float(gradient[i])
        errors[k]=dict(autodiff=ad,finite_difference=fd,scaled_error=abs(fd-ad)/max(1,abs(ad)))
    details['gradient_comparison']=errors
    checks['finite_difference_gradient']=all(v['scaled_error']<.006 for v in errors.values())
    a=like.phot
    q1=jax.jit(lambda pp:model.light_curve(a['time'],pp,a['exposure'],like.oversample,40,like.atmosphere))
    q2=jax.jit(lambda pp:model.light_curve(a['time'],pp,a['exposure'],61,40,like.atmosphere))
    quadrature=[]
    for ci in [.002,p['cosi'],.009]:
        pp={**p,'cosi':ci}
        delta=np.asarray(q1(pp)-q2(pp))[np.asarray(like.phot_mask)]
        err=np.asarray(a['error'])[np.asarray(like.phot_mask)]
        quadrature.append(dict(cosi=ci,max_ppm=float(max(abs(delta))*1e6),weighted_square=float(np.sum((delta/err)**2))))
    details['exposure_quadrature']=quadrature
    checks['exposure_quadrature']=all(r['max_ppm']<3 and r['weighted_square']<.03 for r in quadrature)
    tt=jnp.linspace(TREF-.25,TREF+.25,301)
    # Rephasing must preserve exactly the former BB orbital/photometric model.
    pp={**p,'lambda0':p['lambda0']-2*np.pi*(TREF-EPOCH)/p['period']}
    old=original.light_curve(tt,pp,1/144,15)
    new=model.light_curve(tt,p,1/144,15,40,'BB')
    details['bb_rephase_max_ppm']=float(jnp.max(jnp.abs(new-old))*1e6)
    checks['old_bb_model_recovered']=details['bb_rephase_max_ppm']<1e-4
    checks['old_rv_recovered']=bool(jnp.max(jnp.abs(model.radial_velocity(like.rv['time'],p)-original.radial_velocity(like.rv['time'],pp)))<1e-8)
    checks['reflection_invariance']=bool(jnp.max(jnp.abs(q1(p)-q1({**p,'cosi':-p['cosi']})))<1e-12)
    # Independently form the full transit covariance (including padding) and
    # compare the quadratic form/logdet with the fast common-mode whitening.
    rng=np.random.default_rng(272090787);am=np.asarray(like.ast_mask);err=np.asarray(like.ast_error)
    y=rng.normal(size=(*am.shape,3));w,ld=transit_whiten(jnp.array(err),jnp.array(am),jnp.array(y),.03,.02)
    chi=np.zeros((3,3));det=0.
    for i in range(len(am)):
        ee=err[i,am[i]];yy=y[i,am[i]];C=np.diag(ee**2+.03**2)+.02**2
        chi+=yy.T@np.linalg.solve(C,yy);det+=np.linalg.slogdet(C)[1]
    ww=np.asarray(w).reshape(-1,3)
    checks['transit_covariance_dense_check']=bool(np.allclose(ww.T@ww,chi,atol=1e-7,rtol=1e-12) and abs(float(ld)-det)<1e-8)
    checks['correct_event_counts']=len(like.data['phot'])==(17 if like.full else 12)
    checks['epoch_only']=like.ast_n==660 and len(like.rv['time'])==40
    details['initial_components']=like.components(p)
    return dict(checks=checks,all_passed=all(checks.values()),details=details)


def diagnostics(payload,keys):
    posterior=az.from_dict(posterior={k:payload[k] for k in keys})
    rh=az.rhat(posterior,method='rank');bu=az.ess(posterior,method='bulk');ta=az.ess(posterior,method='tail')
    en=payload['diagnostic_energy'];bfmi=np.mean(np.diff(en,axis=1)**2,axis=1)/np.var(en,axis=1)
    rows={k:dict(rank_rhat=float(rh[k]),bulk_ess=float(bu[k]),tail_ess=float(ta[k])) for k in keys}
    d=dict(max_rank_rhat=max(v['rank_rhat'] for v in rows.values()),min_bulk_ess=min(v['bulk_ess'] for v in rows.values()),
        min_tail_ess=min(v['tail_ess'] for v in rows.values()),e_bfmi_by_chain=bfmi.tolist(),
        divergences=int(payload['diagnostic_diverging'].sum()),tree_depth_limit_hits=int((payload['diagnostic_num_steps']>=1023).sum()),
        mean_accept_probability=float(payload['diagnostic_accept_prob'].mean()),mean_num_steps=float(payload['diagnostic_num_steps'].mean()),by_parameter=rows)
    d['passes_scoped_thresholds']=bool(d['max_rank_rhat']<1.01 and d['min_bulk_ess']>400 and d['min_tail_ess']>400
        and d['divergences']==0 and d['tree_depth_limit_hits']==0 and min(bfmi)>.3)
    return d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['old_BB','full_BB','full_DA'],default='full_DA')
    parser.add_argument('--warmup',type=int,default=1000);parser.add_argument('--max-samples',type=int,default=5000)
    parser.add_argument('--chunk',type=int,default=250);parser.add_argument('--seed',type=int,default=272090788)
    parser.add_argument('--oversample',type=int,default=15);parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--initialized',action='store_true');args=parser.parse_args()
    if jax.default_backend()!='gpu':raise RuntimeError('GPU required, no silent CPU fallback')
    full=args.case.startswith('full');atm=args.case.split('_')[1];out=OUT/args.case;out.mkdir(parents=True,exist_ok=True)
    prefix=out/'nuts_gpu';data=load_data(full,write=True);like=Likelihood(data,atm,args.oversample);tr=like.transform
    hashes=source_hashes();inputhash=sha(OUT/('full_input_manifest.json' if full else 'old_windows_input_manifest.json'))
    runtime=dict(backend=jax.default_backend(),device_kinds=[d.device_kind for d in jax.devices()],
        versions={k:importlib.metadata.version(k) for k in ['jax','jaxlib','numpyro','jaxoplanet','numpy','scipy','arviz']})
    config=dict(case=args.case,chains=4,chain_method='vectorized',warmup=args.warmup,chunk=args.chunk,
        max_samples=args.max_samples,oversample=args.oversample,order=40,seed=args.seed,target_accept=.95,max_tree_depth=10)
    print('RUNTIME',runtime,flush=True);vg=jax.jit(jax.value_and_grad(like.potential));started=time.monotonic();previous=0.;streak=0
    if args.resume:
        run=json.loads(Path(str(prefix)+'_summary.json').read_text());verify_sources(run['source_sha256'], current=hashes)
        assert run['input_manifest_sha256']==inputhash
        with np.load(str(prefix)+'_samples.npz') as a:payload={k:a[k].copy() for k in a.files}
        with Path(str(prefix)+'_state.pkl').open('rb') as f:state=jax.device_put(pickle.load(f))
        value,gradient=jax.jit(jax.vmap(jax.value_and_grad(like.potential)))(state.z)
        np.testing.assert_allclose(value,state.potential_energy,atol=1e-6,rtol=0)
        np.testing.assert_allclose(gradient,state.z_grad,atol=3e-6,rtol=3e-6)
        previous=run['elapsed_seconds'];config={**run['configuration'],'max_samples':args.max_samples}
        kernel=NUTS(potential_fn=like.potential,dense_mass=True,adapt_mass_matrix=False,adapt_step_size=False,
                    max_tree_depth=10,target_accept_prob=.95)
        sampler=MCMC(kernel,num_warmup=0,num_samples=args.chunk,num_chains=4,chain_method='vectorized',progress_bar=False)
        sampler.post_warmup_state=state;rng=state.rng_key;starts=state.z
    elif args.initialized:
        if Path(str(prefix)+'_samples.npz').exists():raise FileExistsError('Existing samples; use --resume')
        definition=json.loads((out/'fit_definition.json').read_text())
        for name,digest in definition['source_sha256'].items():
            if name!='slb5_epochs/run.py':verify_recorded_source(name,digest)
        assert definition['input_manifest_sha256']==inputhash
        assert definition['configuration']['oversample']==args.oversample
        assert json.loads((out/'preflight.json').read_text())['all_passed']
        init=json.loads((out/'initialization.json').read_text());z=jnp.array(init['unconstrained'])
        with np.load(out/'initial_metric.npz') as a:metric=a['inverse_mass_matrix'].copy()
        definition.update(configuration=config,source_sha256=hashes,
            reused_initialization_sha256=sha(out/'initialization.json'),validated_physics_unchanged=True)
        write(out/'fit_definition.json',definition)
        kernel=NUTS(potential_fn=like.potential,dense_mass=True,inverse_mass_matrix=jnp.asarray(metric),adapt_mass_matrix=False,
            step_size=.15,target_accept_prob=.95,max_tree_depth=10)
        sampler=MCMC(kernel,num_warmup=args.warmup,num_samples=args.chunk,num_chains=4,chain_method='vectorized',progress_bar=False)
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
            prior_note='Original TIC stellar and WD thick-H cooling priors; no SED. Half-normal noise-amplitude priors include log-coordinate Jacobians. Equal inclination signs marginalized exactly.',
            secondary='Uniform WD disc during occultation, atmosphere band-integrated flux; exposure averaged.'))
        print('INITIALIZED',float(opt.fun),like.components(p),flush=True)
        if args.prepare:return
        kernel=NUTS(potential_fn=like.potential,dense_mass=True,inverse_mass_matrix=jnp.asarray(metric),adapt_mass_matrix=False,
            step_size=.15,target_accept_prob=.95,max_tree_depth=10)
        sampler=MCMC(kernel,num_warmup=args.warmup,num_samples=args.chunk,num_chains=4,chain_method='vectorized',progress_bar=False)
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
