"""Differentiable joint likelihood and NumPyro NUTS in bounded coordinates.

The prior and data selection match fit.py. HMC uses affine-scaled logit
coordinates and includes their Jacobian exactly once. Correlated-noise filters
and marginalized quadratic baselines are JAX operations; file I/O happens
before tracing. A short run checks execution, not posterior convergence.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from jax import lax
from jax.scipy.linalg import solve_triangular
from .data import load_data, BASE
from .fit import SPECS, KEYS, initial
from .jax_model import EPOCH, derived, light_curve, radial_velocity

LOW = jnp.array([SPECS[k][2] for k in KEYS])
WIDTH = jnp.array([SPECS[k][3]-SPECS[k][2] for k in KEYS])
_NOMINAL = jnp.array([SPECS[k][0] for k in KEYS])
_FRACTION = (_NOMINAL-LOW)/WIDTH
LOGIT_CENTER = jnp.log(_FRACTION)-jnp.log1p(-_FRACTION)
LOGIT_SCALE = jnp.array([SPECS[k][1] for k in KEYS])/(WIDTH*_FRACTION*(1-_FRACTION))


def unconstrained_to_physical(z):
    """Pure JAX scaled-logit transform; return physical dictionary and log Jacobian."""
    logits = LOGIT_CENTER+LOGIT_SCALE*jnp.asarray(z)
    values = LOW+WIDTH*jax.nn.sigmoid(logits)
    log_jacobian = jnp.sum(jnp.log(WIDTH)+jnp.log(LOGIT_SCALE)
                           +jax.nn.log_sigmoid(logits)+jax.nn.log_sigmoid(-logits))
    return {k:values[i] for i,k in enumerate(KEYS)}, log_jacobian


def physical_to_unconstrained(p, clip=0.):
    """Inverse transform; clipping is for sampler initialization only."""
    fraction = (jnp.array([p[k] for k in KEYS])-LOW)/WIDTH
    if clip:
        fraction = jnp.clip(fraction,clip,1-clip)
    return (jnp.log(fraction)-jnp.log1p(-fraction)-LOGIT_CENTER)/LOGIT_SCALE


def ou_whiten(time, variance, amp, tau, matrix, mask=None):
    """Masked O(N) OU innovations with a differentiable lax.scan."""
    time=jnp.asarray(time);matrix=jnp.asarray(matrix)
    if mask is None:mask=jnp.ones(time.shape,dtype=bool)
    dt=jnp.concatenate([jnp.zeros(1),jnp.diff(time)])
    def step(carry, item):
        state,v=carry;delta,var,row,valid=item
        rho=jnp.exp(-delta/tau)
        predicted=rho*state
        predicted_var=rho*rho*v+amp*amp*(-jnp.expm1(-2*delta/tau))
        total=predicted_var+var;innovation=row-predicted
        next_state=predicted+predicted_var/total*innovation
        next_var=predicted_var*var/total
        white=jnp.where(valid,innovation/jnp.sqrt(total),0.)
        logdet=jnp.where(valid,jnp.log(total),0.)
        return (jnp.where(valid,next_state,state),jnp.where(valid,next_var,v)),(white,logdet)
    _,(white,logdet)=lax.scan(step,(jnp.zeros(matrix.shape[-1]),amp*amp),(dt,variance,matrix,mask))
    return white,jnp.sum(logdet)


def _event_likelihood(time, flux, error, center, mask, model, p):
    x=time-center
    design=model[:,None]*jnp.stack([jnp.ones_like(x),x,x*x],axis=-1)
    matrix=jnp.concatenate([(1+flux-model)[:,None],.02*design],axis=-1)
    white,ld=ou_whiten(time,error*error+jnp.exp(2*p['log_phot_jitter']),
                       jnp.exp(p['log_red_amp']),jnp.exp(p['log_red_tau']),matrix,mask)
    r=white[:,0];X=white[:,1:];D=jnp.eye(3)+X.T@X;v=X.T@r
    coef=jnp.linalg.solve(D,v)
    chi=r@r-v@coef;ld=ld+jnp.linalg.slogdet(D)[1]
    return -.5*(chi+ld+jnp.sum(mask)*jnp.log(2*jnp.pi))


def phot_loglike(event,p):
    """Unpadded single-event API for comparison with the reference implementation."""
    t=jnp.asarray(event['time']);model=light_curve(t,p,jnp.asarray(event['exposure']))
    return _event_likelihood(t,jnp.asarray(event['flux']),jnp.asarray(event['error']),
                            event['center'],jnp.ones(t.shape,dtype=bool),model,p)


class JaxJointLikelihood:
    """Data are captured as fixed arrays; compile bound methods with jax.jit."""
    def __init__(self,data,gaia_scale=1.,branch=0,gaia_full=False):
        if gaia_scale<=0 or np.isnan(gaia_scale):raise ValueError('Gaia scale must be positive or infinity')
        if branch not in (0,1):raise ValueError('Gaia branch must be 0 or 1')
        if not data['phot']:raise ValueError('At least one photometric event is required')
        if data['gaia'].get('solution_type')!='Orbital':
            raise ValueError('Epoch RVs require an astrometry-only Gaia Orbital summary')
        self.gaia_scale=gaia_scale;self.branch=branch;self.gaia_full=gaia_full
        count=len(data['phot']);size=max(len(e['time']) for e in data['phot'])
        arrays={k:np.zeros((count,size)) for k in ['time','flux','error','exposure']}
        mask=np.zeros((count,size),bool);centers=[]
        for j,event in enumerate(data['phot']):
            n=len(event['time']);mask[j,:n]=True;centers.append(event['center'])
            for k in arrays:arrays[k][j,:n]=event[k]
            arrays['time'][j,n:]=event['time'][-1]
            arrays['error'][j,n:]=1.
        self.phot={k:jnp.asarray(v) for k,v in arrays.items()}
        self.mask=jnp.asarray(mask);self.centers=jnp.asarray(centers)
        self.rv={k:jnp.asarray(data['rv'][k]) for k in ['time','velocity','error']}
        g=data['gaia'];self.gaia_reference=float(g['reference_btjd'])
        self.gaia_indices=np.arange(8) if gaia_full else np.array([0,1,2,3,6,7])
        self.gaia_mean=jnp.asarray(g['mean'])
        self.gaia_cholesky=jnp.asarray(np.linalg.cholesky(g['cov'][np.ix_(self.gaia_indices,self.gaia_indices)]))
        self.parallax_bias=float(g['parallax_bias_mas'])
        star=data['star']['tic']
        self.primary_mean=jnp.asarray([star['mass'],star['rad'],star['Teff']])
        self.primary_sigma=jnp.asarray([max(.15*star['mass'],star['e_mass']),
                                        max(.15*star['rad'],star['e_rad']),max(200.,star['e_Teff'])])

    def gaia_prediction(self,p):
        d=derived(p);b=self.branch
        return jnp.array([p['parallax']+p['parallax_bias'],d['photocenter_mas'],jnp.arccos(p['cosi']),
                          p['node']+b*jnp.pi,(-1)**b*p['h'],(-1)**b*p['k'],p['period'],
                          p['lambda0']+2*jnp.pi*(self.gaia_reference-EPOCH)/p['period']+b*jnp.pi])

    def components(self,p):
        a=self.phot;model=light_curve(a['time'],p,a['exposure'])
        phot=jnp.sum(jax.vmap(_event_likelihood,in_axes=(0,0,0,0,0,0,None))(
            a['time'],a['flux'],a['error'],self.centers,self.mask,model,p))
        variance=self.rv['error']**2+jnp.exp(2*p['log_rv_jitter'])
        residual=self.rv['velocity']-radial_velocity(self.rv['time'],p)
        rv_chi=jnp.sum(residual**2/variance)
        rv=-.5*(rv_chi+jnp.log(2*jnp.pi*variance).sum())
        gaia=jnp.asarray(0.);gaia_chi=jnp.asarray(0.)
        if np.isfinite(self.gaia_scale):
            delta=self.gaia_prediction(p)-self.gaia_mean
            delta=delta.at[jnp.array([3,7])].set((delta[jnp.array([3,7])]+jnp.pi)%(2*jnp.pi)-jnp.pi)
            chol=self.gaia_cholesky*self.gaia_scale
            z=solve_triangular(chol,delta[self.gaia_indices],lower=True)
            gaia_chi=z@z
            gaia=-.5*(gaia_chi+2*jnp.log(jnp.diag(chol)).sum()+len(self.gaia_indices)*jnp.log(2*jnp.pi))
        return dict(phot=phot,rv=rv,gaia=gaia,gaia_chi2=gaia_chi,rv_chi2=rv_chi)

    def log_likelihood(self,p):
        terms=self.components(p)
        return terms['phot']+terms['rv']+terms['gaia']

    def log_prior(self,p):
        values=jnp.array([p[k] for k in KEYS])
        valid=jnp.all(jnp.isfinite(values)&(values>=LOW)&(values<=LOW+WIDTH))
        valid=valid&(p['h']**2+p['k']**2<.15**2)
        primary=jnp.array([p['m1'],p['r1'],p['t1']])
        lp=-.5*jnp.sum(((primary-self.primary_mean)/self.primary_sigma)**2)
        lp-=.5*((p['parallax_bias']-self.parallax_bias)/.02)**2
        lp-=.5*(p['third_light']/.03)**2
        for key,scale in [('log_rv_jitter',1.),('log_phot_jitter',.001),('log_red_amp',.002)]:
            lp+=p[key]-.5*(jnp.exp(p[key])/scale)**2
        lp-=jnp.log(p['t2'])
        return jnp.where(valid,lp,-jnp.inf)

    def potential(self,z):
        p,log_jacobian=unconstrained_to_physical(z)
        value=-(self.log_likelihood(p)+self.log_prior(p)+log_jacobian)
        d=derived(p)
        return jnp.where(d['beta_g']<d['B'],value,jnp.inf)


def _json_finite(value):
    if isinstance(value,dict):return {str(k):_json_finite(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_finite(v) for v in value]
    if isinstance(value,np.ndarray):return _json_finite(value.tolist())
    if isinstance(value,(float,np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    return value


def main():
    import numpyro
    from numpyro.infer import MCMC,NUTS
    from numpyro.diagnostics import summary
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--warmup',type=int,default=1000)
    parser.add_argument('--samples',type=int,default=1000)
    parser.add_argument('--chains',type=int,default=4)
    parser.add_argument('--seed',type=int,default=272090787)
    parser.add_argument('--max-tree-depth',type=int,default=10)
    parser.add_argument('--target-accept',type=float,default=.9)
    parser.add_argument('--gaia-scale',type=float,default=1.)
    parser.add_argument('--gaia-full',action='store_true')
    parser.add_argument('--branch',type=int,choices=[0,1],default=0)
    parser.add_argument('--include-other',action='store_true')
    parser.add_argument('--output',default='nuts',help='Output prefix inside joint_model, or an absolute path')
    parser.add_argument('--start',type=Path,default=BASE/'joint_model/fit_summary.json')
    parser.add_argument('--smoke',action='store_true',help='Label this run as execution validation only')
    parser.add_argument('--no-progress',action='store_true')
    args=parser.parse_args()
    if min(args.samples,args.chains,args.max_tree_depth)<1 or args.warmup<0:
        parser.error('samples, chains and tree depth must be positive; warmup must be nonnegative')
    if not .5<args.target_accept<1:parser.error('target accept must lie between 0.5 and 1')
    data=load_data(include_other=args.include_other)
    likelihood=JaxJointLikelihood(data,args.gaia_scale,args.branch,args.gaia_full)
    start_record=json.loads(args.start.read_text()) if args.start.exists() else {}
    p=dict(start_record.get('parameters',initial()))
    previous_branch=int(start_record.get('gaia_branch',0))
    p['node']-=np.pi*(args.branch-previous_branch)
    z=physical_to_unconstrained(p,clip=1e-4)
    value,gradient=jax.jit(jax.value_and_grad(likelihood.potential))(z)
    if not np.isfinite(value) or not np.isfinite(gradient).all():raise RuntimeError('Nonfinite initial potential or gradient')
    print(f'Initial potential = {float(value):.6f}; all {len(KEYS)} gradients finite',flush=True)
    rng=jax.random.key(args.seed)
    if args.chains>1:
        z=jnp.broadcast_to(z,(args.chains,len(KEYS)))+.01*jax.random.normal(jax.random.fold_in(rng,1),(args.chains,len(KEYS)))
    kernel=NUTS(potential_fn=likelihood.potential,dense_mass=True,target_accept_prob=args.target_accept,
                max_tree_depth=args.max_tree_depth)
    sampler=MCMC(kernel,num_warmup=args.warmup,num_samples=args.samples,num_chains=args.chains,
                 chain_method='sequential',progress_bar=not args.no_progress)
    started=time.monotonic()
    sampler.run(rng,init_params=z,extra_fields=('diverging','accept_prob','num_steps','potential_energy'))
    draws=np.asarray(sampler.get_samples(group_by_chain=True))
    physical,_=jax.vmap(jax.vmap(unconstrained_to_physical))(jnp.asarray(draws))
    physical={k:np.asarray(v) for k,v in physical.items()}
    extras={k:np.asarray(v) for k,v in sampler.get_extra_fields(group_by_chain=True).items()}
    if not np.isfinite(draws).all() or not np.isfinite(extras['potential_energy']).all():
        raise RuntimeError('Sampler returned nonfinite states or potential energies')
    prefix=Path(args.output)
    if not prefix.is_absolute():prefix=BASE/'joint_model'/prefix
    prefix.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(str(prefix)+'_samples.npz',unconstrained=draws,**physical,
                        **{'diagnostic_'+k:v for k,v in extras.items()})
    diagnostics=summary(physical,prob=.68,group_by_chain=True) if args.samples>=4 else {}
    if args.chains<2:
        for item in diagnostics.values():item['r_hat']=None
    steps=extras['num_steps'];short=args.smoke or args.warmup<200 or args.samples<200
    result=dict(status='Execution smoke test; not posterior inference' if short else 'Posterior draws; inspect diagnostics before scientific use',
        seed=args.seed,warmup=args.warmup,samples_per_chain=args.samples,chains=args.chains,
        elapsed_seconds=time.monotonic()-started,max_tree_depth=args.max_tree_depth,target_accept=args.target_accept,
        divergences=int(extras['diverging'].sum()),mean_accept_probability=float(extras['accept_prob'].mean()),
        tree_depth_limit_hits=int(np.sum(steps>=2**args.max_tree_depth-1)),
        initial_potential=float(value),initial_gradient_finite=True,all_retained_states_finite=True,
        diagnostics=diagnostics,gaia_branch=args.branch,gaia_full=args.gaia_full,
        gaia_scale=args.gaia_scale,include_other=args.include_other,
        initialization='Saved MAP or nominal parameters, clipped only for initialization to 1e-4 of each bounded interval; independent chains receive small coordinate perturbations.',
        coordinates='Affine-scaled logits; physical bounded prior plus logit Jacobian exactly once. Existing log-noise amplitude Jacobians retained.',
        rhat_note='R-hat omitted for fewer than two chains; short runs do not establish convergence.',
        versions={name:importlib.metadata.version(name) for name in ['jax','jaxlib','jaxoplanet','numpyro']},
        code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [Path(__file__),Path(__file__).with_name('jax_model.py')]},
        caveats=['Scientific approximations and priors are inherited from the joint-model record.',
                 'WD grid interpolation is continuous piecewise differentiable, with derivative changes at grid knots.',
                 'A single fixed Gaia node branch is sampled per run; run the other branch separately if needed.',
                 'The red-noise timescale has the existing 2-day upper bound; no prior widening is implicit.'])
    Path(str(prefix)+'_summary.json').write_text(json.dumps(_json_finite(result),indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ['status','divergences','mean_accept_probability','tree_depth_limit_hits','elapsed_seconds']},indent=2),flush=True)

if __name__=='__main__':main()
