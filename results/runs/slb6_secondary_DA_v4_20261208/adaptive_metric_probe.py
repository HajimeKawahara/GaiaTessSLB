"""Performance-only dense metric adaptation probe; never an adopted posterior."""
import json,time,os
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from numpyro.infer import NUTS,MCMC
from scripts.fitting.run_slb6_secondary import Likelihood,load_data
out=Path('results/runs/slb6_secondary_DA_v3_20261208')
Path('/tmp/slb6-secondary-adaptive-fast-probe.pid').write_text(str(os.getpid()))
like=Likelihood(load_data());init=json.loads((out/'initialization.json').read_text())
with np.load(out/'initial_metric.npz') as a:metric=jnp.asarray(a['inverse_mass_matrix'])
rng=jax.random.key(382044803)
starts=jnp.asarray(init['unconstrained'])+.5*jax.random.normal(jax.random.fold_in(rng,1),(4,len(like.transform.keys)))@jnp.linalg.cholesky(metric).T
kernel=NUTS(potential_fn=like.potential,dense_mass=True,inverse_mass_matrix=metric,adapt_mass_matrix=True,step_size=.15,target_accept_prob=.95,max_tree_depth=10)
sampler=MCMC(kernel,num_warmup=300,num_samples=30,num_chains=1,progress_bar=True)
started=time.monotonic();sampler.run(jax.random.split(rng,4)[0],init_params=starts[0],extra_fields=('diverging','accept_prob','num_steps'))
extra=sampler.get_extra_fields()
record={'scope':'Performance diagnostic only: 300 warmup + 30 draws in one chain with dense metric adaptation and the validated v3 likelihood. Not a scientific posterior; four-chain fixed-metric production continues separately.','elapsed_seconds':time.monotonic()-started,'step_size':float(sampler.last_state.adapt_state.step_size),'mean_num_steps':float(extra['num_steps'].mean()),'mean_accept_probability':float(extra['accept_prob'].mean()),'divergences':int(extra['diverging'].sum()),'tree_depth_hits':int((extra['num_steps']>=1023).sum())}
Path('/tmp/slb6-secondary-adaptive-fast-probe.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
