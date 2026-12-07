"""Estimate local transformed covariance for NUTS initialization; target unchanged."""
import json
import numpy as np
import jax
import jax.numpy as jnp
from slc6.data import OUT,load_data,sha
from slc6.likelihood import Likelihood,to_unconstrained,KEYS
from slc6.run import source_hashes,save_json

data=load_data(write=False)
like=Likelihood(data)
record=json.loads((OUT/"initialization.json").read_text())
z=np.asarray(to_unconstrained(record["parameters"]))
vg=jax.jit(jax.value_and_grad(like.potential))
value,gradient=vg(z);jax.block_until_ready(gradient)
trials=[]
for epsilon in [1e-5,1e-6]:
    columns=[]
    for i in range(len(KEYS)):
        step=np.zeros(len(KEYS));step[i]=epsilon
        gp=np.asarray(vg(z+step)[1]);gm=np.asarray(vg(z-step)[1])
        columns.append((gp-gm)/(2*epsilon))
    H=np.column_stack(columns);asym=np.max(abs(H-H.T));H=(H+H.T)/2
    trials.append(dict(step=epsilon,max_asymmetry=float(asym),eigenvalues=np.linalg.eigvalsh(H).tolist()))
eigen,vectors=np.linalg.eigh(H)
floor=max(.2,float(eigen.max())*1e-6)
regular=np.maximum(eigen,floor)
covariance=(vectors/regular)@vectors.T
np.linalg.cholesky(covariance)
np.savez_compressed(OUT/"initial_metric.npz",inverse_mass_matrix=covariance,hessian=H,eigenvalues=eigen,initial_unconstrained=z)
result=dict(potential=float(value),gradient_max_abs=float(abs(np.asarray(gradient)).max()),
            hessian_eigenvalues=eigen.tolist(),hessian_max_asymmetry=float(asym),
            hessian_condition=float(eigen.max()/eigen.min()),regularization_floor=floor,
            finite_difference_steps=trials,
            clipped_eigenvalues=int(np.sum(eigen<floor)),source_sha256=source_hashes(),
            initialization_sha256=sha(OUT/"initialization.json"),
            note="Numerical Hessian of the unchanged transformed target. Its inverse initializes the inverse mass matrix; warmup continues to adapt it. Not a Gaussian posterior approximation used for reported uncertainties.")
save_json(OUT/"initial_metric.json",result)
print(json.dumps(result,indent=2),flush=True)
