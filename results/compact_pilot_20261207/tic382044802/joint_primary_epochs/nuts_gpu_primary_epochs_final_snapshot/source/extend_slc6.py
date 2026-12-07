"""Continue a completed, frozen SLC6 GPU run from its saved HMC state.

Keeps all original draws and writes a new prefix. Restores the adapted step
sizes, metric, position, gradient and RNG; no new adaptation is performed.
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
from numpyro.infer import MCMC, NUTS
from slc6.data import ROOT, OUT, load_data, sha
from slc6.likelihood import Likelihood, KEYS, to_physical
from slc6.run import source_hashes, save_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix",default="nuts_gpu_primary_epochs_parallel")
    parser.add_argument("--output",required=True)
    parser.add_argument("--additional",type=int,default=1000)
    parser.add_argument("--chunk",type=int,default=250)
    parser.add_argument("--stop-when-converged",action="store_true",
                        help="Stop after two consecutive checkpoints pass the predefined diagnostics; additional is a maximum")
    args=parser.parse_args()
    if jax.default_backend()!="gpu":raise RuntimeError("GPU required")
    if args.additional<1 or args.chunk<1 or args.additional%args.chunk:
        parser.error("additional must be a positive multiple of chunk")
    old_prefix=OUT/args.prefix;prefix=OUT/args.output
    if Path(str(prefix)+"_samples.npz").exists():raise FileExistsError(prefix)
    run=json.loads(Path(str(old_prefix)+"_summary.json").read_text())
    if run["status"]!="complete":raise RuntimeError("Only completed checkpoint sets may be continued")
    for name,digest in run["source_sha256"].items():
        if sha(ROOT/name)!=digest:raise RuntimeError("Changed source: "+name)
    if not set(source_hashes()).issubset(run["source_sha256"]):raise RuntimeError("Incomplete source provenance")
    for package,version in run["runtime"]["versions"].items():
        if importlib.metadata.version(package)!=version:raise RuntimeError("Changed dependency: "+package)
    if sha(OUT/"input_manifest.json")!=run["input_manifest_sha256"]:raise RuntimeError("Changed manifest")
    config=dict(run["configuration"])
    if config.get("parallel_ou",False):
        if sha(OUT/"parallel_ou_benchmark.json")!=run["runtime"]["parallel_validation_sha256"]:
            raise RuntimeError("Changed parallel-filter validation")
        import joint_slb.jax_fit as original
        from slc6_parallel_ou import parallel_ou
        original.ou_whiten=parallel_ou
    data=load_data(write=False)
    if data["manifest"]!=json.loads((OUT/"input_manifest.json").read_text()):raise RuntimeError("Changed raw inputs")
    like=Likelihood(data,config["oversample"])
    with np.load(str(old_prefix)+"_samples.npz") as archive:
        payload={k:archive[k].copy() for k in archive.files}
    with Path(str(old_prefix)+"_state.pkl").open("rb") as stream:
        state=jax.device_put(pickle.load(stream))
    np.testing.assert_array_equal(payload["unconstrained"][:,-1,:],np.asarray(state.z))
    n0=payload["unconstrained"].shape[1]
    if n0!=run["retained_per_chain"]:raise RuntimeError("Inconsistent saved sample count")
    # A fresh evaluation verifies that the serialized state belongs to this
    # unchanged potential before using its cached gradients in Hamiltonian steps.
    value,gradient=jax.jit(jax.vmap(jax.value_and_grad(like.potential)))(state.z)
    np.testing.assert_allclose(value,state.potential_energy,rtol=0,atol=1e-6)
    np.testing.assert_allclose(gradient,state.z_grad,rtol=2e-6,atol=2e-6)
    state_check=dict(potential_max_abs_difference=float(jnp.max(jnp.abs(value-state.potential_energy))),
                     gradient_max_abs_difference=float(jnp.max(jnp.abs(gradient-state.z_grad))),
                     step_sizes=np.asarray(state.adapt_state.step_size))
    print("RESTORED_STATE",state_check,flush=True)
    hashes={**run["source_sha256"],str(Path(__file__).resolve().relative_to(ROOT)):sha(__file__)}
    provenance=dict(prefix=args.prefix,samples_sha256=sha(str(old_prefix)+"_samples.npz"),
                    state_sha256=sha(str(old_prefix)+"_state.pkl"),summary_sha256=sha(str(old_prefix)+"_summary.json"),
                    previous_per_chain=n0,maximum_additional_per_chain=args.additional,restored_state_check=state_check,
                    stop_when_converged=args.stop_when_converged,
                    stopping_criteria="Two consecutive checkpoints: no divergences or depth limits; rank R-hat < 1.01; all bulk/tail ESS > 400; each E-BFMI > 0.3.",
                    method="Continue the same chains with their saved RNG, step sizes and mass matrices; no adaptation or discarded draws.")
    save_json(str(prefix)+"_continuation.json",provenance)
    kernel=NUTS(potential_fn=like.potential,dense_mass=True,adapt_mass_matrix=False,adapt_step_size=False,
                max_tree_depth=config["max_tree_depth"],target_accept_prob=config["target_accept"])
    sampler=MCMC(kernel,num_warmup=0,num_samples=args.chunk,num_chains=config["chains"],
                 chain_method=config["chain_method"],progress_bar=True)
    sampler.post_warmup_state=state
    started=time.monotonic()
    config.update(samples=n0+args.additional,chunk=args.chunk,output=args.output)
    streak=0
    for chunk in range(args.additional//args.chunk):
        print("CHUNK_START",chunk+1,flush=True)
        previous_i=np.asarray(state.i).copy()
        previous_step_sizes=np.asarray(state.adapt_state.step_size).copy()
        sampler.run(state.rng_key,init_params=state.z,
                    extra_fields=("diverging","accept_prob","num_steps","potential_energy","energy"))
        draws=np.asarray(sampler.get_samples(group_by_chain=True))
        extras={k:np.asarray(v) for k,v in sampler.get_extra_fields(group_by_chain=True).items()}
        if not np.isfinite(draws).all() or not np.isfinite(extras["energy"]).all():raise RuntimeError("Nonfinite draws")
        physical,_=jax.vmap(jax.vmap(to_physical))(jnp.asarray(draws))
        new={k:np.asarray(v) for k,v in physical.items()}
        new.update(unconstrained=draws,**{"diagnostic_"+k:v for k,v in extras.items()})
        for k in payload:payload[k]=np.concatenate([payload[k],new[k]],axis=1)
        temp=Path(str(prefix)+"_samples.tmp.npz")
        np.savez_compressed(temp,**payload);temp.replace(Path(str(prefix)+"_samples.npz"))
        state=sampler.last_state
        np.testing.assert_array_equal(np.asarray(state.i),previous_i+args.chunk)
        np.testing.assert_array_equal(np.asarray(state.adapt_state.step_size),previous_step_sizes)
        with Path(str(prefix)+"_state.pkl").open("wb") as stream:pickle.dump(jax.device_get(state),stream)
        retained=payload["unconstrained"].shape[1]
        import arviz as az
        diagnostic_data=az.from_dict(posterior={k:payload[k] for k in KEYS})
        rh=az.rhat(diagnostic_data,method="rank")
        bulk=az.ess(diagnostic_data,method="bulk");tail=az.ess(diagnostic_data,method="tail")
        energy=payload["diagnostic_energy"]
        bfmi=np.mean(np.diff(energy,axis=1)**2,axis=1)/np.var(energy,axis=1)
        check=dict(max_rank_rhat=max(float(rh[k]) for k in KEYS),
                   min_bulk_ess=min(float(bulk[k]) for k in KEYS),min_tail_ess=min(float(tail[k]) for k in KEYS),
                   e_bfmi_by_chain=bfmi.tolist(),arviz_version=az.__version__)
        passing=(not payload["diagnostic_diverging"].any() and
                 np.max(payload["diagnostic_num_steps"])<2**config["max_tree_depth"]-1 and
                 check["max_rank_rhat"]<1.01 and check["min_bulk_ess"]>400 and
                 check["min_tail_ess"]>400 and bfmi.min()>.3)
        streak=streak+1 if passing else 0
        check.update(passes_scoped_thresholds=bool(passing),consecutive_passing_checkpoints=streak)
        converged_stop=args.stop_when_converged and streak>=2
        if converged_stop:config["samples"]=retained
        status={**run,"status":"complete" if retained==n0+args.additional else "sampling",
                "retained_per_chain":retained,"configuration":config,"source_sha256":hashes,
                "elapsed_seconds":run["elapsed_seconds"]+time.monotonic()-started,
                "continuation":provenance,"divergences":int(payload["diagnostic_diverging"].sum()),
                "tree_depth_limit_hits":int(np.sum(payload["diagnostic_num_steps"]>=2**config["max_tree_depth"]-1)),
                "mean_accept_probability":float(payload["diagnostic_accept_prob"].mean()),
                "mean_num_steps":float(payload["diagnostic_num_steps"].mean()),"checkpoint_diagnostics":check}
        if converged_stop:
            status.update(status="complete",stopping_reason="Two consecutive checkpoints pass predefined diagnostics")
        save_json(str(prefix)+"_summary.json",status)
        print("CHUNK_DONE",{k:status[k] for k in ["retained_per_chain","elapsed_seconds","divergences","tree_depth_limit_hits"]},flush=True)
        print("DIAGNOSTICS",check,flush=True)
        sampler.post_warmup_state=state
        if converged_stop:break


if __name__=="__main__":main()
