"""GPU NUTS runner for SLC6, with saved initialization and sampling chunks."""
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
from .data import load_data,OUT,ROOT,sha,TREF
from .likelihood import Likelihood,KEYS,SPECS,initial,to_physical,to_unconstrained
from .validate import run_checks
from scripts.common.source_layout import support_paths, verify_recorded_source


def clean(value):
    if isinstance(value,(bool,np.bool_)):return bool(value)
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,np.ndarray):return clean(value.tolist())
    if isinstance(value,(np.floating,float)):return float(value) if np.isfinite(value) else None
    if isinstance(value,(np.integer,int)):return int(value)
    return value


def save_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+"\n");tmp.replace(path)


def source_hashes():
    paths=[ROOT/"slc6"/name for name in ("__init__.py", "data.py", "likelihood.py", "model.py", "run.py", "validate.py", "parallel_ou.py")]
    paths += [ROOT/"joint_slb/jax_model.py",ROOT/"joint_slb/jax_fit.py",ROOT/"joint_slb/data.py",
              ROOT/"joint_slb/model.py",ROOT/"joint_slb/fit.py", *support_paths()]
    return {str(p.relative_to(ROOT)):sha(p) for p in paths}


def main():
    import numpyro
    from numpyro.infer import MCMC,NUTS
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--warmup",type=int,default=1000)
    parser.add_argument("--samples",type=int,default=1000)
    parser.add_argument("--chains",type=int,default=4)
    parser.add_argument("--chunk",type=int,default=250)
    parser.add_argument("--max-tree-depth",type=int,default=10)
    parser.add_argument("--target-accept",type=float,default=.9)
    parser.add_argument("--oversample",type=int,default=15)
    parser.add_argument("--seed",type=int,default=382044802)
    parser.add_argument("--output",default="nuts_gpu_primary_epochs")
    parser.add_argument("--chain-method",choices=["sequential","vectorized"],default="vectorized")
    parser.add_argument("--skip-checks",action="store_true",help="Reuse only an exact-hash passing preflight receipt")
    parser.add_argument("--map-maxiter",type=int,default=450)
    parser.add_argument("--initial-metric",help="NPZ inverse mass matrix from precondition_slc6.py; warmup still adapts it")
    parser.add_argument("--initial-step-size",type=float,default=.2)
    parser.add_argument("--parallel-ou",action="store_true",help="Use the verified exact associative-scan OU filter")
    parser.add_argument("--fixed-metric",action="store_true",help="Keep the initial metric fixed; step size still adapts during warmup")
    args=parser.parse_args()
    if jax.default_backend()!="gpu":raise RuntimeError("GPU required; refusing CPU fallback")
    if args.samples%args.chunk:parser.error("samples must be a multiple of chunk")
    if min(args.chains,args.chunk,args.samples,args.max_tree_depth)<1 or args.warmup<0:parser.error("Invalid sampler lengths")
    OUT.mkdir(parents=True,exist_ok=True)
    data=load_data()
    if args.fixed_metric and not args.initial_metric:parser.error("--fixed-metric requires --initial-metric")
    if args.parallel_ou:
        benchmark=json.loads((OUT/"parallel_ou_benchmark.json").read_text())
        if benchmark["backend"]!="gpu" or len(benchmark["full_potential_checks"])<5:
            raise RuntimeError("Missing complete GPU equivalence validation")
        for name,digest in benchmark["source_sha256"].items():
            if name!="slc6/run.py":
                verify_recorded_source(name, digest)
        if sha(OUT/"input_manifest.json")!=benchmark["input_manifest_sha256"]:
            raise RuntimeError("Parallel filter validation inputs changed")
        import joint_slb.jax_fit as original
        from slc6.parallel_ou import parallel_ou
        original.ou_whiten=parallel_ou
    likelihood=Likelihood(data,args.oversample)
    hashes=source_hashes()
    runtime=dict(devices=[str(d) for d in jax.devices()],device_kinds=[d.device_kind for d in jax.devices()],backend=jax.default_backend(),
                 versions={k:importlib.metadata.version(k) for k in ["jax","jaxlib","jaxoplanet","numpyro","numpy","scipy"]},
                 ou_filter="exact parallel scan" if args.parallel_ou else "sequential Kalman scan",
                 mass_matrix="fixed initial Hessian metric" if args.fixed_metric else "adapted during warmup",
                 parallel_validation_sha256=sha(OUT/"parallel_ou_benchmark.json") if args.parallel_ou else None)
    print("GPU",runtime,flush=True)
    print("DATA",{k:data["manifest"][k] for k in ["phot_event_count","phot_points","rv_points","astrometry_ccds","astrometry_transits"]},flush=True)
    save_json(OUT/"fit_definition.json",dict(
        target="SLC6 / TIC 382044802",components=["TESS primary only","Gaia epoch RV","Gaia AF epoch astrometry"],
        excluded=["secondary exposures and depth summaries","catalogue orbital or parallax likelihood","SED likelihood"],
        parameter_specifications={k:dict(initial=v[0],sampling_scale=v[1],lower=v[2],upper=v[3]) for k,v in SPECS.items()},
        model_reference_btjd=TREF,oversample=args.oversample,
        priors=dict(primary_mass="Gaussian 1.362198 +/- 0.2043297 solar masses",primary_radius="Gaussian 1.6083181 +/- 0.241247715 solar radii",primary_temperature="Gaussian 6630.0854 +/- 200 K",
                    wd_temperature="Log uniform 3000.01 to 39999.9 K",third_light="Half normal scale 0.03",
                    noise="Half normal: RV jitter 1 km/s; photometric jitter 0.001; OU amplitude 0.002; white and common-transit astrometric jitter 0.1 mas each. All densities include log-amplitude Jacobians.",
                    ou_timescale="Log uniform 0.01 to 2 days",other="Uniform inside documented physical bounds; affine-logit transform Jacobian included once."),
        marginalizations=dict(photometry="Independent multiplicative quadratic baseline per event, coefficient priors N(0,0.02^2), integrated with OU covariance.",
                              astrometry="East/North offsets and PM deviations about a numerical origin: Gaussian scale 100 mas or mas/year; colour deviation: supplied nu_eff_error; parallax zero-point: tentative mean +/- 0.02 mas. Exact Gaussian integral.",
                              inclination="Equal prior mixture of both signs of cos(i), integrated by logsumexp of AL likelihoods; photometry and RV reflection invariant."),
        assumptions=["Kepler two-body orbit; no tertiary.","CO-core thick-H WD cooling grid, now 0.4-1.3 solar masses; no extrapolation; blackbody TESS/G light ratios.",
                     "Small-Einstein-radius inverted-transit approximation; jaxoplanet kernel; binary light travel included.",
                     "Gaussian RV errors plus jitter; Gaussian CCD errors plus inferred white and same-transit common jitter; no correlations between FoV transits.",
                     "Astrometric AL coordinates are linear tangent-plane offsets; perspective acceleration below 0.0001 mas over this data span is neglected.",
                     "Primary priors are conditional broad stellar assumptions; WD temperature is expected to remain weakly constrained without secondary or SED.",
                     "No formal MCEG assessment of this new target/model has been inherited from TIC 272090787."],source_sha256=hashes))
    receipt=OUT/"preflight.json"
    if args.skip_checks:
        checked=json.loads(receipt.read_text())
        if not checked["all_passed"] or checked["source_sha256"]!=hashes or checked["oversample"]!=args.oversample or checked.get("parallel_ou",False)!=args.parallel_ou:
            raise RuntimeError("Preflight receipt does not cover current sources/settings")
    else:
        checked=run_checks(likelihood)
        checked.update(source_sha256=hashes,oversample=args.oversample,runtime=runtime,parallel_ou=args.parallel_ou,
                       input_manifest_sha256=sha(OUT/"input_manifest.json"))
        save_json(receipt,checked)
        print("PREFLIGHT",checked["checks"],flush=True)
        if not checked["all_passed"]:raise RuntimeError("Preflight checks failed")
    init_file=OUT/"initialization.json"
    if init_file.exists():
        old=json.loads(init_file.read_text())
        p=old["parameters"]
    else:p=initial()
    z=np.asarray(to_unconstrained(p))
    vg=jax.jit(jax.value_and_grad(likelihood.potential))
    history=[];started=time.monotonic()
    def objective(x):
        v,g=vg(jnp.asarray(x));v=float(v);g=np.asarray(g)
        if not np.isfinite(v) or not np.isfinite(g).all():raise RuntimeError("Nonfinite optimization target")
        return v,g
    def callback(x):
        if len(history)%25==0:print("MAP",len(history),objective(x)[0],"seconds",round(time.monotonic()-started,1),flush=True)
        history.append(float(objective(x)[0]))
    opt=minimize(objective,z,jac=True,method="L-BFGS-B",callback=callback,
                 options=dict(maxiter=args.map_maxiter,ftol=1e-11,gtol=1e-4,maxls=30))
    z=opt.x;p,_=to_physical(z)
    saved=dict(parameters={k:float(v) for k,v in p.items()},unconstrained=z,
               potential=float(opt.fun),success=bool(opt.success),message=str(opt.message),
               iterations=opt.nit,seconds=time.monotonic()-started,
               components={k:float(v) for k,v in likelihood.components(p).items()},
               source_sha256=hashes,
               note="Mode in transformed sampling coordinates for initialization, not a posterior result or physical-density MAP.")
    save_json(init_file,saved);print("INITIALIZATION",saved,flush=True)
    if args.prepare:return
    prefix=OUT/args.output
    if Path(str(prefix)+"_samples.npz").exists():raise FileExistsError("Choose a new output prefix; existing scientific results are preserved")
    run_init=Path(str(prefix)+"_initialization.json")
    save_json(run_init,saved)
    metric=None;metric_record=None
    if args.initial_metric:
        metric_path=Path(args.initial_metric)
        metric_record=json.loads(metric_path.with_suffix(".json").read_text())
        for key,value in metric_record["source_sha256"].items():
            if key!="slc6/run.py":
                verify_recorded_source(key, value)
        with np.load(metric_path) as archive:metric=np.array(archive["inverse_mass_matrix"])
        if metric.shape!=(len(KEYS),len(KEYS)) or not np.allclose(metric,metric.T):raise ValueError("Invalid initial metric")
        np.linalg.cholesky(metric)
        metric=jnp.asarray(metric)
        print("INITIAL_METRIC",args.initial_metric,"condition",metric_record["hessian_condition"],flush=True)
    kernel=NUTS(potential_fn=likelihood.potential,dense_mass=True,
                inverse_mass_matrix=metric,step_size=args.initial_step_size,
                adapt_mass_matrix=not args.fixed_metric,
                target_accept_prob=args.target_accept,max_tree_depth=args.max_tree_depth)
    sampler=MCMC(kernel,num_warmup=args.warmup,num_samples=args.chunk,num_chains=args.chains,
                 chain_method=args.chain_method,progress_bar=True)
    rng=jax.random.key(args.seed)
    starts=jnp.array(z)
    if args.chains>1:starts=jnp.broadcast_to(starts,(args.chains,len(KEYS)))+.1*jax.random.normal(jax.random.fold_in(rng,1),(args.chains,len(KEYS)))
    all_samples=[];all_extras={};started=time.monotonic()
    for chunk in range(args.samples//args.chunk):
        print("CHUNK_START",chunk+1,flush=True)
        kwargs={"init_params":starts} if chunk==0 else {}
        sampler.run(rng,extra_fields=("diverging","accept_prob","num_steps","potential_energy","energy"),**kwargs)
        draws=np.asarray(sampler.get_samples(group_by_chain=True))
        extras={k:np.asarray(v) for k,v in sampler.get_extra_fields(group_by_chain=True).items()}
        assert np.isfinite(draws).all() and np.isfinite(extras["energy"]).all()
        all_samples.append(draws)
        for k,v in extras.items():all_extras.setdefault(k,[]).append(v)
        retained=np.concatenate(all_samples,axis=1)
        physical,_=jax.vmap(jax.vmap(to_physical))(jnp.asarray(retained))
        payload={k:np.asarray(v) for k,v in physical.items()}
        payload.update(unconstrained=retained,**{"diagnostic_"+k:np.concatenate(v,axis=1) for k,v in all_extras.items()})
        temporary=Path(str(prefix)+"_samples.tmp.npz")
        np.savez_compressed(temporary,**payload);temporary.replace(Path(str(prefix)+"_samples.npz"))
        with Path(str(prefix)+"_state.pkl").open("wb") as stream:pickle.dump(jax.device_get(sampler.last_state),stream)
        status=dict(status="complete" if (chunk+1)*args.chunk==args.samples else "sampling",retained_per_chain=retained.shape[1],
                    elapsed_seconds=time.monotonic()-started,configuration=vars(args),runtime=runtime,source_sha256=hashes,
                    input_manifest_sha256=sha(OUT/"input_manifest.json"),preflight_sha256=sha(receipt),
                    initialization_path=str(run_init.relative_to(ROOT)),initialization_sha256=sha(run_init),model_reference_btjd=TREF,
                    divergences=int(payload["diagnostic_diverging"].sum()),
                    tree_depth_limit_hits=int(np.sum(payload["diagnostic_num_steps"]>=2**args.max_tree_depth-1)),
                    mean_accept_probability=float(payload["diagnostic_accept_prob"].mean()),
                    mean_num_steps=float(payload["diagnostic_num_steps"].mean()),
                    initial_metric_sha256=sha(args.initial_metric) if args.initial_metric else None,
                    inclinations="Absolute cos(i) sampled; positive and negative signs exactly marginalized in epoch-astrometry likelihood. Recover sign probabilities per draw.",
                    data="TESS primary only + Gaia epoch RV + Gaia epoch AL; no secondary or catalogue-orbit likelihood.")
        save_json(str(prefix)+"_summary.json",status)
        print("CHUNK_DONE",{k:status[k] for k in ["retained_per_chain","elapsed_seconds","divergences","tree_depth_limit_hits","mean_num_steps"]},flush=True)
        sampler.post_warmup_state=sampler.last_state
        rng=sampler.last_state.rng_key


if __name__=="__main__":main()
