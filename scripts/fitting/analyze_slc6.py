"""Analyze completed SLC6 GPU NUTS draws and render all three data factors."""
import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import arviz as az
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joint_slb.fit import ou_whiten
from slc6.data import ROOT,OUT,TREF,load_data,sha
from slc6.likelihood import Likelihood,KEYS,SPECS,transit_whiten
from slc6.model import derived,primary_curve,radial_velocity,photocentre_al,positions
from slc6.run import source_hashes,save_json
from joint_slb.model import RSUN_AU


def primary_properties(p):
    """Apparent conjunction near TREF, using a local parabolic minimum."""
    def refine(_, center):
        delta = 1e-4
        times = center + jnp.array([-delta, 0., delta])
        a, b = positions(times, p)
        separation2 = jnp.sum((a[..., :2] - b[..., :2])**2, axis=-1)
        displacement = .5 * delta * (separation2[0] - separation2[2]) / (
            separation2[0] - 2 * separation2[1] + separation2[2])
        return center + jnp.clip(displacement, -.2, .2)
    center = jax.lax.fori_loop(0, 5, refine, jnp.asarray(TREF))
    a, b = positions(center, p)
    impact = jnp.sqrt(jnp.sum((a[:2]-b[:2])**2)) / (p["r1"] * RSUN_AU)
    peak = (primary_curve(center, p, 1/144, 15)-1)*1e6
    return dict(primary_epoch_reference_btjd=center,
                primary_epoch_cycle_zero_btjd=center-47*p["period"],
                primary_impact_parameter=impact,primary_peak_10min_ppm=peak)


def table(path,rows):
    with Path(path).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def nuisance(like,p,sign):
    p={**p,"cosi":sign*p["cosi"]}
    orb=photocentre_al(like.ast_time,like.theta,p)
    residual=like.ast_y-p["parallax"]*like.pf-orb
    matrix=jnp.concatenate([residual[like.ast_indices][...,None],like.ast_design],axis=-1)
    white,_=transit_whiten(like.ast_error,like.ast_mask,matrix,
                           jnp.exp(p["log_astrom_white"]),jnp.exp(p["log_astrom_transit"]))
    white=white.reshape((-1,7));X=white[:,1:];r=white[:,0]
    covariance=jnp.linalg.inv(jnp.eye(6)+X.T@X)
    mean=covariance@(X.T@r)
    return mean,covariance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix",default="nuts_gpu_primary_epochs")
    args=parser.parse_args();prefix=OUT/args.prefix
    run=json.loads(Path(str(prefix)+"_summary.json").read_text())
    if run["status"]!="complete":raise RuntimeError("Sampling is not complete")
    current=source_hashes()
    if not set(current).issubset(run["source_sha256"]):
        raise RuntimeError("Run provenance does not cover current fit sources")
    for name,digest in run["source_sha256"].items():
        if sha(ROOT/name)!=digest:
            raise RuntimeError("Fit implementation differs from sampled snapshot: "+name)
    if sha(OUT/"input_manifest.json")!=run["input_manifest_sha256"]:raise RuntimeError("Input manifest changed")
    data=load_data(write=False);like=Likelihood(data,run["configuration"]["oversample"])
    if data["manifest"]!=json.loads((OUT/"input_manifest.json").read_text()):
        raise RuntimeError("Current raw input hashes or selections differ from sampled manifest")
    dest=OUT/(args.prefix+"_analysis");dest.mkdir(exist_ok=True)
    with np.load(str(prefix)+"_samples.npz") as archive:
        samples={k:archive[k].copy() for k in KEYS}
        extras={k.removeprefix("diagnostic_"):archive[k].copy() for k in archive.files if k.startswith("diagnostic_")}
    shape=samples["m2"].shape
    if min(shape)<4:raise RuntimeError("Too few draws for posterior diagnostics")
    posterior=az.from_dict(posterior=samples)
    rhat=az.rhat(posterior,method="rank");bulk=az.ess(posterior,method="bulk");tail=az.ess(posterior,method="tail")
    summaries=[]
    for key in KEYS:
        q=np.quantile(samples[key],[.025,.16,.5,.84,.975])
        summaries.append(dict(parameter=key,p025=q[0],p16=q[1],median=q[2],p84=q[3],p975=q[4],
                              rank_rhat=float(rhat[key]),bulk_ess=float(bulk[key]),tail_ess=float(tail[key])))
    flat={k:jnp.asarray(v.reshape(-1)) for k,v in samples.items()}
    der={k:np.asarray(v) for k,v in jax.jit(jax.vmap(derived))(flat).items()}
    der.update({k:np.asarray(v) for k,v in jax.jit(jax.vmap(primary_properties))(flat).items()})
    sign_prob=np.asarray(jax.jit(jax.vmap(lambda p:jax.nn.softmax(like.astrometry_loglikes(p))[1]))(flat))
    rng=np.random.default_rng(382044802)
    signs=np.where(rng.random(len(sign_prob))<sign_prob,-1.,1.)
    cos_signed=np.asarray(flat["cosi"])*signs
    der.update(inclination_deg=np.rad2deg(np.arccos(cos_signed)),
               absolute_tilt_from_edge_on_deg=np.rad2deg(np.arcsin(np.asarray(flat["cosi"]))),
               negative_cosi_probability=sign_prob)
    derived_rows=[]
    for key,values in der.items():
        q=np.quantile(values,[.025,.16,.5,.84,.975])
        derived_rows.append(dict(parameter=key,p025=q[0],p16=q[1],median=q[2],p84=q[3],p975=q[4]))
    table(dest/"posterior_summary.csv",summaries);table(dest/"derived_summary.csv",derived_rows)
    energy=extras["energy"];bfmi=np.mean(np.diff(energy,axis=1)**2,axis=1)/np.var(energy,axis=1)
    bounds={k:dict(lower_fraction=float(np.mean(samples[k]<v[2]+.01*(v[3]-v[2]))),
                   upper_fraction=float(np.mean(samples[k]>v[3]-.01*(v[3]-v[2])))) for k,v in SPECS.items()}
    # Draw the Gaussian-integrated nuisances conditionally for each physical draw.
    means,covs=jax.jit(jax.vmap(lambda p,s:nuisance(like,p,s)))(flat,jnp.array(signs))
    means,covs=np.asarray(means),np.asarray(covs)
    normals=rng.normal(size=means.shape)
    coefs=means+np.einsum("nij,nj->ni",np.linalg.cholesky(covs),normals)
    ast= data["ast"]
    nuisance_samples={"east_offset_mas":100*coefs[:,0],"north_offset_mas":100*coefs[:,1],
                      "pmra_masyr":like.pm_origin[0]+100*coefs[:,2],"pmdec_masyr":like.pm_origin[1]+100*coefs[:,3],
                      "delta_nu_eff":ast["nu_eff_sigma"]*coefs[:,4],
                      "parallax_bias_mas":like.bias_mean+.02*coefs[:,5]}
    nuisance_rows=[]
    for key,values in nuisance_samples.items():
        q=np.quantile(values,[.025,.16,.5,.84,.975])
        nuisance_rows.append(dict(parameter=key,p025=q[0],p16=q[1],median=q[2],p84=q[3],p975=q[4]))
    table(dest/"astrometry_nuisance_summary.csv",nuisance_rows)
    np.savez_compressed(dest/"derived_samples.npz",**der,cosi_signed=cos_signed,**nuisance_samples)
    diagnostic=dict(chains=shape[0],draws_per_chain=shape[1],divergences=int(extras["diverging"].sum()),
                    tree_depth_limit_hits=run["tree_depth_limit_hits"],max_rank_rhat=max(r["rank_rhat"] for r in summaries),
                    min_bulk_ess=min(r["bulk_ess"] for r in summaries),min_tail_ess=min(r["tail_ess"] for r in summaries),
                    e_bfmi_by_chain=bfmi.tolist(),mean_accept_probability=float(extras["accept_prob"].mean()),
                    negative_cosi_probability=float(sign_prob.mean()),mean_num_steps=float(extras["num_steps"].mean()))
    diagnostic["passes_scoped_sampling_thresholds"]=bool(diagnostic["divergences"]==0 and diagnostic["tree_depth_limit_hits"]==0 and
        diagnostic["max_rank_rhat"]<1.01 and diagnostic["min_bulk_ess"]>400 and diagnostic["min_tail_ess"]>400 and bfmi.min()>.3)
    short_run=run["configuration"]["warmup"]<200 or shape[1]<200
    interpretation=("Execution test only; not posterior inference" if short_run else
                    "Scoped sampler diagnostics passed" if diagnostic["passes_scoped_sampling_thresholds"] else
                    "Posterior convergence diagnostics require review")
    report=dict(target="SLC6 / TIC 382044802",status=interpretation,diagnostics=diagnostic,parameters=summaries,derived=derived_rows,
                astrometric_nuisances=nuisance_rows,bound_occupancy=bounds,
                primary_wd_mass_correlation=float(np.corrcoef(samples["m1"].ravel(),samples["m2"].ravel())[0,1]),
                wd_mass_above_1p25_fraction=float(np.mean(samples["m2"]>1.25)),
                elapsed_seconds=run["elapsed_seconds"],runtime=run["runtime"],source_sha256=run["source_sha256"],
                samples_sha256=sha(str(prefix)+"_samples.npz"),analysis_code_sha256=sha(__file__),
                notes=["Secondary light-curve data and secondary depth are excluded.",
                       "Epoch astrometry replaces catalogue orbital/parallax likelihood, rather than supplementing it.",
                       "Both inclination signs are marginalized exactly; signed draws are reconstructed conditionally, not inferred from MCMC mode crossing.",
                       "WD temperature/radius follow a CO thick-H cooling grid and blackbody approximation; temperature is not a secondary-eclipse measurement.",
                       "Primary stellar priors and covariance/noise assumptions limit physical accuracy; sampler convergence alone does not validate them."])
    crosscheck_path=OUT/"jaxoplanet_orbit_crosscheck.json"
    if crosscheck_path.exists():
        crosscheck=json.loads(crosscheck_path.read_text())
        if all(run["source_sha256"].get(k)==v for k,v in crosscheck["source_sha256"].items()) and crosscheck["all_passed"]:
            report["independent_orbit_validation"]=dict(
                path=str(crosscheck_path.relative_to(ROOT)),sha256=sha(crosscheck_path),
                jaxoplanet_version=crosscheck["jaxoplanet_version"],
                cases=len(crosscheck["cases"]),times_per_case=crosscheck["times_per_case"],
                max_rv_discrepancy_kms=max(x["max_rv_kms"] for x in crosscheck["cases"]),
                max_al_discrepancy_mas=max(x["max_photocentre_al_mas"] for x in crosscheck["cases"]),
                jacobian_max_abs_difference=crosscheck["jacobian_max_abs_difference"])
    # Choose an actual draw near the multivariate center for the fit diagnostic.
    choose=["period","lambda0","h","k","cosi","m1","m2","r1","node","gamma"]
    score=sum(((samples[k].ravel()-np.median(samples[k]))/np.std(samples[k]))**2 for k in choose)
    index=int(np.argmin(score));p={k:float(v.ravel()[index]) for k,v in samples.items()}
    sign=-1. if sign_prob[index]>.5 else 1.
    p["cosi"]*=sign
    pos=jax.jit(lambda t:positions(t,p))
    def separation(t):
        a,b=pos(jnp.asarray(t));return float(jnp.sum((a[:2]-b[:2])**2))
    center=TREF+minimize_scalar(lambda dt:separation(TREF+dt),bounds=(-.3,.3),method="bounded",options={"xatol":1e-10}).x
    # An independent scalar minimizer checks the batched conjunction estimate.
    if abs(center-der["primary_epoch_reference_btjd"][index])>1e-5:
        raise RuntimeError("Conjunction estimators disagree by more than 0.864 seconds")
    phot_model=np.asarray(jax.jit(lambda q:primary_curve(like.phot["time"],q,like.phot["exposure"],like.oversample))(p))
    offsets,corrected,phot_errors=[],[],[]
    for i,event in enumerate(data["phot"]):
        n=len(event["time"]);m=phot_model[i,:n];t=event["time"];x=t-event["center"]
        design=m[:,None]*np.column_stack([np.ones(n),x,x*x])
        matrix=np.column_stack([1+event["flux"]-m,.02*design])
        whitened,_=ou_whiten(t,event["error"]**2+np.exp(2*p["log_phot_jitter"]),np.exp(p["log_red_amp"]),np.exp(p["log_red_tau"]),matrix)
        X=whitened[:,1:];coef=.02*np.linalg.solve(np.eye(3)+X.T@X,X.T@whitened[:,0])
        baseline=1+np.column_stack([np.ones(n),x,x*x])@coef
        offsets.extend((t-center+.5*p["period"])%p["period"]-.5*p["period"])
        corrected.extend(((1+event["flux"])/baseline-1)*1e6)
        phot_errors.extend(event["error"]*1e6)
    offsets,corrected,phot_errors=map(np.asarray,(offsets,corrected,phot_errors))
    bins=[]
    for lower in np.arange(-.5,.5,1/96):
        mask=(offsets>=lower)&(offsets<lower+1/96)
        if mask.sum()<2:continue
        v=corrected[mask];w=1/phot_errors[mask]**2
        bins.append(dict(offset_days=lower+1/192,flux_ppm=float(np.average(v,weights=w)),
                         scatter_sem_ppm=float(np.std(v,ddof=1)/np.sqrt(len(v))),points=int(mask.sum())))
    table(dest/"primary_fold.csv",bins)
    cond_mean,_=nuisance(like,{**p,"cosi":abs(p["cosi"])},sign);coef=np.asarray(cond_mean)
    dt=ast["years_from_ref"];theta=np.deg2rad(ast["theta_deg"]);st,ct=np.sin(theta),np.cos(theta)
    D=np.column_stack([100*st,100*ct,100*dt*st,100*dt*ct,
                       ast["nu_eff_sigma"]*ast["colour_factor"],.02*ast["parallax_factor"]])
    nuisance_model=dt*(like.pm_origin[0]*st+like.pm_origin[1]*ct)+(p["parallax"]+like.bias_mean)*ast["parallax_factor"]+D@coef
    orbit=np.asarray(photocentre_al(jnp.array(ast["time"]),jnp.array(theta),p))
    astrows=[]
    for transit in range(len(ast["transit_ids"])):
        sel=ast["transit_index"]==transit;w=1/(ast["error"][sel]**2+np.exp(2*p["log_astrom_white"]))
        y=np.average((ast["al"]-nuisance_model)[sel],weights=w);m=np.average(orbit[sel],weights=w)
        astrows.append(dict(time_btjd=float(np.average(ast["time"][sel],weights=w)),
                            observed_orbital_al_mas=float(y),model_orbital_al_mas=float(m),residual_mas=float(y-m),
                            error_mas=float(np.sqrt(1/w.sum()+np.exp(2*p["log_astrom_transit"])))) )
    table(dest/"epoch_astrometry_fit.csv",astrows)
    rv=data["rv"];rvmodel=np.asarray(radial_velocity(rv["time"],p));phase=((rv["time"]-center)/p["period"])%1
    table(dest/"epoch_rv_fit.csv",[dict(time_btjd=t,phase=ph,velocity_kms=v,error_kms=e,model_kms=m,residual_kms=v-m)
                                  for t,ph,v,e,m in zip(rv["time"],phase,rv["velocity"],rv["error"],rvmodel)])
    report["representative_draw"]=dict(flat_index=index,parameters=p,primary_epoch_near_reference_btjd=center,
                                       rv_residual_rms_kms=float(np.std(rv["velocity"]-rvmodel)),
                                       astrometry_transit_residual_rms_mas=float(np.std([r["residual_mas"] for r in astrows])))
    save_json(dest/"analysis.json",report)
    # Modest, evenly spaced posterior subset for model uncertainty bands.
    selected=np.linspace(0,len(sign_prob)-1,min(64,len(sign_prob)),dtype=int)
    subset={k:v[selected] for k,v in flat.items()}
    tt=np.linspace(-.5,.5,700);ph=np.linspace(0,1,500)
    pc=np.asarray(jax.jit(jax.vmap(lambda q:primary_curve(center+jnp.array(tt),q,1/144,15)))(subset))
    rc=np.asarray(jax.jit(jax.vmap(lambda q:radial_velocity(center+jnp.array(ph)*p["period"],q)))(subset))
    phot_interval=np.quantile((pc-1)*1e6,[.16,.84],axis=0)
    rv_interval=np.quantile(rc,[.16,.84],axis=0)
    fig,axes=plt.subplots(3,2,figsize=(12,11),layout="constrained")
    ax=axes[0,0];ax.scatter(offsets,corrected,s=1,alpha=.05,color=".4",rasterized=True)
    ax.errorbar([r["offset_days"] for r in bins],[r["flux_ppm"] for r in bins],yerr=[r["scatter_sem_ppm"] for r in bins],fmt="o",ms=3)
    mm=np.asarray(primary_curve(center+tt,p,1/144,31))
    ax.fill_between(tt,*phot_interval,color="C3",alpha=.2,label="68% model interval")
    ax.plot(tt,(mm-1)*1e6,color="C3",label="Representative draw");ax.set(xlim=(-.45,.45),ylim=(-200,600),xlabel="Time from primary (d)",ylabel="PDCSAP (ppm)",title="40 primary windows; secondary excluded")
    ax.legend(fontsize=8)
    ax=axes[0,1];ax.errorbar(phase,rv["velocity"],yerr=np.sqrt(rv["error"]**2+np.exp(2*p["log_rv_jitter"])),fmt="o",ms=4)
    ax.fill_between(ph,*rv_interval,color="C3",alpha=.2)
    ax.plot(ph,np.asarray(radial_velocity(center+ph*p["period"],p)),color="C3")
    ax.set(xlabel="Orbital phase",ylabel="RV (km/s)",title="31 Gaia epoch RVs")
    ax=axes[1,0]
    ax.errorbar([r["time_btjd"] for r in astrows],[r["observed_orbital_al_mas"] for r in astrows],yerr=[r["error_mas"] for r in astrows],fmt="o",ms=3,label="Data, linear terms removed")
    ax.scatter([r["time_btjd"] for r in astrows],[r["model_orbital_al_mas"] for r in astrows],s=12,marker="x",color="C3",label="Projected orbit")
    ax.set(xlabel="BTJD (TDB)",ylabel="Along-scan orbit (mas)",title="681 CCDs / 77 transits");ax.legend(fontsize=8)
    ax=axes[1,1];ax.errorbar([r["time_btjd"] for r in astrows],[r["residual_mas"] for r in astrows],yerr=[r["error_mas"] for r in astrows],fmt="o",ms=3)
    ax.axhline(0,color=".5",lw=.7);ax.set(xlabel="BTJD (TDB)",ylabel="AL residual (mas)",title="Transit residuals")
    ax=axes[2,0];ax.scatter(samples["m1"].ravel(),samples["m2"].ravel(),s=2,alpha=.12)
    ax.set(xlabel="Primary mass (solar masses)",ylabel="WD mass (solar masses)",title="Conditional mass posterior")
    ax=axes[2,1];ax.hist(samples["t2"].ravel(),bins=np.geomspace(3000,40000,35),density=True,alpha=.6)
    ts=np.geomspace(3000,40000,300);ax.plot(ts,1/(ts*np.log(40000/3000)),color="C3",label="Log-uniform prior")
    ax.set(xscale="log",xlabel="WD temperature (K)",ylabel="Density",title="Temperature without secondary/SED");ax.legend(fontsize=8)
    fig.suptitle("SLC6 / TIC 382044802: simultaneous GPU NUTS fit\nPrimary photometry + epoch RV + epoch astrometry\n"+interpretation,fontsize=12)
    fig.savefig(dest/"joint_fit.png",dpi=170);fig.savefig(dest/"joint_fit.pdf");plt.close(fig)
    chosen=["period","m1","m2","r1","cosi","h","k","t2","parallax","node","log_red_tau","log_astrom_transit"]
    fig,axes=plt.subplots(6,2,figsize=(12,13),layout="constrained")
    for ax,key in zip(axes.flat,chosen):
        for chain in range(shape[0]):ax.plot(samples[key][chain],lw=.5,alpha=.7,label=str(chain+1))
        ax.set(title=f"{key}: R-hat {float(rhat[key]):.4f}",xlabel="Retained draw")
    axes[0,0].legend(title="Chain",fontsize=7)
    fig.savefig(dest/"traces.png",dpi=140);fig.savefig(dest/"traces.pdf");plt.close(fig)
    shutil.copy2(__file__,dest/"analysis_source.py")
    print(json.dumps(diagnostic,indent=2),flush=True)
    print("Mass/radius/period",[r for r in summaries if r["parameter"] in ["period","m1","r1","m2","t2"]],flush=True)


if __name__=="__main__":main()
