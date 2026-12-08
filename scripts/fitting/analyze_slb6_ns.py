"""Summarize the separate NS-limit HMC fit and compare it with the frozen WD fit."""
import csv
import json
import shutil
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import arviz as az
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from slc6 import ns
from slc6.likelihood import Likelihood as WDLikelihood, transit_whiten
from slc6.model import primary_curve as wd_curve
from joint_slb.fit import ou_whiten
from joint_slb import jax_fit
from slc6.parallel_ou import parallel_ou
from scripts.fitting.run_slb6_ns import diagnostics, save_json
from scripts.common.source_layout import verify_sources


def table(path, rows):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def quantiles(values):
    return dict(zip(['p025','p16','median','p84','p975'],np.quantile(values,[.025,.16,.5,.84,.975])))


def nuisance(like,p):
    residual=like.ast_y-p['parallax']*like.pf-ns.photocentre_al(like.ast_time,like.theta,p)
    matrix=jnp.concatenate([residual[like.ast_indices][...,None],like.ast_design],axis=-1)
    white,_=transit_whiten(like.ast_error,like.ast_mask,matrix,jnp.exp(p['log_astrom_white']),jnp.exp(p['log_astrom_transit']))
    white=white.reshape((-1,7));X=white[:,1:];r=white[:,0]
    return jnp.linalg.solve(jnp.eye(6)+X.T@X,X.T@r)


def main():
    prefix=ns.OUT/'nuts_gpu_ns'
    run=json.loads(Path(str(prefix)+'_summary.json').read_text())
    if run['status']!='complete':raise RuntimeError('NS inference has not passed its stopping criteria')
    verify_sources(run['source_sha256'])
    data,wd_run=ns.checked_data()
    jax_fit.ou_whiten=parallel_ou
    like=ns.Likelihood(data,15,40)
    wd_like=WDLikelihood(data,15,40)
    with np.load(str(prefix)+'_samples.npz') as archive:
        payload={k:archive[k].copy() for k in archive.files}
    check=diagnostics(payload)
    assert check['passes_scoped_thresholds']
    dest=ns.OUT/'analysis';dest.mkdir(exist_ok=True)
    samples={k:payload[k] for k in ns.KEYS}
    flat={k:jnp.array(v.ravel()) for k,v in samples.items()}
    posterior=az.from_dict(posterior=samples)
    rh=az.rhat(posterior,method='rank');bulk=az.ess(posterior,method='bulk');tail=az.ess(posterior,method='tail')
    rows=[dict(parameter=k,**quantiles(v),rank_rhat=float(rh[k]),bulk_ess=float(bulk[k]),tail_ess=float(tail[k])) for k,v in samples.items()]
    derived={k:np.asarray(v) for k,v in jax.jit(jax.vmap(ns.derived))(flat).items()}
    derived.update({k:np.asarray(v) for k,v in jax.jit(jax.vmap(ns.primary_properties))(flat).items()})
    derived['rv_mass_function_msun'] = np.asarray(flat['m2']**3*(1-flat['cosi']**2)**1.5/(flat['m1']+flat['m2'])**2)
    sign_fn=jax.jit(jax.vmap(lambda p:jax.nn.softmax(like.astrometry_loglikes(p))[1]))
    sign_parts=[]
    n=len(flat['m2'])
    for start in range(0,n,128):
        sign_parts.append(np.asarray(sign_fn({k:v[start:start+128] for k,v in flat.items()})))
    sign_probability=np.concatenate(sign_parts)
    rng=np.random.default_rng(382044803)
    signed=np.asarray(flat['cosi'])*np.where(rng.random(n)<sign_probability,-1.,1.)
    derived['inclination_deg']=np.rad2deg(np.arccos(signed))
    derived['absolute_tilt_from_edge_on_deg']=np.rad2deg(np.arcsin(np.asarray(flat['cosi'])))
    derived['negative_cosi_probability']=sign_probability
    derived_rows=[dict(parameter=k,**quantiles(v)) for k,v in derived.items()]
    table(dest/'posterior_summary.csv',rows);table(dest/'derived_summary.csv',derived_rows)
    np.savez_compressed(dest/'derived_samples.npz',**derived,cosi_signed=signed)
    wd_dest=ns.WD_OUT/'nuts_gpu_primary_epochs_final_analysis'
    wd_report=json.loads((wd_dest/'analysis.json').read_text())
    wd_summary={r['parameter']:r for r in wd_report['parameters']+wd_report['derived']}
    ns_summary={r['parameter']:r for r in rows+derived_rows}
    comparison=[]
    for key in ['period','m1','m2','r1','e','K_kms','parallax','primary_impact_parameter','primary_peak_10min_ppm','photocenter_mas']:
        old,new=wd_summary[key],ns_summary[key]
        comparison.append(dict(parameter=key,wd_median=old['median'],wd_p16=old['p16'],wd_p84=old['p84'],
                               ns_median=new['median'],ns_p16=new['p16'],ns_p84=new['p84'],median_change=new['median']-old['median']))
    table(dest/'wd_ns_comparison.csv',comparison)
    choose=['period','lambda0','h','k','cosi','m1','m2','r1','node','gamma']
    score=sum(((np.asarray(flat[k])-np.median(flat[k]))/np.std(flat[k]))**2 for k in choose)
    index=int(np.argmin(score))
    p={k:float(v[index]) for k,v in flat.items()}
    p['cosi']*= -1 if sign_probability[index]>.5 else 1
    center=float(derived['primary_epoch_reference_btjd'][index])
    wd_p=json.loads((wd_dest/'joint_fit_pulsedip.json').read_text())['representative_draw']['parameters']
    fixed_ns={k:wd_p[k] for k in ns.KEYS}
    # The sign-marginalized likelihood expects |cos(i)| when reporting its
    # negative-sign probability. Curves/nuisance means use the selected sign.
    fixed_wd_components=jax.jit(wd_like.components)({**wd_p,'cosi':abs(wd_p['cosi'])})
    fixed_ns_components=jax.jit(like.components)({**fixed_ns,'cosi':abs(fixed_ns['cosi'])})
    representative_components=jax.jit(like.components)({**p,'cosi':abs(p['cosi'])})
    # Correct each window only by its conditional quadratic baseline, just as
    # in the WD figure; the correlated-noise realization is never subtracted.
    phot_model=np.asarray(jax.jit(lambda q:ns.primary_curve(like.phot['time'],q,like.phot['exposure'],15))(p))
    phot_rows=[]
    for i,event in enumerate(data['phot']):
        count=len(event['time']);m=phot_model[i,:count]
        t=event['time'];x=t-event['center']
        basis=np.column_stack([np.ones(count),x,x*x])
        matrix=np.column_stack([1+event['flux']-m,.02*m[:,None]*basis])
        white,_=ou_whiten(t,event['error']**2+np.exp(2*p['log_phot_jitter']),np.exp(p['log_red_amp']),np.exp(p['log_red_tau']),matrix)
        X=white[:,1:];coef=.02*np.linalg.solve(np.eye(3)+X.T@X,X.T@white[:,0])
        baseline=1+basis@coef
        corrected=(1+event['flux'])/baseline
        corrected_error=np.sqrt(event['error']**2+np.exp(2*p['log_phot_jitter']))/baseline
        offset=(t-center+.5*p['period'])%p['period']-.5*p['period']
        phot_rows.extend(dict(sector=event['sector'],cycle=event['cycle'],time_btjd=time,
                              offset_days=dt,flux_ppm=(f-1)*1e6,model_ppm=(pred-1)*1e6,
                              residual_ppm=(f-pred)*1e6,error_ppm=err*1e6)
                         for time,dt,f,pred,err in zip(t,offset,corrected,m,corrected_error))
    table(dest/'primary_points.csv',phot_rows)
    phot={k:np.array([r[k] for r in phot_rows]) for k in phot_rows[0]}
    bins=[]
    for low in np.arange(-.5,.5,1/72):
        selected=(phot['offset_days']>=low)&(phot['offset_days']<low+1/72)
        if selected.sum()<2:continue
        w=1/phot['error_ppm'][selected]**2
        bins.append(dict(offset_days=low+1/144,flux_ppm=np.average(phot['flux_ppm'][selected],weights=w),
                         residual_ppm=np.average(phot['residual_ppm'][selected],weights=w),points=int(selected.sum())))
    table(dest/'primary_bins.csv',bins)
    a=data['ast'];coef=np.asarray(jax.jit(lambda p:nuisance(like,p))(p))
    orbit=np.asarray(ns.photocentre_al(like.ast_time,like.theta,p))
    st,ct=np.sin(np.deg2rad(a['theta_deg'])),np.cos(np.deg2rad(a['theta_deg']))
    dt=a['years_from_ref']
    design=np.column_stack([100*st,100*ct,100*dt*st,100*dt*ct,a['nu_eff_sigma']*a['colour_factor'],.02*a['parallax_factor']])
    linear=dt*(like.pm_origin[0]*st+like.pm_origin[1]*ct)+(p['parallax']+like.bias_mean)*a['parallax_factor']+design@coef
    ast_rows=[]
    for i in range(len(a['transit_ids'])):
        selected=a['transit_index']==i
        w=1/(a['error'][selected]**2+np.exp(2*p['log_astrom_white']))
        observed=np.average((a['al']-linear)[selected],weights=w)
        model=np.average(orbit[selected],weights=w)
        ast_rows.append(dict(time_btjd=np.average(a['time'][selected],weights=w),observed_orbital_al_mas=observed,
                             model_orbital_al_mas=model,residual_mas=observed-model,error_mas=np.sqrt(1/w.sum()+np.exp(2*p['log_astrom_transit']))))
    table(dest/'epoch_astrometry_fit.csv',ast_rows)
    rv=data['rv'];rv_model=np.asarray(ns.radial_velocity(rv['time'],p))
    phase=((rv['time']-center)/p['period'])%1
    rv_error=np.sqrt(rv['error']**2+np.exp(2*p['log_rv_jitter']))
    table(dest/'epoch_rv_fit.csv',[dict(time_btjd=t,phase=ph,velocity_kms=y,
                                      measurement_error_kms=raw,error_with_jitter_kms=er,
                                      model_kms=m,residual_kms=y-m)
                                 for t,ph,y,raw,er,m in zip(rv['time'],phase,rv['velocity'],rv['error'],rv_error,rv_model)])
    grid=np.linspace(-.4,.4,801)
    ns_flux=(np.asarray(ns.primary_curve(center+grid,p,1/144,15))-1)*1e6
    wd_flux=(np.asarray(wd_curve(center+grid,wd_p,1/144,15))-1)*1e6
    fixed_delta=(np.asarray(ns.primary_curve(center+grid,fixed_ns,1/144,15))-np.asarray(wd_curve(center+grid,wd_p,1/144,15)))*1e6
    table(dest/'primary_model_comparison.csv',[dict(offset_days=t,ns_ppm=x,wd_ppm=y) for t,x,y in zip(grid,ns_flux,wd_flux)])
    report=dict(target='TIC 382044802 / SLB6',case='NS / dark pointlike companion',status='Scoped sampling diagnostics passed',
                diagnostics=check,chains=4,draws_per_chain=samples['m2'].shape[1],parameters=rows,derived=derived_rows,
                comparison_with_wd=comparison,primary_companion_mass_correlation=float(np.corrcoef(samples['m1'].ravel(),samples['m2'].ravel())[0,1]),
                mass_tail_probabilities={str(m):float(np.mean(samples['m2']>m)) for m in [1.,1.1,1.2,1.3,1.4,2.]},
                bound_occupancy={k:dict(lower_one_percent=float(np.mean(samples[k]<v[2]+.01*(v[3]-v[2]))),upper_one_percent=float(np.mean(samples[k]>v[3]-.01*(v[3]-v[2])))) for k,v in ns.SPECS.items()},
                fixed_wd_parameters_test=dict(wd_likelihood_components=fixed_wd_components,ns_likelihood_components=fixed_ns_components,
                    delta_log_likelihood_ns_minus_wd=float(sum(fixed_ns_components[k]-fixed_wd_components[k] for k in ['phot','rv','astrometry'])),
                    maximum_primary_change_ppm=float(np.max(abs(fixed_delta)))),
                representative_draw=dict(flat_index=index,parameters=p,primary_epoch_near_reference_btjd=center,likelihood_components=representative_components,
                    rv_residual_rms_kms=float(np.std(rv['velocity']-rv_model)),astrometry_transit_residual_rms_mas=float(np.std([r['residual_mas'] for r in ast_rows]))),
                samples_sha256=ns.sha(str(prefix)+'_samples.npz'),wd_samples_sha256=wd_report['samples_sha256'],
                input_manifest=dict(source_path=str((ns.WD_OUT/'input_manifest.json').relative_to(ns.ROOT)),
                                    source_sha256=wd_run['input_manifest_sha256'],
                                    ns_copy_sha256=ns.sha(ns.OUT/'input_manifest.json'),
                                    identical_content=json.loads((ns.OUT/'input_manifest.json').read_text())==data['manifest']),
                source_sha256=run['source_sha256'],analysis_code_sha256=ns.sha(__file__),runtime=run['runtime'],elapsed_seconds=run['elapsed_seconds'],
                figure_definition='Primary data use NS conditional quadratic baselines without subtracting an OU realization; the dashed WD curve is a representative-draw overlay at the same times. Twenty-minute photometric bins use baseline-corrected white variances including jitter. AL predictions are unconnected marks. AL and RV error bars include fitted jitters. Residuals use the NS representative draw. Figures have no titles.',
                notes=['NS limit means zero occultation and zero optical companion flux; no WD cooling relation is used.',
                       'Mass is free with a broad uniform 0.400001--3 solar mass prior, not fixed to a canonical NS value and not restricted by a NS mass-population prior.',
                       'Primary mass/radius priors, all selected observations and covariance assumptions match the WD case; secondary and SED are excluded.',
                       'Temperatures have no likelihood dependence in this dark model and are integrated out, not measured.',
                       'Inclination-sign probabilities are exactly marginalized and reconstructed conditionally.',
                       'Likelihood changes at fixed WD parameters are a sensitivity check, not a refitted model-selection statistic or Bayes factor.',
                       'The observations constrain a dark compact companion under these assumptions; this case does not establish a neutron-star identity.'])
    save_json(dest/'analysis.json',report)
    # Title-free diagnostic in the same primary/AL/RV arrangement as the WD fit.
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(14,6.6),sharex='col',layout='constrained',gridspec_kw={'height_ratios':[2,1]})
    ax=axes[0,0]
    ax.scatter(phot['offset_days'],phot['flux_ppm'],s=2,alpha=.06,color='.4',rasterized=True)
    ax.scatter([r['offset_days'] for r in bins],[r['flux_ppm'] for r in bins],s=13,color='#0f172a',zorder=5)
    ax.plot(grid,ns_flux,color='#075985',lw=1.7,label='NS-limit fit')
    ax.plot(grid,wd_flux,color='#be185d',lw=1,ls='--',label='WD fit')
    ax.set(xlim=(-.36,.36),ylim=(-450,750),ylabel='TESS flux (ppm)');ax.legend(frameon=False)
    ax=axes[1,0]
    ax.scatter(phot['offset_days'],phot['residual_ppm'],s=2,alpha=.06,color='.4',rasterized=True)
    ax.scatter([r['offset_days'] for r in bins],[r['residual_ppm'] for r in bins],s=13,color='#0f172a')
    ax.set(ylim=(-450,450),xlabel='Days from fitted conjunction',ylabel='Residual (ppm)')
    at=np.array([r['time_btjd'] for r in ast_rows]);ae=np.array([r['error_mas'] for r in ast_rows])
    axes[0,1].errorbar(at,[r['observed_orbital_al_mas'] for r in ast_rows],yerr=ae,fmt='.',color='#0f172a',ms=4,lw=.8)
    axes[0,1].plot(at,[r['model_orbital_al_mas'] for r in ast_rows],ls='none',marker='_',color='#075985',ms=5)
    axes[0,1].set(ylabel='Orbital AL displacement (mas)')
    axes[1,1].errorbar(at,[r['residual_mas'] for r in ast_rows],yerr=ae,fmt='.',color='#0f172a',ms=4,lw=.8)
    axes[1,1].set(xlabel='BTJD (TDB)',ylabel='Residual (mas)')
    ph=np.linspace(0,1,501)
    axes[0,2].plot(ph,np.asarray(ns.radial_velocity(center+ph*p['period'],p)),color='#075985',lw=1.7)
    axes[0,2].errorbar(phase,rv['velocity'],yerr=rv_error,fmt='.',color='#0f172a',ms=5,lw=.8)
    axes[0,2].set(ylabel='RV (km/s)')
    axes[1,2].errorbar(phase,rv['velocity']-rv_model,yerr=rv_error,fmt='.',color='#0f172a',ms=5,lw=.8)
    axes[1,2].set(xlabel='Orbital phase',ylabel='Residual (km/s)')
    for ax in axes[1]:ax.axhline(0,color='#0891b2',lw=.8)
    for ext in ['png','pdf']:fig.savefig(dest/('joint_fit_ns.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    with np.load(ns.WD_OUT/'nuts_gpu_primary_epochs_final_samples.npz') as archive:wd_mass=archive['m2'].ravel()
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    mass_min=min(float(np.min(wd_mass)),float(np.min(samples['m2'])))
    mass_max=max(float(np.max(wd_mass)),float(np.max(samples['m2'])))
    mass_bins=np.linspace(np.floor(mass_min/.05)*.05,np.ceil(mass_max/.05)*.05,45)
    ax.hist(wd_mass,bins=mass_bins,density=True,histtype='step',lw=1.5,color='#be185d',label='WD model')
    ax.hist(samples['m2'].ravel(),bins=mass_bins,density=True,histtype='step',lw=1.5,color='#075985',label='NS limit')
    ax.set(xlabel=r'Compact object mass ($M_\odot$)',ylabel='Posterior density');ax.legend(frameon=False)
    for ext in ['png','pdf']:fig.savefig(dest/('wd_ns_mass_comparison.'+ext),dpi=180)
    plt.close(fig)
    selected=['period','m1','m2','r1','cosi','h','k','parallax','node','log_red_amp','log_red_tau','log_astrom_transit']
    fig,axes=plt.subplots(6,2,figsize=(12,13),layout='constrained')
    for ax,k in zip(axes.flat,selected):
        for chain in range(4):ax.plot(samples[k][chain],lw=.5,alpha=.7)
        ax.set(ylabel=k,xlabel='Retained draw')
    fig.savefig(dest/'traces.png',dpi=140);plt.close(fig)
    shutil.copy2(__file__,dest/'analysis_source.py')
    print(json.dumps({'diagnostics':check,'comparison':comparison,'mass_tail_probabilities':report['mass_tail_probabilities']},indent=2),flush=True)


if __name__=='__main__':main()
