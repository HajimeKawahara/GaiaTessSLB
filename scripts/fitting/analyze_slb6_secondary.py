"""Summarize and plot the separate SLB6 primary + secondary fit."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import jax
import jax.numpy as jnp
import arviz as az
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from slb5_epochs import analyze as shared
from slb5_epochs.data import save
from slb5_epochs.run import diagnostics
from slc6 import secondary as model, model as primary_model
from slc6.data import OUT as PRIMARY, sha
from scripts.common.source_layout import verify_sources
from .run_slb6_secondary import source_hashes


def conjunction(p, secondary=False):
    def refine(_,center):
        dt=1e-4
        r1,r2=primary_model.positions(center+jnp.array([-dt,0.,dt]),p)
        s=jnp.sum((r1-r2)[...,:2]**2,axis=-1)
        offset=.5*dt*(s[0]-s[2])/(s[0]-2*s[1]+s[2])
        return center+jnp.clip(offset,-.25,.25)
    return jax.lax.fori_loop(0,6,refine,jnp.asarray(model.TREF+(.5*p['period'] if secondary else 0.)))


def properties(p,atmosphere,oversample):
    d=model.derived(p,atmosphere)
    c1=conjunction(p);c2=conjunction(p,True)
    r1,r2=primary_model.positions(c2,p)
    b=jnp.sqrt(jnp.sum((r1-r2)[...,:2]**2))/(p['r1']*model.RSUN_AU)
    d.update(secondary_epoch_reference_btjd=c2,secondary_phase=(c2-c1)/p['period'],
             secondary_impact_parameter=b,
             secondary_depth_10min_ppm=1e6*(1-model.light_curve(c2,p,1/144,oversample,40,atmosphere)))
    return d


def table(path,rows):
    with path.open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def season_depths(like,p):
    """Signed-depth diagnostic at fixed geometry/noise; not another posterior."""
    rows=[]
    curve=jax.jit(lambda t,ex:model.light_curve(t,p,ex,like.oversample,40,like.atmosphere))
    full_depth=float(model.derived(p,like.atmosphere)['secondary_depth_ppm'])/1e6
    for e in like.data['phot']:
        if e['kind']!='secondary':continue
        t=e['time'];x=t-e['center']
        y=np.asarray(curve(t,e['exposure']))-1
        template=-y/full_depth
        D=(1+y[:,None])*np.column_stack([np.ones(len(x)),x,x*x])
        C=(np.diag(e['error']**2+np.exp(2*p['log_phot_jitter']))+
           np.exp(2*p['log_red_amp'])*np.exp(-abs(t[:,None]-t[None,:])/np.exp(p['log_red_tau']))+.02**2*D@D.T)
        ch=cho_factor(C,lower=True);information=float(template@cho_solve(ch,template))
        score=float(-template@cho_solve(ch,e['flux']))
        rows.append(dict(sector=e['sector'],cycle=e['cycle'],information=information,score=score,
                         fitted_depth_ppm=score/information*1e6,error_ppm=1e6/np.sqrt(information)))
    groups=[]
    for name,lo,hi in [('S1-13',1,13),('S27-39',27,39),('S61-69',61,69),('S87+',87,999),('All',1,999)]:
        selected=[r for r in rows if lo<=r['sector']<=hi]
        if not selected:continue
        info=sum(r['information'] for r in selected);score=sum(r['score'] for r in selected)
        groups.append(dict(group=name,events=len(selected),depth_ppm=1e6*score/info,error_ppm=1e6/np.sqrt(info)))
    return dict(groups=groups,events=rows,joint_model_full_depth_ppm=full_depth*1e6,
                scope='Signed linear eclipse amplitude with geometry, OU noise and multiplicative baseline design fixed to the representative draw; quadratic coefficients integrated with the same 0.02 priors. Formal conditional errors, not an independent fit or calibrated detection significance.')


def atmosphere_comparison(p,atmosphere):
    depth=float(model.derived(p,atmosphere)['secondary_depth_ppm'])
    bb_depth=lambda temperature:float(model.derived({**p,'t2':temperature},'BB')['secondary_depth_ppm'])
    lower,upper=3000.01,39999.9
    equivalent=brentq(lambda t:bb_depth(t)-depth,lower,upper) if bb_depth(lower)<=depth<=bb_depth(upper) else None
    return dict(atmosphere=atmosphere,temperature_K=p['t2'],full_depth_ppm=depth,
        bb_depth_at_same_temperature_ppm=bb_depth(p['t2']),bb_temperature_at_same_depth_K=equivalent,
        scope='Flux conversion at the representative posterior draw, retaining the temperature-dependent SLB6 WD radius and fixing all other parameters. This is not a BB posterior or a refit of the primary or Gaia data.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('outdir',type=Path);args=parser.parse_args();out=args.outdir.resolve()
    run=json.loads((out/'nuts_gpu_summary.json').read_text())
    assert run['status']=='complete', 'Sampler convergence criteria have not passed'
    verify_sources(run['source_sha256'],current=source_hashes())
    assert sha(out/'input_manifest.json')==run['input_manifest_sha256']
    data=model.load_data();assert data['manifest']==json.loads((out/'input_manifest.json').read_text())
    atm=run['configuration']['case'].split('_')[-1];oversample=run['configuration']['oversample']
    like=model.Likelihood(data,atm,oversample);keys=like.transform.keys
    with np.load(out/'nuts_gpu_samples.npz') as archive:payload={k:archive[k].copy() for k in archive.files}
    diag=diagnostics(payload,keys);assert diag['passes_scoped_thresholds']
    samples={k:payload[k] for k in keys};flat={k:v.ravel() for k,v in samples.items()}
    der=shared.batch(lambda p:properties(p,atm,oversample),flat,128)
    posterior={k:shared.quantiles(v) for k,v in {**flat,**der}.items()}
    shape=samples['m2'].shape
    derived_idata=az.from_dict(posterior={k:v.reshape(shape) for k,v in der.items()})
    rhat=az.rhat(derived_idata,method='rank');ess=az.ess(derived_idata,method='bulk');tail=az.ess(derived_idata,method='tail')
    derived_diag={k:dict(rank_rhat=float(rhat[k]),bulk_ess=float(ess[k]),tail_ess=float(tail[k])) for k in der}
    derived_pass=all(v['rank_rhat']<1.01 and v['bulk_ess']>400 and v['tail_ess']>400 for v in derived_diag.values())
    table(out/'posterior_summary.csv',[dict(parameter=k,**q) for k,q in posterior.items()])
    with np.load(PRIMARY/'nuts_gpu_primary_epochs_final_samples.npz') as a:
        comparison={k:dict(primary_only_BB=shared.quantiles(a[k]),primary_secondary=posterior[k])
                    for k in ['m1','r1','m2','t2','period','h','k','parallax','log_red_amp','log_red_tau']}
    # Choose one actual draw near the central physical parameters for display.
    scaled=np.stack([(flat[k]-np.median(flat[k]))/np.std(flat[k]) for k in ['m2','r1','t2','cosi','h','k']])
    depth=der['secondary_depth_ppm']
    eligible=abs(depth-np.median(depth))<.2*np.std(depth)
    assert eligible.any(), 'No representative draw near the median eclipse depth'
    index=int(np.argmin(np.where(eligible,np.sum(scaled**2,axis=0),np.inf)));p={k:float(v[index]) for k,v in flat.items()}
    # Reuse the independently implemented dense conditional baseline calculation.
    # These bindings affect only this analysis process, not the fitting modules.
    shared.model=SimpleNamespace(light_curve=jax.jit(lambda t,p,ex,over,order,atm:
        model.light_curve(t,p,ex,oversample,order,atm),static_argnums=(3,4,5)),
        photocentre_al=model.photocentre_al)
    cond=[shared.phot_condition(e,p,atm) for e in data['phot']]
    components=like.components(p)
    fast=float(components['phot']);dense=sum(c['loglike'] for c in cond)
    assert abs(fast-dense)<1e-4
    al_loglikes=np.asarray(like.astrometry_loglikes(p));sign_index=int(np.argmax(al_loglikes))
    signed={**p,'cosi':(-1 if sign_index else 1)*p['cosi']}
    ast=shared.ast_condition(like,signed)
    al_difference=float(ast['loglike']-al_loglikes[sign_index])
    assert abs(al_difference)<.02
    fig,axes=plt.subplots(2,2,figsize=(10.5,6.8),gridspec_kw={'height_ratios':[3,1]},sharex='col')
    exports=[];sel=np.linspace(0,len(flat['m2'])-1,128).astype(int);draws={k:v[sel] for k,v in flat.items()}
    for j,kind in enumerate(['primary','secondary']):
        center=float(conjunction(p,kind=='secondary'));grid=np.linspace(-.3,.3,401)
        x=[];y=[];err=[]
        for event,c in zip(data['phot'],cond):
            if event['kind']!=kind:continue
            dt=(event['time']-center+.5*p['period'])%p['period']-.5*p['period']
            corrected=event['flux']-c['baseline']
            x.extend(dt);y.extend(corrected);err.extend(c['error'])
            exports.extend(dict(kind=kind,sector=event['sector'],cycle=event['cycle'],time=float(t),
                dt_days=float(xx),baseline_corrected_flux=float(yy),error=float(ee),model=float(mm-1),
                conditional_gp=float(gg)) for t,xx,yy,ee,mm,gg in zip(event['time'],dt,corrected,c['error'],c['model'],c['gp']))
        x=np.array(x);y=np.array(y);err=np.array(err);ax=axes[0,j]
        ax.scatter(x*24,y*1e6,s=2,color='.6',alpha=.15,rasterized=True)
        ymodel=np.asarray(model.light_curve(center+jnp.array(x),p,1/144,oversample,40,atm))-1
        for left in np.arange(-.3,.3,1/72):
            mask=(x>=left)&(x<left+1/72)
            if mask.sum()<3:continue
            w=1/err[mask]**2;xx=np.average(x[mask],weights=w)*24;yy=np.average(y[mask],weights=w)*1e6
            error=1e6/np.sqrt(w.sum())
            ax.errorbar(xx,yy,yerr=error,fmt='.',color='#1d6690',ms=5,lw=.7)
            axes[1,j].errorbar(xx,np.average(y[mask]-ymodel[mask],weights=w)*1e6,yerr=error,fmt='.',color='#1d6690',ms=5,lw=.7)
        curve=np.asarray(model.light_curve(center+jnp.array(grid),p,1/144,oversample,40,atm))-1
        band=shared.batch(lambda pp:model.light_curve(center+jnp.array(grid),pp,1/144,oversample,40,atm)-1,draws,16)
        lo,hi=np.quantile(band,[.16,.84],axis=0)*1e6
        ax.fill_between(grid*24,lo,hi,color='#1d6690',alpha=.2);ax.plot(grid*24,curve*1e6,color='#1d6690')
        ax.set_title(kind.capitalize());ax.set_ylabel('Relative flux [ppm]')
        axes[1,j].axhline(0,color='.4',lw=.7);axes[1,j].set(xlabel='Time from conjunction [hours]',ylabel='Residual [ppm]',xlim=(-7.2,7.2))
        for aa in axes[:,j]:aa.grid(alpha=.15)
    fig.tight_layout();fig.savefig(out/'primary_secondary_fit.png',dpi=180);fig.savefig(out/'primary_secondary_fit.pdf');plt.close(fig)
    table(out/'primary_secondary_display.csv',exports)
    seasons=season_depths(like,p);save(out/'secondary_seasons.json',seasons)
    table(out/'secondary_seasons.csv',seasons['groups'])
    fig,ax=plt.subplots(figsize=(7,3.5));groups=seasons['groups']
    ax.errorbar(np.arange(len(groups)),[r['depth_ppm'] for r in groups],
                yerr=[r['error_ppm'] for r in groups],fmt='o',color='#1d6690')
    ax.axhline(0,color='.5',lw=.7);ax.axhline(seasons['joint_model_full_depth_ppm'],color='#b65050',lw=1,label='Joint WD model')
    ax.set(xticks=np.arange(len(groups)),xticklabels=[r['group'] for r in groups],ylabel='Conditional signed depth [ppm]')
    ax.legend();fig.tight_layout();fig.savefig(out/'secondary_seasons.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(3,1,figsize=(10,6),sharex=True)
    for ax,key in zip(axes,['m2','t2','h']):
        for chain in samples[key]:ax.plot(chain,lw=.35,alpha=.7)
        ax.set_ylabel(key)
    axes[-1].set_xlabel('Retained draw');fig.tight_layout();fig.savefig(out/'chain_traces.png',dpi=150);plt.close(fig)
    # Integrator accuracy is checked again in the sampled region, including hot
    # and near-grazing draws that need not resemble the initialization.
    selected={index,0,len(flat['m2'])//2}
    for key in ['t2','cosi','r1']:
        order=np.argsort(flat[key]);selected.update([int(order[int(.025*len(order))]),int(order[int(.975*len(order))])])
    a=like.phot;mask=np.asarray(like.phot_mask)
    coarse=jax.jit(lambda pp:model.light_curve(a['time'],pp,a['exposure'],oversample,40,atm))
    fine=jax.jit(lambda pp:model.light_curve(a['time'],pp,a['exposure'],121,40,atm))
    quad=[]
    for i in sorted(selected):
        pp={k:float(v[i]) for k,v in flat.items()};delta=np.asarray(coarse(pp)-fine(pp))[mask]
        quad.append(dict(draw_index=i,max_ppm=float(max(abs(delta))*1e6),weighted_square=float(np.sum((delta/np.asarray(a['error'])[mask])**2))))
    quad_pass=all(r['max_ppm']<3 and r['weighted_square']<.03 for r in quad)
    result=dict(status='complete' if quad_pass and derived_pass else 'requires_review',posterior=posterior,
        diagnostics=diag,derived_diagnostics=derived_diag,primary_only_comparison=comparison,
        derived_diagnostics_pass=derived_pass,atmosphere_comparison=atmosphere_comparison(p,atm),
        samples_sha256=sha(out/'nuts_gpu_samples.npz'),input_manifest_sha256=sha(out/'input_manifest.json'),
        source_sha256=source_hashes(),analysis_source_sha256={str(Path(__file__).relative_to(model.ROOT)):sha(__file__),
            'slb5_epochs/analyze.py':sha(model.ROOT/'slb5_epochs/analyze.py')},
        representative_draw_index=index,representative_parameters=p,
        representative_selection='Actual draw nearest standardized physical medians among draws within 0.2 posterior SD of median secondary depth.',
        dense_phot_loglike_difference=dense-fast,
        dense_astrometry_loglike_difference=al_difference,
        representative_likelihood_components={k:float(v) for k,v in components.items()},
        secondary_season_diagnostic=seasons,
        posterior_quadrature=dict(passes=quad_pass,draws=quad),
        display='Conditional quadratic baseline removed; correlated-noise realization retained. Display-bin errors propagate white errors only. Bands show 16--84% model intervals; inference uses the full OU covariance.',
        interpretation='Conditional DA WD+MS posterior with log-uniform WD temperature. Positive occultation depth is imposed by the physical model; its interval alone is not a calibrated detection significance. Manuscript adoption is separate.')
    save(out/'analysis.json',result)
    print(json.dumps({k:posterior[k] for k in ['m2','t2','secondary_depth_ppm','secondary_depth_10min_ppm','secondary_phase']},indent=2))
    assert quad_pass, 'Posterior exposure quadrature requires refinement'
    assert derived_pass, 'Derived posterior diagnostics require more samples'


if __name__=='__main__':main()
