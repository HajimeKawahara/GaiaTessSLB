"""Audit saved NUTS draws and generate posterior/fit figures without refitting.

Intervals are equal-tailed quantiles recomputed from retained draws. Inclination
reflection uses physical-density ratios, not unconstrained potential energies.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import time

import arviz as az
import numpy as np
from scipy.linalg import cho_solve, solve_triangular
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import norm, probplot
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import corner

from .data import BASE, ROOT, load_data
from .fit import KEYS, SPECS, JointLikelihood, phot_loglike
from . import model, wd


def quantiles(values, weights=None):
    x = np.asarray(values).ravel()
    levels = [.025, .16, .5, .84, .95, .975]
    if weights is None:
        q = np.quantile(x, levels)
    else:
        order = np.argsort(x)
        w = np.asarray(weights).ravel()[order]
        cdf = (np.cumsum(w) - .5*w) / w.sum()
        q = np.interp(levels, cdf, x[order])
    return dict(zip(['q025', 'q16', 'median', 'q84', 'q95', 'q975'], map(float, q)))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def derived_samples(p):
    e = np.hypot(p['h'], p['k'])
    a = (model.GM*(p['m1']+p['m2'])*(p['period']/(2*np.pi))**2)**(1/3)
    bmass = p['m2']/(p['m1']+p['m2'])
    rw = wd.radius_solar(p['m2'], p['t2'])
    ft = wd.flux_ratio(p['m1'], p['r1'], p['t1'], p['m2'], p['t2'])
    fg = wd.flux_ratio(p['m1'], p['r1'], p['t1'], p['m2'], p['t2'], 'G')
    sini = np.sqrt(1-p['cosi']**2)
    return dict(
        eccentricity=e, inclination_deg=np.degrees(np.arccos(p['cosi'])),
        rwd_solar=rw, semimajor_axis_au=a,
        K_kms=2*np.pi*a*bmass*sini/p['period']/np.sqrt(1-e*e)*model.AU_KMS,
        mass_function_msun=p['m2']**3*sini**3/(p['m1']+p['m2'])**2,
        photocenter_mas=a*np.abs(bmass-fg/(1+fg))*p['parallax'],
        f_tess=ft, f_gaia_g=fg,
        secondary_full_depth_ppm=1e6*ft/(1+ft)/(1+p['third_light']),
        impact_primary_approx=a*np.abs(p['cosi'])/(p['r1']*model.RSUN_AU)*(1-e*e)/(1+p['k']),
        impact_secondary_approx=a*np.abs(p['cosi'])/(p['r1']*model.RSUN_AU)*(1-e*e)/(1-p['k']),
        rv_jitter_kms=np.exp(p['log_rv_jitter']),
        phot_jitter_ppm=1e6*np.exp(p['log_phot_jitter']),
        red_amp_ppm=1e6*np.exp(p['log_red_amp']), red_tau_days=np.exp(p['log_red_tau']),
    )


def conjunction(p, shift):
    d = model.derived(p)
    def separation_squared(t):
        a, b = model.apparent_positions(np.asarray(t), p, d)
        return float(np.sum((a-b)[:2]**2))
    center = model.EPOCH + shift*p['period']
    fit = minimize_scalar(separation_squared, bounds=(center-.4, center+.4),
                          method='bounded', options={'xatol': 1e-10})
    if not fit.success:
        raise RuntimeError('Conjunction minimization failed')
    return float(fit.x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefix', type=Path, default=BASE/'joint_model/nuts_gpu')
    parser.add_argument('--predictive-draws', type=int, default=128)
    args = parser.parse_args()
    start = time.monotonic()
    prefix = args.prefix.resolve()
    out = prefix.parent/(prefix.name+'_analysis')
    out.mkdir(exist_ok=True)
    sample_path = Path(str(prefix)+'_samples.npz')
    summary_path = Path(str(prefix)+'_summary.json')
    stored = json.loads(summary_path.read_text())
    with np.load(sample_path) as archive:
        samples = {k: archive[k].copy() for k in archive.files}
    chains, draws = samples['period'].shape
    raw = {k: samples[k] for k in KEYS}
    if any(v.shape != (chains, draws) or not np.isfinite(v).all() for v in raw.values()):
        raise ValueError('Unexpected posterior shape or nonfinite parameter')
    if not all(np.all((raw[k] >= SPECS[k][2]) & (raw[k] <= SPECS[k][3])) for k in KEYS):
        raise ValueError('Draw outside physical bounds')
    for name, expected in stored['code_sha256'].items():
        actual = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Sampler source changed since sampling: {name}')
    data = load_data(include_other=stored['include_other'], write_manifest=False)
    reference = JointLikelihood(data, stored['gaia_scale'], stored['gaia_branch'], stored['gaia_full'])
    flat = {k: v.ravel() for k, v in raw.items()}
    derived = derived_samples(flat)
    combined = dict(raw, **{k: v.reshape(chains, draws) for k, v in derived.items()})
    diagnostics = {}
    rows = []
    for key, value in combined.items():
        record = dict(parameter=key, **quantiles(value),
                      mean=float(np.mean(value)), sd=float(np.std(value, ddof=1)),
                      rhat_rank=float(az.rhat(value, method='rank')),
                      ess_bulk=float(az.ess(value, method='bulk')),
                      ess_tail=float(az.ess(value, method='tail')),
                      mcse_mean=np.asarray(az.mcse(value, method='mean')).item())
        diagnostics[key] = record
        rows.append(record)
    write_csv(out/'posterior_summary.csv', rows)
    np.savez_compressed(out/'derived_samples.npz', **{k: v.reshape(chains, draws) for k, v in derived.items()})
    diagnostic_summary = dict(
        max_rhat_rank=max(d['rhat_rank'] for d in diagnostics.values()),
        min_ess_bulk=min(d['ess_bulk'] for d in diagnostics.values()),
        min_ess_tail=min(d['ess_tail'] for d in diagnostics.values()),
        parameters_above_rhat_1_01=[k for k, d in diagnostics.items() if d['rhat_rank'] >= 1.01],
        divergences=int(samples['diagnostic_diverging'].sum()),
        tree_depth_limit_hits=int(np.sum(samples['diagnostic_num_steps'] >= 2**stored['max_tree_depth']-1)),
        mean_accept_probability=float(samples['diagnostic_accept_prob'].mean()),
        mean_steps_per_retained_draw=float(samples['diagnostic_num_steps'].mean()),
        max_steps_per_retained_draw=int(samples['diagnostic_num_steps'].max()),
        bfmi=None,
        bfmi_note='Total Hamiltonian energy was not saved. Potential energy alone cannot provide E-BFMI.',
        scope='Diagnostics apply to retained chains in their sampled inclination mode, at the selected Gaia branch.',
    )
    chain_rows = [dict(chain=i+1, divergences=int(samples['diagnostic_diverging'][i].sum()),
                       accept_probability=float(samples['diagnostic_accept_prob'][i].mean()),
                       median_num_steps=float(np.median(samples['diagnostic_num_steps'][i])),
                       **{k+'_median':float(np.median(raw[k][i])) for k in ['m1','m2','t2','cosi','period','log_red_tau']})
                  for i in range(chains)]
    write_csv(out/'chain_summary.csv', chain_rows)
    print('DIAGNOSTICS', json.dumps(diagnostic_summary), flush=True)

    # cos(i) -> -cos(i) leaves photometry, RV, and the physical prior invariant.
    # Only the correlated Gaia summary likelihood changes. This is a Jacobian-1
    # transformation of physical parameters; using the saved logit potential
    # here would incorrectly introduce a coordinate Jacobian ratio.
    mirror = {'performed':False, 'negative_cosi_draw_count':int(np.sum(flat['cosi']<0))}
    mixture_weights = np.full(chains*draws, 1/(chains*draws))
    p50 = {k: float(np.median(v)) for k, v in flat.items()}
    if np.all(flat['cosi']>0) and abs(SPECS['cosi'][2]+SPECS['cosi'][3]) < 1e-15:
        g = data['gaia']; branch = stored['gaia_branch']
        predictions = np.column_stack([
            flat['parallax']+flat['parallax_bias'], derived['photocenter_mas'],
            derived['inclination_deg']*np.pi/180, flat['node']+branch*np.pi,
            (-1)**branch*flat['h'], (-1)**branch*flat['k'], flat['period'],
            flat['lambda0']+2*np.pi*(g['reference_btjd']-model.EPOCH)/flat['period']+branch*np.pi])
        delta = predictions-g['mean']
        delta[:,[3,7]] = (delta[:,[3,7]]+np.pi)%(2*np.pi)-np.pi
        ix = reference.gaia_indices
        chol = np.linalg.cholesky(g['cov'][np.ix_(ix,ix)])*stored['gaia_scale']
        positive = solve_triangular(chol, delta[:,ix].T, lower=True)
        delta[:,2] = np.arccos(-flat['cosi'])-g['mean'][2]
        negative = solve_triangular(chol, delta[:,ix].T, lower=True)
        log_weights = -.5*(np.sum(negative**2,axis=0)-np.sum(positive**2,axis=0))
        weight = np.exp(log_weights)
        ratio = float(np.mean(weight))
        ratio_mcse = np.asarray(az.mcse(weight.reshape(chains,draws), method='mean')).item()
        normalized = np.exp(log_weights-logsumexp(log_weights))
        _, pareto_k = az.psislw(log_weights)
        reflected = dict(p50, cosi=-p50['cosi'])
        t = np.concatenate([e['time'] for e in data['phot']])
        exposure = np.concatenate([e['exposure'] for e in data['phot']])
        phot_delta = float(np.max(np.abs(model.light_curve(t,p50,exposure)-model.light_curve(t,reflected,exposure))))
        rv_delta = float(np.max(np.abs(model.radial_velocity(data['rv']['time'],p50)-model.radial_velocity(data['rv']['time'],reflected))))
        prior_delta = reference.log_prior(reflected)-reference.log_prior(p50)
        if phot_delta > 1e-12 or rv_delta > 1e-10 or abs(prior_delta) > 1e-12:
            raise RuntimeError('Inclination-reflection invariance check failed')
        mixture_weights = (1+weight)/np.sum(1+weight)
        mirror.update(performed=True, method='Unsmooth physical-density importance ratios under cosi reflection; conditional on Gaia branch and positive-mode coverage.',
                      negative_to_positive_evidence_ratio=ratio, ratio_mcse=ratio_mcse,
                      negative_mode_probability=ratio/(1+ratio), probability_mcse=ratio_mcse/(1+ratio)**2,
                      positive_mode_probability=1/(1+ratio),
                      kish_importance_ess=float(1/np.sum(normalized**2)), pareto_k=float(pareto_k),
                      photometry_reflection_max_error=phot_delta, rv_reflection_max_error_kms=rv_delta,
                      physical_prior_difference=float(prior_delta),
                      negative_inclination_deg=quantiles(180-derived['inclination_deg'], normalized),
                      symmetric_parameter_mixture={k:quantiles(combined[k],mixture_weights) for k in combined if k not in ['cosi','inclination_deg']},
                      limitation='Importance reconstruction of an unvisited mirror mode, not direct MCMC mixing between the two modes; no other Gaia branch is added.')
        np.savez_compressed(out/'inclination_reflection_weights.npz', log_density_ratio=log_weights.reshape(chains,draws),
                            even_quantity_mixture_weights=mixture_weights.reshape(chains,draws))
        write_csv(out/'posterior_summary_mirror_mixture.csv',
                  [dict(parameter=k,**v) for k,v in mirror['symmetric_parameter_mixture'].items()])
    print('MIRROR', json.dumps({k:v for k,v in mirror.items() if k not in ['symmetric_parameter_mixture']}), flush=True)

    primary_center = conjunction(p50,0.)
    secondary_center = conjunction(p50,.5)
    event_rows = []; event_plot = []; all_white = []
    phot_q = 0.; phot_ll = 0.; lag_num = 0.; lag_den = 0.
    for event in data['phot']:
        t = event['time']; x = t-event['center']; n = len(t)
        m = model.light_curve(t,p50,event['exposure'])
        X = m[:,None]*np.column_stack([np.ones(n),x,x*x])
        red = np.exp(2*p50['log_red_amp'])*np.exp(-np.abs(t[:,None]-t[None,:])/np.exp(p50['log_red_tau']))
        var = event['error']**2+np.exp(2*p50['log_phot_jitter'])
        covariance = np.diag(var)+red+.02**2*X@X.T
        chol = np.linalg.cholesky(covariance)
        residual = 1+event['flux']-m
        z = solve_triangular(chol,residual,lower=True)
        alpha = cho_solve((chol,True),residual)
        baseline = X@(.02**2*X.T@alpha)
        corrected = event['flux']-baseline
        center = (primary_center if event['kind']=='primary' else secondary_center)+event['cycle']*p50['period']
        q = float(z@z); ll = -.5*(q+2*np.log(np.diag(chol)).sum()+n*np.log(2*np.pi))
        reference_ll = phot_loglike(event,p50)
        if abs(ll-reference_ll)>1e-6:
            raise RuntimeError('Dense covariance does not reproduce fitted likelihood')
        event_rows.append(dict(sector=event['sector'],kind=event['kind'],cycle=event['cycle'],points=n,
                               covariance_chi2=q,chi2_per_point=q/n,
                               rms_after_baseline_ppm=float(np.sqrt(np.mean((corrected-(m-1))**2))*1e6),
                               rms_after_conditional_ou_ppm=float(np.sqrt(np.mean((residual-baseline-red@alpha)**2))*1e6)))
        event_plot.append(dict(kind=event['kind'],sector=event['sector'],time=t,dt=t-center,
                               corrected=corrected,model=m-1,variance=var))
        phot_q += q; phot_ll += ll; all_white.append(z)
        lag_num += float(z[1:]@z[:-1]); lag_den += float(z@z)
    write_csv(out/'event_diagnostics.csv',event_rows)
    white = np.concatenate(all_white)
    rv = data['rv']; rv_prediction = model.radial_velocity(rv['time'],p50)
    rv_residual = rv['velocity']-rv_prediction
    rv_var = rv['error']**2+np.exp(2*p50['log_rv_jitter'])
    parts = reference.components(p50)
    residual_summary = dict(representative='Componentwise posterior medians of the sampled positive-cosi mode, not a MAP.',
        photometry_points=len(white),phot_covariance_chi2=phot_q,phot_chi2_per_point=phot_q/len(white),
        phot_whitened_mean=float(white.mean()),phot_whitened_sd=float(white.std(ddof=1)),
        phot_whitened_lag1=lag_num/lag_den,
        rv_points=len(rv_residual),rv_rms_kms=float(np.sqrt(np.mean(rv_residual**2))),
        rv_chi2_with_jitter=float(np.sum(rv_residual**2/rv_var)),
        gaia_chi2=parts['gaia_chi2'],gaia_dimensions=len(reference.gaia_indices),
        gaia_period_residual_in_catalogue_sigma=(p50['period']-data['gaia']['mean'][6])/np.sqrt(data['gaia']['cov'][6,6]),
        gaia_period_note='Catalogue formal-error units; posterior and Gaia catalogue are not independent estimates.',
        interpretation='Descriptive residual checks with parameters estimated from these data; no calibrated goodness-of-fit p-value.',
        components=parts)
    print('RESIDUALS',json.dumps(residual_summary),flush=True)

    # Balanced deterministic subsample for latent orbital-model credible bands.
    per_chain = max(1,min(draws,args.predictive_draws//chains))
    selected = np.concatenate([c*draws+np.linspace(0,draws-1,per_chain,dtype=int) for c in range(chains)])
    grid = np.linspace(-.32,.32,241)
    time_grid = np.r_[primary_center+grid,secondary_center+grid]
    rv_phase = np.linspace(0,1,301)
    rv_grid = primary_center+rv_phase*p50['period']
    flux_predictions=[]; rv_predictions=[]; peaks=[]; centers=[]
    for j,index in enumerate(selected):
        p = {k:float(v[index]) for k,v in flat.items()}
        f = model.light_curve(time_grid,p,10/1440)-1
        flux_predictions.append(f*1e6)
        rv_predictions.append(model.radial_velocity(rv_grid,p))
        tp = conjunction(p,0.); ts = conjunction(p,.5)
        centers.append([tp,ts,(ts-tp)/p['period']])
        peaks.append((model.light_curve(np.array([tp,ts]),p,10/1440)-1)*1e6)
        if (j+1)%32==0: print('FORWARD_DRAWS',j+1,'/',len(selected),flush=True)
    flux_predictions=np.asarray(flux_predictions);rv_predictions=np.asarray(rv_predictions)
    peaks=np.asarray(peaks);centers=np.asarray(centers)
    # Display the direct sampled-mode intervals, consistent with the diagnostics.
    fb=np.quantile(flux_predictions,[.025,.16,.5,.84,.975],axis=0)
    rb=np.quantile(rv_predictions,[.025,.16,.5,.84,.975],axis=0)
    signal_summary=dict(primary_peak_10min_ppm=quantiles(peaks[:,0]),
                        secondary_depth_10min_ppm=quantiles(-peaks[:,1]),
                        reference_primary_btjd=quantiles(centers[:,0]),
                        secondary_phase=quantiles(centers[:,2]),
                        forward_draws=len(selected),
                        scope='Direct sampled mode; model-mean credible bands, not noisy posterior-predictive intervals or detection significances.')
    np.savez_compressed(out/'model_bands.npz',dt_days=grid,phot_quantiles_ppm=fb,
                        rv_phase=rv_phase,rv_quantiles_kms=rb,quantile_levels=[.025,.16,.5,.84,.975])

    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':170,'figure.facecolor':'white'})
    figures=[]
    with PdfPages(out/'posterior_analysis.pdf') as pdf:
        def save(fig,name):
            fig.savefig(out/(name+'.png'),bbox_inches='tight')
            pdf.savefig(fig,bbox_inches='tight');plt.close(fig);figures.append(name+'.png')
        fig,axes=plt.subplots(2,3,figsize=(14,7),layout='constrained',gridspec_kw={'height_ratios':[2,1]})
        for col,kind in enumerate(['primary','secondary']):
            ev=[e for e in event_plot if e['kind']==kind]
            x=np.concatenate([e['dt'] for e in ev]);y=np.concatenate([e['corrected'] for e in ev])*1e6
            residual=np.concatenate([e['corrected']-e['model'] for e in ev])*1e6
            var=np.concatenate([e['variance'] for e in ev])
            ax=axes[0,col];ax.scatter(x,y,s=3,c='#64748b',alpha=.2,rasterized=True)
            offset=col*len(grid);b=fb[:,offset:offset+len(grid)]
            ax.fill_between(grid,b[0],b[4],color='#0891b2',alpha=.15)
            ax.fill_between(grid,b[1],b[3],color='#0891b2',alpha=.35)
            ax.plot(grid,b[2],color='#075985',lw=1.8)
            edges=np.arange(-.32,.321,20/1440)
            bx=[];by=[];br=[]
            for lo,hi in zip(edges[:-1],edges[1:]):
                mask=(x>=lo)&(x<hi)
                if mask.any():
                    w=1/var[mask];bx.append(np.average(x[mask],weights=w))
                    by.append(np.average(y[mask],weights=w));br.append(np.average(residual[mask],weights=w))
            ax.scatter(bx,by,s=15,c='#0f172a',zorder=5)
            ax.set(title=('Primary lensing pulse' if col==0 else 'Secondary occultation'),ylabel='Flux (ppm)',xlim=(-.32,.32))
            axes[1,col].scatter(x,residual,s=3,c='#64748b',alpha=.2,rasterized=True)
            axes[1,col].scatter(bx,br,s=15,c='#0f172a')
            axes[1,col].axhline(0,color='#0891b2',lw=1)
            axes[1,col].set(xlim=(-.32,.32),xlabel='Days from fitted conjunction',ylabel='Residual (ppm)')
        phase=((rv['time']-primary_center)/p50['period'])%1
        ax=axes[0,2];ax.fill_between(rv_phase,rb[0],rb[4],color='#0891b2',alpha=.15)
        ax.fill_between(rv_phase,rb[1],rb[3],color='#0891b2',alpha=.35)
        ax.plot(rv_phase,rb[2],color='#075985')
        ax.errorbar(phase,rv['velocity'],yerr=rv['error'],fmt='.',color='#0f172a',ms=5)
        ax.set(title='Shared RV orbit',ylabel='RV (km/s)')
        axes[1,2].errorbar(phase,rv_residual,yerr=np.sqrt(rv_var),fmt='.',color='#0f172a',ms=5)
        axes[1,2].axhline(0,color='#0891b2');axes[1,2].set(xlabel='Orbital phase',ylabel='Residual (km/s)')
        fig.suptitle('TIC 272090787 | posterior orbital model: 68% / 95% bands\nPhotometry: conditional quadratic baseline removed; OU noise retained. Dots: 20-min weighted means.',fontsize=12)
        save(fig,'joint_fit')

        fig,axes=plt.subplots(7,3,figsize=(14,16),layout='constrained')
        colors=['#2563eb','#e11d48','#059669','#d97706']
        for ax,key in zip(axes.ravel(),KEYS):
            for c in range(chains):ax.plot(raw[key][c],lw=.45,alpha=.65,color=colors[c%4],label=f'Chain {c+1}')
            ax.set_title(f"{key}  |  rank R-hat {diagnostics[key]['rhat_rank']:.4f}",fontsize=9)
            ax.tick_params(labelsize=8)
        axes[0,0].legend(fontsize=7,ncol=2)
        for ax in axes[-1]:ax.set_xlabel('Retained draw')
        fig.suptitle('All 21 parameter traces | four chains, sampled positive-cos(i) mode',fontsize=14)
        save(fig,'chain_traces')

        ckeys=['m1','m2','r1','t2','impact_primary_approx']
        cvalues=np.column_stack([combined[k].ravel() for k in ckeys])
        labels=[r'$M_1\ [M_\odot]$',r'$M_{\rm WD}\ [M_\odot]$',r'$R_1\ [R_\odot]$',r'$T_{\rm WD}\ [{\rm K}]$',r'$|b_{\rm pri}|$']
        fig=corner.corner(cvalues,labels=labels,bins=35,quantiles=[.16,.5,.84],show_titles=True,
                          title_fmt='.3g',levels=(.68,.95),color='#075985',plot_datapoints=False)
        fig.suptitle('Conditional WD model | direct sampled-mode posterior (2D contours: 68%, 95%)',fontsize=12,y=1.01)
        save(fig,'physical_posterior')

        fig,axes=plt.subplots(2,2,figsize=(11,8),layout='constrained')
        ax=axes[0,0];ax.hist(flat['m1'],bins=40,density=True,color='#0891b2',alpha=.6,label='Posterior')
        s=data['star']['tic'];xx=np.linspace(.5,1.8,400);sigma=max(.15*s['mass'],s['e_mass'])
        ax.plot(xx,norm.pdf(xx,s['mass'],sigma),'--',color='#475569',label='Adopted TIC prior')
        ax.set(xlabel=r'$M_1\ [M_\odot]$',title=f"M1-MWD correlation: {np.corrcoef(flat['m1'],flat['m2'])[0,1]:.3f}");ax.legend(fontsize=8)
        ax=axes[0,1];xx=np.linspace(3000.01,14000,400)
        ax.hist(flat['t2'],bins=40,density=True,color='#0891b2',alpha=.6,label='Posterior')
        ax.plot(xx,1/xx/np.log(SPECS['t2'][3]/SPECS['t2'][2]),'--',color='#475569',label='Log-uniform prior')
        ax.set(xlabel='WD temperature (K)',title='Blackbody / cooling-grid conditional temperature');ax.legend(fontsize=8)
        ax=axes[1,0]
        if mirror['performed']:
            incl=np.r_[derived['inclination_deg'],180-derived['inclination_deg']]
            ww=np.r_[np.ones(chains*draws),weight];ww/=ww.sum()
            ax.hist(incl,weights=ww,bins=np.linspace(89.35,90.65,85),density=True,color='#0891b2',alpha=.65)
            ax.axvline(90,color='#475569',ls='--',lw=1)
            ax.set_title(f"Reflection reconstruction: {100*mirror['positive_mode_probability']:.1f}% / {100*mirror['negative_mode_probability']:.1f}%")
        ax.set(xlabel='Inclination (degrees)',ylabel='Density')
        ax=axes[1,1];tau=derived['red_tau_days'];xx=np.linspace(.02,2,400)
        ax.hist(tau,bins=40,density=True,color='#0891b2',alpha=.6,label='Posterior')
        ax.plot(xx,1/xx/np.log(100),'--',color='#475569',label='Log-uniform prior')
        ax.set(xlim=(.02,2.05),ylim=(0,1.6),xlabel='OU timescale (days)',title='Existing 2-day upper bound');ax.legend(fontsize=8)
        fig.suptitle('Prior comparison and the unvisited inclination mirror mode',fontsize=13)
        save(fig,'priors_and_mirror_mode')

        fig,axes=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
        axes[0].plot(white,'.',ms=2,alpha=.45,color='#075985');axes[0].axhline(0,color='grey',lw=.7)
        axes[0].set(xlabel='Photometric index (event windows concatenated)',ylabel='Whitened residual',title=f"SD {white.std(ddof=1):.3f}; lag-1 {lag_num/lag_den:.3f}")
        axes[1].hist(white,bins=45,density=True,color='#0891b2',alpha=.65)
        xx=np.linspace(-4,4,300);axes[1].plot(xx,norm.pdf(xx),color='#0f172a');axes[1].set(xlabel='Whitened residual',title='Marginal Gaussian covariance check')
        (theory,ordered),_=probplot(white,dist='norm');axes[2].plot(theory,ordered,'.',ms=2,color='#075985')
        axes[2].plot([-4,4],[-4,4],color='#0f172a',lw=1);axes[2].set(xlabel='Normal quantile',ylabel='Observed quantile',title='Residual Q-Q')
        fig.suptitle('Representative median parameters; full OU + baseline covariance; descriptive checks',fontsize=12)
        save(fig,'residual_diagnostics')

    corr_keys=['m1','m2','r1','t2','cosi','log_red_amp','log_red_tau','third_light']
    correlation=np.corrcoef([flat[k] for k in corr_keys])
    write_csv(out/'correlations.csv',[dict(parameter=k,**{j:float(correlation[i,n]) for n,j in enumerate(corr_keys)}) for i,k in enumerate(corr_keys)])
    report=dict(
        target='TIC 272090787 / Gaia 5213080743808714112',
        model='Conditional finite-temperature CO-core thick-H WD model with blackbody passband fluxes.',
        chains=chains,retained_draws_per_chain=draws,warmup_per_chain=stored['warmup'],
        sampler_elapsed_seconds=stored['elapsed_seconds'],
        gaia_branch=stored['gaia_branch'],gaia_full=stored['gaia_full'],gaia_scale=stored['gaia_scale'],
        intervals='Equal-tailed 16/50/84 and 2.5/97.5 percentiles from saved draws; not the original NumPyro highest-density intervals.',
        diagnostics=diagnostic_summary,parameters=diagnostics,chains_summary=chain_rows,
        inclination_reflection=mirror,residual_checks=residual_summary,signal_predictions=signal_summary,
        priors_and_limits=dict(m1_m2_correlation=float(np.corrcoef(flat['m1'],flat['m2'])[0,1]),
            red_amp_tau_correlation=float(np.corrcoef(flat['log_red_amp'],flat['log_red_tau'])[0,1]),
            probability_tau_above_1_8_days=float(np.mean(derived['red_tau_days']>1.8)),
            probability_tau_above_1_9_days=float(np.mean(derived['red_tau_days']>1.9)),
            eccentricity_95pct_upper=float(np.quantile(derived['eccentricity'],.95))),
        limitations=[
            'All direct chains sampled cos(i)>0. Good R-hat within that mode does not establish global inter-mode mixing.',
            'Inclination reflection was importance reconstructed where its exact invariance checks passed; no new NUTS run was made.',
            'The companion is assumed to be a WD; these samples do not establish its nature or confirm the tentative secondary.',
            'Atmosphere, cooling-grid, dilution and selection systematics are not included in the quoted statistical intervals.',
            'Primary-star mass prior has an adopted 15% uncertainty floor and is strongly coupled to companion mass.',
            'Gaia is a compressed catalogue Gaussian, not epoch astrometry; the alternative discrete node branch is not sampled.',
            'The OU timescale prior still ends at 2 days; sensitivity to that choice has not been refitted.',
            'Signal-model bands do not include new measurement or OU noise; baseline-subtracted plots condition on a representative model.',
            'E-BFMI cannot be reconstructed because total Hamiltonian energy was not saved.',
        ],
        figures=figures,report_pdf='posterior_analysis.pdf',
        reproducibility=dict(command='JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 .venv-nuts/bin/python -m joint_slb.analyze_nuts',
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [sample_path,summary_path]},
            versions={k:importlib.metadata.version(k) for k in ['numpy','scipy','arviz','matplotlib','corner']},
            retained_samples_modified=False),
        diagnostic_reference='https://mc-stan.org/learn-stan/diagnostics-warnings.html',
        analysis_elapsed_seconds=time.monotonic()-start,
    )
    (out/'analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('SAVED',out,flush=True)
    print('SIGNAL',json.dumps(signal_summary),flush=True)


if __name__=='__main__':
    main()
