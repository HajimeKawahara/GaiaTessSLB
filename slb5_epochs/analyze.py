"""Posterior summaries, model checks and fit figures for the SLB5 epoch refit."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from .data import OUT,ROOT,TREF,load_data,save,sha
from .likelihood import Likelihood
from . import model
from scripts.common.source_layout import verify_sources


def quantiles(values,weights=None):
    v=np.asarray(values).ravel()
    if weights is None:q=np.quantile(v,[.16,.5,.84,.025,.975,.95])
    else:
        w=np.asarray(weights).ravel();ix=np.argsort(v);c=(np.cumsum(w[ix])-.5*w[ix])/w.sum()
        q=np.interp([.16,.5,.84,.025,.975,.95],c,v[ix])
    return dict(median=q[1],minus=q[1]-q[0],plus=q[2]-q[1],q16=q[0],q84=q[2],q025=q[3],q975=q[4],q95=q[5])


def batch(function,params,size=128):
    fn=jax.jit(jax.vmap(function));n=len(next(iter(params.values())));chunks=[]
    for start in range(0,n,size):
        part={k:jnp.asarray(v[start:start+size]) for k,v in params.items()}
        chunks.append(jax.tree.map(np.asarray,fn(part)))
    return jax.tree.map(lambda *v:np.concatenate(v,axis=0),*chunks)


def phot_condition(event,p,atm):
    t=event['time'];qlp=event['provenance']=='QLP'
    y=np.asarray(model.light_curve(t,p,event['exposure'],15,40,atm))
    scale=np.exp(p.get('log_qlp_signal_scale',0.)) if qlp else 1.
    y=1+(y-1)*scale
    x=t-event['center'];D=y[:,None]*np.column_stack([np.ones(len(x)),x,x*x])
    error=event['error']*(np.exp(p.get('log_qlp_error_scale',0.)) if qlp else 1.)
    var=error**2+np.exp(2*p['log_phot_jitter'])
    amp=np.exp(p['log_qlp_red_amp'] if qlp else p['log_red_amp'])
    tau=np.exp(p['log_qlp_red_tau'] if qlp else p['log_red_tau'])
    K=amp**2*np.exp(-abs(t[:,None]-t[None,:])/tau)
    C=K+np.diag(var)+.02**2*D@D.T
    r=1+event['flux']-y;ch=cho_factor(C,lower=True);a=cho_solve(ch,r)
    base=D@(.02**2*D.T@a);gp=K@a
    corrected=(event['flux']-base-gp)/scale
    residual=event['flux']-base-gp-(y-1)
    ll=-.5*(r@a+2*np.log(np.diag(ch[0])).sum()+len(t)*np.log(2*np.pi))
    return dict(model=y,baseline=base,gp=gp,corrected=corrected,residual=residual,
                error=np.sqrt(var)/scale,loglike=ll,rms_ppm=np.std(residual)*1e6,
                covariance_chi2=float(r@a),scale=scale)


def ast_condition(like,p):
    ast=like.data['ast'];theta=np.deg2rad(ast['theta_deg']);st,ct=np.sin(theta),np.cos(theta);dt=ast['years_from_ref']
    D=np.column_stack([100*st,100*ct,100*dt*st,100*dt*ct,ast['nu_eff_sigma']*ast['colour_factor'],.02*ast['parallax_factor']])
    orbit=np.asarray(model.photocentre_al(ast['time'],theta,p,like.atmosphere))
    residual=np.asarray(like.ast_y)-p['parallax']*ast['parallax_factor']-orbit
    white=np.exp(2*p['log_astrom_white']);common=np.exp(2*p['log_astrom_transit'])
    N=np.diag(ast['error']**2+white)+common*(ast['transit_index'][:,None]==ast['transit_index'][None,:])
    C=N+D@D.T;ch=cho_factor(C,lower=True);a=cho_solve(ch,residual)
    nuisance=D@(D.T@a);corrected=np.asarray(like.ast_y)-p['parallax']*ast['parallax_factor']-nuisance
    ll=-.5*(residual@a+2*np.log(np.diag(ch[0])).sum()+len(residual)*np.log(2*np.pi))
    rows=[]
    for i in range(len(ast['transit_ids'])):
        chosen=ast['transit_index']==i;w=1/(ast['error'][chosen]**2+white);w/=w.sum()
        rows.append(dict(time=float(w@ast['time'][chosen]),observed=float(w@corrected[chosen]),
            model=float(w@orbit[chosen]),error=float(np.sqrt(1/np.sum(1/(ast['error'][chosen]**2+white))+common)),
            theta=float(np.arctan2(w@st[chosen],w@ct[chosen]))))
    return dict(rows=rows,loglike=ll,corrected=corrected,orbit=orbit,nuisance=nuisance,
                residual=corrected-orbit,linear_coefficients=D.T@a)


def posterior_quadrature(like,flat):
    """Validate exposure integration in the sampled, rather than initial, region."""
    n=len(flat['m2']);selected={0,n//2,n-1}
    for key in ['cosi','r1','t2']:
        order=np.argsort(flat[key])
        selected.update([int(order[int(.025*n)]),int(order[int(.975*n)])])
    a=like.phot;mask=np.asarray(like.phot_mask);error=np.asarray(a['error'])[mask]
    coarse=jax.jit(lambda p:model.light_curve(a['time'],p,a['exposure'],15,40,like.atmosphere))
    fine=jax.jit(lambda p:model.light_curve(a['time'],p,a['exposure'],61,40,like.atmosphere))
    rows=[]
    for index in sorted(selected):
        p={k:float(v[index]) for k,v in flat.items()};delta=np.asarray(coarse(p)-fine(p))[mask]
        rows.append(dict(draw_index=index,max_ppm=float(max(abs(delta))*1e6),weighted_square=float(np.sum((delta/error)**2))))
    result=dict(draws=rows,passes=all(v['max_ppm']<3 and v['weighted_square']<.03 for v in rows),
        scope='Actual exposure integration at central/random-order draws and 2.5/97.5 percentile draws in inclination, stellar radius and WD temperature.')
    assert result['passes'],result
    return result


def make_figure(like,p,draws,out):
    atm=like.atmosphere;P=p['period'];phot=[];checks=[]
    for event in like.data['phot']:
        cond=phot_condition(event,p,atm);phot.append((event,cond))
        checks.append(dict(sector=event['sector'],kind=event['kind'],rms_ppm=cond['rms_ppm'],loglike=cond['loglike']))
    sign=float(jax.nn.softmax(like.astrometry_loglikes(p))[1])
    pp={**p,'cosi':(-1 if sign>.5 else 1)*p['cosi']}
    ast=ast_condition(like,pp)
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.2));colors={'SPOC':'#377aaf','TESS-SPOC':'#377aaf','QLP':'#cd8036'}
    grid=np.linspace(-.25,.25,501)
    for ax,kind,shift in [(axes[0,0],'primary',0),(axes[0,1],'secondary',.5)]:
        def separation(offset):
            one,two=model.positions(TREF+shift*P+offset,p,atmosphere=atm)
            return float(jnp.sum((one-two)[...,:2]**2))
        optimum=minimize_scalar(separation,bounds=(-.25,.25),method='bounded',options={'xatol':1e-9})
        center_time=TREF+shift*P+optimum.x
        folded=[]
        for event,cond in phot:
            if event['kind']!=kind:continue
            phase=(event['time']-center_time)/P;delta=(phase-np.round(phase))*P
            ax.errorbar(delta*24,cond['corrected']*1e6,yerr=cond['error']*1e6,fmt='.',ms=2.2,
                        color=colors[event['provenance']],alpha=.28,elinewidth=.35)
            folded.append((delta,cond['corrected'],cond['error']))
        times=np.concatenate([x[0] for x in folded]);flux=np.concatenate([x[1] for x in folded]);errors=np.concatenate([x[2] for x in folded])
        bins=np.arange(-.25,.2501,.01)
        for left,right in zip(bins[:-1],bins[1:]):
            selected=(times>=left)&(times<right)
            if selected.sum()<3:continue
            weights=1/errors[selected]**2
            ax.errorbar(np.average(times[selected],weights=weights)*24,np.average(flux[selected],weights=weights)*1e6,
                yerr=1e6/np.sqrt(weights.sum()),fmt='o',color='#224e73',ms=3,elinewidth=.8,zorder=4)
        time=center_time+grid
        pieces=model.light_curve(time,p,0.,1,40,atm,True)
        curve=np.asarray(sum(pieces))*1e6
        ax.plot(grid*24,curve,color='k',lw=1.3,label='Joint model')
        if kind=='primary':
            ax.plot(grid*24,np.asarray(pieces[0])*1e6,color='#247a58',lw=.8,label='Lensing pulse')
            ax.plot(grid*24,np.asarray(pieces[1])*1e6,color='#9c3c53',lw=.8,label='WD shadow')
        else:ax.plot(grid*24,np.asarray(pieces[2])*1e6,color='#9c3c53',lw=.8)
        n=len(next(iter(draws.values())));idx=np.linspace(0,n-1,min(n,160)).astype(int)
        selection={k:v[idx] for k,v in draws.items()}
        band=batch(lambda q:model.light_curve(center_time+jnp.array(grid),q,0.,1,40,atm)-1,selection,16)
        lo,hi=np.quantile(band,[.16,.84],axis=0)*1e6;ax.fill_between(grid*24,lo,hi,color='gray',alpha=.2,zorder=1)
        ax.set(xlabel='Time from conjunction [hours]',ylabel='Relative flux [ppm]',xlim=(-6,6))
        ax.text(.03,.95,kind.capitalize(),transform=ax.transAxes,va='top');ax.grid(alpha=.15)
        if kind=='primary':
            handles,labels=ax.get_legend_handles_labels()
            handles += [Line2D([],[],marker='.',ls='',color=colors['SPOC']),
                        Line2D([],[],marker='.',ls='',color=colors['QLP'])]
            ax.legend(handles,labels+['PDCSAP','QLP'],fontsize=7.5,loc='lower left',ncol=2)
    ax=axes[1,0];rv=like.data['rv'];phase=((rv['time']-TREF)/P)%1
    ax.errorbar(phase,rv['velocity'],yerr=np.sqrt(rv['error']**2+np.exp(2*p['log_rv_jitter'])),fmt='.',color='#377aaf',ms=5,elinewidth=.7)
    ph=np.linspace(0,1,501);ax.plot(ph,np.asarray(model.radial_velocity(TREF+ph*P,p)),color='k',lw=1)
    ax.set(xlabel='Orbital phase',ylabel='Radial velocity [km s$^{-1}$]',xlim=(0,1));ax.grid(alpha=.15)
    ax=axes[1,1];rows=ast['rows'];x=np.array([r['time'] for r in rows]);y=np.array([r['observed'] for r in rows]);pred=np.array([r['model'] for r in rows]);err=np.array([r['error'] for r in rows])
    ax.errorbar(x,y,yerr=err,fmt='.',ms=4,color='#377aaf',elinewidth=.7,label='Epoch astrometry')
    ax.scatter(x,pred,marker='_',s=35,color='k',linewidths=.9,label='Projected model')
    low,high=np.min(y-err),np.max(y+err);span=high-low
    ax.set(xlabel='BJD(TDB) − 2457000',ylabel='Along-scan orbital displacement [mas]',
           ylim=(low-.1*span,high+.6*span));ax.grid(alpha=.15);ax.legend(fontsize=8,loc='upper left')
    # Reserve actual blank space: the inset must not hide any AL measurements.
    inset_lower=ax.get_ylim()[0]+.68*np.diff(ax.get_ylim())[0]
    assert inset_lower>high
    inset=ax.inset_axes([.53,.68,.43,.29]);d=model.derived(pp,atm)
    r1,r2=model.positions(TREF+ph*P,pp,atmosphere=atm);sky=np.asarray(((1-d['beta_g'])*r1+d['beta_g']*r2)*pp['parallax'])
    inset.plot(sky[:,1],sky[:,0],color='k',lw=.8)
    inset.set_aspect('equal',adjustable='datalim');inset.tick_params(labelsize=7)
    inset.set_xlabel('East [mas]',fontsize=7,labelpad=1);inset.set_ylabel('North [mas]',fontsize=7,labelpad=1)
    fig.tight_layout();fig.savefig(out/'joint_fit_pulsedip_epochs.png',dpi=200);fig.savefig(out/'joint_fit_pulsedip_epochs.pdf');plt.close(fig)
    dense_phot=sum(x['loglike'] for x in checks);components=like.components(p);direct_al=np.asarray(like.astrometry_loglikes(pp))[0]
    validation=dict(dense_phot_loglike_difference=float(dense_phot-components['phot']),
        dense_astrometry_loglike_difference=float(ast['loglike']-direct_al),events=checks,
        representative_negative_cosi_probability=sign,
        sky_inset_above_all_measurement_error_bars=bool(inset_lower>high),
        astrometry_transit_standardized_residual_rms=float(np.sqrt(np.mean(((y-pred)/err)**2))),
        display='Photometry subtracts conditional quadratic baseline and OU mean, and divides QLP signal scale. Blue/orange faint points are PDCSAP/QLP. Larger points are 0.01-day phase bins; their error bars propagate white measurement errors only, whereas parameter bands come from the correlated-noise posterior. AL points are transit means; model marks are not connected across changing scan angles. Sky inset shows the representative signed orbit and occupies reserved blank space above all AL error bars.')
    save(out/'fit_figure_validation.json',validation)
    assert abs(validation['dense_phot_loglike_difference'])<1e-4
    assert abs(validation['dense_astrometry_loglike_difference'])<.02  # dense broad-prior covariance conditioning
    return validation


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--case',default='full_DA');parser.add_argument('--no-figure',action='store_true');args=parser.parse_args()
    out=OUT/args.case;run=json.loads((out/'nuts_gpu_summary.json').read_text())
    data=load_data(args.case.startswith('full'));like=Likelihood(data,args.case.split('_')[1]);keys=like.transform.keys
    with np.load(out/'nuts_gpu_samples.npz') as archive:
        chain={k:archive[k].copy() for k in keys};flat={k:v.ravel() for k,v in chain.items()}
    verify_sources(run['source_sha256'])
    derived=batch(lambda p:model.derived(p,like.atmosphere),flat)
    negative=batch(lambda p:jax.nn.softmax(like.astrometry_loglikes(p))[1],flat)
    summaries={k:quantiles(v) for k,v in {**flat,**derived}.items()}
    ci=flat['cosi'];incl=np.degrees(np.arccos(np.r_[ci,-ci]));iw=np.r_[1-negative,negative]
    summaries['inclination_deg']=quantiles(incl,iw)
    physical_keys=['period','h','k','cosi','m1','m2','r1','t1','t2','q1','q2','parallax']
    score=sum(((flat[k]-np.median(flat[k]))/max(np.std(flat[k]),1e-12))**2 for k in physical_keys)
    eligible=np.ones(len(score),bool)
    for values,tolerance in [(derived['secondary_depth_ppm'],.15),(derived['K_kms'],.5),(flat['period'],.5)]:
        eligible &= abs(values-np.median(values))<tolerance*np.std(values)
    assert eligible.any(), 'No central observable draw available for the display'
    score=np.where(eligible,score,np.inf)
    j=int(np.argmin(score));representative={k:float(v[j]) for k,v in flat.items()}
    np.savez_compressed(out/'derived_samples.npz',**derived,negative_cosi_probability=negative)
    with (out/'posterior_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['parameter',*next(iter(summaries.values())).keys()]);writer.writeheader()
        for k,v in summaries.items():writer.writerow(dict(parameter=k,**v))
    result=dict(case=args.case,status=run['status'],diagnostics=run['diagnostics'],posterior=summaries,
        negative_cosi_probability=float(np.mean(negative)),representative_draw_index=j,representative=representative,
        representative_selection='Actual posterior draw nearest the standardized physical medians among draws within 0.15 posterior SD of median secondary depth and 0.5 SD of median K and period. This avoids a central-looking parameter vector with an atypical derived eclipse depth.',
        samples_sha256=sha(out/'nuts_gpu_samples.npz'),input_manifest_sha256=run['input_manifest_sha256'],
        interpretation='Conditional on original TIC stellar priors, thick-H CO WD cooling radius, primary blackbody and the specified companion spectrum; no SED likelihood. Rwd is model-derived, not a free independent radius.')
    pairs=[('m1','m2'),('m2','rwd_solar'),('r1','t2'),('t1','t2')];all_values={**flat,**derived}
    result['correlations']={a+'/'+b:float(np.corrcoef(all_values[a],all_values[b])[0,1]) for a,b in pairs}
    result['bound_proximity']={k:dict(lower_5percent=float(np.mean(flat[k]<v[2]+.05*(v[3]-v[2]))),
        upper_5percent=float(np.mean(flat[k]>v[3]-.05*(v[3]-v[2])))) for k,v in like.transform.specs.items()}
    result['posterior_exposure_quadrature']=posterior_quadrature(like,flat)
    trace_keys=['period','m2','r1','t2','h','k','cosi','log_red_tau']
    fig,axes=plt.subplots(4,2,figsize=(12,8))
    for ax,key in zip(axes.flat,trace_keys):
        for number,values in enumerate(chain[key]):ax.plot(values,lw=.4,alpha=.65,label=f'Chain {number+1}')
        ax.set_ylabel(key);ax.set_xlabel('Retained draw')
    axes[0,0].legend(fontsize=7,ncol=2);fig.tight_layout();fig.savefig(out/'chain_traces.png',dpi=130);plt.close(fig)
    if not args.no_figure:result['figure_validation']=make_figure(like,representative,flat,out)
    save(out/'analysis.json',result)
    print(json.dumps({k:summaries[k] for k in ['period','m1','r1','m2','t2','rwd_solar','secondary_depth_ppm']},indent=2))


if __name__=='__main__':main()
