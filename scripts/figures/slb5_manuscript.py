"""Prepare a four-column SLB5 manuscript figure from the frozen epoch posterior.

This file creates new display products; it never modifies or reruns the fit.
Photometry removes the conditional quadratic baseline, retaining the OU process,
as in doc_SLB6 Figure 2. A small residual panel accompanies each main panel.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from slb5_epochs.data import ROOT,OUT as FIT,TREF,load_data,save,sha
from slb5_epochs.likelihood import Likelihood
from slb5_epochs import model
from slb5_epochs.analyze import batch,phot_condition,ast_condition,quantiles
from slc6.likelihood import transit_whiten
from scripts.common.source_layout import verify_sources

OUT=ROOT/'results/doc_slb6_slb5_20261208'
STEM='tic272090787_joint_fit_pulsedip_epochs'


def phase_bins(time,flux,residual,error,width=20/1440):
    rows=[]
    for lo in np.arange(-.34,.34,width):
        ok=(time>=lo)&(time<lo+width)
        if ok.sum()<3:continue
        w=1/error[ok]**2
        rows.append([np.average(time[ok],weights=w),np.average(flux[ok],weights=w),
                     np.average(residual[ok],weights=w),1/np.sqrt(w.sum())])
    return np.array(rows)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    folder=FIT/'full_DA';analysis=json.loads((folder/'analysis.json').read_text())
    run=json.loads((folder/'nuts_gpu_summary.json').read_text())
    assert run['status']=='complete' and run['diagnostics']['passes_scoped_thresholds']
    verify_sources(run['source_sha256'])
    assert sha(folder/'nuts_gpu_samples.npz')==analysis['samples_sha256']
    data=load_data(True);like=Likelihood(data,'DA');keys=like.transform.keys
    with np.load(folder/'nuts_gpu_samples.npz') as a:flat={k:a[k].ravel().copy() for k in keys}
    p=analysis['representative'];N=len(flat['m2']);rng=np.random.default_rng(272090791)
    chosen=np.concatenate([rng.choice(np.arange(i*N//4,(i+1)*N//4),128,replace=False) for i in range(4)])
    draws={k:v[chosen] for k,v in flat.items()};payload={};centers={};dense_photo=0.
    grid=np.linspace(-.34,.34,801)
    for kind,shift in [('primary',0.),('secondary',.5)]:
        def separation(dt):
            one,two=model.positions(TREF+shift*p['period']+dt,p,atmosphere='DA')
            return float(jnp.sum((one-two)[...,:2]**2))
        opt=minimize_scalar(separation,bounds=(-.25,.25),method='bounded',options={'xatol':1e-9})
        center=TREF+shift*p['period']+opt.x;centers[kind]=center;rows=[]
        for event in data['phot']:
            if event['kind']!=kind:continue
            cond=phot_condition(event,p,'DA');dense_photo+=cond['loglike']
            phase=(event['time']-center)/p['period'];dt=(phase-np.round(phase))*p['period']
            flux=(event['flux']-cond['baseline'])/cond['scale']
            pred=(cond['model']-1)/cond['scale'];residual=flux-pred
            rows.append(np.column_stack([dt,flux*1e6,residual*1e6,cond['error']*1e6,
                                         np.full(len(dt),event['sector'])]))
        points=np.concatenate(rows);payload[kind+'_points']=points
        payload[kind+'_bins']=phase_bins(*[points[:,j] for j in range(4)])
        pieces=np.asarray(model.light_curve(center+grid,p,10/1440,15,40,'DA',True))*1e6
        direct=np.asarray(model.light_curve(center+grid,p,10/1440,15,40,'DA')-1)*1e6
        np.testing.assert_allclose(pieces.sum(axis=0),direct,atol=1e-7,rtol=0)
        payload[kind+'_components']=pieces;payload[kind+'_grid']=grid
        curves=batch(lambda q:(model.light_curve(center+jnp.asarray(grid),q,10/1440,15,40,'DA')-1)*1e6,draws,16)
        payload[kind+'_bands']=np.quantile(curves,[.025,.16,.5,.84,.975],axis=0)
    components=like.components(p)
    assert abs(float(components['phot'])-dense_photo)<1e-4

    # Match the sign convention used by the representative epoch-data fit.
    neg=float(jax.nn.softmax(like.astrometry_loglikes(p))[1]);pp={**p,'cosi':(-1 if neg>.5 else 1)*p['cosi']}
    ast=ast_condition(like,pp);rows=ast['rows'];a=data['ast']
    payload['astrometry']=np.array([[r[k] for k in ['time','observed','model','error']] for r in rows])
    # A fixed display zero point is applied to every posterior prediction.
    # Conditional linear nuisance means and covariance are propagated exactly.
    D=np.column_stack([100*np.sin(like.theta),100*np.cos(like.theta),
        100*a['years_from_ref']*np.sin(like.theta),100*a['years_from_ref']*np.cos(like.theta),
        a['nu_eff_sigma']*a['colour_factor'],.02*a['parallax_factor']])
    weights=np.zeros((len(rows),len(a['time'])))
    for i in range(len(rows)):
        ok=a['transit_index']==i;w=1/(a['error'][ok]**2+np.exp(2*pp['log_astrom_white']));weights[i,ok]=w/w.sum()
    W=jnp.asarray(weights);DJ=jnp.asarray(D)
    def conditional(q):
        orbit=model.photocentre_al(like.ast_time,like.theta,q,'DA')
        residual=like.ast_y-q['parallax']*like.pf-orbit
        matrix=jnp.concatenate([residual[like.ast_indices][...,None],like.ast_design],axis=-1)
        white,_=transit_whiten(like.ast_error,like.ast_mask,matrix,
            jnp.exp(q['log_astrom_white']),jnp.exp(q['log_astrom_transit']))
        white=white.reshape((-1,7));X=white[:,1:];C=jnp.linalg.inv(jnp.eye(6)+X.T@X)
        mean=C@X.T@white[:,0]
        prediction=W@(orbit+(q['parallax']-p['parallax'])*like.pf+DJ@mean-jnp.asarray(ast['nuisance']))
        return dict(mean=mean,prediction=prediction,nuisance_factor=W@DJ@jnp.linalg.cholesky(C))
    reference=jax.jit(conditional)(pp)
    np.testing.assert_allclose(reference['mean'],ast['linear_coefficients'],atol=2e-6,rtol=0)
    np.testing.assert_allclose(reference['prediction'],payload['astrometry'][:,2],atol=2e-6,rtol=0)
    prob=batch(lambda q:jax.nn.softmax(like.astrometry_loglikes(q))[1],draws,64)
    signed={**draws,'cosi':draws['cosi']*np.where(rng.random(len(prob))<prob,-1.,1.)}
    ac=batch(conditional,signed,32)
    alcurves=ac['prediction']+np.einsum('nij,nj->ni',ac['nuisance_factor'],rng.normal(size=(len(prob),6)))
    payload['astrometry_bands']=np.quantile(alcurves,[.025,.16,.5,.84,.975],axis=0)
    phase=np.linspace(0,1,601);payload['rv_phase']=phase
    payload['rv_curve']=np.asarray(model.radial_velocity(centers['primary']+phase*p['period'],p))
    rvcurves=batch(lambda q:model.radial_velocity(centers['primary']+jnp.asarray(phase)*p['period'],q),draws,64)
    payload['rv_bands']=np.quantile(rvcurves,[.025,.16,.5,.84,.975],axis=0)
    rv=data['rv'];rvmodel=np.asarray(model.radial_velocity(rv['time'],p))
    payload['rv_points']=np.column_stack([((rv['time']-centers['primary'])/p['period'])%1,
        rv['velocity'],rv['velocity']-rvmodel,np.sqrt(rv['error']**2+np.exp(2*p['log_rv_jitter']))])

    # A resolved local maximum for every retained draw, with a refinement check.
    peak_grid=jnp.linspace(-.04,.04,81)
    def peak(q):
        values=(model.light_curve(TREF+peak_grid,q,10/1440,15,40,'DA')-1)*1e6
        index=jnp.argmax(values)
        return dict(peak=values[index],index=index)
    peaks=batch(peak,flat,16);assert np.all((peaks['index']>0)&(peaks['index']<80))
    refine=draws.copy();fine=batch(lambda q:jnp.max((model.light_curve(TREF+jnp.linspace(-.04,.04,321),q,10/1440,15,40,'DA')-1)*1e6),refine,16)
    assert np.max(abs(fine-peaks['peak'][chosen]))<.03
    np.savez_compressed(OUT/'slb5_derived_for_table.npz',primary_peak_10min_ppm=peaks['peak'],
                        distance_pc=1000/flat['parallax'],absolute_tilt_from_edge_on_deg=np.degrees(np.arcsin(abs(flat['cosi']))))
    np.savez_compressed(OUT/(STEM+'_display.npz'),**payload)
    for kind in ['primary','secondary']:
        np.savetxt(OUT/(STEM+'_'+kind+'_points.csv'),payload[kind+'_points'],delimiter=',',
            header='offset_days,flux_ppm,residual_ppm,white_error_ppm,sector',comments='')
    np.savetxt(OUT/(STEM+'_astrometry.csv'),payload['astrometry'],delimiter=',',
        header='time_btjd,observed_orbital_al_mas,model_orbital_al_mas,error_mas',comments='')
    np.savetxt(OUT/(STEM+'_rv.csv'),payload['rv_points'],delimiter=',',
        header='phase,velocity_kms,residual_kms,error_with_jitter_kms',comments='')
    receipt=dict(target='TIC 272090787 / SLB5',samples_sha256=analysis['samples_sha256'],
        preparation_source_sha256=sha(__file__),input_manifest_sha256=run['input_manifest_sha256'],
        representative=p,negative_cosi_probability_at_representative=neg,conjunction_btjd=centers,
        posterior_band_draws=512,diagnostics=run['diagnostics'],
        table_primary_peak=quantiles(peaks['peak']),checks=dict(component_sum=True,
            dense_phot_loglike_difference=float(dense_photo-components['phot']),
            astrometry_conditional_mean_agreement=True,peak_grid_refinement_max_ppm=float(np.max(abs(fine-peaks['peak'][chosen])))),
        display='Four main columns: pulse, secondary, epoch AL, epoch RV. Small residual panels below. Quadratic baseline removed; OU realization retained. QLP signal-scale correction applied. Display bins use white-error weights, without treating them as independent likelihood data. AL bands include sampled conditional linear nuisance uncertainty; model marks are unconnected.',
        figure_model='DA companion spectrum, primary blackbody, thick-H CO cooling relation; same completed epoch posterior, no refit.')
    save(OUT/(STEM+'.json'),receipt)
    print('PREPARED',receipt['table_primary_peak'],flush=True)


def plot():
    with np.load(OUT/(STEM+'_display.npz')) as a:d={k:a[k].copy() for k in a.files}
    dark,teal,cyan,gray='#0f172a','#075985','#0891b2','#64748b'
    plt.rcParams.update({'font.size':16,'axes.spines.top':False,'axes.spines.right':False,
        'figure.facecolor':'white','pdf.fonttype':42,'savefig.dpi':220})
    fig,axes=plt.subplots(2,4,figsize=(14.8,6.2),sharex='col',layout='constrained',
        gridspec_kw={'height_ratios':[2.5,1]})
    for col,kind in enumerate(['primary','secondary']):
        ax=axes[0,col];pts=d[kind+'_points'];bins=d[kind+'_bins'];grid=d[kind+'_grid'];bands=d[kind+'_bands']
        ax.scatter(pts[:,0],pts[:,1],s=3,color=gray,alpha=.13,rasterized=True)
        ax.fill_between(grid,bands[0],bands[4],color=cyan,alpha=.15)
        ax.fill_between(grid,bands[1],bands[3],color=cyan,alpha=.35)
        pieces=d[kind+'_components'];ax.plot(grid,pieces.sum(axis=0),color=teal,lw=1.7,label='Combined model')
        if kind=='primary':
            ax.plot(grid,pieces[0],color='#d97706',lw=.8,label='Pulse (lensing)')
            ax.plot(grid,pieces[1],color='#be185d',lw=.8,label='Dip (WD transit)')
            ax.legend(frameon=False,fontsize=11.5,loc='upper left')
        ax.scatter(bins[:,0],bins[:,1],s=15,color=dark,zorder=5)
        ax.set(xlim=(-.32,.32),ylabel='TESS flux (ppm)',ylim=(-1600,2900) if col==0 else (-1800,1700))
        ax=axes[1,col];ax.scatter(pts[:,0],pts[:,2],s=3,color=gray,alpha=.13,rasterized=True)
        ax.scatter(bins[:,0],bins[:,2],s=15,color=dark,zorder=5)
        ax.set(ylim=(-1600,1600),xlabel='Days from conjunction',ylabel='Residual (ppm)')
    at,ay,am,ae=d['astrometry'].T;ax=axes[0,2];ab=d['astrometry_bands']
    ax.vlines(at,ab[0],ab[4],color=cyan,alpha=.25,lw=3.5)
    ax.vlines(at,ab[1],ab[3],color=cyan,alpha=.55,lw=2.5)
    ax.errorbar(at,ay,yerr=ae,fmt='.',color=dark,ms=4,elinewidth=.7)
    line,=ax.plot(at,am,ls='none',marker='_',ms=5,color=teal,mew=1.1)
    assert line.get_linestyle()=='None'
    ax.set(ylabel='Orbital AL (mas)')
    axes[1,2].errorbar(at,ay-am,yerr=ae,fmt='.',color=dark,ms=4,elinewidth=.7)
    axes[1,2].set(xlabel='BTJD (TDB)',ylabel='Residual (mas)')
    phase,vel,res,error=d['rv_points'].T;ax=axes[0,3];rb=d['rv_bands']
    ax.fill_between(d['rv_phase'],rb[0],rb[4],color=cyan,alpha=.15)
    ax.fill_between(d['rv_phase'],rb[1],rb[3],color=cyan,alpha=.35)
    ax.plot(d['rv_phase'],d['rv_curve'],color=teal,lw=1.7)
    ax.errorbar(phase,vel,yerr=error,fmt='.',color=dark,ms=4,elinewidth=.8)
    ax.set(xlim=(-.02,1.02),ylabel='RV (km/s)')
    axes[1,3].errorbar(phase,res,yerr=error,fmt='.',color=dark,ms=4,elinewidth=.8)
    axes[1,3].set(xlabel='Orbital phase',ylabel='Residual (km/s)')
    for ax in axes[1]:ax.axhline(0,color=cyan,lw=.8)
    for ax in axes.flat:
        ax.tick_params(labelsize=13);ax.yaxis.set_major_locator(MaxNLocator(5 if ax in axes[0] else 3))
    for ax in axes[1]:ax.xaxis.set_major_locator(MaxNLocator(4))
    assert not any(ax.get_title() for ax in axes.flat) and fig._suptitle is None
    for ext in ['png','pdf']:fig.savefig(OUT/(STEM+'.'+ext))
    plt.close(fig)
    receipt=json.loads((OUT/(STEM+'.json')).read_text());receipt.update(render_source_sha256=sha(__file__),
        panel_order=['pulse','secondary','astrometry','rv'],no_titles=True,
        outputs_sha256={p.name:sha(p) for p in sorted(OUT.glob(STEM+'*')) if p.suffix!='.json'})
    save(OUT/(STEM+'.json'),receipt)
    print('PLOTTED',OUT/(STEM+'.pdf'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    if not args.plot_only:prepare()
    plot()
