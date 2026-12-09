"""Prepare and render SLB6 Figure 2 in the adopted Figure 3 format.

Preparation uses the completed secondary-inclusive posterior. Cached display
arrays can be rendered on the CPU with --plot-only, without loading the fit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT/'results/runs/slb6_secondary_DA_v4_20261208'
OUT = RUN/'figure2'
STEM = 'tic382044802_joint_fit_orbit_inset'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2,default=lambda x:np.asarray(x).tolist())+'\n')


def prepare(run):
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from slc6 import secondary as model, model as orbit
    from slc6.likelihood import transit_whiten
    from slb5_epochs import analyze as shared
    from scripts.fitting.analyze_slb6_secondary import conjunction
    from scripts.fitting.run_slb6_secondary import source_hashes
    from scripts.common.source_layout import verify_sources
    from scripts.figures.slb5_manuscript import phase_bins

    analysis=json.loads((run/'analysis.json').read_text())
    summary=json.loads((run/'nuts_gpu_summary.json').read_text())
    assert analysis['status']=='complete' and summary['status']=='complete'
    assert summary['diagnostics']['passes_scoped_thresholds']
    verify_sources(summary['source_sha256'],current=source_hashes())
    assert sha(run/'nuts_gpu_samples.npz')==analysis['samples_sha256']
    assert sha(run/'input_manifest.json')==summary['input_manifest_sha256']
    data=model.load_data();assert data['manifest']==json.loads((run/'input_manifest.json').read_text())
    atm=summary['configuration']['case'].split('_')[-1];over=summary['configuration']['oversample']
    like=model.Likelihood(data,atm,over);keys=like.transform.keys
    with np.load(run/'nuts_gpu_samples.npz') as archive:
        flat={k:archive[k].ravel().copy() for k in keys};shape=archive['m2'].shape
    assert shape[0]==4
    p=analysis['representative_parameters'];rng=np.random.default_rng(382044807)
    chosen=np.concatenate([i*shape[1]+rng.choice(shape[1],128,replace=False) for i in range(4)])
    draws={k:v[chosen] for k,v in flat.items()};payload={};centers={};dense_phot=0.
    shared.model=SimpleNamespace(light_curve=jax.jit(lambda t,q,ex,unused,order,atmosphere:
        model.light_curve(t,q,ex,over,order,atmosphere),static_argnums=(3,4,5)),
        photocentre_al=model.photocentre_al)
    grid=np.linspace(-.34,.34,801)
    for kind in ['primary','secondary']:
        center=float(conjunction(p,kind=='secondary'));centers[kind]=center;rows=[]
        for event in data['phot']:
            if event['kind']!=kind:continue
            cond=shared.phot_condition(event,p,atm);dense_phot+=cond['loglike']
            dt=(event['time']-center+.5*p['period'])%p['period']-.5*p['period']
            flux=event['flux']-cond['baseline'];residual=flux-(cond['model']-1)
            rows.append(np.column_stack([dt,flux*1e6,residual*1e6,cond['error']*1e6,
                                         np.full(len(dt),event['sector'])]))
        points=np.concatenate(rows);payload[kind+'_points']=points
        payload[kind+'_bins']=phase_bins(*[points[:,j] for j in range(4)])
        pieces=np.asarray(model.light_curve(center+grid,p,10/1440,over,40,atm,True))*1e6
        direct=np.asarray(model.light_curve(center+grid,p,10/1440,over,40,atm)-1)*1e6
        np.testing.assert_allclose(pieces.sum(axis=0),direct,atol=1e-7,rtol=0)
        payload[kind+'_components']=pieces;payload[kind+'_grid']=grid
        curves=shared.batch(lambda q:(model.light_curve(center+jnp.asarray(grid),q,10/1440,over,40,atm)-1)*1e6,draws,16)
        payload[kind+'_bands']=np.quantile(curves,[.025,.16,.5,.84,.975],axis=0)
    components=like.components(p)
    assert abs(float(components['phot'])-dense_phot)<1e-4
    neg=float(components['negative_cosi_probability'])
    pp={**p,'cosi':(-1 if neg>.5 else 1)*p['cosi']}
    ast=shared.ast_condition(like,pp);rows=ast['rows'];a=data['ast']
    payload['astrometry']=np.array([[r[k] for k in ['time','observed','model','error']] for r in rows])
    D=np.column_stack([100*np.sin(like.theta),100*np.cos(like.theta),
        100*a['years_from_ref']*np.sin(like.theta),100*a['years_from_ref']*np.cos(like.theta),
        a['nu_eff_sigma']*a['colour_factor'],.02*a['parallax_factor']])
    weights=np.zeros((len(rows),len(a['time'])))
    for i in range(len(rows)):
        ok=a['transit_index']==i;w=1/(a['error'][ok]**2+np.exp(2*pp['log_astrom_white']))
        weights[i,ok]=w/w.sum()
    W=jnp.asarray(weights);DJ=jnp.asarray(D)
    def conditional(q):
        al=model.photocentre_al(like.ast_time,like.theta,q,atm)
        residual=like.ast_y-q['parallax']*like.pf-al
        matrix=jnp.concatenate([residual[like.ast_indices][...,None],like.ast_design],axis=-1)
        white,_=transit_whiten(like.ast_error,like.ast_mask,matrix,
            jnp.exp(q['log_astrom_white']),jnp.exp(q['log_astrom_transit']))
        white=white.reshape((-1,7));X=white[:,1:];C=jnp.linalg.inv(jnp.eye(6)+X.T@X)
        mean=C@X.T@white[:,0]
        prediction=W@(al+(q['parallax']-p['parallax'])*like.pf+DJ@mean-jnp.asarray(ast['nuisance']))
        return dict(mean=mean,prediction=prediction,nuisance_factor=W@DJ@jnp.linalg.cholesky(C))
    reference=jax.jit(conditional)(pp)
    np.testing.assert_allclose(reference['mean'],ast['linear_coefficients'],atol=2e-6,rtol=0)
    np.testing.assert_allclose(reference['prediction'],payload['astrometry'][:,2],atol=2e-6,rtol=0)
    prob=shared.batch(lambda q:jax.nn.softmax(like.astrometry_loglikes(q))[1],draws,64)
    signed={**draws,'cosi':draws['cosi']*np.where(rng.random(len(prob))<prob,-1.,1.)}
    ac=shared.batch(conditional,signed,32)
    alcurves=ac['prediction']+np.einsum('nij,nj->ni',ac['nuisance_factor'],rng.normal(size=(len(prob),6)))
    payload['astrometry_bands']=np.quantile(alcurves,[.025,.16,.5,.84,.975],axis=0)
    phase=np.linspace(0,1,601);payload['rv_phase']=phase
    payload['rv_curve']=np.asarray(orbit.radial_velocity(centers['primary']+phase*p['period'],p))
    rvcurves=shared.batch(lambda q:orbit.radial_velocity(centers['primary']+jnp.asarray(phase)*p['period'],q),draws,64)
    payload['rv_bands']=np.quantile(rvcurves,[.025,.16,.5,.84,.975],axis=0)
    rv=data['rv'];rvmodel=np.asarray(orbit.radial_velocity(rv['time'],p))
    payload['rv_points']=np.column_stack([((rv['time']-centers['primary'])/p['period'])%1,
        rv['velocity'],rv['velocity']-rvmodel,np.sqrt(rv['error']**2+np.exp(2*p['log_rv_jitter']))])

    derived=model.derived(pp,atm)
    def sky_photocentre(time):
        one,two=orbit.positions(time,pp,derived)
        center=((1-derived['beta_g'])*one+derived['beta_g']*two)*pp['parallax']
        return center[...,jnp.array([1,0])]
    phase=np.linspace(0,1,1201)
    sky=np.asarray(jax.jit(sky_photocentre)(centers['primary']+phase*p['period']))
    np.testing.assert_allclose(sky[0],sky[-1],atol=1e-10,rtol=0)
    ccd_sky=np.asarray(jax.jit(sky_photocentre)(a['time']));theta=np.deg2rad(a['theta_deg'])
    vectors=np.column_stack([np.sin(theta),np.cos(theta)])
    projected=np.sum(ccd_sky*vectors,axis=1)
    direct=np.asarray(model.photocentre_al(a['time'],theta,pp,atm))
    np.testing.assert_allclose(projected,direct,atol=1e-12,rtol=0)
    constraints=[]
    for i,(time,observed,predicted,error) in enumerate(payload['astrometry']):
        ok=a['transit_index']==i;w=weights[i,ok]
        v=w@vectors[ok];r=w@ccd_sky[ok];norm=np.linalg.norm(v);assert norm>.99
        np.testing.assert_allclose(w@a['time'][ok],time,atol=1e-10,rtol=0)
        np.testing.assert_allclose(w@projected[ok],predicted,atol=1e-10,rtol=0)
        residual=observed-predicted;anchor=r+residual*v/norm**2;error_vector=error*v/norm**2
        constraints.append([time,*r,*v,*anchor,*(v/norm),residual,error,*error_vector])
    values=np.asarray(constraints);r,v,anchor=values[:,1:3],values[:,3:5],values[:,5:7]
    al_unit,error_vector=values[:,7:9],values[:,11:13]
    ac_unit=np.column_stack([-al_unit[:,1],al_unit[:,0]])
    recovered_residual=np.sum((anchor-r)*v,axis=1);recovered_error=np.sum(error_vector*v,axis=1)
    ac_offset=np.sum((anchor-r)*ac_unit,axis=1)
    np.testing.assert_allclose(recovered_residual,values[:,9],atol=1e-12,rtol=0)
    np.testing.assert_allclose(recovered_error,values[:,10],atol=1e-12,rtol=0)
    np.testing.assert_allclose(ac_offset,0,atol=1e-12,rtol=0)
    assert len(values)==77
    half_tick=.035*float(derived['photocenter_mas'])
    OUT.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(OUT/(STEM+'_display.npz'),**payload)
    np.savez_compressed(OUT/(STEM+'_sky_display.npz'),phase=phase,sky=sky,
        constraints=values,ac_unit=ac_unit,locus_half_length_mas=half_tick)
    np.savetxt(OUT/(STEM+'_sky.csv'),np.column_stack([phase,sky]),delimiter=',',
        header='phase_from_primary,photocentre_east_mas,photocentre_north_mas',comments='')
    np.savetxt(OUT/(STEM+'_sky_constraints.csv'),values,delimiter=',',comments='',
        header='time_btjd,model_east_mas,model_north_mas,weighted_scan_east,weighted_scan_north,locus_anchor_east_mas,locus_anchor_north_mas,al_unit_east,al_unit_north,al_residual_mas,al_error_mas,error_vector_east_mas,error_vector_north_mas')
    receipt=dict(target='TIC 382044802 / SLB6',run=str(run.relative_to(ROOT)),
        samples_sha256=analysis['samples_sha256'],input_manifest_sha256=summary['input_manifest_sha256'],
        analysis_sha256=sha(run/'analysis.json'),fit_source_sha256=summary['source_sha256'],
        preparation_source_sha256={name:sha(ROOT/name) for name in
            ['scripts/figures/slb6_secondary.py','scripts/figures/slb5_manuscript.py',
             'scripts/fitting/analyze_slb6_secondary.py','slb5_epochs/analyze.py']},
        style_reference_sha256=sha(ROOT/'scripts/figures/slb5_orbit_inset.py'),
        representative=p,negative_cosi_probability_at_representative=neg,conjunction_btjd=centers,
        posterior_band_draws=512,band_draws_per_chain=128,diagnostics=summary['diagnostics'],
        photometry_counts={kind:sum(e['kind']==kind for e in data['phot']) for kind in ['primary','secondary']},
        checks=dict(component_sum=True,dense_phot_loglike_difference=float(dense_phot-components['phot']),
            astrometry_conditional_mean_agreement=True),
        sky_inset=dict(signed_representative=pp,photocentre_semimajor_mas=float(derived['photocenter_mas']),
            construction='For model r and scan v: anchor=r+(observed_AL-model_AL)*v/(v.v), sigma_vector=error_AL*v/(v.v). AC positions are anchored to the model; these are not measured two-coordinate positions.',
            locus_half_length_mas=half_tick,locus_length_meaning='Illustrative, not an across-scan uncertainty.',
            geometry_checks=dict(transits=77,omitted_transits=0,
                orbit_closure_max_error_mas=float(np.max(abs(sky[0]-sky[-1]))),
                ccd_sky_to_al_max_error_mas=float(np.max(abs(projected-direct))),
                residual_recovery_max_error_mas=float(np.max(abs(recovered_residual-values[:,9]))),
                sigma_recovery_max_error_mas=float(np.max(abs(recovered_error-values[:,10]))),
                unmeasured_ac_offset_max_mas=float(np.max(abs(ac_offset))))),
        display='Four columns: primary, secondary, epoch AL, epoch RV, with residuals below. Conditional quadratic baselines removed; OU realization retained. Ten-minute points and model integration, twenty-minute display bins. Pointwise 68/95 percent model bands; AL bands also propagate conditional linear nuisance uncertainty. Equal-scale sky inset with east left, north up, barycentre cross and one-dimensional scan constraints.',
        figure_model='DA WD atmosphere, primary blackbody, extended SLB6 CO thick-H cooling relation. Same completed secondary-inclusive posterior.',
        cached_inputs_sha256={suffix:sha(OUT/(STEM+suffix)) for suffix in ['_display.npz','_sky_display.npz']})
    save(OUT/(STEM+'.json'),receipt)
    print('PREPARED',OUT,flush=True)


def plot():
    record=json.loads((OUT/(STEM+'.json')).read_text())
    for suffix,digest in record['cached_inputs_sha256'].items():
        assert sha(OUT/(STEM+suffix))==digest, 'Cached figure input changed'
    with np.load(OUT/(STEM+'_display.npz')) as a:
        d = {k:a[k].copy() for k in a.files}
    with np.load(OUT/(STEM+'_sky_display.npz')) as a:
        s = {k:a[k].copy() for k in a.files}
    dark, teal, cyan, gray = '#0f172a', '#075985', '#0891b2', '#64748b'
    plt.rcParams.update({'font.size':16, 'axes.spines.top':False, 'axes.spines.right':False,
        'figure.facecolor':'white', 'pdf.fonttype':42, 'savefig.dpi':220})
    fig, axes = plt.subplots(2, 4, figsize=(14.8, 6.2), sharex='col', layout='constrained',
        gridspec_kw={'height_ratios':[2.5, 1]})
    for col, kind in enumerate(['primary', 'secondary']):
        ax=axes[0,col];pts=d[kind+'_points'];bins=d[kind+'_bins'];grid=d[kind+'_grid'];bands=d[kind+'_bands']
        ax.scatter(pts[:,0],pts[:,1],s=3,color=gray,alpha=.13,rasterized=True)
        ax.fill_between(grid,bands[0],bands[4],color=cyan,alpha=.15)
        ax.fill_between(grid,bands[1],bands[3],color=cyan,alpha=.35)
        pieces=d[kind+'_components'];ax.plot(grid,d.get(kind+'_curve',pieces.sum(axis=0)),color=teal,lw=1.7,label='Combined model')
        if kind=='primary':
            ax.plot(grid,pieces[0],color='#d97706',lw=.8,label='Pulse (lensing)')
            ax.plot(grid,pieces[1],color='#be185d',lw=.8,label='Dip (WD transit)')
            ax.legend(frameon=False,fontsize=11.5,loc='upper left')
        ax.scatter(bins[:,0],bins[:,1],s=15,color=dark,zorder=5)
        ax.set(xlim=(-.32,.32),ylabel='TESS flux (ppm)',ylim=(-450,750) if col==0 else (-450,450))
        ax=axes[1,col];ax.scatter(pts[:,0],pts[:,2],s=3,color=gray,alpha=.13,rasterized=True)
        ax.scatter(bins[:,0],bins[:,2],s=15,color=dark,zorder=5)
        ax.set(ylim=(-450,450),xlabel='Days from conjunction',ylabel='Residual (ppm)')
    at,ay,am,ae=d['astrometry'].T;ax=axes[0,2];ab=d['astrometry_bands']
    ax.vlines(at,ab[0],ab[4],color=cyan,alpha=.25,lw=3.5)
    ax.vlines(at,ab[1],ab[3],color=cyan,alpha=.55,lw=2.5)
    ax.errorbar(at,ay,yerr=ae,fmt='.',color=dark,ms=4,elinewidth=.7)
    line,=ax.plot(at,am,ls='none',marker='_',ms=5,color=teal,mew=1.1)
    assert line.get_linestyle()=='None'
    low=min(np.min(ay-ae),np.min(ab[0]));high=max(np.max(ay+ae),np.max(ab[4]))
    bottom=low-.06*(high-low);top=bottom+(high-bottom)/.44
    ax.set(ylabel='Orbital AL (mas)',ylim=(bottom,top))
    inset=ax.inset_axes([.12,.59,.84,.39])
    r,anchor=s['constraints'][:,1:3],s['constraints'][:,5:7]
    error_vector=s['constraints'][:,11:13];half_tick=float(s['locus_half_length_mas'])
    locus=np.stack([anchor-half_tick*s['ac_unit'],anchor+half_tick*s['ac_unit']],axis=1)
    sigma=np.stack([anchor-error_vector,anchor+error_vector],axis=1)
    inset.add_collection(LineCollection(np.stack([r,anchor],axis=1),colors=gray,
        linewidths=.5,linestyles='dotted',alpha=.6,zorder=1))
    inset.add_collection(LineCollection(sigma,colors='#9ca3af',linewidths=.6,alpha=.8,zorder=2))
    inset.add_collection(LineCollection(locus,colors=dark,linewidths=.7,alpha=.8,zorder=3))
    inset.plot(s['sky'][:,0],s['sky'][:,1],color=teal,lw=.95,zorder=4)
    inset.scatter(r[:,0],r[:,1],s=3,color=teal,zorder=5)
    inset.plot(0,0,marker='+',color='.35',ms=5,mew=.8,zorder=6)
    limit=max(.4,np.ceil(np.max(abs(np.concatenate([locus,sigma])))*1.06/.05)*.05)
    inset.set(xlim=(limit,-limit),ylim=(-limit,limit),xticks=[-.3,0,.3],yticks=[-.3,0,.3])
    inset.set_aspect('equal',adjustable='box')
    inset.tick_params(labelsize=10,length=2,pad=1)
    inset.set_xlabel(r'$\Delta\alpha^\ast$ (mas)',fontsize=11,labelpad=1)
    inset.set_ylabel(r'$\Delta\delta$ (mas)',fontsize=11,labelpad=1)
    for spine in inset.spines.values():spine.set_visible(True);spine.set_linewidth(.5)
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
    axes[0,2].set_yticks(np.arange(np.ceil(bottom/.5)*.5,np.floor(top/.5)*.5+.25,.5))
    for ax in axes[1]:ax.xaxis.set_major_locator(MaxNLocator(4))
    assert not any(ax.get_title() for ax in [*axes.flat,inset]) and fig._suptitle is None
    assert inset.get_aspect()==1.0 and inset.xaxis_inverted()
    fig.canvas.draw()
    # Include the inset labels, not just its plotting rectangle, in the overlap check.
    box=inset.get_tightbbox(fig.canvas.get_renderer())
    highest_pixel=axes[0,2].transData.transform([at[0],high])[1]
    assert box.y0>highest_pixel+5, (box.y0,highest_pixel)
    for ext in ['png','pdf']:fig.savefig(OUT/(STEM+'.'+ext))
    plt.close(fig)
    receipt=json.loads((OUT/(STEM+'.json')).read_text())
    receipt.update(render_source_sha256=sha(__file__),panel_order=['pulse','secondary','astrometry','rv'],no_titles=True,
        original_display_sha256=sha(OUT/(STEM+'_display.npz')),
        outputs_sha256={p.name:sha(p) for p in sorted(OUT.glob(STEM+'*')) if p.suffix!='.json'})
    receipt['sky_inset']['layout_checks']=dict(equal_angular_scales=True,east_left_north_up=True,
        no_titles=True,unconnected_AL_predictions=True,all_data_and_intervals_below_inset=True,
        clearance_pixels=float(box.y0-highest_pixel))
    save(OUT/(STEM+'.json'),receipt)
    print('PLOTTED',OUT/(STEM+'.pdf'),flush=True)


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=RUN)
    parser.add_argument('--outdir',type=Path,default=OUT)
    parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    OUT=args.outdir.resolve()
    if not args.plot_only:prepare(args.run.resolve())
    plot()


if __name__=='__main__':main()
