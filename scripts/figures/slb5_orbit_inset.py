"""Add the Figure 2 sky-orbit convention to the cached SLB5 four-panel figure.

All existing photometry, RV, AL data, model curves and intervals are reused.
The new inset shows one-dimensional Gaia constraints, not measured 2D points.
No likelihood or posterior is changed.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
from slb5_epochs.data import ROOT, OUT as FIT, load_data, save, sha
from slb5_epochs import model
from scripts.common.source_layout import verify_sources

BASE = ROOT/'results/doc_slb6_slb5_20261208'
OUT = ROOT/'results/doc_slb6_slb5_orbit_inset_20261208'
STEM = 'tic272090787_joint_fit_pulsedip_epochs'


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((BASE/(STEM+'.json')).read_text())
    summary = json.loads((FIT/'full_DA/nuts_gpu_summary.json').read_text())
    assert summary['status'] == 'complete'
    verify_sources(summary['source_sha256'])
    assert sha(FIT/'full_DA/nuts_gpu_samples.npz') == old['samples_sha256']
    assert sha(BASE/(STEM+'_display.npz')) == old['outputs_sha256'][STEM+'_display.npz']
    with np.load(BASE/(STEM+'_display.npz')) as archive:
        existing = {k:archive[k].copy() for k in archive.files}
    data = load_data(full=True, write=False)
    p = dict(old['representative'])
    p['cosi'] *= -1 if old['negative_cosi_probability_at_representative'] > .5 else 1
    derived = model.derived(p, 'DA')

    def sky_photocentre(time):
        one, two = model.positions(time, p, derived, 'DA')
        center = ((1-derived['beta_g'])*one + derived['beta_g']*two)*p['parallax']
        return center[..., jnp.array([1, 0])]  # East, North in mas

    phase = np.linspace(0, 1, 1201)
    sky = np.asarray(jax.jit(sky_photocentre)(old['conjunction_btjd']['primary']+phase*p['period']))
    np.testing.assert_allclose(sky[0], sky[-1], atol=1e-10, rtol=0)
    ast = data['ast']; theta = np.deg2rad(ast['theta_deg'])
    ccd_sky = np.asarray(jax.jit(sky_photocentre)(ast['time']))
    vectors = np.column_stack([np.sin(theta), np.cos(theta)])
    projected = np.sum(ccd_sky*vectors, axis=1)
    direct = np.asarray(model.photocentre_al(ast['time'], theta, p, 'DA'))
    np.testing.assert_allclose(projected, direct, atol=1e-12, rtol=0)
    rows = []
    for i, (time, observed, predicted, error) in enumerate(existing['astrometry']):
        selected = ast['transit_index'] == i
        weights = 1/(ast['error'][selected]**2+np.exp(2*p['log_astrom_white']))
        v = np.average(vectors[selected], weights=weights, axis=0)
        r = np.average(ccd_sky[selected], weights=weights, axis=0)
        norm = np.linalg.norm(v)
        assert norm > .99
        np.testing.assert_allclose(np.average(ast['time'][selected], weights=weights), time, atol=1e-10, rtol=0)
        np.testing.assert_allclose(np.average(projected[selected], weights=weights), predicted, atol=1e-10, rtol=0)
        residual = observed-predicted
        anchor = r+residual*v/norm**2
        error_vector = error*v/norm**2
        unit = v/norm
        rows.append([time, *r, *v, *anchor, *unit, residual, error, *error_vector])
    values = np.asarray(rows)
    r, v, anchor = values[:, 1:3], values[:, 3:5], values[:, 5:7]
    al_unit, error_vector = values[:, 7:9], values[:, 11:13]
    ac_unit = np.column_stack([-al_unit[:, 1], al_unit[:, 0]])
    recovered_residual = np.sum((anchor-r)*v, axis=1)
    recovered_error = np.sum(error_vector*v, axis=1)
    ac_offset = np.sum((anchor-r)*ac_unit, axis=1)
    np.testing.assert_allclose(recovered_residual, values[:, 9], atol=1e-12, rtol=0)
    np.testing.assert_allclose(recovered_error, values[:, 10], atol=1e-12, rtol=0)
    np.testing.assert_allclose(ac_offset, 0, atol=1e-12, rtol=0)
    assert len(values) == 74
    half_tick = .035*float(derived['photocenter_mas'])
    np.savez_compressed(OUT/(STEM+'_sky_display.npz'), phase=phase, sky=sky,
        constraints=values, ac_unit=ac_unit, locus_half_length_mas=half_tick)
    np.savetxt(OUT/(STEM+'_sky.csv'), np.column_stack([phase, sky]), delimiter=',',
        header='phase_from_primary,photocentre_east_mas,photocentre_north_mas', comments='')
    np.savetxt(OUT/(STEM+'_sky_constraints.csv'), values, delimiter=',', comments='',
        header='time_btjd,model_east_mas,model_north_mas,weighted_scan_east,weighted_scan_north,locus_anchor_east_mas,locus_anchor_north_mas,al_unit_east,al_unit_north,al_residual_mas,al_error_mas,error_vector_east_mas,error_vector_north_mas')
    receipt = dict(old)
    receipt['previous_figure_record_sha256'] = sha(BASE/(STEM+'.json'))
    receipt['inset_preparation_source_sha256'] = sha(__file__)
    receipt['sky_inset'] = dict(
        convention='Figure 2: equal East/North scales, east left and north up, photocentre orbit and barycentre cross. Short black segments are AC loci of one-dimensional AL data. Gray bars are +/-1 sigma along scan; dotted links are AL residuals. Unmeasured AC positions are anchored to the same representative model, not independent 2D observations.',
        signed_representative=p, inclination_deg=float(np.degrees(np.arccos(p['cosi']))),
        photocentre_semimajor_mas=float(derived['photocenter_mas']),
        construction='For weighted model position r and scan vector v, anchor=r+(observed_AL-model_AL)*v/(v.v), sigma_vector=error_AL*v/(v.v).',
        locus_half_length_mas=half_tick, locus_length_meaning='Illustrative, not an across-scan uncertainty.',
        geometry_checks=dict(transits=74, omitted_transits=0,
            orbit_closure_max_error_mas=float(np.max(abs(sky[0]-sky[-1]))),
            ccd_sky_to_al_max_error_mas=float(np.max(abs(projected-direct))),
            residual_recovery_max_error_mas=float(np.max(abs(recovered_residual-values[:, 9]))),
            sigma_recovery_max_error_mas=float(np.max(abs(recovered_error-values[:, 10]))),
            unmeasured_ac_offset_max_mas=float(np.max(abs(ac_offset)))))
    receipt['display'] += ' The astrometry panel includes an equal-scale sky-orbit inset in reserved space above all measurements and posterior intervals.'
    save(OUT/(STEM+'.json'), receipt)
    print('PREPARED', receipt['sky_inset']['geometry_checks'], flush=True)


def plot():
    record=json.loads((OUT/(STEM+'.json')).read_text())
    for suffix,digest in record.get('cached_inputs_sha256',{}).items():
        assert sha(OUT/(STEM+suffix))==digest, 'Cached figure input changed'
    with np.load(BASE/(STEM+'_display.npz')) as a:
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
    limit=np.ceil(np.max(abs(np.concatenate([locus,sigma])))*1.06/.1)*.1
    inset.set(xlim=(limit,-limit),ylim=(-limit,limit),xticks=[-1,0,1],yticks=[-1,0,1])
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
    axes[0,2].set_yticks(np.arange(np.ceil(bottom),np.floor(top)+1))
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
        original_display_sha256=sha(BASE/(STEM+'_display.npz')),
        outputs_sha256={p.name:sha(p) for p in sorted(OUT.glob(STEM+'*')) if p.suffix!='.json'})
    receipt['sky_inset']['layout_checks']=dict(equal_angular_scales=True,east_left_north_up=True,
        no_titles=True,unconnected_AL_predictions=True,all_data_and_intervals_below_inset=True,
        clearance_pixels=float(box.y0-highest_pixel))
    save(OUT/(STEM+'.json'),receipt)
    print('PLOTTED',OUT/(STEM+'.pdf'),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    if not args.plot_only:prepare()
    plot()
