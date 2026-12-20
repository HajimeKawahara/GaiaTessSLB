"""Render the TIC 52869343 block using the SLB6 Figure 2 plot and target-specific axis ranges."""
import sys
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator

STEM='tic52869343_joint_fit_orbit_inset'
from scripts.figures.slb6_secondary import sha,save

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
    limits={}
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
        ax.set(xlim=(-.32,.32),ylabel='TESS flux (ppm)',ylim=(-1800,2700) if col==0 else (-1800,1800))
        ax=axes[1,col];ax.scatter(pts[:,0],pts[:,2],s=3,color=gray,alpha=.13,rasterized=True)
        ax.scatter(bins[:,0],bins[:,2],s=15,color=dark,zorder=5)
        ax.set(ylim=(-1800,1800),xlabel='Days from conjunction',ylabel='Residual (ppm)')
        for row,tag in enumerate(['flux','residual']):
            xmin,xmax=axes[row,col].get_xlim()
            low,high=axes[row,col].get_ylim()
            used=(pts[:,0]>=xmin)&(pts[:,0]<=xmax)
            visible=bins[(bins[:,0]>=xmin)&(bins[:,0]<=xmax),row+1]
            # Keep every displayed bin when the representative epoch shifts a bin edge.
            if visible.min()<=low or visible.max()>=high:
                bound=100*np.ceil(1.05*np.max(abs(visible))/100)
                low,high=axes[row,col].set_ylim(min(low,-bound),max(high,bound))
            assert visible.min()>low and visible.max()<high
            limits[kind+'_'+tag]=dict(x_days=[xmin,xmax],y_ppm=[low,high],in_time_range=int(used.sum()),bins=len(visible),
                outside_vertical_range=int(np.sum((pts[used,row+1]<low)|(pts[used,row+1]>high))))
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
    limit=max(.30,np.ceil(np.max(abs(np.concatenate([locus,sigma])))*1.06/.025)*.025)
    inset.set(xlim=(limit,-limit),ylim=(-limit,limit),xticks=[-.2,0,.2],yticks=[-.2,0,.2])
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
    axes[0,2].set_yticks(np.arange(np.ceil(bottom/.25)*.25,np.floor(top/.25)*.25+.125,.25))
    for ax in axes[1]:ax.xaxis.set_major_locator(MaxNLocator(4))
    assert not any(ax.get_title() for ax in [*axes.flat,inset]) and fig._suptitle is None
    assert inset.get_aspect()==1.0 and inset.xaxis_inverted()
    fig.canvas.draw()
    # Include the inset labels, not just its plotting rectangle, in the overlap check.
    box=inset.get_tightbbox(fig.canvas.get_renderer())
    highest_pixel=axes[0,2].transData.transform([at[0],high])[1]
    assert box.y0>highest_pixel+5, (box.y0,highest_pixel)
    if record['run']=='pilot':
        axes[0,3].text(.03,.965,'Pilot fit',transform=axes[0,3].transAxes,va='top',ha='left',color='#9a3412',fontsize=14,weight='bold')
    fig.savefig(OUT/(STEM+'.png'))
    fig.savefig(OUT/(STEM+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    receipt=json.loads((OUT/(STEM+'.json')).read_text())
    receipt.update(render_source_sha256=sha(__file__),photometric_limits=limits,panel_order=['pulse','secondary','astrometry','rv'],no_titles=True,
        original_display_sha256=sha(OUT/(STEM+'_display.npz')),
        outputs_sha256={p.name:sha(p) for p in sorted(OUT.glob(STEM+'*')) if p.suffix!='.json'})
    receipt['sky_inset']['layout_checks']=dict(equal_angular_scales=True,east_left_north_up=True,
        no_titles=True,unconnected_AL_predictions=True,all_data_and_intervals_below_inset=True,
        clearance_pixels=float(box.y0-highest_pixel))
    save(OUT/(STEM+'.json'),receipt)
    print('PLOTTED',OUT/(STEM+'.pdf'),flush=True)


if __name__=='__main__':
    OUT=Path(sys.argv[1])
    plot()
