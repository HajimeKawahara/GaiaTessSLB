"""Build the three panels of the TIC 52869343 counterpart to Figure 1."""
from datetime import datetime
from pathlib import Path
import hashlib, json, sys
import numpy as np
from scipy.ndimage import map_coordinates
from astropy.coordinates import SkyCoord
from astropy import units as u
from astropy.io import fits
from astropy.time import Time
from astropy.visualization import AsinhStretch, ImageNormalize
from astropy.wcs import WCS
from scripts.pixels.inspect_382044802_event_centroids import sector_styles
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from centroid import source, gaia, save, D

def mosaic(folder, limit):
    atlas=Path(__file__).parent/'atlas'
    receipt=json.loads((atlas/'retrieval.json').read_text())
    records=receipt['records']
    dates=[datetime.strptime(r['metadata']['ut_date']+' '+r['metadata']['ut'],'%y%m%d %H:%M:%S.%f') for r in records]
    epoch=Time(Time(dates,scale='utc').jd.mean(),format='jd',scale='utc')
    assert float(gaia['ref_epoch'])==2017.5
    origin=SkyCoord(*source(epoch.jyear),unit='deg')
    grid=np.arange(-169.5,170.)
    east,north=np.meshgrid(grid,grid)
    sky=origin.spherical_offsets_by(east*u.arcsec,north*u.arcsec)
    zero=np.mean([r['metadata']['magzp'] for r in records])
    values=[]; checks=[]
    for r in records:
        path=atlas/r['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        image,h=fits.getdata(path,header=True)
        assert h['FILTER'].strip().lower()=='j' and str(h['UT_DATE'])=='990124'
        wcs=WCS(h)
        x,y=wcs.world_to_pixel(sky)
        adjusted=(image.astype(float)-h['SKYVAL'])*10**(.4*(zero-h['MAGZP']))
        values.append(map_coordinates(adjusted,[y,x],order=1,mode='constant',cval=np.nan))
        checks.append(np.max(wcs.pixel_to_world(x[::15,::15],y[::15,::15]).separation(sky[::15,::15]).arcsec))
    n=np.isfinite(values).sum(axis=0)
    field=np.divide(np.nansum(values,axis=0),n,out=np.full(n.shape,np.nan),where=n>0)
    inside=np.maximum(abs(east),abs(north))<=limit
    assert n[inside].min()>0 and max(checks)<1e-4
    near=np.hypot(east,north)<5
    y,x=np.unravel_index(np.nanargmax(np.where(near,field,np.nan)),n.shape)
    assert np.hypot(east[y,x],north[y,x])<2
    norm=ImageNormalize(vmin=-1.,vmax=np.percentile(field[inside],99.9),stretch=AsinhStretch(.02))
    meta=dict(**receipt,acquisition_date_utc=epoch.isot,image_center_ra_deg=origin.ra.deg,
        image_center_dec_deg=origin.dec.deg,gaia_reference_epoch=float(gaia['ref_epoch']),
        pmra_mas_per_year=float(gaia['pmra']),pmdec_mas_per_year=float(gaia['pmdec']),
        central_peak_east_north_arcsec=[east[y,x],north[y,x]],maximum_wcs_roundtrip_error_arcsec=max(checks),
        grid_pixel_arcsec=1,display_half_width_arcsec=limit,central_box_width_arcsec=70,tess_pixel_arcsec=21,
        displayed_coverage_fraction=np.mean(n[inside]>0),reference_magzp=zero,display_vmin=norm.vmin,
        display_vmax=norm.vmax,asinh_a=.02,orientation='North up and east right.',
        processing='Subtract SKYVAL, match MAGZP, reproject by bilinear interpolation and average covered pixels. No registration shift.')
    print('field',limit,meta['central_peak_east_north_arcsec'],max(checks))
    save(folder/'field.json',meta)
    np.savez_compressed(folder/'field.npz',offset_arcsec=grid,mosaic=field,coverage=n)
    return field,norm,epoch.isot[:10]

def controls(folder,rows,obs):
    # Repeat the distinct-window and phase-dependent thinning checks of the SLB6 tail review.
    threshold=np.linalg.norm(obs,axis=1).max()
    pools={r['sector']:{} for r in rows}
    for r in rows:
        for m in r['mocks']:
            bank=pools[r['sector']]
            k=m['center_btjd']
            if k in bank:np.testing.assert_allclose(bank[k],m['offset_arcsec'],rtol=0,atol=1e-8)
            bank[k]=m['offset_arcsec']
    def evaluate(shift=None):
        trials=hits=0
        rates={}
        for s,bank in pools.items():
            last=-np.inf if shift is None else min(bank)+shift-3*D
            kept=[]
            for t in sorted(bank):
                if shift is None or t-last>=3*D-1e-10:
                    kept.append(bank[t])
                    last=t
            k=np.sum(np.linalg.norm(kept,axis=1)>=threshold)
            rates[s]=k/len(kept)
            trials+=len(kept)
            hits+=k
        return dict(start_days=shift,trials=trials,hits=hits,at_least_one=1-np.prod([1-rates[r['sector']] for r in rows]))
    seed=52869343
    rng=np.random.default_rng(seed)
    means=np.mean([rng.choice([m['offset_arcsec'] for m in r['mocks']],size=50000) for r in rows],axis=0)
    radius=np.linalg.norm(means,axis=1)
    save(folder/'tails.json',dict(distinct=evaluate(),nonoverlap=[evaluate(s) for s in np.linspace(0,3*D,21,endpoint=False)],
        resampling_seed=seed,replicates=len(means),observed_mean_radius_arcsec=np.linalg.norm(obs.mean(0)),
        control_mean_radius_50_95_arcsec=np.quantile(radius,[.5,.95]),
        mean_tail=np.mean(radius>=np.linalg.norm(obs.mean(0))),
        caveat='One draw per event from its own 67 injections. Reused real pixels and common systematics limit independence. Localization diagnostic only.'))

def main(folder):
    rows=json.loads((folder/'events.json').read_text())
    obs=np.array([r['offset_arcsec'] for r in rows])
    mocks=np.array([[m['offset_arcsec'] for m in r['mocks']] for r in rows])
    assert mocks.shape==(12,67,2)
    controls(folder,rows,obs)
    limit=155.
    assert np.max(abs(np.vstack([obs,mocks.reshape(-1,2)])))<limit
    field,norm,date=mosaic(folder,limit)
    styles=sector_styles(set(r['sector'] for r in rows))
    plt.rcParams.update({'pdf.fonttype':42,'font.size':12})
    fig,axes=plt.subplots(1,3,figsize=(13.2,4.75))
    ax=axes[0]
    ax.imshow(field,origin='lower',extent=(-170,170,-170,170),cmap='gray_r',norm=norm,interpolation='nearest',rasterized=True)
    ax.scatter(0,0,marker='+',s=100,linewidth=1.3,color='#D55E00')
    start,height=-limit+18,-limit+22
    halo=[patheffects.withStroke(linewidth=2.2,foreground='white',alpha=.8)]
    ax.plot([start,start+21],[height]*2,color='k',lw=2,path_effects=[patheffects.withStroke(linewidth=4,foreground='white',alpha=.7)])
    ax.vlines([start,start+21],height-3,height+3,color='k',lw=1.2)
    ax.text(start,height+9,'1 TESS pixel (~21 arcsec)',fontsize=10,va='bottom',path_effects=halo)
    for ax,color in zip(axes,['#0072B2','.4']):
        ax.add_patch(Rectangle((-35,-35),70,70,fill=False,linestyle='--',linewidth=.9,edgecolor=color))
    for ax in axes[1:]:
        ax.axhline(0,color='.6',lw=.7)
        ax.axvline(0,color='.6',lw=.7)
        for r,m,p in zip(rows,mocks,obs):
            style=styles[r['sector']]
            ax.scatter(*m.T,s=12,alpha=.18,linewidths=0,**style)
            ax.scatter(*p,s=70,edgecolor='k',linewidth=.6,zorder=4,**style)
            if ax==axes[1] and np.linalg.norm(p)>35:
                dx,dy={0:(-7,-6),1:(-2,-13),2:(0,-14),45:(-4,22),133:(0,9),174:(0,9)}[r['cycle']]
                ax.annotate(f"S{r['sector']} (n={r['cycle']})",p,xytext=(dx,dy),ha='right' if r['cycle'] in (0,45) else 'center',
                    textcoords='offset points',fontsize=8,zorder=6,path_effects=halo,
                    arrowprops=dict(arrowstyle='-',color='.25',lw=.6,shrinkB=4) if dy>15 else None)
        ax.scatter(*obs.mean(axis=0),marker='+',s=170,linewidth=2,color='purple',zorder=5)
    for ax,b,title in zip(axes,[limit,limit,35],[f'2MASS J ({date})','All offsets','Central view']):
        ax.set(xlim=(-b,b),ylim=(-b,b),aspect='equal',title=title,xlabel='East offset (arcsec)',ylabel='North offset (arcsec)')
    handles=[Line2D([],[],**style,markeredgecolor='k',markersize=7,markeredgewidth=.6,linestyle='none',label=f'S{s}') for s,style in styles.items()]
    fig.legend(handles=handles,loc='lower center',ncol=8,frameon=False,fontsize=11,bbox_to_anchor=(.5,.018),columnspacing=1.5)
    fig.subplots_adjust(left=.055,right=.99,bottom=.24,top=.975,wspace=.28)
    stem=folder/'tic52869343_centroid_offsets'
    fig.savefig(stem.with_suffix('.pdf'),dpi=200,bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(stem.with_suffix('.png'),dpi=200,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main(Path(sys.argv[1]))
