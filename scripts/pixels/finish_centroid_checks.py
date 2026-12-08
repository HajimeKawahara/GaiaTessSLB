"""Audit optimizer flags and generate the final centroid comparison figures."""
import json
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u
from scripts.pixels.inspect_prf_centroids import (ROOT,RAW,BASE,OUT,PRFROOT,TESS_PRF,Fitter,windows,difference,
                                   DURATION,template,box,dump,plot_event,summarize,plt)


def polish(r):
    bad=[m for m in r['mocks'] if not m['success']]
    if not bad:return r
    backup=OUT/'optimizer_checks'/(r['event_id']+'_before_mock_polish.json')
    if not backup.exists():dump(backup,r)
    with fits.open(ROOT/r['path']) as h:
        d=h[1].data;head=h[1].header
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
        t=d['TIME'][good].astype(float);cube=d['FLUX'][good].astype(float);noise=np.nanmedian(d['FLUX_ERR'][good],axis=0)
        col=head['1CRV4P']+r['catalogue_pixel'][0];row=head['2CRV4P']+r['catalogue_pixel'][1]
    prf=TESS_PRF(r['camera'],r['ccd'],r['sector'],col,row,localdatadir=str(PRFROOT));fitter=Fitter(prf,noise)
    yy,xx=np.indices((9,9));outer=np.hypot(xx-r['catalogue_pixel'][0],yy-r['catalogue_pixel'][1])>3.5
    cube-=np.median(cube[:,outer],axis=1)[:,None,None]
    ref=np.array(r['reference_pixel']);source=prf.locate(*ref,(9,9));cadence=r['cadence_days'];sign=1 if r['kind']=='primary' else -1
    with np.load(OUT/(r['event_id']+'.npz')) as z:arrays=dict(z)
    J=arrays['sky_matrix'];max_change=0.
    for m in bad:
        c=m['center_btjd'];masks=windows(t,c,DURATION,cadence)
        shape=template(t,c,DURATION) if sign>0 else box(t,c,DURATION,cadence)
        signal=shape[masks[0]].mean()-.5*(shape[masks[1]].mean()+shape[masks[2]].mean())
        data=sign*difference(cube,masks)+r['mock_amplitude_ppm']*1e-6*r['reference_flux']*signal*source
        f=fitter.fit(data,ref);assert f['success'],(r['event_id'],c)
        delta=f['xy']-ref;sky=J@delta;max_change=max(max_change,float(np.hypot(delta[0]-m['dx_pixel'],delta[1]-m['dy_pixel'])))
        m.update(dx_pixel=float(delta[0]),dy_pixel=float(delta[1]),east_arcsec=float(sky[0]),north_arcsec=float(sky[1]),
                 amplitude=f['amplitude'],boundary=f['boundary'],success=f['success'])
    offsets=np.array([[m['east_arcsec'],m['north_arcsec']] for m in r['mocks']]);mid=np.median(offsets,axis=0)
    rad=np.linalg.norm(offsets-mid,axis=1);obs=float(np.linalg.norm(np.array(r['offset_arcsec'])-mid))
    r.update(mock_median_offset_arcsec=mid.tolist(),mock_offset_std_arcsec=np.std(offsets,axis=0,ddof=1).tolist(),
             mock_radial_95_arcsec=float(np.quantile(rad,.95)),observed_radius_from_mock_median_arcsec=obs,
             empirical_radial_tail_fraction=float((1+(rad>=obs).sum())/(len(rad)+1)),
             mock_boundary_fraction=float(np.mean([m['boundary'] for m in r['mocks']])),
             optimizer_polish=dict(mock_count=len(bad),maximum_position_change_pixels=max_change))
    arrays['mock_offsets']=offsets;np.savez_compressed(OUT/(r['event_id']+'.npz'),**arrays)
    dump(OUT/(r['event_id']+'.json'),r);plot_event(r)
    print('POLISHED',r['event_id'],len(bad),max_change,flush=True)
    return r


def figures(rows, field_record=None):
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for ax,kind in zip(axes,['primary','secondary']):
        subset=[r for r in rows if r['kind']==kind];colors=plt.cm.tab10(np.linspace(0,1,len(subset)))
        for r,color in zip(subset,colors):
            xy=np.array([[m['east_arcsec'],m['north_arcsec']] for m in r['mocks']]);ax.scatter(xy[:,0],xy[:,1],s=10,alpha=.2,color=color)
            ax.scatter(*r['offset_arcsec'],marker='^',s=75,color=color,edgecolor='k',lw=.4,label=f"S{r['sector']}"+(' *' if r['fit_boundary'] else ''))
        if kind=='primary':ax.scatter(*np.mean([r['offset_arcsec'] for r in subset],axis=0),marker='+',s=170,lw=2,color='purple',label='Observed mean')
        ax.axhline(0,color='.6',lw=.7);ax.axvline(0,color='.6',lw=.7)
        ax.set(xlim=(-35,35),ylim=(-35,35),xlabel='East from sector-mean centroid (arcsec)',ylabel='North from sector-mean centroid (arcsec)',title=kind.capitalize());ax.set_aspect('equal');ax.legend(fontsize=8,ncols=2)
    fig.suptitle('Centroid comparison: central view; * = boundary solution outside this view\nTriangles: observations. Dots: 67 on-reference artificial signals per sector.')
    fig.savefig(OUT/'centroid_offsets_zoom.png',dpi=160);plt.close(fig)
    if field_record is None:
        catalog=json.loads((RAW/'mast/tic_centroid_field_5213080743808714112.json').read_text())['data']
        neighbours=[]
        origin=SkyCoord(115.74719130977996*u.deg,-77.18863482450332*u.deg)
        for r in catalog:
            if r['Tmag'] is None or r['Tmag']>=16:continue
            # TIC coordinates are J2000. Propagate to the catalogue/WCS comparison epoch.
            ra=r['ra']+(r['pmRA'] or 0)*17.5/(3.6e6*np.cos(np.deg2rad(r['dec'])))
            dec=r['dec']+(r['pmDEC'] or 0)*17.5/3.6e6
            east,north=origin.spherical_offsets_to(SkyCoord(ra*u.deg,dec*u.deg))
            neighbours.append(dict(tic_id=str(r['ID']),gaia_source_id=str(r['GAIA']),Tmag=r['Tmag'],
                                   east_arcsec=east.arcsec,north_arcsec=north.arcsec,separation_arcsec=float(np.hypot(east.arcsec,north.arcsec))))
        dump(OUT/'field_stars.json',dict(epoch_jyear=2017.5,stars=neighbours,note='TIC proper motions propagated linearly; missing proper motions treated as zero. Absolute PRF/WCS systematics are not calibrated.'))
    else:
        neighbours=field_record['stars']
        dump(OUT/'field_stars.json',field_record)
    fig,axes=plt.subplots(1,2,figsize=(11,5),layout='constrained')
    for ax,kind in zip(axes,['primary','secondary']):
        for r in [r for r in rows if r['kind']==kind]:
            with np.load(OUT/(r['event_id']+'.npz')) as z:J=z['sky_matrix']
            xy=J@(np.array(r['difference_pixel'])-r['catalogue_pixel'])
            ax.scatter(*xy,marker='^',s=45,label=f"S{r['sector']}"+(' *' if r['fit_boundary'] else ''))
        for n in neighbours:
            if abs(n['east_arcsec'])<40 and abs(n['north_arcsec'])<40:
                ax.scatter(n['east_arcsec'],n['north_arcsec'],s=130,marker='*',facecolor='none',edgecolor='k')
                ax.annotate('TIC '+n['tic_id']+'\nT='+str(round(n['Tmag'],2)),(n['east_arcsec'],n['north_arcsec']),xytext=(5,5),textcoords='offset points',fontsize=8)
        ax.axhline(0,color='.8',lw=.7);ax.axvline(0,color='.8',lw=.7);ax.set(xlim=(-35,40),ylim=(-35,40),xlabel='East from Gaia position (arcsec)',ylabel='North from Gaia position (arcsec)',title=kind.capitalize());ax.set_aspect('equal');ax.legend(fontsize=8,ncols=2,loc='lower left')
    fig.suptitle('Catalogue comparison: absolute positions include uncalibrated PRF/WCS systematics\nBoundary solutions are not physical source identifications.')
    fig.savefig(OUT/'field_centroids.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(5,4,figsize=(12,15),layout='constrained')
    for ax,r in zip(axes.flat,rows):
        with np.load(OUT/(r['event_id']+'.npz')) as z:im=z['difference'];ref=z['reference_pixel'];dif=z['difference_pixel']
        limit=max(1.,np.nanpercentile(abs(im),98));ax.imshow(im,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.plot(*ref,'+',color='lime',ms=10,mew=2);ax.plot(*dif,'kx',ms=8,mew=2)
        ax.set_title(f"{r['kind']} S{r['sector']} / {r['offset_radius_pixel']:.2f} pix\nReduced chi2={r['difference_reduced_chi2']:.1f}",fontsize=9)
    for ax in list(axes.flat)[len(rows):]:ax.axis('off')
    fig.suptitle('Signed difference images: positive = pulse brightening or eclipse fading\nGreen +: sector-mean PRF centroid. Black x: difference-image PRF centroid.')
    fig.savefig(OUT/'difference_montage.png',dpi=140);plt.close(fig)


def main():
    rows=[polish(json.loads(f.read_text())) for f in sorted(OUT.glob('*_s[0-9][0-9][0-9][0-9].json'))]
    assert len(rows)==17 and sum(len(r['mocks']) for r in rows)==1139
    assert all(r['fit_success'] and all(m['success'] for m in r['mocks']) for r in rows)
    summarize(rows);figures(rows)
    v=json.loads((OUT/'validation.json').read_text());v.update(events=17,mocks=1139,optimizer_failures=0,boundary_events=[r['event_id'] for r in rows if r['fit_boundary']])
    dump(OUT/'validation.json',v)

if __name__=='__main__':main()
