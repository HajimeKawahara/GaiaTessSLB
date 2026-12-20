"""Figure 1 event test using the manuscript fitter, window cuts and injection law."""
from pathlib import Path
from zipfile import ZipFile
import csv,json,sys
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scripts.pixels.inspect_prf_centroids import Fitter,windows,difference,sky_matrix
from scripts.pixels.inspect_382044802_pixels import get_prf,NMOCK
from scripts.pixels.analyze_382044802_centroid_tails import counts
from scripts.common.pulse_search import template

sectors=[6,7,33,34,87,108,109,110]
gaia=next(csv.DictReader(open('raw/gaia_source.csv')))
assert gaia['source_id']=='5583084926455785728'
trigger=json.loads(Path('search.json').read_text())['periodic']['8']
P,T,D,A=[trigger[k] for k in ('period_days','center_btjd','duration_days','amplitude_ppm')]

def source(year):
    ra,dec=[float(gaia[k]) for k in ('ra','dec')]
    y=(year-2017.5)/3600000
    return ra+y*float(gaia['pmra'])/np.cos(np.deg2rad(dec)),dec+y*float(gaia['pmdec'])

def sector(s):
    with ZipFile(f'raw/s{s}.zip') as z,z.open(z.namelist()[0]) as stream,fits.open(stream) as h:
        data=h[1].data
        hdr=h[1].header
        assert hdr['SECTOR']==s and data['FLUX'].shape[1:]==(15,15)
        wcs=WCS(h[2].header)
        cad=hdr['TIMEDEL']
        cube=data['FLUX'][:,3:12,3:12]
        error=data['FLUX_ERR'][:,3:12,3:12]
        ok=(data['QUALITY']==0)&np.isfinite(data['TIME'])
        ok&=(np.isfinite(cube)&np.isfinite(error)&(error>0)).all((1,2))
        t=data['TIME'][ok].astype(float)
        y=cube[ok].astype(float)
        noise=np.median(error[ok],axis=0).astype(float)
    ra,dec=source(Time(2457000+np.median(t),format='jd',scale='tdb').jyear)
    xy=np.asarray(wcs.world_to_pixel_values(ra,dec))
    prf,refs,_=get_prf(hdr['CAMERA'],hdr['CCD'],s,hdr['1CRV4P']+xy[0],hdr['2CRV4P']+xy[1])
    xy-=3
    yy,xx=np.indices((9,9))
    y-=np.median(y[:,np.hypot(xx-xy[0],yy-xy[1])>3.5],axis=1)[:,None,None]
    phase=(t-T+P/2)%P-P/2
    reference=y[abs(phase)>D].mean(0)
    fitter=Fitter(prf,noise)
    ref=fitter.fit(reference,xy)
    assert ref['success'] and not ref['boundary']
    J=sky_matrix(wcs,ref['xy']+3)
    src=prf.locate(*ref['xy'],(9,9))
    pos=ref['xy']+[.55,-.35]
    test=fitter.fit(2*prf.locate(*pos,(9,9)),ref['xy'])
    recovery=np.linalg.norm(J@(test['xy']-pos))
    assert test['success'] and recovery<.02
    valid=np.array([u for u in t[::max(1,int(.05/cad))] if abs((u-T+P/2)%P-P/2)>3*D and windows(t,u,D,cad)])
    rows=[]; excluded=[]
    for j in range(int(np.ceil((t[0]-T-D/2)/P)),1+int(np.floor((t[-1]-T+D/2)/P))):
        center=T+j*P
        identifier=f'primary_s{s:04d}_n{j:03d}'
        masks=windows(t,center,D,cad)
        if masks is None:
            excluded.append(dict(sector=s,cycle=j,center_btjd=center,reason='Incomplete pulse or adjacent windows.'))
            continue
        image=difference(y,masks)
        fit=fitter.fit(image,ref['xy'])
        offset=J@(fit['xy']-ref['xy'])
        noise_factor=np.sqrt(sum(w/m.sum() for w,m in zip([1,.25,.25],masks)))
        mocks=[];images=[]
        for c in np.random.default_rng(52869343+1000*s+j).choice(valid,NMOCK,replace=False):
            m=windows(t,c,D,cad)
            response=difference(template(t,c,D),m)
            injected=difference(y,m)+A*1e-6*ref['amplitude']*response*src
            trial=fitter.fit(injected,ref['xy'])
            mocks.append(dict(center_btjd=c,offset_arcsec=J@(trial['xy']-ref['xy']),
                    fit_success=trial['success'],fit_boundary=trial['boundary']))
            images.append(injected)
        offsets=np.array([m['offset_arcsec'] for m in mocks])
        med=np.median(offsets,axis=0)
        radii=np.linalg.norm(offsets-med,axis=1)
        rad=np.linalg.norm(offset-med)
        record=dict(event_id=identifier,sector=s,cycle=j,center_btjd=center,window_counts=[m.sum() for m in masks],
            offset_arcsec=offset,difference_pixel=fit['xy'],formal_amplitude_snr=fit['amplitude']/fit['base_amplitude_error']/noise_factor,
            difference_fraction_ppm=1e6*fit['amplitude']/ref['amplitude'],fit_success=fit['success'],fit_boundary=fit['boundary'],
            mock_median_offset_arcsec=med,mock_radius95_arcsec=np.quantile(radii,.95),mock_radius_centered_arcsec=rad,
            empirical_radial_tail_fraction=(1+(radii>=rad).sum())/(NMOCK+1),mocks=mocks)
        arrays=dict(reference=reference,difference=image,model=fit['model'],residual=image-fit['model'],fit_noise=noise,
                    difference_noise=noise*noise_factor,sky_matrix=J,mock_images=images)
        rows.append((record,arrays))
    print('sector',s,len(rows),'events',len(excluded),'excluded',len(valid),'available controls',flush=True)
    return rows,excluded,dict(sector=s,cadences=len(t),cadence=cad,reference_pixel=ref['xy'],
         catalogue_pixel=xy,reference_flux=ref['amplitude'],sky_matrix=J,prf_files=refs,recovery_error_arcsec=recovery)

def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:np.asarray(x).tolist())+'\n')
def table(path,rows):
    with path.open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def main(folder):
    from concurrent.futures import ProcessPoolExecutor
    folder.mkdir()
    rows=[];miss=[];info=[];arrays={}
    with ProcessPoolExecutor(5) as pool:
        for items,excluded,meta in pool.map(sector,sectors):
            info.append(meta)
            miss.extend(excluded)
            for r,d in items:
                rows.append(r)
                arrays.update({r['event_id']+'_'+k:v for k,v in d.items()})
    rows.sort(key=lambda r:r['center_btjd'])
    obs=np.array([r['offset_arcsec'] for r in rows])
    radius=np.linalg.norm(obs,axis=1)
    threshold=max(radius)
    summary=dict(tic=52869343,gaia='5583084926455785728',period=P,epoch=T,duration_days=D,injection_ppm=A,
        total=len(rows),excluded=miss,metadata=info,mean_arcsec=obs.mean(0),maximum_arcsec=threshold,
        maximum_event=rows[np.argmax(radius)]['event_id'],comparison=counts(rows,threshold),
        interior=counts(rows,threshold,omit_boundary=True),
        observed_failures=sum(not r['fit_success'] for r in rows),observed_boundary=sum(r['fit_boundary'] for r in rows),
        outside_centered_95=[r['event_id'] for r in rows if r['mock_radius_centered_arcsec']>r['mock_radius95_arcsec']],
        mock_failures=sum(not m['fit_success'] for r in rows for m in r['mocks']),
        mock_boundary=sum(m['fit_boundary'] for r in rows for m in r['mocks']),
        reference='PRF of each sector mean outside one search duration on either side of all predicted primary centers.',
        rule='No cuts on amplitude, SNR, offset or fit boundary. Same-sector controls can overlap. Tails measure localization scatter only.')
    save(folder/'summary.json',summary)
    save(folder/'events.json',rows)
    np.savez_compressed(folder/'images.npz',**arrays)
    table(folder/'centroid_summary.csv',[dict(event_id=r['event_id'],sector=r['sector'],cycle=r['cycle'],center_btjd=r['center_btjd'],
        east_arcsec=x,north_arcsec=y,radius_arcsec=np.hypot(x,y),formal_snr=r['formal_amplitude_snr'],boundary=r['fit_boundary'],success=r['fit_success'],
        local_tail=r['empirical_radial_tail_fraction'],centered_radius=r['mock_radius_centered_arcsec'],mock_radius95=r['mock_radius95_arcsec']) for r,(x,y) in zip(rows,obs)])
    print('maximum',threshold,summary['comparison']['mock_exceedances'],summary['comparison']['mock_trials'])
if __name__=='__main__':main(Path(sys.argv[1]))
