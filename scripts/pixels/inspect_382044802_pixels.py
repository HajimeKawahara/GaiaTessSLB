"""TESS PRF localization of all coverage-selected TIC 382044802 pulses.

Kawahara et al. (2018), Appendix A.1: in-minus-adjacent-out difference images,
PRF centroids relative to the out-of-pulse star, and injections in real pixels.
Sector stacks retain every event with complete image windows. Mock trials are
localization diagnostics, not independent trials or detection false-alarm rates.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urljoin
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from PRF import TESS_PRF
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT, RAW, http
from scripts.common.pulse_search import template, write_csv
from scripts.pixels.inspect_prf_centroids import Fitter, windows, difference, sky_matrix

BASE = ROOT/'results/compact_pilot_20261207/tic382044802'
OUT = BASE/'prf_centroids'
SID = '4763604543604790272'
RA, DEC = 79.35052259248339, -56.55281937425922
PERIOD, EPOCH = 21.705238857850134, 1345.3125657830751
DURATION = .20939408125079506
NMOCK = 67
INJECTION_PPM = 323.23999274648486
PAPER = 'https://arxiv.org/html/1801.07874#A1'


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def get_prf(camera, ccd, sector, column, row):
    epoch = 'start_s0001' if sector < 4 else 'start_s0004'
    folder = RAW/'prf'/epoch
    sub = f'cam{camera}_ccd{ccd}'
    url = f'https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/{epoch}/{sub}/'
    index = RAW/'prf'/f'{epoch}_{sub}.html'
    if not index.exists():
        status = http(url, index)
        if status['http_status'] != '200' or status['curl_exit']:
            raise RuntimeError(status)
    names = [f for f in re.findall(r'href="([^"/]+-row\d{4}-col\d{4}\.fits)"', index.read_text()) if '-phot-' not in f]
    positions = np.array([[int(f[-9:-5]), int(f[-17:-13])] for f in names])
    refs = []
    for sx, sy in [(-1,-1),(-1,1),(1,-1),(1,1)]:
        inds = np.where(((positions[:,0]-column)*sx>0)&((positions[:,1]-row)*sy>0))[0]
        if not len(inds):
            raise ValueError('Target outside the PRF interpolation grid')
        k = inds[np.argmin(np.linalg.norm(positions[inds]-[column,row],axis=1))]
        name = names[k]; path = folder/sub/name
        try:
            with fits.open(path) as h:
                valid = h[0].data.shape == (117,117) and np.isfinite(h[0].data).all()
        except (OSError,TypeError,ValueError):
            valid = False
        if not valid:
            pending = path.with_suffix('.fits.part'); status = http(urljoin(url,name),pending)
            if status['http_status'] != '200' or status['curl_exit']:
                raise RuntimeError(status)
            with fits.open(pending) as h:
                assert h[0].data.shape == (117,117) and np.isfinite(h[0].data).all()
            pending.replace(path)
        refs.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),url=urljoin(url,name)))
    return TESS_PRF(camera,ccd,sector,column,row,localdatadir=str(folder)),refs,epoch


def difference_variance(error, masks):
    return sum(weight*np.sum(error[mask]**2,axis=0)/mask.sum()**2 for weight,mask in zip([1.,.25,.25],masks))


def plot_sector(record, arrays):
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    limit=max(1e-9,float(np.nanpercentile(abs(arrays['difference']),98)))
    for ax,name in zip(axes.flat[:4],['reference','difference','model','residual']):
        values=arrays[name]
        if name=='reference':im=ax.imshow(np.log10(np.maximum(values+1,1)),origin='lower',cmap='viridis')
        else:im=ax.imshow(values,origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.plot(*record['catalogue_pixel'],'o',mfc='none',mec='white',ms=9)
        ax.plot(*record['reference_pixel'],'+',color='lime',ms=11,mew=2)
        ax.plot(*record['difference_pixel'],'x',color='black',ms=8)
        ax.set_title(name);fig.colorbar(im,ax=ax,shrink=.7)
    ax=axes[1,1];scale=max(1.,float(np.nanpercentile(abs(arrays['fractional_ppm']),95)))
    im=ax.imshow(arrays['fractional_ppm'],origin='lower',cmap='RdBu_r',vmin=-scale,vmax=scale)
    ax.set_title('Signed per-pixel fractional difference');fig.colorbar(im,ax=ax,shrink=.7,label='ppm')
    ax=axes[1,2];m=arrays['mock_offsets_arcsec'];ax.scatter(m[:,0],m[:,1],s=12,alpha=.45,label='67 injected stacks')
    ax.scatter(*record['offset_arcsec'],marker='^',s=80,color='C3',label='Observed')
    ax.axhline(0,color='.6',lw=.5);ax.axvline(0,color='.6',lw=.5)
    ax.set(xlabel='East offset (arcsec)',ylabel='North offset (arcsec)');ax.legend(fontsize=8)
    ax.set_aspect('equal',adjustable='datalim')
    fig.suptitle(f"TIC 382044802 / S{record['sector']} / {record['event_count']} pulses\nPRF offset {record['offset_radius_pixels']:.3f} pixel; empirical tail {record['empirical_radial_tail_fraction']:.3f}")
    fig.savefig(OUT/f"s{record['sector']:04d}.png",dpi=140);plt.close(fig)


def run_sector(sector, events):
    key=f's{sector:04d}';saved=OUT/(key+'.json')
    code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if saved.exists():
        old=json.loads(saved.read_text())
        if old.get('code_sha256')==code_hash and (OUT/(key+'.npz')).exists():return old
    paths=list((RAW/'tesscut').glob(f'tess-s{sector:04d}-*_79.350523_-56.552819_9x9_astrocut.fits'))
    if len(paths)!=1:raise ValueError('Missing or ambiguous image file for '+key)
    path=paths[0]
    with fits.open(path) as hdus:
        d=hdus[1].data;header=hdus[1].header;wcs=WCS(hdus[2].header)
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
        good &= np.all(np.isfinite(d['FLUX_ERR'])&(d['FLUX_ERR']>0),axis=(1,2))
        time=d['TIME'][good].astype(float);cube=d['FLUX'][good].astype(float);error=d['FLUX_ERR'][good].astype(float)
        camera,ccd=int(header['CAMERA']),int(header['CCD']);cadence=float(header['TIMEDEL'])
        assert int(header['SECTOR'])==sector and cube.shape[1:]==(9,9)
        # Use Gaia proper motion for the catalogue marker; relative PRF offsets
        # use the measured out-of-pulse centroid and do not depend on WCS zero point.
        years=Time(2457000.+np.median(time),format='jd',scale='tdb').jyear-2017.5
        ra=RA+20.22981041206687*years/(3.6e6*np.cos(np.deg2rad(DEC)))
        dec=DEC+32.13310946169251*years/3.6e6
        xy=np.array(wcs.world_to_pixel_values(ra,dec))
        column=float(header['1CRV4P'])+xy[0];row=float(header['2CRV4P'])+xy[1]
    assert np.all((xy>1)&(xy<7))
    prf,refs,prf_epoch=get_prf(camera,ccd,sector,column,row)
    yy,xx=np.indices((9,9));outer=np.hypot(xx-xy[0],yy-xy[1])>3.5
    background=np.median(cube[:,outer],axis=1);cube-=background[:,None,None]
    phase=(time-EPOCH+PERIOD/2)%PERIOD-PERIOD/2
    reference=cube[abs(phase)>DURATION].mean(axis=0)
    ref_fitter=Fitter(prf,np.median(error,axis=0));ref=ref_fitter.fit(reference,xy)
    if not ref['success'] or ref['boundary']:raise ValueError('Unusable reference PRF fit')
    J=sky_matrix(wcs,ref['xy']);invJ=np.linalg.inv(J)
    included=[];excluded=[];images=[];variances=[];responses=[];event_details=[]
    for event in events:
        center=float(event['center_btjd']);m=windows(time,center,DURATION,cadence)
        if m is None:
            excluded.append(dict(event_id=event['event_id'],center_btjd=center,reason='Incomplete quality-zero image pulse/adjacent-baseline windows.'));continue
        delta=difference(cube,m);variance=difference_variance(error,m)
        shape=template(time,center,DURATION);response=float(shape[m[0]].mean()-.5*(shape[m[1]].mean()+shape[m[2]].mean()))
        single=Fitter(prf,np.sqrt(variance)).fit(delta,ref['xy'])
        event_details.append(dict(event_id=event['event_id'],sector=sector,center_btjd=center,
            window_counts=[int(a.sum()) for a in m],offset_arcsec=(J@(single['xy']-ref['xy'])).tolist(),
            peak_fraction_ppm=float(single['amplitude']/ref['amplitude']/response*1e6),
            formal_amplitude_snr=float(single['amplitude']/single['base_amplitude_error']),
            fit_boundary=single['boundary'],fit_success=single['success']))
        included.append(center);images.append(delta);variances.append(variance);responses.append(response)
    if not included:
        dump(saved,dict(sector=sector,event_count=0,excluded=excluded,code_sha256=code_hash));return json.loads(saved.read_text())
    image=np.mean(images,axis=0);noise=np.sqrt(np.sum(variances,axis=0))/len(images)
    fitter=Fitter(prf,noise);observed=fitter.fit(image,ref['xy'])
    # All mock centres have complete windows and avoid all true pulses, including
    # any in the sector not present in the photometric coverage list.
    step=max(1,int(.05/cadence));candidates=time[::step]
    valid=[float(t) for t in candidates if abs((t-EPOCH+PERIOD/2)%PERIOD-PERIOD/2)>3*DURATION and windows(time,float(t),DURATION,cadence) is not None]
    if len(valid)<len(images):raise ValueError('Insufficient out-of-pulse mock windows')
    rng=np.random.default_rng(382044802+sector);mocks=[];mock_images=[];mock_centers=[];mock_responses=[]
    source=prf.locate(*ref['xy'],(9,9))
    for _ in range(NMOCK):
        selected=[]
        for index in rng.permutation(len(valid)):
            t=valid[index]
            if all(abs(t-v)>3*DURATION for v in selected):selected.append(t)
            if len(selected)==len(images):break
        if len(selected)!=len(images):raise ValueError('Insufficient separated mock windows')
        pieces=[];response=[]
        for center in selected:
            m=windows(time,center,DURATION,cadence);shape=template(time,center,DURATION)
            scale=float(shape[m[0]].mean()-.5*(shape[m[1]].mean()+shape[m[2]].mean()))
            pieces.append(difference(cube,m));response.append(scale)
        mock=np.mean(pieces,axis=0)+INJECTION_PPM*1e-6*ref['amplitude']*np.mean(response)*source
        fitted=fitter.fit(mock,ref['xy']);offset=J@(fitted['xy']-ref['xy'])
        mocks.append(dict(east_arcsec=float(offset[0]),north_arcsec=float(offset[1]),fit_boundary=fitted['boundary'],fit_success=fitted['success']))
        mock_images.append(mock);mock_centers.append(selected);mock_responses.append(np.mean(response))
    offsets=np.array([[m['east_arcsec'],m['north_arcsec']] for m in mocks]);median=np.median(offsets,axis=0)
    observed_offset=J@(observed['xy']-ref['xy']);radius=np.linalg.norm(offsets-median,axis=1)
    frac=np.divide(image,reference,out=np.full((9,9),np.nan),where=reference>max(10.,reference.max()*.02))*1e6
    record=dict(sector=sector,event_count=len(images),centers_btjd=included,excluded=excluded,events=event_details,
        camera=camera,ccd=ccd,detector_column=column,detector_row=row,prf_epoch=prf_epoch,
        cadence_days=cadence,duration_days=DURATION,quality_policy='QUALITY == 0; finite flux and positive finite FLUX_ERR in all cutout pixels.',
        cutout_path=str(path.relative_to(ROOT)),cutout_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        catalogue_pixel=xy.tolist(),reference_pixel=ref['xy'].tolist(),reference_minus_catalogue_arcsec=(J@(ref['xy']-xy)).tolist(),
        reference_amplitude=float(ref['amplitude']),difference_pixel=observed['xy'].tolist(),offset_arcsec=observed_offset.tolist(),
        offset_radius_pixels=float(np.linalg.norm(observed['xy']-ref['xy'])),
        template_response=float(np.mean(responses)),peak_fraction_ppm=float(observed['amplitude']/ref['amplitude']/np.mean(responses)*1e6),
        formal_amplitude_snr=float(observed['amplitude']/observed['base_amplitude_error']),
        reduced_chi2=float(observed['chi2']/(81-6)),fit_success=observed['success'],fit_boundary=observed['boundary'],
        injection_peak_ppm=INJECTION_PPM,mock_count=NMOCK,mock_median_offset_arcsec=median.tolist(),
        mock_radius95_arcsec=float(np.quantile(radius,.95)),
        empirical_radial_tail_fraction=float((1+np.sum(radius>=np.linalg.norm(observed_offset-median)))/(NMOCK+1)),
        mock_boundary_fraction=float(np.mean([m['fit_boundary'] for m in mocks])),mock_failed_fraction=float(np.mean([not m['fit_success'] for m in mocks])),
        mocks=mocks,prf_files=refs,method_reference=PAPER,code_sha256=code_hash)
    arrays=dict(reference=reference,difference=image,noise=noise,model=observed['model'],residual=image-observed['model'],fractional_ppm=frac,
                sky_matrix=J,mock_images=np.array(mock_images),mock_centers=np.array(mock_centers),mock_responses=np.array(mock_responses),mock_offsets_arcsec=offsets,
                event_differences=np.array(images),event_variances=np.array(variances))
    np.savez_compressed(OUT/(key+'.npz'),**arrays);dump(saved,record);plot_sector(record,arrays)
    print('PRF',sector,'events',len(images),'offset',np.round(observed_offset,2),'tail',record['empirical_radial_tail_fraction'],'SNR',round(record['formal_amplitude_snr'],1),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--sector',type=int);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    events=list(csv.DictReader((BASE/'all_predicted_pulses.csv').open()))
    sectors=sorted({int(e['sector']) for e in events});records=[];failures=[]
    for sector in sectors:
        if args.sector is not None and args.sector!=sector:continue
        try:records.append(run_sector(sector,[e for e in events if int(e['sector'])==sector]))
        except Exception as exc:
            failures.append(dict(sector=sector,error=str(exc)));print('PRF ERROR',failures[-1],flush=True)
    if args.sector is None:
        dump(OUT/'run_summary.json',dict(attempted_events=len(events),attempted_sectors=len(sectors),events=sum(r['event_count'] for r in records),failures=failures,excluded=[e for r in records for e in r['excluded']]))
    print('PRF COMPLETE',len(records),'sector records;',len(failures),'failures',flush=True)


if __name__=='__main__':main()
