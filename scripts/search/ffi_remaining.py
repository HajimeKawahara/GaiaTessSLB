"""Search TESScut images for the two targets without supplied light curves."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile,is_zipfile
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scripts.common.archive import RAW,ROOT,http
from scripts.common.pulse_search import bin_series,robust_sigma,search,fit_pulse,orbit_compatibility,actual_window_fraction,PROCESSED,DURATIONS,BIN
from scripts.search.finish_sample import OUT,dump

NO_USABLE_CADENCES = 'No usable TESScut cadences after QUALITY == 0 and finite-data selection'


def extract_cutout(path,ra,dec,bin_days=BIN):
    with fits.open(path) as h:
        d=h[1].data
        x,y=WCS(h[2].header).world_to_pixel_values(ra,dec)
        column=float(h[1].header['1CRV5P'])+float(x)
        detector_row=float(h[1].header['2CRV5P'])+float(y)
        if not (45<=column<=2092 and 1<=detector_row<=2048):
            raise ValueError(f'Target lies outside the CCD science region: column={column:.3f}, row={detector_row:.3f}')
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
        if not good.any():
            raise ValueError(NO_USABLE_CADENCES)
        time=d['TIME'][good].astype(float);pixels=d['FLUX'][good].astype(float)
        x,y=WCS(h[2].header).world_to_pixel_values(ra,dec)
    yy,xx=np.indices(pixels.shape[1:]);dist=np.hypot(xx-x,yy-y)
    aperture=dist<1.6;outer=dist>2.5
    background=np.median(pixels[:,outer],axis=1)
    raw=pixels[:,aperture].sum(axis=1)-aperture.sum()*background
    regressors=pixels[:,outer]-background[:,None]
    u,_,_=np.linalg.svd((regressors-np.median(regressors,axis=0))/np.maximum(np.std(regressors,axis=0),1.),full_matrices=False)
    X=np.column_stack([np.ones(len(raw)),u[:,:3]])
    keep=np.ones(len(raw),dtype=bool)
    for _ in range(3):
        coef=np.linalg.lstsq(X[keep],raw[keep],rcond=None)[0]
        residual=raw-X@coef
        keep=abs(residual-np.median(residual))<5*robust_sigma(residual)
    corrected=raw-X[:,1:]@coef[1:]
    weights=np.maximum(pixels[:,aperture]-background[:,None],0.)
    cx=np.sum(weights*xx[aperture],axis=1)/np.sum(weights,axis=1)
    cy=np.sum(weights*yy[aperture],axis=1)/np.sum(weights,axis=1)
    time,arrays=bin_series(time,{'flux':corrected/np.median(corrected)-1,'sap':raw/np.median(raw)-1,
                               'background':background,'cx':cx,'cy':cy},bin_days)
    return {'time':time,**arrays},{'quality_zero_fraction':float(good.mean()),'aperture_pixels':int(aperture.sum()),
        'background_pixels':int(outer.sum()),'flux_column':'custom aperture + 3 outer-pixel PCs',
        'quality_note':'TESScut QUALITY = 0; simple independent photometry, no official PDC'}


def _one(args):
    row,sector=args;sid=row['source_id'];ra=float(row['ra']);dec=float(row['dec'])
    zip_path=RAW/'tesscut'/f'tic{row["tic_id"]}_s{sector:04d}.zip'
    url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode({'ra':ra,'dec':dec,'x':7,'y':7,'units':'px','sector':sector})
    if not zip_path.exists() or not is_zipfile(zip_path):
        reply=http(url,zip_path,max_time=300)
        if reply['http_status']!='200' or reply['curl_exit']!=0:raise RuntimeError(str(reply))
    if not is_zipfile(zip_path):
        try: payload=json.loads(zip_path.read_text())
        except (ValueError,UnicodeDecodeError): payload={}
        if payload.get('results')==[] and payload.get('msg'):
            raise ValueError('TESScut unavailable for this target and sector: '+payload['msg'])
        raise ValueError('TESScut response is not a valid ZIP archive')
    with ZipFile(zip_path) as z:
        name=next(n for n in z.namelist() if n.endswith('.fits'))
        path=zip_path.parent/Path(name).name
        if not path.exists():path.write_bytes(z.read(name))
    bin_days=1/144 if float(row['duration_days'])<.12 else BIN
    data,meta=extract_cutout(path,ra,dec,bin_days)
    bin_days=max(bin_days,round(float(np.median(np.diff(data['time'])))*86400)/86400)
    durations=sorted(set([*DURATIONS,max(4*bin_days,min(1.8,float(row['duration_days'])))]))
    label=f'tic{row["tic_id"]}_s{sector:04d}'
    if OUT.name!='remaining231':label+=f'_gaia{sid}'
    np.savez_compressed(PROCESSED/f'{label}.npz',**data)
    events,scales=search(data['time'],data['flux'],durations=durations,bin_days=bin_days)
    for e in events:
        e.update(source_id=sid,tic_id=row['tic_id'],sector=sector,label=label)
        e['orbit_overlap_fraction']=orbit_compatibility(sid,e['center_btjd'],e['duration_days'])
        sap=fit_pulse(data['time'],data['sap'],e['center_btjd'],e['duration_days'],bin_days=bin_days)
        e['sap_amplitude_ppm']=sap['amplitude_ppm'] if sap else None
        e['sap_local_snr']=sap['local_snr'] if sap else None
    summary={'source_id':sid,'tic_id':row['tic_id'],'sector':sector,'provenance':'TESScut aperture',
        'uri':url,'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'label':label,**meta,'start_btjd':float(data['time'].min()),'stop_btjd':float(data['time'].max()),
        'search_bin_days':bin_days,'search_durations':json.dumps(durations),
        'usable_30min_bins':len(data['time']),'actual_window_fraction':actual_window_fraction(sid,data['time']),
        'point_to_point_ppm':robust_sigma(np.diff(data['flux']))/np.sqrt(2)*1e6,
        'largest_positive_score':max([e['score'] for e in events if e['sign']==1],default=0),
        'largest_negative_score':min([e['score'] for e in events if e['sign']==-1],default=0),
        'duration_scales':json.dumps(scales)}
    result={'complete':True,'sector':summary,'events':events}
    dump(OUT/'sectors'/f'{sid}_s{sector:04d}_ffi.json',result)
    print('FFI',row['tic_id'],sector,'bins',len(data['time']),'triggers',sum(e['score']>=6 for e in events),flush=True)
    return result


def one(args):
    row,sector=args
    cached=OUT/'sectors'/f"{row['source_id']}_s{sector:04d}_ffi.json"
    if cached.exists():
        old=json.loads(cached.read_text())
        if old.get('complete') or old.get('error')==NO_USABLE_CADENCES or any(note in old.get('error','') for note in ['outside the CCD science region','TESScut unavailable for this target and sector']):return old
    try:return _one(args)
    except Exception as exc:
        result={'complete':False,'source_id':row['source_id'],'tic_id':row['tic_id'],
                'sector_number':sector,'error':str(exc)}
        dump(OUT/'sectors'/f"{row['source_id']}_s{sector:04d}_ffi.json",result)
        print('FFI UNUSABLE',row['tic_id'],sector,str(exc),flush=True)
        return result


def main():
    matched=list(csv.DictReader((OUT/'tess_matches.csv').open()))
    rows=[r for r in matched if int(r['available_lc_sectors'])==0]
    jobs=[];coverage=[]
    for row in rows:
        path=RAW/'tesscut'/f"sectors_{row['source_id']}.json"
        if not path.exists():
            url='https://mast.stsci.edu/tesscut/api/v0.1/sector?'+urlencode({'ra':row['ra'],'dec':row['dec']})
            reply=http(url,path)
            if reply['http_status']!='200' or reply['curl_exit']!=0:raise RuntimeError(str(reply))
        sectors=json.loads(path.read_text())['results']
        coverage.append({'source_id':row['source_id'],'tic_id':row['tic_id'],'nominal_sectors':[int(s['sector']) for s in sectors]})
        jobs.extend((row,int(s['sector'])) for s in sectors)
    matches={r['source_id']:r for r in matched}
    errors=OUT/'search_errors.json'
    if errors.exists():
        for item in json.loads(errors.read_text()):
            r=item['product'];jobs.append((matches[r['source_id']],int(r['sector'])))
    jobs=list({(r['source_id'],sector):(r,sector) for r,sector in jobs}.values())
    dump(OUT/'ffi_coverage.json',coverage)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(one,jobs))
    dump(OUT/'ffi_results.json',results)
    print('FFI COMPLETE',len(results),flush=True)


if __name__=='__main__':main()
