"""Apply the manuscript's per-event localization test to the catalog examples."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from urllib.parse import urlencode
from zipfile import ZipFile
import fcntl
import json

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scripts.common.archive import http
from scripts.common.pulse_search import template
from scripts.pixels.inspect_382044802_pixels import get_prf, Fitter, windows, difference, sky_matrix
from targets import CACHE, ROOT, INPUT, R, S, P, read, stars

DIR = CACHE/'prf'
PIX = R/'selection12_single_review_20261212/pixels'
PIX3 = S/'vetting/single_review/pixels'


def jobs():
    for row in read(INPUT):
        key = row['event_id']
        meta = json.loads(((PIX3 if row['selection']=='3' else PIX)/(key+'.json')).read_text())
        yield row['tic_id'], row['review_id'], int(row['sector']), float(row['fitted_btjd']), float(row['fitted_hours'])/24, float(row['native_ppm']), meta['cutout_path']
    for tic, directory, sectors in [('70983169', S, [9,36,63]), ('143150847', P, [7,8,35,62,88])]:
        r = next(a for a in read(directory/'periodic_review.csv') if a['tic_id']==tic)
        for sec in sectors:
            sector = json.loads((directory/'sectors'/f"{r['source_id']}_s{sec:04d}.json").read_text())['sector']
            t = np.load(ROOT/'data/processed'/(sector['label']+'.npz'))['time']
            c, p = float(r['center_btjd']), float(r['period_days'])
            yield tic, f'{tic}-s{sec}', sec, c+p*round((t.mean()-c)/p), float(r['duration_days']), float(r['amplitude_ppm']), None
    for f in sorted((P/'followup_tic20227700/pixels').glob('*eclipse_t*.json')):
        r = json.loads(f.read_text())
        yield '20227700', f.stem, int(r['sector']), r['center_btjd'], r['duration_days'], -42000., r['cutout_path']
    for r in read(ROOT/'catalogs/selection3_singles/dip_check.csv'):
        if r['sector'] in ('22','73'):
            path = next(PIX3.glob(f"tic233126177_s{int(r['sector']):04d}_*.json"))
            yield '233126177', 'dip'+r['sector'], int(r['sector']), float(r['dip_btjd']), .40, -10000., json.loads(path.read_text())['cutout_path']


def cutout(star, sec):
    path = DIR/f"{star['tic_id']}_s{sec}.fits"
    if not path.exists():
        params = dict(ra=star['ra'], dec=star['dec'], x=9, y=9, units='px', sector=sec)
        url = 'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(params)
        z = path.with_suffix('.zip')
        reply = http(url, z, max_time=125)
        if reply['http_status']!='200':
            raise ValueError(reply)
        with ZipFile(z) as archive:
            path.write_bytes(archive.read(next(f for f in archive.namelist() if f.endswith('.fits'))))
    return path


def fit(params, *, reference_radius=None):
    star, (tic, key, sec, c, w, ppm, archive) = params
    out = DIR/(key+'.json')
    if out.exists():
        cache = json.loads(out.read_text())
        if (len(cache.get('mocks', [])) == 67 and cache.get('reference_radius') == reference_radius
                and (reference_radius is None or 'difference' in cache)):
            return
    try:
        path = ROOT/archive if archive else cutout(star,sec)
        with fits.open(path) as h:
            header, d = h[1].header, h[1].data
            ok = (d['QUALITY']==0) & np.isfinite(d['TIME'])
            ok &= np.isfinite(d['FLUX']).all((1,2)) & (d['FLUX_ERR']>0).all((1,2)) & np.isfinite(d['FLUX_ERR']).all((1,2))
            t, cube = d['TIME'][ok].astype(float), d['FLUX'][ok].astype(float)
            noise = np.median(d['FLUX_ERR'][ok],axis=0).astype(float)
            wcs = WCS(h[2].header)
            xy = np.array(wcs.world_to_pixel_values(float(star['ra']),float(star['dec'])))
            col, row = header['1CRV4P']+xy[0], header['2CRV4P']+xy[1]
            cam, ccd, cadence = header['CAMERA'], header['CCD'], float(header['TIMEDEL'])
            assert header['SECTOR']==sec and cube.shape[1:]==(9,9)
        yy, xx = np.indices((9,9))
        cube -= np.median(cube[:,np.hypot(xx-xy[0],yy-xy[1])>3.5],axis=1)[:,None,None]
        masks = windows(t,c,w,cadence)
        supplemental = masks is None
        if supplemental or w < 4*cadence:
            # Match missing cadences in the control windows, retaining strict quality flags.
            u = (t-c)/w
            masks = [abs(u)<.5, (u>=-1.5)&(u<=-.5), (u>=.5)&(u<=1.5)]
            if min(m.sum() for m in masks)<3:
                masks = None
            else:
                ref_time = t[np.argmin(abs(t-c))]
                runs = [t[m]-ref_time for m in masks]
                def matching(v):
                    idx = [np.searchsorted(t, v+r-.35*cadence) for r in runs]
                    if any(i.max()>=len(t) or np.max(abs(t[i]-v-r))>.35*cadence for i,r in zip(idx,runs)):
                        return None
                    return idx
        meta = dict(tic=tic, key=key, sector=sec, center=c, width=w, injection_ppm=ppm,
                    path=str(path.relative_to(ROOT)), sha256=sha256(path.read_bytes()).hexdigest())
        if masks is None:
            meta['excluded'] = 'Incomplete event or adjacent image windows'
        else:
            with (DIR/f'{cam}_{ccd}.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                prf, files, _ = get_prf(cam,ccd,sec,col,row)
            fit = Fitter(prf,noise).fit
            # A brighter star near the edge can capture the reference fit.
            # Only the reference may use a local mask. Search the full stamp
            # for the observed excess and for every simulated excess.
            reference_fit = fit
            if reference_radius is not None:
                near = np.hypot(xx-xy[0], yy-xy[1]) <= reference_radius
                reference_fit = Fitter(prf, np.where(near, noise, np.inf)).fit
                meta['reference_radius'] = reference_radius
            ref = reference_fit(cube[abs(t-c)>w].mean(axis=0),xy)
            xy0 = ref['xy']
            jac = sky_matrix(wcs,xy0)
            delta = np.sign(ppm)*difference(cube,masks)
            obs = fit(delta,xy0)
            if reference_radius is not None:
                meta.update(reference_xy=xy0.tolist(), excess_xy=obs['xy'].tolist(),
                            difference=delta.tolist())
            source = prf.locate(*xy0,(9,9))
            align = supplemental or w < 4*cadence
            test = matching if align else lambda v: windows(t,v,w,cadence)
            valid = [v for v in t[::max(1,int(.05/cadence))] if abs(v-c)>3*w and test(v) is not None]
            if len(valid)<67:
                valid = [v for v in t if abs(v-c)>3*w and test(v) is not None]
            meta.update(supplemental=supplemental, counts=[int(m.sum()) for m in masks])
            rng = np.random.default_rng(int(tic)+1000*sec+int(c))
            mocks = []
            for tm in rng.choice(valid,size=min(67,len(valid)),replace=False):
                m = test(tm)
                if align:
                    tm += c-ref_time
                response = template(t,tm,w)[m[0]].mean()
                injected = np.sign(ppm)*difference(cube,m)+abs(ppm)*1e-6*ref['amplitude']*response*source
                x = fit(injected,xy0)
                mocks.append([float(tm),*(jac@(x['xy']-xy0)),bool(x['success']),bool(x['boundary'])])
            meta.update(offset_arcsec=(jac@(obs['xy']-xy0)).tolist(),mocks=mocks,
                        reference_arcsec=(jac@(xy0-xy)).tolist(),prf=files,
                        success=bool(obs['success'] and ref['success']),boundary=bool(obs['boundary'] or ref['boundary']))
        out.write_text(json.dumps(meta,allow_nan=False))
        print(key,meta.get('excluded',len(meta.get('mocks',[]))),flush=True)
    except Exception as e:
        print('ERROR',key,str(e)[:250],flush=True)


if __name__=='__main__':
    DIR.mkdir(exist_ok=True,parents=True)
    a=stars()
    tasks=list(jobs())
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(fit,[(a[j[0]],j) for j in tasks[::-1]]))
    assert all((DIR/(x[1]+'.json')).exists() for x in tasks)
