"""Recover the sign of the unnormalized reference of each survey TESScut.

The legacy normalized arrays do not retain the denominator. Reconstruct it
from the quality-zero images and compare with the saved time, flux and SAP.
The three sector ledgers specify every raw image and series by content hash.
Extra camera-footprint tests have separate reductions and are not pooled.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.common.pulse_search import bin_series, robust_sigma
from . import ROOT, OUT, CAT, dump, sha
from .catalog import write
from .census import BATCH, source
from .roster import BATCHES


def levels(t, pixels, x, y, cadence):
    j,i = np.indices(pixels.shape[1:])
    d = np.hypot(i-x,j-y)
    core, outer = d < 1.6, d > 2.5
    sky = np.median(pixels[:,outer],axis=1)
    raw = pixels[:,core].sum(axis=1)-core.sum()*sky
    reg = pixels[:,outer]-sky[:,None]
    scale = np.maximum(np.std(reg,axis=0),1.)
    u,_,_ = np.linalg.svd((reg-np.median(reg,axis=0))/scale,full_matrices=False)
    X = np.column_stack([np.ones(len(raw)),u[:,:3]])
    keep = np.ones(len(t),bool)
    for _ in range(3):
        beta = np.linalg.lstsq(X[keep],raw[keep],rcond=None)[0]
        error = raw-X@beta
        keep = abs(error-np.median(error)) < 5*robust_sigma(error)
    net = raw-X[:,1:]@beta[1:]
    ref, sap = np.median(net), np.median(raw)
    stats = dict(frames=len(t), aperture=int(core.sum()), sky=int(outer.sum()),
                 reference=float(ref), raw=float(sap), negative=bool(ref<0), raw_negative=bool(sap<0),
                 negative_fraction=float(np.mean(net<0)), sky_median=float(np.median(sky)))
    assert np.isfinite(ref) and np.isfinite(sap) and ref!=0 and sap!=0
    time, arrays = bin_series(t,dict(flux=net/ref-1, sap=raw/sap-1),cadence)
    return stats, time, arrays


def images(file,ra,dec,digest):
    b = file.read_bytes()
    assert hashlib.sha256(b).hexdigest()==digest,file
    with fits.open(io.BytesIO(b)) as h:
        d = h[1].data
        x,y = WCS(h[2].header).world_to_pixel_values(ra,dec)
        ok = (d['QUALITY']==0)&np.isfinite(d['TIME'])&np.isfinite(d['FLUX']).all(axis=(1,2))
        return d['TIME'][ok].astype(float),d['FLUX'][ok].astype(float),float(x),float(y)


def measure(task):
    r, sample, ra, dec, p, expected = task
    # Search steps can round up to the nearest cadence after binning.
    step = (max(1/720,min(1/48,expected/6)) if p<50 else (1/144 if expected<.12 else 1/48))
    base = BATCHES[sample] if sample in BATCHES else BATCH[sample][1]
    path = base/'processed'/(r['series']+'.npz')
    assert sha(path)==r['series_sha256'],path
    stats, t, curves = levels(*images(ROOT/r['file'],ra,dec,r['raw_sha256']),step)
    stats['requested_days']=step
    assert max(step,round(float(np.median(np.diff(t)))*86400)/86400)==float(r['search_bin_days']),path
    with np.load(path) as a:
        assert len(t)==int(r['n']) and np.array_equal(t,a['time']),path
        for k,v in curves.items():
            delta = np.max(abs(a[k]-v))
            assert np.isfinite(delta)
            stats[k+'_err_max'] = float(delta)
            stats[k+'_matched'] = bool(np.allclose(a[k],v,atol=1.e-10,rtol=1.e-9))
    return dict(sample=sample,source_id=r['source_id'],tic_id=r['tic_id'],sector=int(r['sector']),
                positive=int(r['positive']),negative_peaks=int(r['negative']),
                positive_max=float(r['max_positive']),negative_max=float(r['max_negative']),**stats)


def tasks(pins,smoke):
    entries=[]
    for label,(cat,out,_) in BATCH.items():
        stars={r['source_id']:(r['sample'],float(r['ra']),float(r['dec']),
                                float(r['period_days']),float(r['duration_days']))
               for r in source(cat/'targets.csv',pins)}
        n=0
        for r in source(out/'ledger/sectors.csv.gz',pins):
            if r['usable']=='True' and r['provenance']=='TESScut aperture':
                n+=1
                if not smoke or n<=64 or n%501==0 or r['tic_id']=='394400967':
                    entries.append((r,*stars[r['source_id']]))
        print(label,n,flush=True)
    return entries


def run(smoke,workers):
    directory = OUT/('smoke/aperture_levels' if smoke else 'aperture_levels')
    directory.mkdir(exist_ok=True,parents=True)
    pins={}
    groups=tasks(pins,smoke)
    rows=[]
    flipped=0
    with ProcessPoolExecutor(workers) as pool:
        for i,a in enumerate(pool.map(measure,groups,chunksize=12),1):
            rows.append(a)
            flipped+=a['negative']
            if i%1000==0:
                print('Verified',i,len(groups),'negative',flipped,flush=True)
    assert len({(r['source_id'],r['sector']) for r in rows})==len(rows)
    assert sum(r['tic_id']=='394400967' and r['negative'] for r in rows)==7
    stats=dict(checked=len(rows),stars=len({r['source_id'] for r in rows}),flipped=flipped,
               stars_flipped=len({r['source_id'] for r in rows if r['negative']}),
               sap_flipped=sum(r['raw_negative'] for r in rows),
               different_sign=sum(r['raw_negative']!=r['negative'] for r in rows),
               positive=sum(r['positive'] for r in rows if r['negative']),
               negative=sum(r['negative_peaks'] for r in rows if r['negative']),
               unmatched=Counter(k for r in rows for k in ('flux','sap') if not r[k+'_matched']),
               max_error=max(max(r['flux_err_max'],r['sap_err_max']) for r in rows),
               samples=Counter(r['sample'] for r in rows if r['negative']))
    print(stats,flush=True)
    file=(directory if smoke else CAT)/'aperture_levels.csv.gz'
    write(file,rows)
    dump(directory/'checks.json',dict(inputs=pins,files={file.name:sha(file)},summary=stats))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))
