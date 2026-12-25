"""Check normalization of sectors outside the first footprint.

The fallback explicitly requires a positive raw and corrected median. Re-run
that extraction for truncated stamps and compare the stored series. For
standard photometry, also report the two reconstructed denominators.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import ROOT, OUT, CAT, dump, sha
from .aperture_levels import images, levels
from .catalog import write
from .census import BATCH, source
from .field_series import finite_aperture


def check(task):
    r, ra, dec, p, width, base = task
    step = max(1/720,min(1/48,width/6)) if p<50 else (1/144 if width<.12 else 1/48)
    file = ROOT/r['file']
    path = base/'field_search/processed'/(r['series']+'.npz')
    assert sha(path)==r['series_sha256']
    x,y=map(float,(r['x'],r['y']))
    if r['method']=='standard':
        a = images(file,ra,dec,r['raw_sha256'])
        assert np.allclose([x,y],a[2:],atol=1.e-7,rtol=0.)
        info,t,arrays = levels(*a,step)
    else:
        assert r['method']=='finite' and sha(file)==r['raw_sha256']
        arrays,metadata = finite_aperture(file,dict(x=x,y=y),step)
        t = arrays['time']
        # This branch would raise ValueError if either level were nonpositive.
        info=dict(negative=False,raw_negative=False,aperture=metadata['aperture_pixels'],
                  sky=metadata['background_pixels'])
    assert len(t)==int(r['bins']) and info['aperture']==int(r['aperture'])
    with np.load(path) as a:
        assert np.array_equal(a['time'],t)
        for k in ('flux','sap'):
            info[k+'_err_max']=float(np.max(abs(arrays[k]-a[k])))
            assert np.allclose(a[k],arrays[k],atol=1.e-10,rtol=1.e-9),path
    return dict(sample=r['sample'],source_id=r['source_id'],tic_id=r['tic_id'],sector=int(r['sector']),
                method=r['method'],positive=int(r['positive']),negative_peaks=int(r['negative']),
                positive_max=float(r['largest']),negative_max=float(r['deepest']),**info)


def run(smoke,workers):
    dest=OUT/('smoke/field_levels' if smoke else 'field_levels')
    dest.mkdir(parents=True,exist_ok=True)
    inputs,jobs={},[]
    for cat,base,_ in BATCH.values():
        stars={t['source_id']:tuple(float(t[k]) for k in ('ra','dec','period_days','duration_days'))
               for t in source(cat/'targets.csv',inputs)}
        seen=Counter()
        for r in source(cat/'field_recovery.csv',inputs):
            if r['status']!='measured':
                continue
            seen[r['method']]+=1
            if not smoke or seen[r['method']]<=16:
                jobs.append((r,*stars[r['source_id']],base))
        print(cat.name,seen,flush=True)
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(check,jobs,chunksize=4))
    assert len({(r['source_id'],r['sector']) for r in rows})==len(rows)
    file=(dest if smoke else CAT)/'field_levels.csv'
    write(file,rows)
    stats=dict(sectors=len(rows),stars=len({r['source_id'] for r in rows}),
               negative=sum(r['negative'] for r in rows),sap_negative=sum(r['raw_negative'] for r in rows),
               methods=Counter(r['method'] for r in rows),
               max_error=max(max(r[k+'_err_max'] for k in ('sap','flux')) for r in rows))
    dump(dest/'checks.json',dict(inputs=inputs,files={file.name:sha(file)},summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
