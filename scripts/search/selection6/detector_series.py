"""Detector photometry for a second pulse search, without aperture division.

Use every standard TESScut in all four samples, including footprint
recoveries, and all original sectors for the four controls. The ledgers
bind every source and pixel file by digest. Store a per-source archive
and its digest to retain the native data used in the temporal fits.
"""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.common.pulse_search import robust_sigma
from scripts.search.selection3_review import clean
from . import CAT, ROOT, OUT, load, dump, sha
from . import detector_inputs as inputs, differential
from .catalog import write
from .census import BATCH,source
from .roster import BATCHES

STORE=OUT/'detector_series'
SPECIAL={'5853242149032200704','4054309493746466304','1816758075151119488'}


def jobs(pins):
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    controls=inputs.controls(pins)
    sources={}
    files=defaultdict(dict)
    original=source(CAT/'aperture_levels.csv.gz',pins)
    known={(r['source_id'],int(r['sector'])):r for r in original}
    assert len(known)==89242
    for r in source(CAT/'field_levels.csv',pins):
        if r['method']=='standard':
            pair=r['source_id'],int(r['sector'])
            assert pair not in known
            known[pair]=r
    for cat,base,_ in BATCH.values():
        for r in source(base/'ledger/sources.csv',pins):
            sid=r['source_id']
            assert stars[sid]['sample']==r['sample'] and sid not in sources
            sources[sid]=r
        for file,origin in [(base/'ledger/sectors.csv.gz','original'),(cat/'field_recovery.csv','added')]:
            for r in source(file,pins):
                if origin=='original':
                    if r['usable']!='True' or r['provenance']!='TESScut aperture':
                        continue
                elif r['status']!='measured' or r['method']!='standard':
                    continue
                sid=r['source_id']
                s=int(r['sector'])
                q=known.pop((sid,s))
                assert r['tic_id']==q['tic_id'] and s not in files[sid]
                files[sid][s]=dict(source_id=sid,sector=s,file=r['file'],raw_sha256=r['raw_sha256'],
                                  origin=origin,inverted=q['negative']=='True')
    assert not known and sources.keys()==stars.keys()
    for sid,items in controls.items():
        for s,r in items.items():
            files[sid].setdefault(s,dict(r,origin='control',inverted=None))
    def rank(sid):
        r=stars[sid]
        return (sid not in controls,sid not in SPECIAL,r['no_nss_solution']!='True',
                r['no_astro_two_body']!='True',int(sid))
    return [(stars[sid],sources[sid],list(sorted(files[sid].values(),key=lambda r:r['sector'])))
            for sid in sorted(files,key=rank)]


def decorrelate(flux,components):
    """Subtract four components estimated orthogonally to the target PRF.

    Only the nuisance coefficients are clipped. Retain the full time series
    for the search, including excursions of either sign.
    """
    x=np.column_stack((np.ones(len(flux)),components[:,:4]))
    keep=np.ones(len(flux),bool)
    for _ in range(3):
        if keep.sum()<20:
            raise ValueError('too few baseline samples')
        beta,_,rank,_=np.linalg.lstsq(x[keep],flux[keep],rcond=1.e-10)
        if rank<5:
            raise ValueError('component rank loss')
        residual=flux-x@beta
        keep=abs(residual-np.median(residual))<5*robust_sigma(residual)
    return residual,beta


def observe(star,job,pins,curves):
    sid=star['source_id']
    s=job['sector']
    meta={key:job[key] for key in ['source_id','sector','origin','inverted','file','raw_sha256']}
    meta.update(tic_id=star['tic_id'],sample=star['sample'],no_nss_solution=star['no_nss_solution'])
    try:
        a=differential.detector(star,job,pins)
        if len(a.times)<50 or not np.all(np.diff(a.times)>0):
            raise ValueError('time or quality')
        differential.fit_target(a)
        flux,beta=decorrelate(a.flux,a.components)
        sky=np.median(a.pixels,axis=1)
        sigma=robust_sigma(np.diff(flux))/np.sqrt(2.)
        raw=robust_sigma(np.diff(a.flux))/np.sqrt(2.)
        if (not np.isfinite(flux).all() or not np.isfinite(a.flux).all()
                or not min(sigma,raw)>0):
            raise ValueError('invalid dispersion')
    except (ValueError,np.linalg.LinAlgError) as exc:
        return dict(meta,status=str(exc))
    arr=np.stack([a.times,flux,a.flux,sky])
    assert np.isfinite(arr).all()
    curves['s'+str(s)]=arr
    return dict(meta,status='measured',frames=len(a.times),cadence=a.cad,first=a.times[0],last=a.times[-1],
                x=a.center[0],y=a.center[1],noise_eps=sigma,native_eps=raw,coefficient_norm=np.linalg.norm(beta[1:]))


def fingerprint(star,ledger,items,key):
    info=json.dumps([star,ledger,items,key],ensure_ascii=True,sort_keys=True)
    return hashlib.sha256(info.encode()).hexdigest()


def measure(task):
    job,dest,key=task
    t,ledger,items=job
    sid=t['source_id']
    path=dest/'series'/(sid+'.npz')
    receipt=path.with_suffix('.json')
    signature=fingerprint(t,ledger,items,key)
    if receipt.is_file():
        q=load(receipt)
        if q['signature']==signature and path.is_file() and sha(path)==q['sha256']:
            return q
    base=BATCHES[t['sample']] if t['sample'] in BATCHES else BATCH[t['sample']][1]
    target=base/'targets'/(sid+'.json')
    assert sha(target)==ledger['source_sha256']
    star=load(target)['match']
    assert star['source_id']==sid and star['tic_id']==t['tic_id']
    use_t=star.get('tmag') not in (None,'') and np.isfinite(float(star['tmag']))
    mag=float(star['tmag'] if use_t else t['g_mag'])
    rate=10.**(.4*(20.44-mag))
    assert np.isfinite(rate) and rate>0
    pins,curves={},{}
    rows=[observe(t,r,pins,curves) for r in items]
    temp=path.with_suffix('.tmp.npz')
    np.savez_compressed(temp,**curves)
    temp.replace(path)
    summary=dict(source_id=sid,tic_id=star['tic_id'],sample=t['sample'],
                 no_astro_two_body=t['no_astro_two_body'],no_nss_solution=t['no_nss_solution'],
                 new_source=t['new_source'],control_tic=t['control_tic'],photometric_scale='T' if use_t else 'G',
                 magnitude=mag,nominal_eps=rate,attempted=len(rows),measured=len(curves),
                 source_sha256=ledger['source_sha256'],file=str(path.relative_to(ROOT)),sha256=sha(path))
    record=clean(dict(signature=signature,summary=summary,sha256=summary['sha256'],records=rows,pins=pins))
    dump(receipt,record)
    return record


def run(smoke,preview,workers):
    assert smoke or not preview
    dest=OUT/('smoke/detector_series' if smoke else 'detector_series')
    (dest/'series').mkdir(parents=True,exist_ok=True)
    output=dest if smoke else CAT
    pins={}
    tasks=jobs(pins)
    print('Identified',len(tasks),'stars',sum(len(z[2]) for z in tasks),'sectors',flush=True)
    if not preview:
        inputs.grid(pins)
    if smoke:
        tasks=[q for j,q in enumerate(tasks) if j<14 or j%max(1,len(tasks)//95)==0]
    # Partial results can be reused only for the same observed inputs and code.
    code=[Path(__file__),Path(inputs.__file__),Path(differential.__file__),
          Path(differential.repeat_images.__file__),Path(differential.images.__code__.co_filename),
          Path(differential.get_prf.__code__.co_filename)]
    key=json.dumps([sorted(pins.items()),[sha(k) for k in code]],sort_keys=True)
    key=hashlib.sha256(key.encode()).hexdigest()
    sources,records=[],[]
    frames=0
    with ProcessPoolExecutor(workers) as pool:
        for i,q in enumerate(pool.map(measure,[(j,dest,key) for j in tasks],chunksize=2),1):
            for name,h in q['pins'].items():
                if preview:
                    pins.setdefault(name,h)
                assert pins[name]==h
            sources.append(q['summary'])
            records.extend(q['records'])
            frames+=sum(x.get('frames',0) for x in q['records'])
            if i%250==0:
                print('Checked',i,len(records),'frames',frames,flush=True)
    assert len(sources)==len({q['source_id'] for q in sources})
    assert len(records)==len({(q['source_id'],q['sector']) for q in records})
    assert sum(q['attempted'] for q in sources)==len(records)
    assert sum(q['measured'] for q in sources)==sum(q['status']=='measured' for q in records)
    files={}
    for name,rows in [('detector_series.csv.gz',sources),('detector_sectors.csv.gz',records)]:
        file=output/name
        write(file,rows)
        files[name]=sha(file)
    stats=dict(stars=len(sources),measured=sum(q['measured']>0 for q in sources),
               epochs=len(records),frames=frames,controls={q['tic_id']:q['measured'] for q in sources if q['control_tic']},
               scales=Counter(r['photometric_scale'] for r in sources),origins=Counter(r['origin'] for r in records),
               status=Counter(r['status'] for r in records))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats,provenance=key))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))
