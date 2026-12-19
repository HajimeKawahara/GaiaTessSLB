"""Search the four single-trigger lists for moving sources without an orbit or repeat cut."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from scripts.common.archive import ROOT
from scripts.search import lc_lookalikes as lc
from scripts.search import selection12_single_frames as frames
from scripts.search.selection12_single_images import BATCHES, read
from scripts.search.selection3_review import write_table
from scripts.pixels import pixel_vet

R = ROOT/'results'
EXT = R/'compact_remaining_20261210'
THREE = R/'selection3_search_20261212'
FOUR = R/'selection4_search_20261213'
ALT = FOUR/'aperture_review'
OLD12 = R/'selection12_single_review_20261212'
OLD3 = THREE/'vetting/single_review'
WORK = R/'moving_sources_20261215'
CAT = ROOT/'catalogs'
DATA = ROOT/'data/processed'


def get(path):
    return json.loads(path.read_text())


def inputs():
    channels = {r['source_id']: {'':1, 'WD':1, 'NS_BH':2}[r['mode']]
                for p in ('prior_assessed_status.csv','targets.csv') for r in read(EXT/p)}
    for b in (*BATCHES[1], *BATCHES[2]):
        path = EXT/'screen007/single_metrics.csv' if b == EXT.name else R/b/'vetting_decisions.csv'
        rows = read(path)
        if b != EXT.name:
            original = [r for r in read(R/b/'pulse_events.csv') if float(r['score']) >= 6]
            def match(r):
                return r['label'],float(r['center_btjd']),float(r['duration_days'])
            assert Counter(map(match,original)) == Counter(map(match,rows))
        for r in rows:
            yield channels[r['source_id']], b, r
    for r in read(THREE/'screen/single_metrics.csv'):
        yield 3, THREE.name, r
    # Replace, rather than append, the re-extracted target records.
    for r in read(FOUR/'final_coverage.csv'):
        if int(r['singles']) == 0:
            continue
        sid = r['source_id']
        file = ALT/'screen'/(sid+'.json')
        if not file.exists():
            file = FOUR/'screen/targets'/(sid+'.json')
        events = get(file)['singles']
        assert len(events)==int(r['singles'])
        for e in events:
            yield 4, str(file.parents[1].relative_to(R)) if 'aperture_review' in file.parts else FOUR.name, e


def trigger(job):
    sel, batch, event = job
    keys = ('source_id','tic_id','event_id','label','sector','center_btjd','duration_days',
            'search_bin_days','score','amplitude_ppm','local_snr')
    row = {k:event[k] for k in keys}
    assert float(row['score']) >= 6
    row.update(selection=sel,batch=batch)
    loc = ALT/'processed' if batch.endswith('aperture_review') else DATA
    # lc.metrics uses the processed-file label. Absolute paths select a replacement series.
    label = str(loc/row['label'])
    c,w,dt = [float(row[k]) for k in ('center_btjd','duration_days','search_bin_days')]
    m = lc.metrics(label,c,w,dt)
    row.update(shape=lc.passes(m))
    if m:
        row.update(m)
    return row


def screen(workers):
    records=list(inputs())
    assert len(records)==3018+122+11600+2291+24689
    assert len(records)==len({r['event_id'] for _,_,r in records})
    with ProcessPoolExecutor(workers) as pool:
        rows=list(pool.map(trigger,records,chunksize=70))
    write_table(WORK/'triggers.csv',rows)
    print('Shape screen',Counter((r['selection'],r['shape']) for r in rows))
    print('No TIC',Counter((r['selection'],r['shape']) for r in rows if not r['tic_id']))


def selections():
    return read(WORK/'triggers.csv')


def prior(r):
    n=int(r['selection'])
    return (OLD12 if n<3 else OLD3 if n==3 else FOUR)/'pixels'


def pixel_path(r):
    key=r['event_id']
    for p in [prior(r),WORK/'pixels']:
        if (p/(key+'.json')).is_file() and (p/(key+'.npz')).is_file():
            return p


def requests():
    for r,m in zip(selections(),read(WORK/'motion.csv'),strict=True):
        assert r['event_id']==m['event_id']
        if r['shape']!='True' or not r['tic_id']:
            continue
        width=float(r['duration_days'])
        if width>.5:
            continue
        if float(m['drift'] or 0)>=4 and float(m['sap_snr'] or 0)>=6 and abs(float(m['sky_snr'] or 0))<=3:
            yield r


def rawcut(r):
    path=ROOT/'data/raw/tesscut'/f"vet_tic{r['tic_id']}_s{int(r['sector']):04d}_9x9.zip"
    return path


def inspect(r):
    try:
        if not r['tic_id']:
            return dict(event_id=r['event_id'],error='No TIC assigned')
        rec=pixel_vet.inspect(r)
        assert rec['event_id']==r['event_id']
        return dict(event_id=r['event_id'],status='ok')
    except Exception as exc:
        return dict(event_id=r['event_id'],error=str(exc)[:360])


def fetch(workers):
    from concurrent.futures import as_completed
    import time
    pixel_vet.PIX=WORK/'pixels'
    pixel_vet.PIX.mkdir(exist_ok=True)
    todo=[r for r in requests() if pixel_path(r) is None]
    sectors=defaultdict(set)
    for r in requests():
        sectors[r['tic_id']].add(r['sector'])
    todo.sort(key=lambda r:(not rawcut(r).exists(),len(sectors[r['tic_id']])<2,-float(r['score'])))
    print('Image requests',len(todo),Counter(r['selection'] for r in todo),flush=True)
    pixel_vet.TARGETS={}
    for path in (R/'all_assessed_status.csv',EXT/'tess_matches.csv',THREE/'tess_matches.csv',FOUR/'tess_matches.csv'):
        for star in read(path):
            pixel_vet.TARGETS[star['source_id']]=star
    assert all(r['source_id'] in pixel_vet.TARGETS for r in todo if r['tic_id'])
    start=time.monotonic()
    # Preserve strict-window failures across interrupted runs and flag recovery.
    retried={r['event_id'] for r in todo}
    path=WORK/'errors.csv'
    errors=[s for s in read(path) if s['event_id'] not in retried] if path.exists() else []
    with ThreadPoolExecutor(workers) as pool:
        tasks=[pool.submit(inspect,r) for r in todo]
        for i,job in enumerate(as_completed(tasks),1):
            result=job.result()
            if result.get('error'):
                print(result,flush=True)
                errors.append(result)
            if i%10==0 or i==len(todo):
                print(i,len(todo),'errors',len(errors),'seconds',round(time.monotonic()-start),flush=True)
    write_table(WORK/'errors.csv',errors)


def measure(r):
    key=r['event_id']
    frames.PIX=pixel_path(r)
    if not frames.PIX:
        return
    frames.FRAMES=WORK/'frames'
    try:
        rec=frames.measure(dict(r,review_id=key))
        return rec
    except Exception as exc:
        return dict(event_id=key,error=str(exc))


def stamps(workers):
    (WORK/'frames').mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows=[v for v in pool.map(measure,selections(),chunksize=40) if v]
    print('Sequences',Counter(r.get('image_status','error') for r in rows))
    print('Errors',[r for r in rows if r.get('error')][:4])
    write_table(WORK/'stamps.csv',rows)


def motion(r):
    loc = ALT/'processed' if r['batch'].endswith('aperture_review') else DATA
    data=lc.series(str(loc/r['label']))
    c=float(r['center_btjd'])
    w=float(r['duration_days'])
    dt=float(r['search_bin_days'])
    t=(data['time']-c)/w
    use=np.abs(t)<max(2.5,min(5,.55/w))
    t=t[use]
    result={'event_id':r['event_id']}
    # Constant + linear + quadratic + even/odd localized templates.
    # In a crossing the photocentre changes sign on either side of the pulse.
    def fit(names,kind):
        if not all(k in data for k in names):
            return
        series=np.stack([data[k][use] for k in names],axis=-1)
        finite=np.isfinite(series).all(axis=1)
        x=t[finite]
        if min(sum(x<-.65),sum(x>.65))<4 or min(sum((x>-.65)&(x<0)),sum((x>=0)&(x<.65)))<1:
            return
        y=series[finite]
        y=y-y.mean(axis=0)
        even=np.exp(-.5*(x/.38)**2)
        odd=x*even
        A=np.stack([np.ones(len(x)),x,x*x,even,odd],axis=1)
        pinv=np.linalg.pinv(A)
        beta=pinv@y
        residual=y-A@beta
        cov=residual.T@residual/(len(x)-5)
        if not np.linalg.det(cov)>0:
            return
        if kind=='pos':
            inv=np.linalg.pinv(cov,rcond=1.e-6,hermitian=True)
            result['drift']=np.sqrt(max(0,beta[-1]@inv@beta[-1]))/np.linalg.norm(pinv[-1])
            result['offset']=np.sqrt(max(0,beta[-2]@inv@beta[-2]))/np.linalg.norm(pinv[-2])
        else:
            result[kind+'_snr']=beta[-2,0]/(np.sqrt(cov[0,0])*np.linalg.norm(pinv[-2]))
            result[kind+'_amp']=beta[-2,0]
    fit(['cx','cy'],'pos')
    fit(['sap'],'sap')
    fit(['flux'],'flux')
    fit(['background'],'sky')
    return result


def drift(workers):
    rows=selections()
    with ProcessPoolExecutor(workers) as pool:
        summary=list(pool.map(motion,rows,chunksize=48))
    write_table(WORK/'motion.csv',summary)
    print('Centroids',sum('drift' in r for r in summary),'of',len(rows))


def edge():
    """Recover the two triggers at the bottom of camera 1 CCD 4 in Sector 63."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from urllib.parse import urlencode
    from zipfile import ZipFile, is_zipfile
    from scripts.common.archive import http

    # A target-centred request returned no sector. Shift the image centre about
    # two pixels towards the active rows and retain the Gaia position for photometry.
    tic='49456151'
    rows=[r for r in requests() if r['tic_id']==tic and int(r['sector'])==63]
    assert len(rows)==2
    sid=rows[0]['source_id']
    star=next(s for s in read(FOUR/'tess_matches.csv') if s['source_id']==sid)
    ra,dec=float(star['ra']),float(star['dec'])
    url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode(
        dict(ra=ra-.0044,dec=dec-.0098,x=9,y=9,units='px',sector=63))
    # Isolate the shifted archive from the standard target-centred cache.
    pixel_vet.RAW=WORK/'edge'
    pixel_vet.PIX=WORK/'pixels'
    pixel_vet.TARGETS[sid]=star
    path=pixel_vet.RAW/'tesscut'/rawcut(rows[0]).name
    path.parent.mkdir(exist_ok=True,parents=True)
    if not is_zipfile(path):
        response=http(url,path,max_time=120)
        if response['http_status']!='200':
            raise RuntimeError(response)
    with ZipFile(path) as data:
        name=next(k for k in data.namelist() if k.endswith('.fits'))
        with fits.open(data.open(name)) as hdus:
            header=hdus[1].header
            assert (header['SECTOR'],header['CAMERA'],header['CCD'])==(63,1,4)
            target=WCS(hdus[2].header).world_to_pixel_values(ra,dec)
            assert np.allclose(target,[4.24,2.41],atol=.1)
    recovered=set()
    for row in rows:
        info=pixel_vet.inspect(row)
        assert np.allclose(info['target_pixel'],target)
        assert (ROOT/info['cutout_path']).parent==path.parent
        info.update(url=url,shifted_cutout=True)
        pixel_vet.dump(pixel_vet.PIX/(row['event_id']+'.json'),info)
        recovered.add(row['event_id'])
    errors=[e for e in read(WORK/'errors.csv') if e['event_id'] not in recovered]
    write_table(WORK/'errors.csv',errors)
    print('Edge cutout',target,len(recovered),'triggers')


def flags(workers):
    # The original pixel check uses quality-zero cadences. Re-test failed windows
    # separately allowing only the predicted stray-light bit (2048).
    pixel_vet.PIX=WORK/'pixels'
    STARS={r['source_id']:r for p in (R/'all_assessed_status.csv',EXT/'tess_matches.csv',THREE/'tess_matches.csv',FOUR/'tess_matches.csv') for r in read(p)}
    desired={r['event_id']:r for r in requests()}
    output=[]
    for k,r in desired.items():
        p=pixel_path(r)
        if p and (p==prior(r) or get(p/(k+'.json')).get('allowed_quality_bits',0)==0):
            continue
        if not rawcut(r).is_file():
            continue
        if not p:
            from zipfile import is_zipfile
            if not is_zipfile(rawcut(r)):
                continue
        pixel_vet.TARGETS.setdefault(r['source_id'],STARS.get(r['source_id']))
        result=inspect(dict(r,pixel_allowed_quality_bits=2048))
        output.append(result)
    write_table(WORK/'flags.csv',output)
    print('Supplemental image checks',len(output),Counter(r.get('status','error')for r in output))


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['screen','fetch','stamps','drift','edge','flags'])
    cli.add_argument('--workers',type=int,default=8)
    args=cli.parse_args()
    if args.action=='edge':
        return edge()
    {'screen':screen,'fetch':fetch,'stamps':stamps,'drift':drift,'flags':flags}[args.action](args.workers)


if __name__=='__main__':
    main()
