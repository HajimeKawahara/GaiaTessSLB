"""Timed difference images for isolated event review candidates from both samples."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import numpy as np
from astropy.io import fits

from . import OUT, ROOT, BATCH, dump, load, sha
from .roster import BATCHES
from scripts.search.selection3_review import clean,write_table

os.environ['GAIA_TESS_BATCH']=BATCH
from scripts.pixels import pixel_vet
from scripts.search import selection12_single_frames as frames

DEST=OUT/'image_checks'
PIX=DEST/'pixels'
FRAMES=DEST/'frames'
EVENTS=DEST/'results'
pixel_vet.PIX=frames.PIX=PIX
frames.FRAMES=FRAMES


def queue(part,paths):
    """Every high-priority, widened and native-curve follow-up event."""
    for path in paths:
        review=load(path)
        if not review['measurements'] or not any(q['kind']=='single' for q in review['measurements']):
            continue
        base=BATCHES[part]
        input_path=base/'screen/targets'/path.name
        assert review['input']==sha(input_path)
        events=load(input_path)['events']
        assert len(events)==len(review['measurements'])
        for e,x in zip(events,review['measurements']):
            assert e['event_id']==x['event_id']
            if e['kind']!='single' or not (e['inspect'] or x['follow'] or (x['native_shape'] and x['plausible'])):
                continue
            record=EVENTS/(e['event_id']+'.json')
            if record.exists() and load(record)['image_status']!='error':
                continue
            item={k:e[k] for k in ['source_id','tic_id','event_id','sector','duration_days','center_btjd','raw_ppm']}
            yield dict(item,sample=part,focus=x['focus'])


def outside_bh():
    for sid,r in load(OUT/'bh_outside_fits/results.json').items():
        for e in r['events']:
            key=f"table_{sid}_s{e['sector']:04d}_t{e['center_btjd']:.6f}"
            record=EVENTS/(key+'.json')
            if record.exists() and load(record)['image_status']!='error':
                continue
            yield dict(event_id=key,source_id=sid,tic_id=r['target']['tic_id'],sample='outside_fits',
                       sector=e['sector'],center_btjd=e['center_btjd'],duration_days=e['duration_days'],
                       raw_ppm=e['amplitude_ppm'],focus=False)


def motion(data):
    """A displacement is reported only when both halves have a resolved maximum."""
    xy=data['target']
    values=[]
    for image in [data['early'],data['late']]:
        ok=np.isfinite(image)
        if ok.sum()<15:
            return {}
        v=image-np.nanmedian(image)
        sig=1.4826*np.nanmedian(abs(v))
        if np.nanmax(v)<=5*sig:
            return {}
        y,x=np.unravel_index(np.nanargmax(v),v.shape)
        inside=np.hypot(*np.indices(v.shape)-np.array([y,x])[:,None,None])<1.55
        w=np.where(inside & ok & (v>2*sig),v,0.)
        if not w.sum()>0:
            return {}
        values.append(np.array([np.sum(q*w)/w.sum() for q in np.indices(v.shape)[::-1]]))
    return dict(half_motion_pix=np.linalg.norm(values[1]-values[0]),
                early_dist_pix=np.linalg.norm(values[0]-xy),late_dist_pix=np.linalg.norm(values[1]-xy))


def test(e):
    key=e['event_id']
    sid=e['source_id']
    if e['sample']=='outside_fits':
        t=load(OUT/'bh_outside_fits/results.json')[sid]['target']
    else:
        t=load(BATCHES[e['sample']]/'targets'/(sid+'.json'))['match']
    assert t['tic_id']==e['tic_id']
    pixel_vet.TARGETS[sid]=t
    item=dict(e,tic_id=e['tic_id'] or 'unmatched_gaia'+sid,review_id=key)
    r=dict(e)
    try:
        try:
            metadata=pixel_vet.inspect(item)
        except (ValueError,np.linalg.LinAlgError) as exc:
            r['strict_problem']=str(exc)
            metadata=None
        if metadata is None or metadata['in_event_image_cadences']<2:
            # Relax only a single FFI quality bit and record the exception.
            alternate=dict(item,pixel_allowed_quality_bits=2048)
            try:
                metadata=pixel_vet.inspect(alternate)
            except (ValueError,np.linalg.LinAlgError) as exc:
                r['quality_problem']=str(exc)
        if metadata is None or metadata['in_event_image_cadences']<2:
            r.update(image_status='insufficient')
        else:
            path=ROOT/metadata['cutout_path']
            assert metadata['source_id']==sid and abs(metadata['center_btjd']-e['center_btjd'])<1.e-8
            header=fits.getheader(path,1)
            assert int(header['SECTOR'])==e['sector']
            r.update(camera=header['CAMERA'],ccd=header['CCD'],cutout=metadata['cutout_path'],
                     cutout_sha256=sha(path),quality_bits=metadata['allowed_quality_bits'])
            a=frames.measure(item)
            assert a['event_id']==key
            r.update({k:v for k,v in a.items() if k not in ['review_id','cutout_url']})
            with np.load(PIX/(key+'.npz')) as data:
                r.update(motion(data))
            r['frames_sha256']=sha(FRAMES/(key+'.npz'))
            r['pixel_sha256']=sha(PIX/(key+'.npz'))
    except Exception as exc:
        r.update(image_status='error',message=repr(exc)[:300])
        print('Retry later',key,r['message'],flush=True)
    dump(EVENTS/(key+'.json'),clean(r))
    return r['image_status']


def measure(batch,pool):
    by=defaultdict(list)
    for event in batch:
        by[event['source_id']].append(event)
    if not by:
        return
    def order(k):
        return not any(e['focus'] for e in by[k])
    status=Counter()
    for result in pool.map(source,[by[k] for k in sorted(by,key=order)]):
        status.update(result)
    print('Done',len(by),dict(status),flush=True)


def source(events):
    return [test(e) for e in events]


def run(workers,watch):
    for folder in [DEST,PIX,FRAMES,EVENTS]:
        folder.mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(pixel_vet.__file__),Path(frames.__file__),
           ROOT/'scripts/common/pulse_search.py',ROOT/'scripts/common/archive.py',
           OUT/'bh_outside_fits/results.json']+[d/'review/manifest.json' for d in BATCHES.values()]
    state={str(p.relative_to(ROOT)):sha(p) for p in files}
    marker=DEST/'manifest.json'
    if marker.exists():
        assert load(marker)==state
    else:
        dump(marker,state)
    seen=set()
    with ProcessPoolExecutor(workers) as pool:
        measure(list(outside_bh()),pool)
        while True:
            done=all((d/'review/summary.json').exists() for d in BATCHES.values())
            for part,base in BATCHES.items():
                paths=[p for p in (base/'review/targets').glob('*.json') if p.stem not in seen]
                batch=list(queue(part,paths))
                seen.update(p.stem for p in paths)
                print(part,len(paths),len(batch),flush=True)
                measure(batch,pool)
            if done:
                break
            if not watch:
                return
            time.sleep(180)
        for _ in range(2):
            retry=[]
            for f in EVENTS.glob('*.json'):
                event=load(f)
                if event['image_status']=='error':
                    retry.append({k:event[k] for k in ('event_id','source_id','sample','sector','tic_id',
                                                          'duration_days','center_btjd','raw_ppm','focus')})
            if not retry:
                break
            measure(retry,pool)
    rows=[load(f) for f in sorted(EVENTS.glob('*.json'))]
    summary=dict(events=len(rows),sources=len({r['source_id'] for r in rows}),
                 image_status=Counter(r['image_status'] for r in rows))
    write_table(DEST/'measurements.csv',rows)
    dump(DEST/'summary.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
