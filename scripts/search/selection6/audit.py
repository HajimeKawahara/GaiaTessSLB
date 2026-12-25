"""Independently reconcile the survey, photometric files and both signs of each scan."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import io
from pathlib import Path
import re
import time

import numpy as np
from astropy.io import fits

from . import OUT,ROOT,CAT,CONTROL,load,dump,sha
from .roster import BATCHES,index,records
from .phase_control import find,inputs
from scripts.search.selection3_review import clean,write_table

DEST=OUT/'ledger'
SOURCES=DEST/'targets'


def camera(path):
    with path.open('rb') as f:
        header=f.read(23040)
    def value(k):
        m=re.search(k+rb'\s*=\s*([1-4])\s',header)
        return int(m[1]) if m else None
    cam,ccd=value(b'CAMERA '),value(b'CCD ')
    if not cam or not ccd:
        with fits.open(path) as h:
            cam=next((x.header['CAMERA'] for x in h if 'CAMERA' in x.header),None)
            ccd=next((x.header['CCD'] for x in h if 'CCD' in x.header),None)
    return cam,ccd


def audit(task):
    part,sid=task
    base=BATCHES[part]
    output=SOURCES/(sid+'.json')
    source=base/'targets'/output.name
    if output.exists():
        prev=load(output)
        if prev['source_sha256']==sha(source):
            return
    a=load(source)
    assert a['complete'] and a['source_id']==sid
    t=a['match']
    assert t['source_id']==sid
    assert t['sample_sha256']==sha(ROOT/t['orbit_sample_path'])
    tic=t['tic_id']
    if tic:
        assert float(t['tic_epoch_separation_arcsec'])<=1.
    if int(sid) in CONTROL:
        assert tic==CONTROL[int(sid)]
    footprint=set(a['coverage']['footprint_sectors'])
    supplied=set(map(int,t.get('supplied_sector_numbers','').split()))
    requested=footprint|supplied
    assert len(requested)==a['requested_sectors']
    excluded={r['sector_number']:r for r in a['unusable_sectors']}
    p=float(t['period_days'])
    info=dict(source_id=sid,tic_id=tic,sample=part,tic_match=t['tic_match'],
              offset_arcsec=t.get('tic_epoch_separation_arcsec'),requested=len(requested),
              searched=a['searched_sectors'],unavailable=len(excluded),
              singles=a['positive_single_triggers'],negative_singles=0,sector_only=0,
              both_sign_peaks=0,periodic_evaluated=bool(a['periodic_result']),
              nominal_single=p>=10,nominal_periodic=p<50)
    data=[]
    pairs=[]
    count=0
    used=0
    for s in sorted(requested):
        file=base/'sectors'/f'{sid}_s{s:04d}.json'
        rec=load(file)
        row=dict(source_id=sid,tic_id=tic,sector=s,in_footprint=s in footprint,
                 supplied=s in supplied,usable=rec['complete'],sector_sha256=sha(file))
        if not rec['complete']:
            assert s in excluded and excluded[s]==rec
            row.update(reason=rec['error'])
            pairs.append(row)
            continue
        assert s not in excluded
        m=rec['sector']
        assert (m['source_id'],m['tic_id'],int(m['sector']))==(sid,tic,s)
        phot=ROOT/m['path']
        processed=base/'processed'/(m['label']+'.npz')
        assert m['sha256']==sha(phot),str(phot)
        cam,ccd=camera(phot)
        with np.load(processed) as z:
            tm=z['time']
            f=z['search_flux']
            assert len(tm)==m['usable_30min_bins']==len(f) and len(tm)>=50
            assert np.isfinite(tm).all() and (np.diff(tm)>=0).all() and np.isfinite(f).all()
            assert tm[0]==m['start_btjd'] and tm[-1]==m['stop_btjd']
        assert bool(m['single_event_search_performed'])==(p>=10)
        if p<10:
            assert not rec['events']
        if p<50:
            data.append((tm,f,m['search_bin_days'],s))
        scores=[e['score'] for e in rec['events']]
        pos=sum(v>=6 for v in scores)
        neg=sum(v<=-6 for v in scores)
        info['negative_singles']+=neg
        info['both_sign_peaks']+=len(scores)
        info['sector_only']+=int(m['provenance']=='TESScut aperture')
        count+=pos
        used+=1
        row.update(provenance=m['provenance'],column=m.get('flux_column'),camera=cam,ccd=ccd,
                   search_bin_days=m['search_bin_days'],first_btjd=tm[0],last_btjd=tm[-1],
                   n=len(tm),positive=pos,negative=neg,max_positive=max(scores+[0.]),
                   max_negative=-min(scores+[0.]),file=m['path'],raw_sha256=m['sha256'],
                   series=m['label'],series_sha256=sha(processed))
        pairs.append(row)
    assert len(pairs)==len(requested)==len(excluded)+used and used==info['searched']
    assert count==info['singles']
    if data and a['periodic_result']:
        e=a['periodic_result']
        assert not e['period_grid_capped']
        t0,y,order,blocks,noise=inputs(t,e,data)
        neg=find(t0[order],y[order],noise,blocks,-1)
        info.update(periodic_snr=e['formal_depth_snr'],periodic_days=e['period_days'],
                    periodic_positive=e['formal_depth_snr']>=6,periodic_negative=neg['score']>=6,
                    periodic_min_snr=neg['score'],dip_period=neg['period'],dip_epoch=neg['center'],
                    dip_days=neg['width'],dip_ppm=neg['depth'],
                    grid_refined=bool(e.get('initial_grid_capped')),trials=e['period_grid_points'])
    else:
        assert not a['periodic_result']
    dump(output,clean(dict(source_sha256=sha(source),sample_sha256=t['sample_sha256'],
                           coverage=info,sectors=pairs)))


def collect():
    targets=index(CAT/'targets.csv')
    files=sorted(SOURCES.glob('*.json'))
    assert set(targets)=={p.stem for p in files}
    stats=Counter()
    provenance=Counter()
    peak=Counter()
    coverage=[]
    products=DEST/'sectors.csv.gz'
    keys=('source_id tic_id sector in_footprint supplied usable reason provenance column camera ccd '
          'search_bin_days first_btjd last_btjd n positive negative max_positive max_negative '
          'file raw_sha256 series series_sha256 sector_sha256').split()
    with gzip.GzipFile(filename=products,mode='wb',mtime=0) as out,io.TextIOWrapper(out,newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=keys)
        writer.writeheader()
        for f in files:
            item=load(f)
            r=item['coverage']
            assert r['source_id']==f.stem and r['sample']==targets[f.stem]['sample']
            writer.writerows(item['sectors'])
            for v in item['sectors']:
                if v['usable']:
                    provenance[v['provenance']]+=1
                    stats['camera_unavailable']+=int(not(v.get('camera') and v.get('ccd')))
            for k in ['requested','searched','unavailable','singles','negative_singles',
                      'periodic_positive','periodic_negative','periodic_evaluated','both_sign_peaks','grid_refined']:
                stats[k]+=int(r.get(k,0))
            stats['targets']+=1
            stats['with_photometry']+=int(r['searched']>0)
            stats['no_matching_tic']+=int(not r['tic_id'])
            stats['searched_singles']+=int(r['searched']>0 and r['nominal_single'])
            stats['searched_short_without_bls']+=int(r['searched']>0 and r['nominal_periodic'] and not r['periodic_evaluated'])
            peak[('+' if r.get('periodic_positive') else '.')+('-' if r.get('periodic_negative') else '.')]+=int(r['periodic_evaluated'])
            coverage.append(dict(r,source_sha256=item['source_sha256'],sample_sha256=item['sample_sha256'],
                                 ledger_sha256=sha(f)))
    for base in BATCHES.values():
        assert not load(base/'unresolved.json')
        assert load(base/'progress.json')['stage']=='complete'
    expected=sum(load(d/'selection.json')['targets'] for d in BATCHES.values())
    assert stats['targets']==expected and sum(provenance.values())==stats['searched']
    assert stats['searched']+stats['unavailable']==stats['requested']
    write_table(DEST/'sources.csv',coverage)
    result=dict(counts=stats,products=provenance,periodic_signs=peak,
                source_sha256=sha(DEST/'sources.csv'),sectors_sha256=sha(products))
    dump(DEST/'summary.json',result)
    print(result,flush=True)


def run(workers,watch,limit):
    SOURCES.mkdir(exist_ok=True,parents=True)
    inputs=[Path(__file__),Path(__file__).with_name('phase_control.py'),
            Path(__file__).with_name('roster.py'),CAT/'targets.csv',
            *[v/'run_manifest.json' for v in BATCHES.values()]]
    state={str(f.relative_to(ROOT)):sha(f) for f in inputs}
    marker=DEST/'manifest.json'
    if marker.exists():
        assert state==load(marker)
    else:
        dump(marker,state)
    seen=set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=all(load(d/'progress.json')['stage']=='complete' for d in BATCHES.values())
            for part,d in BATCHES.items():
                todo=[(part,p.stem) for p in sorted((d/'targets').glob('*.json'))
                      if p.stem not in seen and load(p)['complete']]
                if limit:
                    todo=todo[:limit]
                for i,_ in enumerate(pool.map(audit,todo,chunksize=8),1):
                    if i%500==0:
                        print('Verified',part,i,len(todo),flush=True)
                seen.update(s for _,s in todo)
                print('Verified',part,len(todo),'total',len(seen),flush=True)
            if limit:
                return
            if final:
                break
            if not watch:
                return
            time.sleep(240)
    collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--limit',type=int,default=0)
    run(**vars(cli.parse_args()))
