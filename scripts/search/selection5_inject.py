"""Compare single-pulse recovery across G bins, conditional on a covered window."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import sys

import numpy as np
from scripts.common.pulse_search import PROCESSED, fit_pulse, template, search
from scripts.search.selection5_fetch import OUT
from scripts.search.selection4_parent import ROOT, read, dump
from scripts.search.selection3_review import write_table


def trial(args):
    row,files,bin_id=args
    sid=row['source_id']
    rng=np.random.default_rng(int(sid)+20261219)
    rng.shuffle(files)
    for path in files:
        rec=json.loads(path.read_text())
        if not rec['complete']:continue
        meta=rec['sector']
        if (meta['point_to_point_ppm'] or 0)<5:continue
        with np.load(PROCESSED/(meta['label']+'.npz')) as data:
            t,y=data['time'],data['search_flux']
        if np.ptp(t)<5:continue
        dt=meta['search_bin_days']
        widths=[v['duration_days'] for v in meta['duration_scales']]
        assert .5 in widths
        for center in rng.uniform(t.min()+2,t.max()-2,40):
            if not fit_pulse(t,y,center,.5,bin_days=dt):continue
            if any(e['score']>=6 and abs(center-e['center_btjd'])<.25 for e in rec['events']):continue
            result=dict(bin_id=bin_id,source_id=sid,g_mag=row['g_mag'],sector=meta['sector'],
                product=meta['provenance'],scatter_ppm=meta['point_to_point_ppm'],btjd=center)
            for ppm in (1000,3000,5000):
                shifted=y+template(t,center,.5)*ppm/1e6
                events,_=search(t,shifted,durations=widths,bin_days=dt)
                result['score_'+str(ppm)]=max([e['score'] for e in events if e['sign']==1 and
                    abs(e['center_btjd']-center)<.25]+[0])
            return result
    return None


def run(bin_id,n=150):
    lo,hi=[(12,13),(13,13.5),(13.5,14)][bin_id]
    folder=ROOT/'results/compact_remaining_20261210' if bin_id==0 else OUT
    targets=[r for r in read(folder/'targets.csv') if 'WD'==r['mode'] and lo<=float(r['g_mag'])<hi
             and float(r['period_days'])>=50]
    np.random.default_rng(20261219+bin_id).shuffle(targets)
    by_star=defaultdict(list)
    for path in (folder/'sectors').glob('*.json'):
        by_star[path.name.split('_')[0]].append(path)
    results=[]
    dest=OUT/'injection'
    dest.mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:
        for start in range(0,len(targets),10):
            args=[(t,sorted(by_star[t['source_id']]),bin_id) for t in targets[start:start+10]]
            for r in pool.map(trial,args):
                if r:results.append(r)
            write_table(dest/f'bin{bin_id}.csv',results[:n])
            print('Trials',bin_id,'completed',len(results),'of',n,flush=True)
            if len(results)>=n:break
    assert len(results)>=n
    counts={k:sum(r[k]>=6 for r in results[:n]) for k in ['score_1000','score_3000','score_5000']}
    dump(dest/f'bin{bin_id}.json',dict(g=[lo,hi],n=n,counts=counts,
         median_noise_ppm=float(np.median([r['scatter_ppm'] for r in results[:n]])),
         scope='One injected 0.5-day pulse per amplitude per WD-channel source after detrending. Random covered sector and time without a pre-existing score >=6. Recovery requires score >=6 within 0.25 d. Conditional diagnostic only.'))
    print(counts)


if __name__=='__main__':
    run(int(sys.argv[1]))
