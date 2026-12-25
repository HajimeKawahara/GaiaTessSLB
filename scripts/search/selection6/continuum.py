"""Check repeat centers against both wings with no time-domain trend fit.

Use the raw pixel-response estimate and the unfiltered archive aperture
where available. Hold the chosen times fixed. Compare the central median
with each adjacent continuum median. Keep the two contrasts separate and
also record a symmetric midpoint contrast. Do not combine the two sources
of photometry or interpret the overlapping offsets as independent trials.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np
from scripts.pixels.tic52869343 import mad
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT,OUT,ROOT,dump,load,sha
from . import dip_masks,repeat_images
from .epoch_checks import pin
from .roster import BATCHES,records,index
from .catalog import write

LABELS = ('left','right','mid')
BANDS = np.array([-3.,-.75,-.40,.40,.75,3.])
EXAMPLES = {'274625582','232617745','398879802','375496897','20527470','289538700',
            '309409885','92442500','390349461','138212216','149179763','157999789'}


def contrasts(t,y,cadence,centers,width):
    """Return ppm differences. Count finite in-band samples on both sides."""
    assert len(t)==len(y) and np.isfinite(t).all() and np.all(np.diff(t)>=0)
    assert width>0 and cadence>0
    limit = np.maximum(3,np.ceil(.60*width*np.diff(BANDS)[::2]/cadence)).astype(int)
    edges = np.searchsorted(t,centers[:,None]+BANDS[None,:]*width)
    value = np.full((len(centers),3),np.nan)
    for i,row in enumerate(edges):
        j = [y[u:v] for u,v in zip(row[::2],row[1::2],strict=True)]
        if any(len(a)<m for a,m in zip(j,limit,strict=True)):
            continue
        a,b,d = [np.median(x) for x in j]
        value[i] = [b-a,b-d,b-.5*(a+d)]
    return value


def measure(times,flux,dt,observed,comparison,w,p):
    """Same windows in one sector, excluding offsets that reuse the pulse core."""
    good = np.isfinite(times)&np.isfinite(flux)
    t,y = times[good],flux[good]
    if not len(t) or 3.4*w>=.5*p:
        return [{} for tc in observed]
    phases = ((comparison-observed[0]+.5*p)%p)-.5*p
    ctrl = comparison[abs(phases)>=3.4*w]
    diffs = contrasts(t,y,dt,np.r_[observed,ctrl],w)
    ref = diffs[len(observed):]
    ref = ref[np.isfinite(ref).all(axis=1)]
    if len(ref)<25:
        return [{} for tc in observed]
    bias = np.median(ref,axis=0)
    scale = np.array([mad(v) for v in ref.T])
    if not np.isfinite(scale).all() or min(scale)<=0:
        return [{} for tc in observed]
    ans = []
    for v in diffs[:len(observed)]:
        if not np.isfinite(v).all():
            ans.append({})
            continue
        row = dict(shifts=len(ref),above=bool(v[0]>0 and v[1]>0))
        for j,key in enumerate(LABELS):
            row[key+'_raw'] = v[j]
            row[key+'_bias'] = bias[j]
            row[key+'_ppm'] = v[j]-bias[j]
            row[key+'_err'] = scale[j]
            row[key+'_snr'] = (v[j]-bias[j])/scale[j]
            row[key+'_ge'] = np.count_nonzero(ref[:,j]>=v[j])
        ans.append(row)
    return ans


def combined(rows,name):
    values = [r for r in rows if name+'_shifts' in r]
    tests = {name+'_above':sum(v[name+'_above'] for v in values)}
    for side in LABELS:
        tag = name+'_'+side
        visits = [dict(cycle=r['cycle'],sector=r['sector'],amplitude_ppm=r[tag+'_ppm'],
                       error_ppm=r[tag+'_err']) for r in values]
        q = summary(visits)
        tests.update({tag+'_'+k:q.get(k) for k in ('ppm','err','snr','other_snr','min_sector_snr','chi2dof')})
        if side=='mid':
            tests.update({name+'_'+k:q[k] for k in ('cycles','sectors','positive')})
    if values:
        tests[name+'_lower_snr'] = min(tests[name+'_'+k+'_snr'] for k in ('left','right'))
        if len(values)>1:
            tests[name+'_lower_other_snr'] = min(tests[name+'_'+k+'_other_snr'] for k in ('left','right'))
    return tests


def check(row):
    sid,key = row['source_id'],row['event_id']
    base = BATCHES[row['sample']]
    path = OUT/'repeat_images/fits'/(key+'.json.gz')
    pins = {}
    pin(pins,path)
    archive = json.loads(gzip.decompress(path.read_bytes()))
    prior = archive['summary']
    assert prior['event_id']==key and prior['source_id']==sid
    c,p,w = [float(row[k]) for k in ('center_btjd','period_days','fit_duration_days')]
    info = {k:row[k] for k in ('tic_id','event_id','source_id','kind','priority','no_nss_solution','new_source')}
    groups = defaultdict(list)
    for r in archive['visits']:
        groups[int(r['sector'])].append(r)
    rows = []
    for s,group in groups.items():
        measured = []
        for r in group:
            tc = float(r['center_btjd'])
            assert abs(tc-c-int(r['cycle'])*p)<1.e-6 and float(r['duration_days'])==w
            q = dict(info,sector=s,cycle=int(r['cycle']),center_btjd=tc,width=w,image_status=r['status'])
            if r['status']=='measured':
                q.update(previous_pc4=r['pc4_snr'])
                measured.append((q,r))
            rows.append(q)
        if not measured:
            continue
        source = base/'sectors'/f'{sid}_s{s:04d}.json'
        pin(pins,source)
        meta = load(source)['sector']
        assert meta['source_id']==sid and meta['sector']==s
        lc = base/'processed'/(meta['label']+'.npz')
        pin(pins,lc)
        with np.load(lc) as data:
            t,y = data['time'],data['sap']
        a = dip_masks.image(sid,s,row,c,p,w,archive,pins)
        ctrl = {k:np.array(z) for k,z in archive['details'][str(s)]['controls'].items()}
        first = measured[0][1]
        q,_ = repeat_images.one(a,first,ctrl,w,min(.39*p,max(.75,2.5*w)))
        assert np.isclose(q['pc4_ppm'],first['pc4_ppm'],atol=.001,rtol=1.e-6)
        centers = np.array([z['center_btjd'] for z,_ in measured])
        for name,times,flux,cadence in [('prf',a.times,a.flux,a.cad),('sap',t,1.e6*y,meta['search_bin_days'])]:
            values = measure(times,flux,cadence,centers,ctrl['time'],w,p)
            for (q,_),v in zip(measured,values,strict=True):
                q.update({name+'_'+k:x for k,x in v.items()})
    assert len(rows)==prior['wanted'] and len({v['cycle'] for v in rows})==len(rows)
    out = dict(info,period_days=p,center_btjd=c,width=w,visits=len(rows),images=prior['measured'],
               **combined(rows,'prf'),**combined(rows,'sap'))
    return clean(out),clean(rows),pins


def run(smoke,quick,workers):
    assert smoke or not quick
    dest = OUT/('smoke/continuum' if smoke else 'continuum')
    table = dest if smoke else CAT
    dest.mkdir(parents=True,exist_ok=True)
    pins,files = {},{}
    for name in ('controls.csv','repeated.csv'):
        pin(pins,CAT/name)
    known = set(index(CAT/'controls.csv','event_id'))
    tests = list(records(CAT/'repeated.csv'))
    assert len(tests)==290 and len(known)==4
    tests.sort(key=lambda r:(r['event_id'] not in known,r['tic_id'] not in EXAMPLES,r['event_id']))
    if quick:
        tests = [r for r in tests if r['event_id'] in known or r['tic_id'] in EXAMPLES]
    events,visits = [],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,rows,inputs) in enumerate(pool.map(check,tests),1):
            for name,h in inputs.items():
                assert pins.setdefault(name,h)==h
            events.append(q)
            visits.extend(rows)
            if i%25==0 or i<=18:
                print(i,q['tic_id'],q['prf_cycles'],q['prf_above'],
                      *[round(q.get(k) or 0,2) for k in ['prf_left_snr','prf_right_snr','prf_mid_snr',
                        'prf_lower_other_snr','sap_left_snr','sap_right_snr']],flush=True)
    assert len({q['event_id'] for q in events})==len(tests)
    assert len({(r['event_id'],r['cycle']) for r in visits})==len(visits)
    controls = [q for q in events if q['event_id'] in known]
    assert len(controls)==4 and all(q['prf_cycles'] for q in controls)
    for name,data in [('continuum.csv',events),('continuum_visits.csv.gz',visits)]:
        write(table/name,data)
        files[name] = sha(table/name)
    stats = dict(events=len(events),visits=len(visits),prf=sum(r['prf_cycles'] for r in events),
                 sap=sum(r['sap_cycles'] for r in events),
                 used=sum(r['prf_cycles']>0 for r in events),image_status=Counter(r['image_status'] for r in visits))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--quick',action='store_true')
    run(**vars(cli.parse_args()))
