"""Check for isolated or drifting dimmings beside fixed recurrent pulse times.

The two-visit cases cannot use the multi-visit training rule in flanks.
Search a signed dip grid in the original survey flux separately for each
visit, allowing a different displacement on each. Never move a pulse,
exclude a point in its core, or optimize the mask on the remeasured PRF
contrast. Apply the same relative exclusions to all off-time windows.
The grid maximum is descriptive and carries a trials penalty.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np

from scripts.pixels.tic52869343 import mad,pulse
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import ROOT,OUT,CAT,load,dump,sha,prf,flanks,repeat_images
from .roster import BATCHES,records,index
from .catalog import write
from .epoch_checks import pin
from .image_visits import find

THRESHOLD = 6.
RADIUS = .75
EXAMPLES = ('349091983','153838604','341688154','182273653','65659135')
PLACE = OUT/'dip_masks'


def exclusion(t,w,shift,span):
    return (abs(t)>.5*w)&(abs(t-shift)<RADIUS*span)


def detect(time,flux,cad,v,p):
    visit = {k:float(v[k]) for k in ('center_btjd','duration_days','noise_ppm')}
    visit.update(cycle=int(v['cycle']),sector=int(v['sector']))
    a = flanks.measure(time,flux,cad,visit,p)
    if a is None or not a['good'].any():
        return dict(checked=False,masked=False),None
    j = np.argmax(np.where(a['good'],a['score'],-np.inf))
    shift,span = flanks.GRID[j]*a['width']
    z = a['score'][j]
    m = exclusion(a['t'],a['width'],shift,span)
    enabled = z>=THRESHOLD and m.any()
    info = dict(checked=True,masked=bool(enabled),offset=shift,span=span,depth=a['depth'][j],depth_snr=z,
               survey_before=a['height'],survey_joint=a['height']+a['depth'][j]*a['hp'][j],
               survey_uncertainty=a['error'],excluded=int(m.sum()) if enabled else 0)
    keep = ~m if enabled else np.ones(len(a['t']),bool)
    assert keep[a['h']>0].sum()>0
    h,y,b = a['h'][keep],a['y'][keep],a['basis'][keep]
    sig = h-b@np.linalg.lstsq(b,h,rcond=1.e-10)[0]
    if sig@sig>.01:
        info.update(survey_after=y@sig/(sig@sig),survey_err=a['noise']/np.linalg.norm(sig))
    panel = dict(days=a['t'].tolist(),survey=a['y'].tolist(),keep=keep.tolist())
    return info,panel


def statistic(a,center,w,half,dip,profile=False):
    """Return amplitude times template norm in the masked design."""
    lo,hi = np.searchsorted(a.times,[center-half,center+half])
    dt = a.times[lo:hi]-center
    mask = exclusion(dt,w,dip['offset'],dip['span'])
    inside = abs(dt)<w/2
    assert not (inside&mask).any()
    if min(sum((sgn*dt>w/2)&~mask) for sgn in [-1,1])<4 or inside.sum()<max(3,.7*w/a.cad):
        return None
    t = dt[~mask]
    y = a.flux[lo:hi][~mask]
    h = pulse(t,w,a.cad)
    basis = np.vander(t/half,3,increasing=True)
    comp = a.components[lo:hi][~mask,:8]
    comp = comp/np.maximum(1.e-15,np.linalg.norm(comp,axis=0))
    design = np.column_stack([basis,comp])
    scores = []
    for pc in (0,4,8):
        X = design[:,:3+pc]
        v = h-X@np.linalg.lstsq(X,h,rcond=1.e-10)[0]
        power = v@v
        if power<max(.002*(h@h),1.e-7):
            return None
        norm = np.sqrt(power)
        assert abs(v@h/power-1.)<1.e-7
        scores.append([v@y/norm,norm])
        if pc==4 and profile:
            beta = np.linalg.lstsq(X,y-(v@y/power)*h,rcond=1.e-10)[0]
            curve = y-X@beta
    if profile:
        bins = np.floor(t/max(a.cad,w/18))
        view = np.array([[np.mean(z[bins==b]) for z in (t,curve,h)] for b in np.unique(bins[abs(t)<2.4*w])])
        return np.asarray(scores),view,int(mask.sum())
    return np.asarray(scores)[:,0]


def refit(a,v,w,half,dip,control,panel):
    center = float(v['center_btjd'])
    result = statistic(a,center,w,half,dip,True)
    if result is None:
        return dict(result='insufficient baseline')
    values,profile,n = result
    inputs = [statistic(a,t,w,half,dip) for t in control['time']]
    ref = np.asarray([z for z in inputs if z is not None])
    if len(ref)<25:
        return dict(result='insufficient comparisons')
    info = dict(result='measured',image_excluded=n,comparisons=len(ref))
    for j,k in enumerate(('native','pc4','pc8')):
        y,root = values[j]
        zero,scale = np.median(ref[:,j]),mad(ref[:,j])
        assert scale>0
        ppm,err = (y-zero)/root,scale/root
        info.update({k+'_ppm':ppm,k+'_error':err,k+'_snr':ppm/err,k+'_ge':sum(ref[:,j]>=y),
                     k+'_relative_power':(root/float(v[k+'_power_root']))**2})
        if j==1 and panel is not None:
            profile[:,1] -= zero/root
            panel['curve'] = profile.tolist()
    return info


def image(sid,sector,star,c,p,w,previous,pins):
    cube = find(sid,f's{sector:04d}.json')
    field = find(sid,'field.json')
    table = field.with_suffix('.csv')
    for f in (cube,field,table):
        pin(pins,f,previous['inputs'][str(f.relative_to(ROOT))])
    rows = sorted(records(table),key=lambda x:x['source_id']!=sid)
    assert rows[0]['source_id']==sid and star['source_id']==sid
    a = prf.calibrate(cube,rows,c,p,w)
    for name,digest in a.cal['inputs'].items():
        assert previous['inputs'][name]==digest
        pin(pins,ROOT/name,digest)
    stamp = 'start_s0001' if sector<4 else 'start_s0004'
    pin(pins,ROOT/f'data/raw/prf/{stamp}_cam{a.cam}_ccd{a.ccd}.html')
    repeat_images.prepare(a)
    return a


def combine(items,method):
    v = [dict(sector=r['sector'],cycle=r['cycle'],amplitude_ppm=r[method+'_ppm'],error_ppm=r[method+'_error'])
         for r in items if method+'_ppm' in r]
    q = summary(v)
    return {method+'_'+k:q.get(k) for k in ('cycles','positive','ppm','err','snr','other_snr','chi2dof')}


def case(star):
    sid,key,tic = star['source_id'],star['event_id'],star['tic_id']
    base = BATCHES[star['sample']]
    pins = {}
    path = OUT/'repeat_images/fits'/(key+'.json.gz')
    pin(pins,path)
    archive = json.loads(gzip.decompress(path.read_bytes()))
    previous = archive['summary']
    assert previous['source_id']==sid and previous['event_id']==key and previous['tic_id']==tic
    c,p,w = [float(star[k]) for k in ['center_btjd','period_days','fit_duration_days']]
    half = min(.39*p,max(.75,2.5*w))
    visits = archive['visits']
    meta = dict(event_id=key,source_id=sid,tic_id=tic)
    groups = defaultdict(list)
    for v in visits:
        groups[int(v['sector'])].append(v)
    rows,panels = [],[]
    for s,group in groups.items():
        file = base/'sectors'/f'{sid}_s{s:04d}.json'
        pin(pins,file)
        m = load(file)['sector']
        assert m['sector']==s and m['source_id']==sid
        lc = base/'processed'/(m['label']+'.npz')
        pin(pins,lc)
        with np.load(lc) as f:
            t,flux = f['time'],f['flux']
        a = None
        for v in group:
            tc = float(v['center_btjd'])
            cycle = int(v['cycle'])
            assert abs(tc-c-cycle*p)<1.e-6 and abs(w-float(v['duration_days']))<1.e-9
            dip,panel = detect(t,flux,m['search_bin_days'],v,p)
            row = dict(meta,sector=s,cycle=cycle,center_btjd=tc,width=w,original=v['status'],
                       result='not measured',**dip)
            if v['status']=='measured':
                row.update(original_ppm=v['pc4_ppm'],original_error=v['pc4_error'],original_snr=v['pc4_snr'])
                detail = archive['details'][str(s)]
                if dip['masked']:
                    if a is None:
                        a = image(sid,s,star,c,p,w,archive,pins)
                    ctrl = {k:np.array(z) for k,z in detail['controls'].items()}
                    check,_ = repeat_images.one(a,v,ctrl,w,half)
                    assert np.isclose(check['pc4_ppm'],v['pc4_ppm'],atol=.001,rtol=1.e-6),(key,s,cycle)
                    row.update(refit(a,v,w,half,dip,ctrl,panel))
                else:
                    row.update(result='retained',image_excluded=0,comparisons=v['shifts'])
                    for mode in repeat_images.MODES:
                        for suffix in ('_ppm','_error','_snr','_ge'):
                            row[mode+suffix] = v[mode+suffix]
                if panel is not None and (tic in EXAMPLES or star['priority']=='reference'):
                    panel.update(sector=s,cycle=cycle,width=w,dip=dip,
                              original=detail['phases'][str(cycle)],pc4=row.get('pc4_ppm'))
                    panels.append(panel)
            rows.append(row)
    out = dict(meta,priority=star['priority'],kind=star['kind'],new_source=star['new_source'],
              no_nss_solution=star['no_nss_solution'],period_days=p,width=w,
              visits=len(visits),checked=sum(r['checked'] for r in rows),masked=sum(r['masked'] for r in rows),
              masked_measured=sum(r['masked'] and r['result']=='measured' for r in rows))
    for label in ('original','native','pc4','pc8'):
        out.update(combine(rows,label))
    assert out['original_cycles']==previous['measured']
    if previous.get('pc4_snr') is not None:
        assert np.isclose(out['original_snr'],previous['pc4_snr'])
    retained = [r for r in rows if 'pc4_ppm' in r]
    same = combine(retained,'original')
    out.update(same_original_snr=same['original_snr'],same_original_ppm=same['original_ppm'],
               same_original_err=same['original_err'])
    return clean(dict(summary=out,visits=rows,panels=panels,pins=pins))


def run(smoke,quick,workers):
    assert smoke or not quick
    place = OUT/'smoke/dip_masks' if smoke else PLACE
    place.mkdir(exist_ok=True,parents=True)
    table = place if smoke else CAT
    path = CAT/'repeated.csv'
    inputs = {}
    pin(inputs,path)
    events = list(records(path))
    first = index(CAT/'controls.csv','event_id')
    pin(inputs,CAT/'controls.csv')
    events.sort(key=lambda x:(x['tic_id'] not in EXAMPLES,x['event_id'] not in first,x['event_id']))
    if quick:
        events = [e for e in events if e['tic_id'] in EXAMPLES or e['event_id'] in first]
    print('Events',len(events),flush=True)
    tests,measurements,examples = [],[],{}
    with ProcessPoolExecutor(workers) as pool:
        for i,obj in enumerate(pool.map(case,events),1):
            for name,h in obj['pins'].items():
                assert inputs.setdefault(name,h)==h
            tests.append(obj['summary'])
            measurements.extend(obj['visits'])
            q = obj['summary']
            if obj['panels']:
                examples[q['event_id']] = obj['panels']
            if i%20==0 or i<=9:
                print(i,q['tic_id'],q['visits'],q['masked'],q['original_snr'],q['pc4_snr'],q['pc4_other_snr'],flush=True)
    assert {q['event_id'] for q in tests}=={r['event_id'] for r in events}
    assert len({(v['event_id'],v['cycle']) for v in measurements})==len(measurements)
    assert set(first)<=examples.keys()
    write(table/'dip_masks.csv',tests)
    write(table/'masked_visits.csv.gz',measurements)
    dump(place/'profiles.json',examples)
    stats = dict(events=len(tests),visits=len(measurements),checked=sum(r['checked'] for r in measurements),
                 masked=sum(r['masked'] for r in measurements),status=Counter(r['result'] for r in measurements),
                 examples=len(examples))
    dump(place/'checks.json',dict(inputs=inputs,summary=stats,files={f.name:sha(f) for f in [
           table/'dip_masks.csv',table/'masked_visits.csv.gz',place/'profiles.json']}))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    run(**vars(parser.parse_args()))
