"""Revisit every isolated trigger with a supported orbit in the conditional repeat test.

Freeze the originally selected period and center, include the discovery
visit and every measured sector crossing, and retain flux and noise for
individual visits and off-phase comparisons. Compare the strongest dip
and the phase profile with and without data near obvious eclipses.
"""
import argparse
from collections import Counter
from unittest.mock import patch

import numpy as np
from scripts.search.selection3_review import clean, local_fit
from scripts.search.selection5_periodic import summary
from . import crowded, dip_masks, faint_positions, long_stability, repeat_images
from . import OUT, ROOT, CAT, load, sha, dump
from . import imaging, image_visits
from .roster import BATCHES, records
from .epoch_checks import pin
from .catalog import write

DEST = OUT/'conditional'
ARCHIVE = DEST/'imaging'


def targets(pins):
    paths = [OUT, *(ROOT/f'results/selection6_{k}_20261223' for k in ('edge','faint'))]
    for base in paths:
        directory = base/'recurrence'
        tab = directory/'checks.csv'
        pin(pins,tab)
        for item in records(tab):
            if int(item['supported'])<1:
                continue
            sid = item['source_id']
            rel = sid+'.json'
            path = directory/'targets'/rel
            pin(pins,path)
            record = load(path)
            [hit] = [q for q in record['checks'] if q['stats']['event_id']==item['event_id']]
            assert hit['stats']['supported']==int(item['supported'])
            root = BATCHES[item['sample']] if base==OUT else base
            screen = root/'screen/targets'/rel
            pin(pins,screen,record['signature'])
            survey = load(screen)
            [r] = [q for q in survey['events'] if q['event_id']==item['event_id']]
            assert r['tic_id']==item['tic_id'] and r['kind']=='single'
            ledger = base/'ledger/targets'/rel
            pin(pins,ledger)
            sectors = load(ledger)
            pin(pins,root/'targets'/rel,sectors['source_sha256'])
            t = load(root/'targets'/rel)['match']
            assert t['source_id']==sid and t['tic_id']==item['tic_id']
            period = float(item['prediction_period'])
            clock = float(r['center_btjd'])
            assert np.isclose(period,hit['stats']['prediction_period'],rtol=1e-12)
            width = float(r['duration_days'])
            details = hit['other']
            original = dict(zip(zip(details['cycle'],details['sector'],strict=True),
                                details['center_btjd'],strict=True))
            original[0,int(item['sector'])] = clock
            wanted = {}
            for s in sectors['sectors']:
                if not s['usable']:
                    continue
                l = int(np.ceil((s['first_btjd']-clock)/period))
                h = int(np.floor((s['last_btjd']-clock)/period))
                for n in range(l,h+1):
                    k = (n,s['sector'])
                    center = clock+period*n
                    if k in original:
                        assert abs(center-original[k]) < 1.1*s['search_bin_days']
                    wanted[k] = (center,original.get(k))
            assert original.keys()<=wanted.keys()
            yield root,t,item,clock,period,width,wanted


def locations(root):
    return (root/'imaging',*image_visits.SOURCES, OUT/'single_images/imaging', ARCHIVE)


def locate(root,sid,name):
    return next((d/sid/name for d in locations(root) if (d/sid/name).is_file()), ARCHIVE/sid/name)


def obtain():
    for root,t,info,c,p,w,visits in targets({}):
        sid = t['source_id']
        missing = [s for _,s in visits if not locate(root,sid,f's{s:04d}.json').is_file()]
        need = sorted(set(missing))
        print(t['tic_id'],len(visits),'missing',need,flush=True)
        with patch.object(imaging,'FIELDS',ARCHIVE):
            if need:
                imaging.collect(sid,base=root,sectors=need)
            elif not locate(root,sid,'field.json').is_file():
                imaging.field(t)


def denser(a,c,p,w,half):
    """Smaller phase spacing for broad pulses. The controls overlap."""
    from scripts.pixels.tic52869343 import contrast, mad
    from .prf import offset
    values, stamps = [], []
    for t in np.arange(a.times[0],a.times[-1],max(.04,2*a.cad)):
        if abs(offset(t,c,p/2))<min(.20*p,half+w/2):
            continue
        design,_ = contrast(a.times,t,a.cad,w,half)
        if design is None:
            continue
        q = repeat_images.regression(design,a.flux,a.components)
        if q is not None:
            stamps.append(t)
            values.append(q[:,0]*q[:,1])
    if len(values)<repeat_images.MIN_SHIFT:
        return None
    matrix = np.array(values)
    scale = np.array([mad(v) for v in matrix.T])
    assert np.isfinite(matrix).all() and min(scale)>0
    return dict(time=stamps,values=matrix,bias=np.median(matrix,axis=0),scale=scale)


def deep_dip(a, visit, w, half, ctrl):
    """Repeat the check after padding any broad deep dip in the images.

    Independent of the grid search in survey photometry. Test the same
    interval on all control windows and leave the pulse core intact.
    """
    dt = a.times-visit['center_btjd']
    flag = (abs(dt)<half)&(abs(dt)>w/2)&(a.flux<np.median(a.flux)-50000.)
    if np.sum(flag)<max(3,.04/a.cad):
        return dict(wide_mask=False)
    t = dt[flag]
    groups = np.split(t,np.flatnonzero(np.diff(t)>max(.03,2.5*a.cad))+1)
    a0 = max(groups,key=len)
    if len(a0)<max(3,.04/a.cad):
        return dict(wide_mask=False)
    offset = (a0.min()+a0.max())/2
    span = (.5*np.ptp(a0)+.18)/dip_masks.RADIUS
    q = dip_masks.refit(a,visit,w,half,dict(offset=offset,span=span),ctrl,None)
    return dict(wide_mask=True,wide_offset=offset,wide_exclusion_days=2*dip_masks.RADIUS*span,
                **{'wide_'+k:v for k,v in q.items()})


def measure(root, sid, coords, pins, visit, c, p, w):
    s = visit['sector']
    t = visit['center_btjd']
    half = min(.39*p,max(.75,2.5*w))
    file = root/'sectors'/f'{sid}_s{s:04d}.json'
    pin(pins,file)
    m = load(file)['sector']
    assert m['source_id']==sid and m['sector']==s
    lc = root/'processed'/(m['label']+'.npz')
    pin(pins,lc)
    with np.load(lc) as f:
        x, y = f['time'], f['flux']
    cad = m['search_bin_days']
    fit = local_fit(x,y,t,w,cad)
    mask = dict(checked=False,masked=False)
    if fit is not None and (fit.get('noise_ppm') or 0.)>0.:
        visit.update(noise_ppm=fit['noise_ppm'],survey_ppm=fit['amplitude_ppm'],
                     survey_err=fit['error_ppm'])
        mask,_ = dip_masks.detect(x,y,cad,visit,p)
    visit.update(**mask)
    # Use the same reference-field translation prescription for all sources.
    cube = locate(root,sid,f's{s:04d}.json')
    pin(pins,cube)
    meta = load(cube)
    pin(pins,ROOT/meta['path'],meta['sha256'])
    def find(source,name):
        assert source==sid
        return locate(root,sid,name)
    with patch.object(image_visits,'find',find),patch.object(long_stability,'remote',faint_positions.remote):
        a = crowded.calibration(visit,coords,p,c,w,pins)
    visit.update(dense_controls=False,wide_mask=False)
    try:
        ctrl = repeat_images.background(a,c,p,w,half)
    except ValueError as ex:
        if 'Fewer than 25' not in str(ex):
            raise
        ctrl = denser(a,c,p,w,half)
        visit['dense_controls'] = True
        if ctrl is None:
            visit['status'] = visit['result'] = 'insufficient comparisons'
            return
    b,_ = repeat_images.one(a,visit,ctrl,w,half)
    assert all(b[k]==v for k,v in visit.items())
    visit.update({k:v for k,v in b.items() if not k.startswith(('pc4_','pc8_','native_'))})
    if b['status']!='measured':
        visit['result'] = b['status']
        return
    for mode in repeat_images.MODES:
        for field in ('_ppm','_error','_snr','_ge'):
            visit['original_'+mode+field] = b[mode+field]
    visit.update(deep_dip(a,b,w,half,ctrl))
    if mask['masked']:
        visit.update(dip_masks.refit(a,b,w,half,mask,ctrl,None))
    else:
        visit.update(result='retained',image_excluded=0,comparisons=b['shifts'])
        for mode in repeat_images.MODES:
            for field in ('_ppm','_error','_snr','_ge'):
                visit[mode+field] = b[mode+field]


def combine(visits,key):
    by_cycle = {}
    for v in visits:
        if key+'_error' not in v:
            continue
        j = v['cycle']
        if j not in by_cycle or v[key+'_error']<by_cycle[j]['error_ppm']:
            by_cycle[j] = dict(cycle=j,sector=v['sector'],amplitude_ppm=v[key+'_ppm'],
                               error_ppm=v[key+'_error'])
    before = list(by_cycle.values())
    after = [r for r in before if r['cycle']!=0]
    results = {}
    for k,data in [(key,before),(key+'_elsewhere',after)]:
        b = summary(data)
        results.update({k+'_'+field:b.get(field) for field in
                        ('cycles','positive','ppm','err','snr','chi2dof','other_snr')})
    first = by_cycle.get(0)
    if first is not None:
        results[key+'_initial_snr'] = first['amplitude_ppm']/first['error_ppm']
    return results


def run(smoke):
    dest = OUT/'smoke/conditional' if smoke else DEST
    dest.mkdir(parents=True,exist_ok=True)
    output = dest if smoke else CAT
    pins, files, totals, entries = {}, {}, [], []
    for root,t,item,c,p,w,wanted in targets(pins):
        sid = item['source_id']
        info = {k:item[k] for k in ('sample','tic_id','source_id','event_id','supported','chosen_draw',
                                     'compact_compatible','other_epochs','observed_other_snr')}
        info.update(epoch_btjd=c,period_days=p,duration_days=w)
        field = locate(root,sid,'field.json')
        pin(pins,field)
        tab = field.with_suffix('.csv')
        pin(pins,tab,load(field)['sha256'])
        coords = sorted(records(tab),key=lambda q:(q['source_id']!=sid,crowded.mag(q)))
        assert coords[0]['source_id']==sid
        visits = []
        for (n,s),(tc,old) in sorted(wanted.items()):
            v = dict(info,sector=s,cycle=n,center_btjd=tc,comparison_btjd=old,original_visit=old is not None)
            measure(root,sid,coords,pins,v,c,p,w)
            if not v['wide_mask'] and 'pc4_error' in v:
                for label in ('pc4_ppm','pc4_error','pc4_snr'):
                    v['wide_'+label] = v[label]
            visits.append(v)
        entries.extend(visits)
        sub = dict(info,opportunities=len(visits),masked=sum(r['masked'] for r in visits))
        for label in ('original_pc4','native','pc4','pc8','wide_pc4'):
            sub.update(combine(visits,label))
        totals.append(sub)
        print(t['tic_id'],len(visits),sub['masked'],sub['pc4_cycles'],
              *(round(sub[k],2) if sub.get(k) is not None else '-' for k in
                ('original_pc4_initial_snr','pc4_initial_snr','pc4_elsewhere_snr','pc4_snr')),flush=True)
    assert len(totals)==len({r['event_id'] for r in totals})
    for name,rows in [('conditional.csv',totals),('conditional_visits.csv',entries)]:
        write(output/name,clean(rows))
        files[name] = sha(output/name)
    stats = dict(events=len(totals),sources=len({r['source_id'] for r in totals}),visits=len(entries),
                 original=sum(r['original_visit'] for r in entries),masked=sum(r['masked'] for r in entries),
                 status=Counter(r['result'] for r in entries))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    args = parser.parse_args()
    if args.fetch:
        obtain()
    else:
        run(args.smoke)
