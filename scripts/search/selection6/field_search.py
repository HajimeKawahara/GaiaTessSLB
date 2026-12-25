"""Test the new sectors alone and on the full earlier time baseline.

The frozen catalog is unchanged. Only newly measured sectors can add
isolated events here. Repeat tests use the union of old and new sectors.
An ID shared with the main catalog can have a different best ephemeris.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.search.selection3_review import clean
from . import ROOT, OUT, dump,load,sha
from . import survey,field_series,phase_control,diagnose,review,windows,recurrence
from . import coherent,coherent_review,triage,weak_singles
from .catalog import write
from .roster import BATCHES,index,records
from .epoch_checks import pin


def period(star,series):
    if float(star['period_days'])>=50.:
        return None,None
    time,y = [np.concatenate([z[name] for m,z in series]) for name in ['time','search_flux']]
    order = np.argsort(time)
    p,dp,w = [float(star[k]) for k in ['period_days','period_error_days','duration_days']]
    cadence = np.median([m['search_bin_days'] for m,z in series])
    fit = survey.periodic(time[order],y[order],p,dp,w,float(cadence))
    if not fit:
        return None,None
    assert not fit['period_grid_capped']
    pairs = [(z['time'],z['search_flux'],m['search_bin_days'],m['sector']) for m,z in series]
    tm,flux,i,blocks,noise = phase_control.inputs(star,fit,pairs)
    return fit,phase_control.find(tm[i],flux[i],noise,blocks,-1)


def prepare(t,rows,area,view,pins):
    sid = t['source_id']
    base = field_series.FAINT if t['sample']=='faint' else BATCHES[t['sample']]
    ledger = field_series.FAINT if t['sample']=='faint' else OUT
    original = ledger/'ledger/targets'/(sid+'.json')
    pin(pins,original)
    a = load(original)
    target = base/'targets'/original.name
    pin(pins,target,a['source_sha256'])
    star = dict(load(target)['match'],supplied_sector_numbers='')
    assert star['source_id']==sid and star['tic_id']==rows[0]['tic_id']
    pin(pins,ROOT/star['orbit_sample_path'],star['sample_sha256'])
    earlier = {int(x['sector']):x for x in a['sectors'] if x['usable']}
    new = {int(x['sector']):x for x in rows}
    assert len(earlier)==int(a['coverage']['searched'])==int(rows[0]['searched'])
    assert new.keys().isdisjoint(earlier) and len(new)==len(rows)
    for d in ['sectors','processed','targets','ledger/targets']:
        (view/d).mkdir(exist_ok=True,parents=True)
    series,survey_rows = [],[]
    positives = 0
    for s in sorted(set(new)|set(earlier)):
        recent = s in new
        record = new[s] if recent else earlier[s]
        here = area if recent else base
        sector = here/'sectors'/f'{sid}_s{s:04d}.json'
        pin(pins,sector,record['sector_sha256'])
        raw = load(sector)
        m = raw['sector']
        assert raw['complete'] and m['sector']==s and m['source_id']==sid and m['label']==record['series']
        processed = here/'processed'/(m['label']+'.npz')
        pin(pins,processed,record['series_sha256'])
        with np.load(processed) as data:
            z = dict(data)
        assert len(z['time'])==m['usable_30min_bins']
        series.append((m,z))
        # Only exposure arrays are linked into the disposable view. Earlier
        # rows are retained for refitting but do not create new single peaks.
        (view/'processed'/processed.name).symlink_to(processed)
        if recent:
            pin(pins,ROOT/m['path'],m['sha256'])
            positives += sum(e['score']>=6. for e in raw['events'])
        else:
            raw = dict(raw,events=[])
        fn = view/'sectors'/sector.name
        dump(fn,raw)
        values = [e['score'] for e in raw['events']]
        survey_rows.append(dict(usable=True,sector=s,series=m['label'],series_sha256=record['series_sha256'],
                            sector_sha256=sha(fn),first_btjd=m['start_btjd'],last_btjd=m['stop_btjd'],
                            search_bin_days=m['search_bin_days'],max_positive=max([0.]+values),
                            max_negative=-min([0.]+values)))
    plus,minus = period(star,series)
    union = dict(source_id=sid,match=star,coverage=dict(footprint_sectors=[m['sector'] for m,z in series]),
             requested_sectors=len(series),searched_sectors=len(series),positive_single_triggers=positives,
             unusable_sectors=[],complete=True,periodic_result=plus)
    current = view/'targets'/original.name
    dump(current,clean(union))
    frame = view/'ledger/targets'/original.name
    dump(frame,dict(source_sha256=sha(current),sample_sha256=star['sample_sha256'],sectors=survey_rows,
                    coverage=dict(source_id=sid,searched=len(series))))
    return sorted(new),union,minus


def screen(view,t):
    sid = t['source_id']
    name = sid+'.json'
    BATCHES['added'] = view
    diagnose.BASE = review.BASE = view
    recurrence.DEST = view/'recurrence'
    windows.DEST = view/'windows'
    diagnose.analyze(sid)
    review.audit(sid)
    windows.evaluate(('added',sid))
    recurrence.analyze(('added',sid))
    d = load(view/'screen/targets'/name)
    checks = load(view/'review/targets'/name)
    window = load(view/'windows/targets'/name)
    r = view/'recurrence/targets'/name
    rec = load(r)['checks'] if r.is_file() else []
    associated = {x['stats']['event_id']:x['stats'] for x in rec}
    assert len(associated)==sum(x['kind']=='single' for x in d['events'])
    events = []
    for e,x in zip(d['events'],checks['measurements'],strict=True):
        events.append(triage.classify(t,e,x,None,associated.get(e['event_id'],{}),None,[]))
    if 'event' in window:
        events.append(triage.classify(t,window['event'],window['review'],None,{},None,[]))
    return events,dict(screen=d,review=checks,windows=window,recurrence=rec)


def lower(view,t):
    sid = t['source_id']
    temp = dict(t,sample='added')
    weak,check,profile = [],None,None
    if t['primary_scale']=='FLAME' and t['no_astro_two_body']=='True' and float(t['period_days'])>=50:
        weak_singles.OUT = view
        _,_,_,weak,_ = weak_singles.evaluate(temp)
        for r in weak:
            r['sample'] = t['sample']
    if t['primary_scale']=='FLAME' and int(t['white_draws'])+int(t['massive_draws'])>0:
        coherent.OUT = coherent_review.OUT = view
        (view/'coherent.so').symlink_to(OUT/'coherent.so')
        row,visits,scores = coherent.measure(temp)
        path = view/'coherent/targets'/(sid+'.json')
        profile = dict(signature=sha(view/'ledger/targets'/path.name),source=row,visits=visits,
                       scores=None if scores is None else scores.tolist())
        dump(path,profile)
        check = coherent_review.check((path,sha(path)))
        if check:
            check['sample'] = t['sample']
    return weak,check,profile


def measure(item):
    t,rows,folder,source = item
    sid = t['source_id']
    pins = {}
    # Each worker reads a verified, per-source view, never a nominal output
    # path in the primary, supplemental, or faint archive.
    with TemporaryDirectory(dir=folder) as directory:
        view = Path(directory)
        new,combined,dip = prepare(t,rows,source,view,pins)
        events,detail = screen(view,t)
        weak,check,profile = lower(view,t)
    assert all(x['source_id']==sid for x in events+weak)
    path = folder/'fits'/(sid+'.json')
    base = dict(source_id=sid,tic_id=rows[0]['tic_id'],sample=t['sample'],new_source=t['new_source'],
                no_nss_solution=t['no_nss_solution'],added=' '.join(map(str,new)),additional=len(new),
                searched=combined['searched_sectors'],singles=combined['positive_single_triggers'])
    assert base['singles']==sum(e['kind']=='single' for e in events)
    for e in events:
        e.update(added=base['added'],additional=len(new))
        if e['kind']=='single':
            assert e['sector'] in new
    p = combined['periodic_result']
    x = detail['windows']['counts']
    summary = dict(base,bls=p['formal_depth_snr'] if p else None,dip_bls=dip['score'] if dip else None,
                   window_positive=x['pos_pass'],window_negative=x['neg_pass'],
                   stack_positive=sum(e['kind']=='stack' for e in events),
                   weak_up=sum(r['direction']=='up' for r in weak),
                   weak_down=sum(r['direction']=='down' for r in weak),
                   coherent_score=profile['source'].get('up_score') if profile else None,
                   coherent_inspect=check['inspect'] if check else None,
                   s5_shared=sum(int(e.get('shared',False)) for e in events))
    dump(path,clean(dict(coverage=summary,positive_bls=p,negative_bls=dip,epochs=combined['coverage'],
                        detail=detail,coherent=profile,lower=check,weak=weak,events=events)))
    return clean(dict(coverage=summary,events=events,weak=weak,review=check,pins=pins,sha256=sha(path)))


def run(part,smoke,workers,limit,preview):
    dest,cat = field_series.paths(part,smoke)
    source = dest if preview else field_series.paths(part,False)[0]
    assert smoke or not (limit or preview)
    if preview and dest!=source:
        raise ValueError('Use a temporary preview only')
    series = (source if preview else cat)/'field_recovery.csv'
    stars = index(cat/'targets.csv')
    inputs = {}
    for path in [series,cat/'targets.csv',source/'series.json',OUT/'coherent.so',OUT/'local_snr.so']:
        pin(inputs,path)
    assert sha(series)==load(source/'series.json')['table']
    dest.mkdir(exist_ok=True,parents=True)
    targets = defaultdict(list)
    for r in records(series):
        if r['status']=='measured':
            targets[r['source_id']].append(r)
    append = list(targets.keys())
    if limit:
        append = append[:limit]
    print('sources',len(append),flush=True)
    rows,events,weak,checked,outputs = [],[],[],[],{}
    jobs = [(stars[k],targets[k],dest,source) for k in append]
    with ProcessPoolExecutor(workers) as pool:
        for i,data in enumerate(pool.map(measure,jobs,chunksize=2),1):
            rows.append(data['coverage'])
            events.extend(data['events'])
            weak.extend(data['weak'])
            if data['review']:
                checked.append(data['review'])
            for path,h in data['pins'].items():
                assert inputs.setdefault(path,h)==h
            outputs['fits/'+rows[-1]['source_id']+'.json'] = data['sha256']
            if i%100==0:
                print(i,'combined events',len(events),flush=True)
    assert len(set(r['event_id'] for r in events))==len(events)
    assert sum(r['additional'] for r in rows)==sum(len(targets[k]) for k in append)
    dest_cat = dest if smoke else cat
    for k,data in [('field_combined.csv',rows),('field_events.csv.gz',events),
                   ('field_weak.csv',weak),('field_coherent.csv',checked)]:
        path = dest_cat/k
        write(path,data)
        outputs[k] = sha(path)
    stats = dict(stars=len(rows),added=sum(r['additional'] for r in rows),events=Counter(e['kind'] for e in events),
                 priorities=Counter(e['priority'] for e in events),weak=Counter(r['direction'] for r in weak),
                 evaluated=sum(r['bls'] is not None for r in rows),
                 coherent=len(checked),inspect=sum(e['inspect'] for e in checked),
                 shared=sum(r['s5_shared'] for r in rows))
    dump(dest/'combined.json',dict(inputs=inputs,outputs=outputs,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=['main','faint'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int,default=0)
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
