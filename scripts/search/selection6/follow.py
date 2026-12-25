"""Check whether a foreground conjunction is compatible with DR4 epoch velocities."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import time

from . import OUT, ROOT, CONTROL, dump, load, sha
from . import rv
from .review import number
from scripts.search.selection3_review import write_table

DEST=OUT/'velocity'


def selected(e,x):
    """Choose the available epoch checks, without using an RV result in the filter."""
    if int(e['source_id']) in CONTROL:
        return e['kind']!='single'
    if e['kind']=='single':
        return bool(x['focus'] and x['scale_ok'] and not x['negative_flag'] and (
            x['native_shape'] or not x['instrumental_flag'] or e['repeat_priority']))
    repeated=bool(e['shared'] or x['two_or_more'] or x['focus'])
    # Keep ambiguous dips for inspection. A repeat that sits immediately
    # adjacent to a deep (~1 percent) eclipse has its own diagnostic.
    obvious=x['negative_flag'] and max(x['folded_dip_ppm'],x['nearby_dip_ppm'])>10000
    return bool(repeated and not obvious)


def sources():
    with (OUT/'flags.csv').open() as stream:
        flags={r['source_id']:r for r in csv.DictReader(stream)}
    assert sha(OUT/'flags.csv')==load(OUT/'flags.json')['sha256']
    items=defaultdict(list)
    meta=load(OUT/'archive.json')
    for name,digest in meta['responses'].items():
        path=OUT/'archive'/(name+'.csv')
        assert sha(path)==digest
        with path.open() as stream:
            for r in csv.DictReader(stream):
                sid=r['source_id']
                if sid in flags and r['semi_amplitude_primary']:
                    items[sid].append(r)
    return flags,items


def jobs(ids,flags,catalogue):
    for sid in ids:
        review=load(OUT/'review/targets'/(sid+'.json'))
        if not any(r['follow'] or r['coherent'] for r in review['measurements']) and int(sid) not in CONTROL:
            continue
        path=OUT/'screen/targets'/(sid+'.json')
        assert sha(path)==review['input']
        screen=load(path)
        f=flags[sid]
        details={d['key']:d for d in screen['detail']}
        selected_events=[]
        assert len(screen['events'])==len(review['measurements'])
        for e,r in zip(screen['events'],review['measurements']):
            assert e['event_id']==r['event_id']
            if not selected(e,r):
                continue
            key=e['event_id']
            file=DEST/'events'/(key+'.json')
            if file.exists() and load(file).get('outcome')!='unavailable':
                continue
            centers=[]
            if e['kind']!='single':
                pred=(e['diagnostic']!='compatible' and e['pred_diagnostic']=='compatible')
                d=details[key]['expected' if pred else 'measured']
                if pred:
                    e=dict(e,duration_days=e['expected_duration_days'])
                centers=[a['center_btjd'] for a in d['fits']]
            selected_events.append((e,centers))
        if selected_events:
            yield sid,f['has_epoch_rv'].lower()=='true',catalogue[sid],selected_events


def examine(task):
    sid,available,catalogue,events=task
    t=load(OUT/'targets'/(sid+'.json'))['match']
    info=dict(source_id=sid,available=available)
    if available:
        try:
            from scripts.fitting import fetch_candidate_epochs as fetch
            from scripts.common.archive import http
            fetch.http=lambda url,path,max_time:http(url,path,max_time=max(180,max_time))
            info.update(rv.retrieve(sid))
        except Exception as exc:
            info.update(valid_csv=False,message=repr(exc))
    counters=Counter()
    for e,centers in events:
        key=e['event_id']
        result=dict(source_id=sid,tic_id=t['tic_id'],event_id=key,kind=e['kind'],request=info)
        if not available:
            result['outcome']='no_epoch_rv_flag'
        elif not info['valid_csv']:
            result['outcome']='unavailable'
        else:
            result['fit']=rv.check(t,e,catalogue,centers)
            result['outcome']='measured' if result['fit']['valid']['n']>=9 else 'sparse'
        dump(DEST/'events'/(key+'.json'),result)
        counters.update([result['outcome']])
    print(sid,len(events),dict(counters),flush=True)


def collect():
    output=[]
    problems=[]
    expected=load(OUT/'review/summary.json')
    assert expected
    for file in sorted((DEST/'events').glob('*.json')):
        r=load(file)
        info={k:r[k] for k in ['source_id','tic_id','event_id','kind','outcome']}
        info.update(sha256=sha(file),rv_sha256=r['request'].get('sha256'))
        if r['outcome']=='unavailable':
            problems.append(r)
        if r.get('fit'):
            for label,prefix in [('valid',''),('status_zero','strict_')]:
                fit=r['fit'][label]
                info[prefix+'n']=fit['n']
                if fit['n']<9:
                    continue
                for k in ['flat_chi2','free_chi2dof','delta_chi2','success','outside_period_window']:
                    info[prefix+k]=fit[k]
                a,b=fit['free'],fit['foreground']
                info.update({prefix+k:v for k,v in dict(free_period=a['theta'][0],K=a['theta'][1],
                        e=a['theta'][2],free_chi2=a['chi2'],foreground_chi2=b['chi2'],
                        max_offset_days=a['max_offset'],mass_function_msun=a['mass_function_msun']).items()})
        output.append(info)
    dump(DEST/'unavailable.json',problems)
    if problems:
        raise RuntimeError('Retry incomplete Gaia requests before finishing')
    summary=dict(events=len(output),sources=len({q['source_id'] for q in output}),
                 measured_sources=len({q['source_id'] for q in output if q['outcome']=='measured'}),
                 outcomes=Counter(q['outcome'] for q in output))
    write_table(DEST/'measurements.csv',output)
    dump(DEST/'summary.json',summary)
    print('Complete',summary,flush=True)


def run(workers,watch=False):
    (DEST/'events').mkdir(parents=True,exist_ok=True)
    files=[Path(__file__),Path(rv.__file__),Path(__file__).with_name('review.py'),
           OUT/'review/manifest.json',OUT/'flags.csv',OUT/'archive.json',
           ROOT/'scripts/search/selection4_epoch.py',ROOT/'scripts/fitting/fetch_candidate_epochs.py']
    state={str(f.relative_to(ROOT)):sha(f) for f in files}
    marker=DEST/'manifest.json'
    if marker.exists():
        assert state==load(marker)
    else:
        dump(marker,state)
    flags,cat=sources()
    done=set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=(OUT/'review/summary.json').exists()
            ids=[q.stem for q in (OUT/'review/targets').glob('*.json') if q.stem not in done]
            todo=sorted(jobs(ids,flags,cat),key=lambda x:(int(x[0]) not in CONTROL,not x[1],int(x[0])))
            print('New input',len(ids),'RV sources',len(todo),flush=True)
            for _ in pool.map(examine,todo):
                pass
            done.update(ids)
            if final:
                break
            if not watch:
                return
            time.sleep(180)
        # Give any transiently incomplete retrievals two additional opportunities.
        for _ in range(2):
            bad={load(q)['source_id'] for q in (DEST/'events').glob('*.json') if load(q)['outcome']=='unavailable'}
            if not bad:
                break
            for _ in pool.map(examine,jobs(sorted(bad),flags,cat)):
                pass
    collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--watch',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
