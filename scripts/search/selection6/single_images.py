"""At measured single-event centers compare native, PC4 and PC8 target flux.

Cover all 52 events from the pre-comparison reading queue, including the four
later demoted by the CCD test, and all 18 targeted lower-scoring events.
Known moving objects stay in the sample. Do not promote star classifications
using only a value from this conditional comparison.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time
import warnings
from scripts.search.selection3_review import clean
from . import ROOT, CAT, OUT, dump, sha, load, imaging
from .catalog import write
from .roster import BATCHES, index, records
from .repeat_images import sector
from .image_visits import find
from .reselect import pin

PLACE = OUT/'single_images'


def all_rows():
    weak = index(CAT/'weak_checks.csv','event_id')
    right = [r for r in records(CAT/'weak_singles.csv') if r['event_id'] in weak]
    left = list(records(CAT/'minor_planets.csv'))
    assert len(left)==52 and len(right)==len(weak)==18
    seen = set()
    for group,rows in [('queue',left),('weak',right)]:
        for r in rows:
            k = r['event_id']
            assert k not in seen
            seen.add(k)
            yield group,r


def inputs(r):
    sid = r['source_id']
    base = BATCHES[r['sample']]
    target = base/'targets'/(sid+'.json')
    star = load(target)['match']
    assert star['source_id']==sid and star['tic_id']==r['tic_id']
    def locate(name):
        path = find(sid,name)
        for f in [base/'imaging'/sid/name,path,PLACE/'imaging'/sid/name]:
            if f.exists():
                return f
    return target,star,locate('field.json'),locate(f"s{int(r['sector']):04d}.json")


def obtain():
    imaging.FIELDS = PLACE/'imaging'
    todo = {}
    for _,r in all_rows():
        _,star,field,cube = inputs(r)
        assert cube is not None,r['event_id']
        if field is None:
            todo[r['source_id']] = star
    print('Request additional Gaia fields',len(todo),flush=True)
    fails = []
    for sid,star in todo.items():
        for attempt in range(3):
            try:
                imaging.field(star)
            except Exception as exc:
                if attempt==2:
                    fails.append(sid)
                    print(sid,str(exc)[:200],flush=True)
                else:
                    time.sleep(6+attempt*5)
            else:
                print(sid,star['tic_id'],'ready',flush=True)
                break
    if fails:
        raise RuntimeError(fails)


def evaluate(item):
    group,r = item
    target,star,field,cube = inputs(r)
    members = sorted(records(field.with_suffix('.csv')),key=lambda m:m['source_id']!=r['source_id'])
    assert members[0]['source_id']==r['source_id'] and sha(field.with_suffix('.csv'))==load(field)['sha256']
    files = pin([target,field,field.with_suffix('.csv')])
    c,w,p = float(r['center_btjd']),float(r['duration_days']),float(star['period_days'])
    obs = {k:r[k] for k in ('event_id','source_id','tic_id','sector','center_btjd','duration_days','sample')}
    obs.update(group=group,cycle=0,period_days=p,objects_within_42_arcsec=r.get('within_radius'))
    info = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',RuntimeWarning)
        data, = sector(star,members,cube,[obs],files,info,c,p,w)
    for warning in caught:
        if str(warning.message) not in ('Mean of empty slice','invalid value encountered in scalar divide'):
            warnings.warn(str(warning.message),warning.category)
    if data['status']=='measured':
        data['masked'] = info['calibration']['masked']
    return clean(dict(row=data,detail=info,inputs=files))


def run(smoke,workers,fetch):
    if fetch:
        obtain()
        return
    dest = OUT/'smoke/single_images' if smoke else PLACE
    dest.mkdir(exist_ok=True,parents=True)
    table = (dest if smoke else CAT)/'single_images.csv'
    files = pin([CAT/name for name in ['minor_planets.csv','weak_singles.csv','weak_checks.csv']])
    rows,details = [],{}
    with ProcessPoolExecutor(workers) as pool:
        for obj in pool.map(evaluate,all_rows()):
            data = obj['row']
            rows.append(data)
            details[data['event_id']] = obj['detail']
            for file,h in obj['inputs'].items():
                assert files.setdefault(file,h)==h
            if data['status']!='measured':
                print(data['event_id'],data['status'],flush=True)
    write(table,rows)
    stats = dict(events=len(rows),targets=len({r['source_id'] for r in rows}),
                 measured=sum(r['status']=='measured' for r in rows),sha256=sha(table))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(**stats,inputs=files,details=details))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
