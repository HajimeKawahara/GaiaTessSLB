"""Request selected long-period detector windows not included in the close review.

Use the original long-period selection, before withholding sectors, without
requiring field, orbit, or out-of-sample support. Reserve images already
assigned to the direct and LIA follow-ups. Include both signs that meet
the stack criterion on these stars, without double-counting identical draws.
"""
import argparse
from collections import defaultdict,Counter
import math
import time
from unittest.mock import patch

from . import CAT,OUT,ROOT,load
from . import direct_coverage as coverage,direct_more as more,imaging,lia_images
from .census import source
from .epoch_checks import pin

PLACE=OUT/'stack_frames/imaging'


def signals(pins):
    summary={(v['source_id'],v['subset']):v for v in source(CAT/'stack_holdout_summary.csv',pins)
             if v['partition']=='season'}
    all_pos={v['event_id']:v for v in source(CAT/'detector_events.csv.gz',pins) if v['kind']=='stack'}
    grouped=defaultdict(dict)
    for r in source(CAT/'direct_null.csv.gz',pins):
        sid=r['source_id']
        label=r['subset']
        test=summary[sid,label]
        assert float(r['strength'])==float(test['full_strength'])
        if float(r['strength'])<1.:
            continue
        sign=1 if label.startswith('positive') else -1
        k=sign,int(r['draw']),float(r['width'])
        rec=dict(test_id=sid+'_'+label,subset=label,tic_id=r['tic_id'],source_id=sid,
                 sign=sign,center_btjd=float(r['center']),period_days=float(r['period']),
                 duration_days=float(r['width']),full_score=float(r['score']),full_other=float(r['other_snr']),
                 observed=int(r['observed']),draw=int(r['draw']),transits=r['transits'],compact=r['compact'],
                 tail=float(r['tail']),test_count=int(test['tested']),test_score=test['score'])
        if sign==1:
            key=sid+'_stack_'+label.split('_')[1]
            q=all_pos.get(key)
            if q:
                assert all(abs(rec[a]-float(q[b]))<1.e-7 for a,b in [
                      ('center_btjd','center_btjd'),('period_days','period_days'),('duration_days','duration_days')])
                rec.update(event_id=key,priority=q['priority'],warnings=q['warnings'],
                           initial_check_days=float(q['fit_duration_days']))
        if k in grouped[sid]:
            prev=grouped[sid][k]
            assert abs(prev['center_btjd']-rec['center_btjd'])<1.e-10
            if prev.get('event_id') and not rec.get('event_id'):
                continue
            if not rec.get('event_id') and label.endswith('all'):
                continue
        grouped[sid][k]=rec
    assert set(grouped)=={q[0] for q in summary}
    assert all(any(v['sign']==1 for v in g.values()) for g in grouped.values())
    return {sid:list(items.values()) for sid,items in grouped.items()}


def groups(pins):
    items=signals(pins)
    sectors=coverage.sectors(set(items),pins)
    # The ledger file can be a light curve even if a different cube is available.
    images={(r['source_id'],int(r['sector'])):r for r in source(CAT/'detector_sectors.csv.gz',pins)
            if r['source_id'] in items and r['status']=='measured'}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in items}
    levels={r['source_id']:r for r in source(CAT/'detector_series.csv.gz',pins) if r['source_id'] in items}
    for sid,tests in items.items():
        visits=defaultdict(list)
        stamps={}
        for r in tests:
            c,p=r['center_btjd'],r['period_days']
            count=0
            for s,meta in sectors[sid].items():
                start=float(meta['first_btjd'])
                end=float(meta['last_btjd'])
                for n in range(math.ceil((start-c)/p),math.floor((end-c)/p)+1):
                    visits[s].append((r,n,c+n*p))
                    count+=1
                    if meta.get('direct'):
                        stamps[s]=images[sid,s]
                        assert stamps[s]['origin']==meta['direct']
            assert count>=r['observed']
        yield stars[sid],levels[sid],tests,dict(visits),stamps


def locate(star,s):
    common=more.locate(star,s)
    if common is not None:
        return common
    own=PLACE/star['source_id']/f's{s:04d}.json'
    return own if own.is_file() else None


def jobs(pins,preview):
    for star,ref,tests,visits,stamps in groups(pins):
        for s in visits:
            if s in stamps:
                continue
            q=locate(star,s)
            if q is None and preview:
                continue
            assert q is not None,(star['source_id'],s)
            pin(pins,q)
            info=load(q)
            assert info['source_id']==star['source_id'] and int(info['sector'])==s
            pin(pins,ROOT/info['path'],info['sha256'])
            stamps[s]=dict(sector=s,file=info['path'],raw_sha256=info['sha256'])
        if stamps.keys()==visits.keys():
            yield star,ref,tests,visits,stamps
        else:
            assert preview


def fetch(check,remaining,passes):
    other=more.assigned()
    other.update((r['source_id'],int(r['sector'])) for r in source(CAT/'direct_opportunities.csv.gz',{}))
    pending=[]
    counters=Counter()
    for star,ref,tests,visits,stamps in groups({}):
        counters.update(stars=1,tests=len(tests),positive=sum(t['sign']==1 for t in tests),
                        covered=len(stamps),epochs=sum(map(len,visits.values())))
        for s in visits:
            if s in stamps:
                continue
            if locate(star,s):
                counters['stored']+=1
            elif (star['source_id'],s) in other and not remaining:
                counters['reserved']+=1
            else:
                pending.append((star,s))
    pending.sort(key=lambda pair:(pair[0]['no_nss_solution']!='True',int(pair[0]['source_id']),pair[1]))
    print('Requested',counters,'missing',len(pending),flush=True)
    if check:
        return
    pins={}
    with patch.object(imaging,'FIELDS',PLACE):
        for j in range(passes):
            failed=[]
            for i,(star,s) in enumerate(pending,1):
                sid=star['source_id']
                (PLACE/sid).mkdir(exist_ok=True,parents=True)
                if locate(star,s):
                    continue
                try:
                    imaging.cube(lia_images.match(star,pins),s)
                    assert locate(star,s)
                except Exception as exc:
                    failed.append((star,s))
                    print('Retry',j,i,sid,s,str(exc)[:130],flush=True)
                else:
                    print('Retrieved',j,i,sid,s,flush=True)
                time.sleep(3.)
            if not failed:
                return
            pending=failed
            time.sleep(40.)
    raise RuntimeError([(star['source_id'],s) for star,s in pending])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--remaining',action='store_true')
    cli.add_argument('--passes',type=int,default=4)
    fetch(**vars(cli.parse_args()))
