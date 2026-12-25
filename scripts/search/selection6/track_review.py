"""Cross-link the independent moving-source fits to the additional image search.

Retain each timestamp and its identity, including repeated hypotheses at
one exposure. Count connected overlaps at each sector separately from the
number of tests. Never change another clock or apply a field-wide rejection
because of a single contaminating passage.
"""
import argparse
from collections import defaultdict

from . import CAT,OUT,dump,sha
from .census import source
from .catalog import write

PHASES=('initial','expanded','lia','sampled','paired')
LABELS=('near','imaged','directed','attenuated','persists')


def overlap(rows):
    """Assign interval components by Gaia source and sector for accounting."""
    def order(r):
        return int(r['source_id']),int(r['sector']),r['left'],r['right'],r['sample_test'],r['event_id']
    key=None
    for r in sorted(rows,key=order):
        x=r['source_id'],r['sector']
        if key!=x:
            key=x
            count=0
            stop=-float('inf')
        if r['left']>stop:
            count+=1
        stop=max(r['right'],stop)
        r['group']=f'{x[0]}.{x[1]}.{count}'


def model(stage,table,stars,control,pins):
    windows=list(source(CAT/(stage+'_moving_windows.csv'),pins))
    def key(q):
        return q['event_id'],q['query_sha256']
    tracks={key(q):q for q in source(CAT/(stage+'_tracks_pulses.csv'),pins)}
    records=defaultdict(list)
    for b in source(CAT/(stage+'_tracks_bodies.csv'),pins):
        records[key(b)].append(b)
    assert len({key(q) for q in windows})==len(windows)
    assert set(tracks)=={key(q) for q in windows if int(q['window_hits'])}
    for q in windows:
        sid=q['source_id']
        star=stars[sid]
        trial=table[q['event_id']]
        assert q['sample_test']==stage and sid==trial['source_id']
        c,w=float(q['center_btjd']),float(q['duration_days'])
        r=dict(q,period_days=trial['period_days'],kind='lia' if stage=='lia' else trial['kind'],
               test_sign=trial.get('sign','1'),left=c-w/2,right=c+w/2,
               control_tic=star['control_tic'],new_source=star['new_source'],
               no_nss_solution=star['no_nss_solution'],flag_bits=star['flag_bits'])
        if sid in control:
            # The selected window need not be on the reference clock.
            m=control[sid]
            p,t,d=map(float,(m['period_days'],m['center_btjd'],m['duration_days']))
            n=round((c-t)/p)
            dt=c-t-n*p
            r.update(control_cycle=n,control_offset_days=dt,overlap_control=abs(dt)<=(w+d)*.5)
        fit=tracks.get(key(q))
        r.update(near=fit is not None,imaged=False,directed=False,attenuated=False,persists=False)
        if fit:
            r.update(status=fit['status'],track_count=int(fit['tracks']))
            assert fit['track_model']=='Horizons' and fit['source_id']==sid
            group=records[key(q)]
            assert not group or fit['status']=='measured'
            if group:
                assert len(group)==int(fit['tracks'])
                def strongest(x):
                    return min(float(x['moving_snr'])/5.,float(x['direction_snr'])/3.)
                b=max(group,key=strongest)
                r.update(imaged=True,directed=strongest(b)>=1.,
                         moving_name=b['object'],number=b['number'],distance_pixels=b['distance_pixels'],
                         moving_snr=b['moving_snr'],direction_snr=b['direction_snr'],
                         closest_btjd=b['closest_btjd'],vmag=b['vmag'],
                         affected_ppm=sum(float(x['contribution_ppm']) for x in group))
                for label in ['raw','constant','variable','derivative']:
                    r[label+'_snr']=float(fit[label+'_snr'])
                r['attenuated']=(r['directed'] and r['raw_snr']>=3. and
                            max(abs(r['variable_snr']),abs(r['derivative_snr']))<3.)
                r['persists']=min(r['variable_snr'],r['derivative_snr'])>=3.
        yield r


def count(group,label,stage):
    stats=dict(sample=label,stage=stage,windows=len(group))
    for k in ('all',)+LABELS:
        rows=[q for q in group if k=='all' or q[k]]
        stats[k+'_tests']=len(rows)
        stats[k+'_groups']=len({q['group'] for q in rows})
        stats[k+'_stars']=len({q['source_id'] for q in rows})
    return stats


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'track_review'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    control={r['source_id']:r for r in source(CAT/'controls.csv',pins)}
    assert len(control)==4
    items=[]
    phases=PHASES[:1] if preview else PHASES
    for stage in phases:
        if stage=='sampled':
            from . import pulse_motion
            table=pulse_motion.clocks(pins)
        elif stage=='paired':
            from . import pair_motion
            table=pair_motion.clocks(pins)
        else:
            clocks=CAT/('lia_follow.csv' if stage=='lia' else 'direct_clocks.csv')
            table={r['test_id']:r for r in source(clocks,pins)}
        items+=list(model(stage,table,stars,control,pins))
    overlap(items)
    groups,tests=[],[]
    for label,x in [('all',items),('missing_nss',[r for r in items if r['no_nss_solution']=='True']),
                    ('new',[r for r in items if r['new_source']=='True']),
                    ('reference',[r for r in items if r['control_tic']])]:
        for stage in ('combined',)+phases:
            groups.append(count([v for v in x if stage=='combined' or v['sample_test']==stage],label,stage))
    nested=defaultdict(list)
    for r in items:
        nested[r['source_id']].append(r)
    for k,obs in nested.items():
        top=max(obs,key=lambda v:float(v.get('direction_snr',-1.e12)))
        row={s:top[s] for s in ['source_id','tic_id','new_source','no_nss_solution','flag_bits','control_tic']}
        row.update(tests=len(obs),groups=len({v['group'] for v in obs}),sectors=len({q['sector'] for q in obs}))
        for col in LABELS:
            row[col]=len({v['group'] for v in obs if v[col]})
        if top['imaged']:
            for name in 'event_id sample_test sector center_btjd moving_name distance_pixels direction_snr moving_snr raw_snr variable_snr derivative_snr'.split():
                row['largest_'+name]=top[name]
        tests.append(row)
    files={}
    for name,rows in [('track_review.csv.gz',items),('track_stars.csv',tests),('track_counts.csv',groups)]:
        file=(dest if smoke else CAT)/name
        write(file,rows)
        files[name]=sha(file)
    stats=groups[0]
    print(stats,flush=True)
    dump(dest/'checks.json',dict(summary=stats,files=files,inputs=pins))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
