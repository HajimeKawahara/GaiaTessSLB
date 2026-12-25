"""Locate positive and negative pulses found by withholding entire seasons.

Selection follows the observed timing tests and is descriptive. Take the
union of the WD and observing-opportunity panels, never summing the same
TESS exposures twice. Reuse the same image and off-time operators as for
the sampled clocks. Compute both signed maps if either direction passes.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import CAT,OUT,ROOT,dump,sha
from . import opportunity_input,wd_follow,pulse_images,pulse_location as pl,detector_inputs
from .catalog import write
from .census import source
from .epoch_checks import pin


def select(q,t):
    def val(name):
        return float(q.get(name) or '-inf')
    reasons=[]
    if q['control_tic']:
        reasons.append('reference')
    if (q['eligible']=='True' and val('held_measured')>=2 and val('held_positive')>=2
            and val('held_z')>=2.5 and min(val('held_drop1'),val('held_away'))>=1.5):
        reasons.append('forecast')
    if (int(t['measured'] or 0)>=3 and float(t['z'] or '-inf')>=4.
            and min(float(t[k] or '-inf') for k in ('drop1','away'))>=2.):
        reasons.append('full')
    if (int(t['measured'] or 0)>=2 and float(t['z'] or '-inf')>=3.5
            and min(float(t[k] or '-inf') for k in ('drop1','away'))>=2.
            and .33<=abs(float(t['ppm']))/float(t['expected'])<=3.):
        reasons.append('scale')
    return reasons


def panel(pins,preview):
    rows={}
    selected=set()
    labels=defaultdict(list)
    for layer in (('wd',) if preview else ('opportunity','wd')):
        fits={q['test_id']:q for q in source(CAT/(layer+'_native_fits.csv.gz'),pins) if q['rule']=='repeat'}
        for v in source(CAT/(layer+'_forecasts.csv.gz'),pins):
            t=fits.pop(v['test_id'])
            sid,sign=t['source_id'],t['sign']
            assert all(t[k]==v[k] for k in ('tic_id','source_id','sign','control_tic'))
            key=sid,sign
            reasons=select(v,t)
            if reasons:
                selected.add(sid)
            if key in rows:
                # Both stages use identical exposures, fit and validation
                # seeds. There is no independent confirmation in the overlap.
                q=rows[key]
                for k in ('tic_id','period_days','center_btjd','duration_days','impact','model','expected','cycles','z'):
                    assert q[k]==t[k],(v['test_id'],k)
                assert q['selection']==' '.join(reasons)
                for k in ('held_z','held_measured','held_positive','held_away'):
                    assert q[k]==v[k]
            else:
                fields=('eligible groups seasons held_measured held_positive held_z held_away held_drop1 '
                        'held_ppm held_error matching gain_tail rest_tail').split()
                rows[key]=dict(t,layer=layer,selection=' '.join(reasons),**{k:v[k] for k in fields})
            labels[key].append(v['test_id'])
        assert not fits
    grouped=defaultdict(dict)
    for key,q in rows.items():
        sid,_=key
        if sid in selected:
            grouped[sid][q['test_id']]=dict(q,links=' '.join(labels[key]))
    for clocks in grouped.values():
        assert len(clocks)==2 and {q['sign'] for q in clocks.values()}=={'1','-1'}
    return grouped


def jobs(pins,grouped):
    detector_inputs.grid(pins)
    stars={q['source_id']:dict(q,route='opportunity') for q in opportunity_input.subset(pins)}
    for q in wd_follow.sample(pins):
        sid=q['source_id']
        assert stars.setdefault(sid,q)['route']==q['route']
    stars={sid:stars[sid] for sid in grouped}
    wanted={k:v for clocks in grouped.values() for k,v in clocks.items()}
    events=defaultdict(list)
    count=Counter()
    for layer in sorted({v['layer'] for v in wanted.values()}):
        for v in source(CAT/(layer+'_native_visits.csv.gz'),pins):
            key=v['test_id']
            if key not in wanted or v['status']!='measured':
                continue
            t=wanted[key]
            c=float(t['center_btjd'])+int(v['cycle'])*float(t['period_days'])
            assert abs(c-float(v['center_btjd']))<1.e-8
            events[t['source_id']].append(v)
            count[key]+=1
    assert all(count[k]==int(v['measured']) for k,v in wanted.items())
    stamps=defaultdict(dict)
    for group,(_,stage,_) in wd_follow.PARTS.items():
        if not any(q['route']==group for q in stars.values()):
            continue
        name='opportunity_images' if group=='opportunity' else stage
        for r in source(CAT/(name+'.csv.gz'),pins):
            sid=r['source_id']
            if sid in stars and stars[sid]['route']==group:
                sector=int(r['sector'])
                assert sector not in stamps[sid]
                stamps[sid][sector]=r
    for sid,star in sorted(stars.items(),key=lambda item:int(item[0])):
        route=star['route']
        stage=wd_follow.PARTS[route][1]
        path=OUT/stage/'series'/(sid+'.npz')
        pin(pins,path)
        assert len(stamps[sid])==int(star['total_sectors'])
        for v in events[sid]:
            r=stamps[sid][int(v['sector'])]
            pin(pins,ROOT/r['file'],r['raw_sha256'])
        levels={s:float(r['nominal_eps']) for s,r in stamps[sid].items()}
        store=pulse_images.pulse_input.WD/'imaging' if route=='wd' else pulse_images.STORE
        field=pl.field_members(pulse_images.field(star,pins,store))
        yield star,grouped[sid],path,field,stamps[sid],levels,events[sid]


def run(smoke,preview,trials,workers,tic):
    assert smoke or not (preview or trials!=pl.TRIALS or tic)
    pins={}
    folder=(OUT/'smoke' if smoke else OUT)/'held_location'
    folder.mkdir(exist_ok=True,parents=True)
    grouped=panel(pins,preview)
    all_tasks=list(jobs(pins,grouped))
    tasks=[(*job,trials) for job in all_tasks if not tic or job[0]['tic_id'] in tic]
    print('Stars',len(grouped),'tasks',len(tasks),flush=True)
    tables=defaultdict(list)
    for t in tasks:
        tables['clocks']+=list(t[1].values())
    with ProcessPoolExecutor(workers) as pool:
        for task,(data,inputs) in zip(tasks,pool.map(pl.work,tasks),strict=True):
            for k,h in inputs.items():
                assert pins[k]==h
            for key,records in data.items():
                tables[key]+=records
            print(task[0]['tic_id'],len(data['epochs']),len(data['summary']),flush=True)
    files={}
    for name,data in tables.items():
        path=(folder if smoke else CAT)/('held_location_'+name+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(tasks),trials=trials,**{k:len(v) for k,v in tables.items()},
               status=Counter(q['status'] for q in tables['epochs']))
    dump(folder/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--trials',type=int,default=pl.TRIALS)
    run(**vars(cli.parse_args()))
