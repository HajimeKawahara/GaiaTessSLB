"""Confirm a draw-selected ephemeris with Gaia epochs and measured TESS images."""
import argparse
import numpy as np
from . import OUT,sha,load,dump,ROOT
from . import dynamics,rv,prf
from .roster import BATCHES
from .clock_test import astrometric
from .solo import fit
from scripts.search.selection3_review import clean


def check(key,part,smoke):
    sid=key.split('_')[0]
    base=BATCHES[part]
    target=base/'targets'/(sid+'.json')
    star=load(target)['match']
    assert star['source_id']==sid and star['primary_scale']=='FLAME'
    if key.endswith('_window'):
        analysis=OUT/'windows'
        source=analysis/'targets'/target.name
        data=load(source)
        event=data['event']
        detail=data['detail']
        rv.FOLDER=analysis/'velocity/followup'
    else:
        analysis=base
        source=base/'screen/targets'/target.name
        data=load(source)
        event=next(e for e in data['events'] if e['event_id']==key)
        detail=next(e for e in data['detail'] if e['key']==key)
        rv.FOLDER=base/'followup'
    assert event['event_id']==key and data['signature']==sha(target)
    assert event['kind'] in ('periodic','window','stack')
    output=OUT/('smoke/draw_checks' if smoke else 'draw_checks')
    path=analysis/'velocity/events'/(key+'.json')
    raw=load(path) if path.exists() else {}
    if raw.get('fit'):
        record=raw['fit']
        velocities=rv.read_velocity(sid)
    else:
        assert raw.get('outcome') in (None,'no_epoch_rv_flag')
        assert not raw or raw['source_id']==sid
        pred=event['diagnostic']!='compatible' and event['pred_diagnostic']=='compatible'
        mode='expected' if pred else 'measured'
        centers=[z['center_btjd'] for z in detail[mode]['fits']] or [event['center_btjd']]
        width=event['expected_duration_days'] if pred else event['duration_days']
        record=dict(starts=rv.starts(star,[]),period=event['period_days'],
                    centers=sorted(set(centers)),duration=width)
        velocities=(np.zeros(0),)*3+(np.zeros(0,bool),)
    dynamics.FOLDER=base/'followup'
    al=dynamics.astrometric_epochs(sid)
    n=len(velocities[0])
    q=dict(source_id=sid,tic_id=event['tic_id'],event_id=key,al_transits=len(al[0]),
           sample=part,valid_rv=n,centers=record['centers'],width=record['duration'],
           source_sha256=sha(source),target_sha256=sha(target))
    if n>=9 and len(record['centers'])>=2:
        q['joint']=dict(valid=dynamics.solve(star,record,al,velocities))
        if velocities[3].sum()>=9:
            q['joint']['status_zero']=dynamics.solve(star,record,al,velocities,True)
    else:
        q['gaia']=fit(star,record,al,velocities)
        if n<9:
            fixed=astrometric(star,record,al)
            for k,r in fixed.items():
                r['delta']=r['chi2']-q['gaia']['fits']['free']['chi2']
            q['fixed_clock']=fixed
    # The PRF implementation consumes a screen entry. Preserve the selected
    # draw separately from the blind-search results, with source identity.
    screen=output/key/'screen/targets'/(sid+'.json')
    duplicate=dict(events=[event],source=str(source.relative_to(ROOT)),sha256=sha(source))
    if screen.exists() and not smoke:
        assert load(screen)==duplicate
    dump(screen,duplicate)
    prf.FIELDS=base/'imaging'
    prf.assess(sid,key,output/key,record['duration'])
    result=load(output/key/'prf'/key/'result.json')
    q['prf']=result['stack']['prf']
    q['prf_sha256']=sha(output/key/'prf'/key/'result.json')
    dump(output/'orbits'/(key+'.json'),clean(q))
    fits=q['joint']['valid']['fits'] if 'joint' in q else q['gaia']['fits']
    print(key,n,len(al[0]),[(k,float(r['delta'])) for k,r in fits.items()],q['prf'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+')
    parser.add_argument('--part',choices=list(BATCHES),default='primary')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    for key in args.keys:
        check(key,args.part,args.smoke)
