"""Recheck a selected single outside the original velocity and image queue.

Use the exact same Gaia epoch and image fits as solo.py. For an event absent
from the automated queue start from the two OpenOrbit orientations. Leave all
source, survey, image-priority and velocity records unchanged.
"""
import argparse
from scripts.search.selection3_review import clean

from . import OUT, load, dump
from . import rv, dynamics, solo
from .roster import BATCHES


def examine(key,part,smoke):
    base=BATCHES[part]
    if (base/'velocity/events'/(key+'.json')).exists():
        return solo.run(key,part,smoke)
    sid=key.split('_gaia')[1].split('_')[0]
    star=load(base/'targets'/(sid+'.json'))['match']
    assert star['source_id']==sid and star['primary_scale']=='FLAME'
    search=load(base/'screen/targets'/(sid+'.json'))
    event=next(x for x in search['events'] if x['event_id']==key)
    assert event['kind']=='single'
    rec=load(OUT/'recurrence/targets'/(sid+'.json'))['checks']
    info=dict(recurrence=next(x['stats'] for x in rec if x['stats']['event_id']==key),
              period_error_days=star['period_error_days'],sector=event['sector'])
    record=dict(source_id=sid,starts=rv.starts(star,[]),centers=[event['center_btjd']],
                period=float(star['period_days']),duration=event['duration_days'])
    rv.FOLDER=dynamics.FOLDER=base/'followup'
    ast=dynamics.astrometric_epochs(sid)
    velocity=rv.read_velocity(sid)
    solution=solo.fit(star,record,ast,velocity)
    dest=OUT/('smoke/solo' if smoke else 'solo')/key
    images=solo.image_checks(dest,record,base,solution,info)
    dump(dest/'result.json',clean(dict(source_id=sid,tic_id=star['tic_id'],event_id=key,
                                       gaia=solution,images=images,initial=record)))
    print(key,solution['transits'],solution['valid_rv'],images['position']['target_score'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+')
    parser.add_argument('--part',choices=list(BATCHES),default='primary')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    for event in args.keys:
        examine(event,args.part,args.smoke)
