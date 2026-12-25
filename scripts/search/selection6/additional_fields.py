"""Record the absence of stable pixels for additional repeat checks.

Keep the strict PRF measurement whenever a visit survives. If none do,
report a separate sensitivity test with native quality-zero frames only.
Leave the heights null when neither extraction covers a visit. Preserve
the original timing grid in both cases.
"""
import argparse
from contextlib import contextmanager
from unittest.mock import patch

from scripts.search.selection3_review import clean
from . import draw_check,prf,stable_fields
from . import load,sha,dump
from .solo import native


_standard = prf.assess
_calibrate = prf.calibrate


def empty(error,key):
    # Only the named absence of visits can use the secondary extraction.
    return (len(error.args)==1 and isinstance(error.args[0],tuple) and len(error.args[0])==2
            and error.args[0][0]==key and isinstance(error.args[0][1],dict))


def assess(sid,key,base,custom_width=None):
    out=base/'prf'/key
    status={}
    attempts=[]
    def restored(*args,**kwargs):
        a=_calibrate(*args,**kwargs)
        attempts.append(dict(a.cal,stable=len(a.t)))
        return native(a)
    for mode in ('stable','native_only'):
        try:
            with patch.object(prf,'calibrate',_calibrate if mode=='stable' else restored):
                _standard(sid,key,base,custom_width)
        except AssertionError as error:
            if not empty(error,key):
                raise
            status[mode]=error.args[0][1]
            continue
        result=load(out/'result.json')
        result.update(reduction=mode,no_visits=status,quality_zero_attempts=clean(attempts))
        dump(out/'result.json',result)
        return
    e=next(t for t in load(base/'screen/targets'/(sid+'.json'))['events'] if t['event_id']==key)
    out.mkdir(exist_ok=True,parents=True)
    (out/'cycles.csv').write_text('sector,cycle,center_btjd,used,prf,prf_error\n')
    (out/'field_scores.csv').write_text('source_id,arcsec,G,score,amp_target_ppm,beats_target_in_injections\n')
    result=dict(source_id=sid,tic_id=e['tic_id'],event_id=key,center=e['center_btjd'],
                period=e['period_days'],width=custom_width or e['duration_days'],available=0,
                reduction='unavailable',problems=status['native_only'],no_visits=status,
                field=sha(prf.FIELDS/sid/'field.csv'),quality_zero_attempts=attempts,
                calibrations=attempts,stack=dict(prf=dict(n=0,positive=0,height=None,error=None,snr=None)),
                position=dict(radial_offset=None,as_far=None,injections=0),alternatives={})
    dump(out/'result.json',clean(result))


@contextmanager
def additional_fields():
    with patch.object(prf,'measure',stable_fields.measure),patch.object(prf,'assess',assess):
        yield


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('keys',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    with additional_fields():
        for key in args.keys:
            draw_check.check(key,'primary',args.smoke)
