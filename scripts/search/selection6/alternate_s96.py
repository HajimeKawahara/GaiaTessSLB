"""Recover the third off-footprint TARS case, on camera 3 CCD 2."""
import argparse
import numpy as np
from astropy.io import fits

from scripts.search.selection3_review import clean
from . import OUT, CAT, load, dump, sha
from .alternate_inputs import signals
from .alternate_checks import clock
from .alternate_margin import obtain
from .catalog import write
from .census import source
from .edge_checks import aperture
from .epoch_checks import pin
from .roster import BATCHES

CASES={('4905443781266971520',96)}


def run(fetch,smoke):
    pins={}
    pin(pins,OUT/'pointing/reader/tess_stars2px.py')
    projected={(r['source_id'],int(r['sector'])):r for r in source(OUT/'footprint/projected.csv.gz',pins)
               if (r['source_id'],int(r['sector'])) in CASES and r['camera']=='3' and r['ccd']=='2'}
    assert projected.keys()==CASES
    tasks={}
    for q,t,entries in signals(pins):
        e,visits=clock(q,t,entries)
        for v in visits:
            key=(q['source_id'],v['sector'])
            if key in CASES:
                if key not in tasks:
                    file=BATCHES[q['sample']]/'targets'/(q['source_id']+'.json')
                    pin(pins,file)
                    star=load(file)['match']
                    assert star['source_id']==q['source_id'] and star['tic_id']==q['tic_id']
                    stamp,m=obtain(projected[key],star,pins,fetch)
                    tasks[key]=(stamp,m,[])
                tasks[key][2].append(v)
    assert tasks.keys()==CASES
    if fetch:
        return
    rows=[]
    for (sid,s),(stamp,m,visits) in tasks.items():
        with fits.open(stamp) as h:
            d=h[1].data
            xy=np.array([m['x'],m['y']])
            for v in visits:
                c,w=v['center_btjd'],v['duration_days']
                select=(d['QUALITY']==0)&np.isfinite(d['TIME'])&(abs(d['TIME']-c)<max(1.5,2.5*w))
                stars=d['FLUX'][select].astype(float)
                t=d['TIME'][select].astype(float)
                v.update(x=m['x'],y=m['y'],offset=m['detector_shift'])
                if len(t)<15 or (abs(t-c)<w/2).sum()<2:
                    v.update(result='sparse')
                else:
                    v.update(result='measured',**aperture(stars,t,xy,c,w))
                rows.append(v)
    dest=OUT/('smoke/alternate_s96' if smoke else 'alternate_s96')
    dest.mkdir(exist_ok=True,parents=True)
    path=(dest if smoke else CAT)/'alternate_s96.csv'
    write(path,clean(rows))
    summary=dict(epochs=len(rows),measured=sum(r['result']=='measured' for r in rows),sectors=len(tasks))
    dump(dest/'checks.json',dict(inputs=pins,files={path.name:sha(path)},summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
