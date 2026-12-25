"""Finish the astrometry-only checks for isolated peaks without published RV.

The original epoch table preserves the absence of the RV product. This
separate check uses no velocity constraint and both astrometric nodes.
Apparent companion scales assume a dark companion and the FLAME inputs.
"""
import argparse

import numpy as np

from scripts.search.selection3_review import clean
from .extension_singles import configure


def run(smoke):
    configure('faint')
    from . import CAT, OUT, ROOT, FITS, dump, load, sha
    from . import dynamics, rv, single_extra, epoch_checks as ep
    from .catalog import write
    from .roster import records, index
    folder=OUT/('smoke/faint_without_rv' if smoke else 'faint_without_rv')
    folder.mkdir(exist_ok=True,parents=True)
    pins,outputs,solutions,rows,visits={},{},{},[],[]
    for p in [FITS,ep.ASTEROID,CAT/'targets.csv',CAT/'single_epochs.csv',CAT/'single_images.csv']:
        ep.pin(pins,p)
    targets=index(CAT/'targets.csv')
    signals=index(CAT/'single_images.csv','event_id')
    dynamics.FOLDER=OUT/'followup'
    marker=load(ep.ASTEROID)['center_btjd']
    velocity=tuple(np.empty(0) for _ in range(3))+(np.empty(0,bool),)
    for before in records(CAT/'single_epochs.csv'):
        if not before['missing']:
            continue
        k=before['event_id']
        r=signals[k]
        sid=r['source_id']
        assert before['missing']=='epoch_rv' and not before['fixed_delta']
        assert targets[sid]['epoch_rv_flag'].lower()=='false'
        assert targets[sid]['epoch_astrometry_flag'].lower()=='true'
        pairs=ep.lightcurves(sid,'faint',r['tic_id'],pins)
        star=load(OUT/'targets'/(sid+'.json'))['match']
        assert star['source_id']==sid and star['primary_scale']=='FLAME'
        req=dynamics.FOLDER/sid/'epoch_astrometry.request.json'
        meta=load(req)
        ep.pin(pins,req)
        ep.pin(pins,ROOT/meta['path'],meta['sha256'])
        if 'original_request' in meta:
            ep.pin(pins,ROOT/meta['original_request'],meta['original_request_sha256'])
        al=dynamics.astrometric_epochs(sid)
        c,w=float(r['center_btjd']),float(r['duration_days'])
        spec=dict(source_id=sid,starts=rv.starts(star,[]),centers=[c],duration=w)
        solution=single_extra.one_fit(star,spec,al,velocity)
        solutions[k]=solution
        row={key:r[key] for key in ('event_id','tic_id','source_id','sector','center_btjd','duration_days',
                                   'period_days','status','native_snr','pc4_snr','pc8_snr')}
        row.update(flag_bits=star['flag_bits'],no_nss_solution=targets[sid]['no_nss_solution'],
                   within_delta=solution['fits']['within']['delta'],nested=solution['ordered'])
        ep.orbit_check(dict(gaia=solution),row)
        ep.raw_checks(pairs,row,marker,visits)
        assert row['valid_rv']==0 and row['transits']==len(al[0])
        rows.append(row)
        print(r['tic_id'],r['center_btjd'],row['transits'],row['nested'],
              *(row.get(key) for key in ['fixed_delta','central_delta','free_b','gaia_snr','other_node_snr']))
    assert len(rows)==2 and {r['tic_id'] for r in rows}=={'1422630835'}
    for name,data in [('astrometry_only.csv',rows),('astrometry_only_visits.csv',visits)]:
        file=(folder if smoke else CAT)/name
        write(file,clean(data))
        outputs[name]=sha(file)
    dump(folder/'solutions.json',clean(solutions))
    outputs['solutions.json']=sha(folder/'solutions.json')
    stats=dict(events=len(rows),stars=len({r['source_id'] for r in rows}),
               visits=len(visits),ordered=sum(bool(r['nested']) for r in rows))
    dump(folder/'checks.json',dict(inputs=pins,files=outputs,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(cli.parse_args().smoke)
