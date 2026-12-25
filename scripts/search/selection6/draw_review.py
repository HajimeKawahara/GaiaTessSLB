"""Report strengths, counter-signs and tails from the missing-NSS orbit bank.

Compare each peak to signed and two-sided maxima over the whole
nonreference sample and specified subsets. Use exact-width diagnostics
for the reading order. Keep orbital constraints, rotation ranks and
local shape checks separate. No clock here is an adopted solution.
"""
import argparse
from collections import Counter

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,draw_search,lens_population as lp
from .catalog import write
from .census import source
from .epoch_checks import pin

GROUPS=('missing_nss','unflagged','repeat6','fainter_repeat','remaining')
CHECKS=('tail_cut','scale','recurrent','other_sectors','sides','review','opposite_stronger')


def part(s,g):
    if s['control_tic']:
        return False
    assert s['no_nss_solution']=='True'
    return g=='missing_nss' or (g=='unflagged' and int(s['flag_bits'])==0) or s['group']==g or (
        g=='remaining' and s['group'] not in ('repeat6','fainter_repeat'))


def tests(q,opposite):
    direction=int(q['sign'])
    def val(key):
        return float(q[key]) if q.get(key) else -np.inf
    def signed(key):
        return direction*float(q[key]) if q.get(key) else -np.inf
    repeated=q['rule']=='repeat'
    # Treat a measured single separately from a repeat with missing phases.
    complete=val('measured')==val('selected')
    scale=complete and .33<=val('ratio')<=3. and val('sum_gain')>0.
    light=val('z')>=(3.5 if repeated else 4.)
    tail_cut=val('tail')<=(.05 if repeated else .01) and val('score')>0.
    recurrent=val('measured')>=2 and val('drop1')>=2.
    sectors=recurrent and val('away')>=2.
    sides=(val('near_min')>=1. and val('far_min')>=1. and signed('local_snr')>=2.
           and signed('local_remote_snr')>=2.)
    passes=light and scale and tail_cut and sides and (sectors if repeated else True)
    return dict(complete=complete,light=light,tail_cut=tail_cut,scale=scale,recurrent=recurrent,
                other_sectors=sectors,sides=sides,review=passes,
                opposite_stronger=float(opposite['score'])>val('score'),
                opposite_score=opposite['score'],opposite_tail=opposite['tail'],opposite_z=opposite['z'],
                opposite_test=opposite['test_id'])


def run(smoke,preview):
    assert smoke or not preview
    folder=(OUT/'smoke' if smoke else OUT)/'draw_review'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    root=(OUT/'smoke' if preview else OUT)/'draw_search'
    where=root if preview else CAT
    stars={r['source_id']:r for r in source(where/'draw_sources.csv.gz',pins)}
    rows=list(source(where/'draw_winners.csv.gz',pins))
    catalog={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in stars}
    previously={r['source_id'] for r in source(CAT/'gaia_predictions.csv.gz',pins)}
    assert len(stars)==len(catalog) and (preview or len(stars)==7482)
    archive={}
    peaks=[]
    order=[]
    for name,field in [('all','tested'),('repeat','repeated')]:
        path=root/(name+'.npz')
        pin(pins,path)
        with np.load(path) as data:
            ids=list(map(str,data['source_id']))
            assert ids==[sid for sid,q in stars.items() if q[field]=='True']
            x=data['scores'].transpose(0,2,1)
            assert x.shape[:2]==(len(ids),2) and np.isfinite(x).all()
            assert preview or x.shape[-1]==draw_search.TRIALS+1
        for group in GROUPS:
            indices=[j for j,sid in enumerate(ids) if part(stars[sid],group)]
            if not indices:
                continue
            info=[catalog[ids[j]] for j in indices]
            lp.evaluate(x[indices],info,group,name,archive,peaks,order)
    ranks={(r['source_id'],r['metric'],r['polarity']):r for r in order if r['sample']=='missing_nss'}
    by_key={(q['source_id'],q['rule'],int(q['sign'])):q for q in rows}
    assert len(by_key)==len(rows)
    summary=[]
    for (sid,rule,sign),r in by_key.items():
        r.update(tested_before=sid in previously,**tests(r,by_key[sid,rule,-sign]))
        if not r['control_tic']:
            result=ranks[sid,rule,'rise' if sign>0 else 'dip']
            assert int(r['ge'])==result['local_ge']
            both=ranks[sid,rule,'either']
            r.update(family_ge=result['group_ge'],family_tail=result['group_tail'],
                     family_rank=result['rank'],either_tail=both['group_tail'])
    for group in ('control',)+GROUPS:
        for name in ('all','repeat'):
            for sign in (1,-1):
                selected=[r for r in rows if (r['control_tic'] if group=='control' else part(r,group))
                          and r['rule']==name and int(r['sign'])==sign]
                counts={k:sum(bool(r[k]) for r in selected) for k in CHECKS}
                summary.append(dict(sample=group,rule=name,sign=sign,stars=len(selected),**counts,
                    review_without_prior_fit=sum(r['review'] and not r['tested_before'] for r in selected)))
    files={}
    for name,data in [('draw_review.csv.gz',rows),('draw_counts.csv',summary),
                      ('draw_extremes.csv',peaks),('draw_population.csv.gz',order)]:
        f=(folder if smoke else CAT)/name
        write(f,clean(data))
        files[f.name]=sha(f)
    f=folder/'maxima.npz'
    np.savez_compressed(f,**archive)
    files[f.name]=sha(f)
    stats=dict(stars=len(stars),clocks=len(rows),tests=len(peaks),profiles=len(order),
               for_review=Counter(r['group']+'_'+r['sign'] for r in rows if r['review']))
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    run(**vars(parser.parse_args()))
