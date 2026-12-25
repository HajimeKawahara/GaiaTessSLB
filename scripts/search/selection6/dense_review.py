"""Audit the total and two repeated statistics on the independent timing grid.

Compare fixed amplitudes and signed height ranks at the same clocks.
The latter can promote a match far from the predicted physical scale.
Count those separately. Retain both tails and the full comparison sets.
"""
import argparse
from collections import Counter

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,dense_search,lens_population as lp
from . import draw_review as dr
from .catalog import write
from .census import source
from .epoch_checks import pin

GROUPS=dr.GROUPS+('no_original_draw',)
CHECKS=dr.CHECKS+('shape_review',)


def tests(q,opposite):
    repeated=q['rule']!='all'
    raw=dr.tests(dict(q,rule='repeat' if repeated else 'all'),opposite)
    raw['shape_review']=all(raw[k] for k in ('complete','light','tail_cut','sides')) and (
        not repeated or raw['other_sectors'])
    assert raw['shape_review'] or not raw['review']
    return raw


def run(smoke,preview):
    assert smoke or not preview
    folder=(OUT/'smoke' if smoke else OUT)/'dense_review'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    root=(OUT/'smoke' if preview else OUT)/'dense_search'
    where=root if preview else CAT
    stars={r['source_id']:r for r in source((OUT/'smoke/dense_grid' if preview else CAT)/'dense_grid.csv.gz',pins)}
    rows=list(source(where/'dense_winners.csv.gz',pins))
    catalog={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in stars}
    previously={r['source_id'] for r in source(CAT/'gaia_predictions.csv.gz',pins)}
    assert len(stars)==len(catalog) and (preview or len(stars)==9776)
    archive={}
    peaks=[]
    order=[]
    for name in dense_search.METHODS:
        field='selected' if name=='all' else 'repeat_selected'
        path=root/(name+'.npz')
        pin(pins,path)
        with np.load(path) as data:
            ids=list(map(str,data['source_id']))
            eligible={sid for sid,q in stars.items() if int(q[field])>0}
            assert len(ids)==len(set(ids)) and (set(ids)<=eligible if preview else set(ids)==eligible)
            x=data['scores'].transpose(0,2,1)
            assert x.shape[:2]==(len(ids),2) and np.isfinite(x).all()
            assert preview or x.shape[-1]==dense_search.TRIALS+1
        for group in GROUPS:
            indices=[j for j,sid in enumerate(ids) if dr.part(stars[sid],group)]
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
        for name in dense_search.METHODS:
            for sign in (1,-1):
                selected=[r for r in rows if (r['control_tic'] if group=='control' else dr.part(r,group))
                          and r['rule']==name and int(r['sign'])==sign]
                counts={k:sum(bool(r[k]) for r in selected) for k in CHECKS}
                summary.append(dict(sample=group,rule=name,sign=sign,stars=len(selected),**counts,
                    review_without_prior_fit=sum(r['review'] and not r['tested_before'] for r in selected)))
    files={}
    for name,data in [('dense_review.csv.gz',rows),('dense_counts.csv',summary),
                      ('dense_extremes.csv',peaks),('dense_population.csv.gz',order)]:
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
