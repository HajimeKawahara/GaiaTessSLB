"""Extend the two TESS repeat searches to the disjoint remaining DR4 sources.

Use only the existing TESS light curves, observing ledger and Gaia archive.
Eight interleaved groups limit the number of in-memory trials and files in
one execution. Compute no population ranks within these arbitrary groups.
Use the exact period-pair search for every untested source and the high
resolution physical search wherever the primary has FLAME constraints.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import dense_grid as dg,dense_search as dense,dense_review as dr
from . import draw_injections as di,pair_search as ps,pair_match as pm,pair_review as pr
from .census import source
from .epoch_checks import pin

PARTS=8
TOTAL=63768
TRIALS=1023


def population(pins):
    previous={q['source_id'] for q in source(CAT/'pair_tess_stars.csv.gz',pins)}
    prior={q['source_id'] for q in source(CAT/'dense_grid.csv.gz',pins)}
    stars=[]
    n_pair=n_grid=0
    for r in source(CAT/'census.csv.gz',pins):
        sid=r['source_id']
        if not int(r['total_sectors']):
            assert sid not in previous|prior
            continue
        first=bool(r['control_tic']) or r['no_nss_solution']=='True'
        assert (sid in previous)==(first or r['tic_id'] in ps.ALSO)
        assert (sid in prior)==(first and r['primary_scale']=='FLAME')
        if not first:
            stars.append(r)
            n_pair+=sid not in previous
            n_grid+=r['primary_scale']=='FLAME'
    assert len(stars)==len({q['source_id'] for q in stars})==TOTAL
    assert n_pair==63765 and n_grid==63725
    return sorted(stars,key=lambda q:int(q['source_id']))


def string(row):
    return defaultdict(str,{k:str(x) if x is not None else '' for k,x in row.items()})


def pair(job,lib,trials):
    q,orbit,series,chosen,extra,asteroid=job
    meta={k:q[k] for k in ps.COMMON}
    meta.update(reference=False,mission='TESS',number=q['tic_id'],group='additional')
    args=meta,q,(series,chosen,extra,asteroid)
    (info,noise,filters,tests,visits),shifts=ps.inspect((args,lib,trials))
    assert len(noise)==int(q['total_sectors'])
    reviews=[]
    if tests:
        model=pm.prepare(orbit)
        reviews=[pr.read_sign(string(row),model) for row in tests]
    return dict(info=info,noise=noise,filters=filters,tests=tests,visits=visits,review=reviews),shifts


def measure(inputs):
    job,record,stellar,libs,trials=inputs
    r=job[0]
    sid=r['source_id']
    physical,free,paired=libs
    data=dict(source_id=sid,tic_id=r['tic_id'])
    times={}
    packed=None
    if r['primary_scale']=='FLAME':
        meta,packed=dg.measure((job,record,stellar))
        data['grid']=meta
        if packed is not None:
            (noise,tests,visits),spins=dense.measure((job,packed,meta,physical,free,trials))
            twins={(v['rule'],v['sign']):v for v in tests}
            assert len(twins)==len(tests)==2*len(spins)
            for (rule,sign),v in twins.items():
                v.update(dr.tests(string(v),string(twins[rule,-sign])))
            data.update(noise=noise,tests=tests,visits=visits)
            times.update(spins)
    if r['tic_id'] not in ps.ALSO:
        sample,shifts=pair(job,paired,trials)
        data['pair']=sample
        times['pair']=shifts
    for u,v in times.items():
        assert v.shape==(trials+1,2) and np.isfinite(v).all(),(u,sid,v.shape)
    return clean(data),packed,times


def label(part):
    assert 0<=part<PARTS
    return 'wide_'+str(part)


def run(part,smoke,preview,limit,workers,trials):
    assert trials>=3 and (smoke or not (preview or limit or trials!=TRIALS))
    root=(OUT/'smoke' if smoke else OUT)/label(part)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    stars=population(pins)[part::PARTS]
    assert len(stars)==TOTAL//PARTS
    # Put one example of each special route first during preflight.
    if smoke and (limit or preview):
        head=[]
        for want in (lambda r:r['tic_id'] in ps.ALSO,lambda r:r['primary_scale']!='FLAME',
                     lambda r:int(r['window_repeat6_draws'])>0,lambda r:r['new_source']=='True'):
            q=next((x for x in stars if want(x) and x not in head),None)
            if q:
                head.append(q)
        stars=head+[q for q in stars if q not in head]
    stars=stars[:preview]
    libs=OUT/'dense_search/draw_peaks.so',OUT/'dense_search/rank_peaks.so',OUT/'pair_tess/pair_scan.so'
    for lib in libs:
        pin(pins,lib)
    fits,stellar=di.star_inputs(pins,stars)
    jobs=dg.jobs(pins,stars)
    tasks=[(job,fits[sid],stellar[sid],libs,trials) for job in jobs[:limit] if (sid:=job[0]['source_id'])]
    print('Inputs',len(pins),'stars',len(jobs),'test',len(tasks),'shifts',trials,flush=True)
    banks={}
    rotations={}
    stats=Counter()
    buf=root/'measurements.jsonl.gz'
    with gzip.GzipFile(filename=buf,mode='wb',compresslevel=3,mtime=0) as stream, ProcessPoolExecutor(workers) as pool:
        for j,(v,model,scores) in enumerate(pool.map(measure,tasks),1):
            sid=v['source_id']
            assert sid==tasks[j-1][0][0]['source_id']
            if model is not None:
                banks[sid]=model
            for method,x in scores.items():
                rotations[sid+'.'+method]=x
            stream.write((json.dumps(v,separators=(',',':'),allow_nan=False)+'\n').encode())
            tests=v.get('tests',[])
            pairs=v.get('pair',{})
            stats.update(dict(stars=1,physical=int('grid' in v),paired=int('pair' in v),
                         sectors=int(tasks[j-1][0][0]['total_sectors']),models=0 if model is None else len(model),
                         clocks=len(tests),visits=len(v.get('visits',[])),repeat=int('repeat' in scores),
                         pair_tests=len(pairs.get('tests',[])),pair_visits=len(pairs.get('visits',[])),
                         pair_hits=sum(x['strict'] and x['sign']=='1' for x in pairs.get('review',[])),
                         grid_hits=sum(x['review'] and x['sign']==1 for x in tests)))
            if j<=5 or j%100==0:
                print(j,v['tic_id'],stats['models'],stats['clocks'],stats['pair_tests'],flush=True)
    files={buf.name:sha(buf)}
    for name,data in [('models',banks),('rotations',rotations)]:
        path=root/(name+'.npz')
        np.savez_compressed(path,**data)
        files[path.name]=sha(path)
    result=dict(stats,selected=len(banks),trials=trials)
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=result))
    print(result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',type=int,choices=range(PARTS))
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',type=int)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=7)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
