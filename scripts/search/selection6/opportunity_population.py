"""Compare the coverage-selected maxima with the same search on control offsets.

Analyze the overlap and additional targets as separate panels, along with
the whole sample lacking NSS and its zero-bit subset. Preserve unequal
coverage, ranking ties and both directions. Use common shifts across
hypotheses of one target within each method. The methods share data.
"""
import argparse
import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump,lens_population as lp
from .catalog import write
from .census import source
from .epoch_checks import pin

GROUPS=('missing_nss','overlap','additional','unflagged')
STATS=('rank','binned')+lp.METRICS
WD_GROUPS=('missing_nss','overlap','additional','prior_epoch')
WD_STATS=('sampled','free')+lp.METRICS


def selected(row,group,wd=False):
    if row['control_tic']:
        return False
    assert row['no_nss_solution']=='True'
    if wd:
        return (group=='missing_nss' or (group=='overlap' and row['opportunity']=='True')
                or (group=='additional' and row['opportunity']=='False')
                or (group=='prior_epoch' and row['prior_epoch_search']=='True'))
    return (group=='missing_nss' or (group=='overlap' and row['prior_epoch_search']=='True')
            or (group=='additional' and row['prior_epoch_search']=='False')
            or (group=='unflagged' and int(row['flag_bits'])==0))


def scores(path,pins,preview,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    stages=([('scan','repeat','sampled'),('scan','free','free')] if wd else
            [('ranks','rotations','rank'),('lens','controls','binned')])
    for step,file,stat in stages+[('forecast','controls',None)]:
        p=path/(prefix+step)/(file+'.npz')
        pin(pins,p)
        with np.load(p,allow_pickle=False) as raw:
            if stat:
                ids=list(map(str,raw['source_id']))
                data=raw['scores'].transpose(0,2,1) if wd else raw['maxima']
                if stat=='binned':
                    data=data.transpose(0,2,1,3)[...,1]
                assert data.shape[:2]==(len(ids),2)
                assert preview or data.shape[2]==(1024 if wd or stat=='rank' else 4096)
                assert len(set(ids))==len(ids) and np.isfinite(data).all()
                yield ids,stat,data
            else:
                ids=sorted(raw.files,key=int)
                block=np.stack([raw[k] for k in ids])
                assert block.shape[:2]==(len(ids),2) and block.shape[-1]==5
                assert preview or block.shape[2]==4096
                for item in lp.METRICS:
                    yield ids,item,lp.measure(block,item)


def run(smoke,preview,wd=False):
    prefix='wd_' if wd else 'opportunity_'
    groups,metrics=(WD_GROUPS,WD_STATS) if wd else (GROUPS,STATS)
    assert smoke or not preview
    pins={}
    path=OUT/'smoke' if preview else OUT
    base=path/'opportunity_input' if preview else CAT
    if wd:
        meta={r['source_id']:dict(r,prior_epoch_search=r['prior'])
              for r in source(CAT/'wd_panel.csv.gz',pins) if r['selected']=='True'}
    else:
        meta={r['source_id']:r for r in source(base/'opportunity_input.csv',pins)}
    survey={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in meta}
    assert survey.keys()==meta.keys()
    matrices={}
    best=[]
    profiles=[]
    for ids,metric,values in scores(path,pins,preview,wd):
        for group in groups:
            use=sorted([i for i,sid in enumerate(ids) if selected(meta[sid],group,wd)],key=lambda i:int(ids[i]))
            if not use:
                assert preview
                continue
            records=[survey[ids[i]] for i in use]
            matrices[group+'.'+metric+'_ids']=np.array([ids[i] for i in use],np.int64)
            lp.evaluate(values[use],records,group,metric,matrices,best,profiles)
    root=(OUT/'smoke' if smoke else OUT)/(prefix+'population')
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,data in [(prefix+'extremes.csv',best),(prefix+'population.csv.gz',profiles)]:
        f=(root if smoke else CAT)/name
        write(f,clean(data))
        files[name]=sha(f)
    f=root/'maxima.npz'
    np.savez_compressed(f,**matrices)
    files[f.name]=sha(f)
    assert len(best)==len({(r['sample'],r['metric'],r['polarity']) for r in best})
    stats=dict(tests=len(best),profiles=len(profiles),samples=len(groups),metrics=len(metrics),
               missing=len(groups)*len(metrics)*3-len(best))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))
