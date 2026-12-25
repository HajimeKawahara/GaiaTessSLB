"""Compare conditional Gaia orbit predictions with scan-angle alternatives."""
import argparse
from collections import Counter
import gzip
import json

from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump
from . import direct_orbits,dynamics as dyn,scan_models as scan
from .census import source
from .catalog import write
from .epoch_checks import pin


def calculate(pins,preview,tic):
    stars={q['source_id']:q for q in source(CAT/'census.csv.gz',pins)}
    data={}
    for stage in ('direct','lia'):
        label=stage+'_orbits'
        table=OUT/'smoke'/label if preview else CAT
        products=(OUT/'smoke' if preview else OUT)/label/'fits'
        for q in source(table/(label+'.csv'),pins):
            sid=q['source_id']
            star=stars[sid]
            if q['status']!='measured' or (tic and star['tic_id'] not in tic):
                continue
            if sid not in data:
                dyn.FOLDER=direct_orbits.product(star,'epoch_astrometry',preview,pins)
                data[sid]=dyn.astrometric_epochs(sid)
            key=q['test_id']
            f=products/(key+'.json.gz')
            pin(pins,f)
            with gzip.open(f,'rt') as stream:
                record=json.load(stream)
            assert record['source_id']==sid and record['test_id']==key
            info=dict(stage=stage,test_id=key,tic_id=star['tic_id'],source_id=sid)
            flag=int(star['flag_bits'])
            for result,obs in scan.test(data[sid],record):
                result.update(flag_bits=flag,window=bool(flag&8),no_nss_solution=star['no_nss_solution'],
                              control_tic=star['control_tic'],timing_checked=q['timing_checked'])
                yield dict(info,**result),[dict(info,**v) for v in obs]


def run(smoke,preview,tic):
    assert smoke or not (preview or tic)
    dest=(OUT/'smoke' if smoke else OUT)/'scan_tests'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,ROOT/'data/raw/openorbit_20261223/README.txt')
    models=[]
    visits=[]
    for q,v in calculate(pins,preview,tic):
        models.append(q)
        visits+=v
        if len(models)%800==0:
            print('Tested',len(models)//8,len(visits),flush=True)
    assert len(models)==8*len({q['test_id'] for q in models})>0
    assert len(visits)==sum(r['tested'] for r in models if r['clock']=='central' and r['nuisance'] in ('base','odd'))
    files={}
    for suffix,rows in [('models',models),('transits',visits)]:
        path=(dest if smoke else CAT)/('scan_'+suffix+'.csv.gz')
        write(path,clean(rows))
        files[path.name]=sha(path)
    chosen=[v for v in models if v['nuisance']=='odd' and v['clock']=='central']
    counts=dict(stars=len({q['source_id'] for q in chosen}),tests=Counter(q['stage'] for q in chosen),
                models=len(models),visits=len(visits),suspicious=len({q['source_id'] for q in chosen if q['window']}),
                rank_losses=sum(1 for v in models if not v['full_rank']))
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    run(**vars(cli.parse_args()))
