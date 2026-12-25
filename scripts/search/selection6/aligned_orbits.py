"""Use the actual TESS observation for the free-period single-epoch fit.

The original run passed the phase origin to the single-time RV helper,
which replaces the list of centers in that special case. An origin an
integer number of periods earlier is equivalent only at fixed period.
Retain the earlier products, fit the entire panel again and publish a
crosswalk. All repeated clocks have to reproduce the earlier fit.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math

from . import OUT,CAT,FITS,sha,dump
from . import pulse_panel,pulse_orbits
from .catalog import write
from .census import source
from .epoch_checks import pin


def at_observation(task,run):
    star,event,folder,preview=task
    cycles=sorted(set(map(int,event['cycles'].split())))
    assert len(cycles)==int(event['n_epochs'])>0
    pivot=float(event['center_btjd'])
    period=float(event['period_days'])
    centers=[pivot+i*period for i in cycles]
    aligned=event
    if len(centers)==1 and cycles[0]!=0:
        aligned=dict(event,center_btjd=centers[0],cycles='0')
    row,inputs,files=run((star,aligned,folder,preview))
    if row['status']=='measured':
        path=folder/'fits'/(event['test_id']+'.json.gz')
        with gzip.open(path,'rt') as f:
            result=json.load(f)
        assert result['test_id']==event['test_id']
        assert all(abs(a-b)<1.e-8 for a,b in zip(centers,result['record']['centers'],strict=True))
        assert abs(centers[0]-float(row['first_btjd']))<1.e-8
        assert abs(centers[-1]-float(row['last_btjd']))<1.e-8
    # The tabular clock is still the *original* epoch plus integer cycle.
    return dict(row,center_btjd=event['center_btjd'],cycles=event['cycles']),inputs,files


def measure(task):
    return at_observation(task,pulse_orbits.measure)


def run(smoke,workers):
    name='aligned_orbits'
    root=(OUT/'smoke' if smoke else OUT)/name
    (root/'fits').mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,FITS)
    stars,tests=pulse_panel.inputs(pins,False)
    ready={q['source_id'] for q in source(CAT/'pulse_input.csv',pins) if q['ready']=='True'}
    batch=[]
    previous={r['test_id']:r for r in source(CAT/'pulse_orbits.csv',pins)}
    for star in stars:
        sid=star['source_id']
        assert sid in ready
        for q in tests[sid]:
            event={k:q[k] for k in ('source_id','tic_id','test_id','sign','control_tic','no_nss_solution',
                   'new_source','kind','cycles','n_epochs','center_btjd','period_days','duration_days')}
            batch.append((star,event,root,False))
    assert len(batch)==len(previous)==197
    rows=[]
    changes=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(r,inputs,products) in enumerate(pool.map(measure,batch),1):
            for k,h in inputs.items():
                assert pins.setdefault(k,h)==h
            assert not files.keys()&products.keys()
            files.update(products)
            key=r['test_id']
            old=previous[key]
            assert old['status']==r['status']=='measured'
            assert old['source_id']==r['source_id'] and old['cycles']==r['cycles']
            if int(r['n_epochs'])==1 and int(r['cycles'])!=0:
                src=OUT/'pulse_orbits/fits'/(key+'.json.gz')
                pin(pins,src)
                with gzip.open(src,'rt') as f:
                    c,=json.load(f)['record']['centers']
                assert abs(c-float(r['center_btjd']))<1.e-8 and abs(c-r['first_btjd'])>1.e-7
                detail={k:r[k] for k in ('source_id','tic_id','test_id','sign','cycles','period_days','control_tic')}
                detail.update(previous_btjd=c,observation_btjd=r['first_btjd'])
                for metric in ('fixed_delta','central_delta','timing_checked','rv_delta'):
                    detail['prior_'+metric]=old.get(metric,'')
                    detail[metric]=r.get(metric)
                changes.append(detail)
            else:
                for field in ('first_btjd','last_btjd','free_chi2','fixed_delta','central_delta','free_period'):
                    assert math.isclose(float(r[field]),float(old[field]),rel_tol=2.e-9,abs_tol=1.e-8),(key,field)
                assert str(r['timing_checked'])==old['timing_checked']
            rows.append(r)
            if j%20==0:
                print('Aligned',j,'changed',len(changes),flush=True)
    assert len(changes)==7 and not any(v['control_tic'] for v in changes)
    for label,items in ((name,rows),('alignment_changes',changes)):
        path=(root if smoke else CAT)/(label+'.csv')
        write(path,items)
        files[path.name]=sha(path)
    counts=dict(stars=len({q['source_id'] for q in rows}),tests=len(rows),realigned=len(changes),
                changed_stars=len({q['source_id'] for q in changes}),
                checked=sum(bool(q.get('timing_checked')) for q in rows),status=Counter(q['status'] for q in rows))
    dump(root/'checks.json',dict(inputs=pins,summary=counts,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))
