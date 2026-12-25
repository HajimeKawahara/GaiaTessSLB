"""Check archival Kepler/K2 clocks with Gaia DR4 epoch measurements.

For single events restrict only the epoch. Repeated tests constrain
both the epoch and period. Reuse the exact measurements and solver
of all previous timing checks by DR4 source identifier.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

from . import CAT,OUT,FITS,ROOT,load,dump,sha
from . import pair_data as pd,earlier_panel as ep,opportunity_input as oi
from . import opportunity_epochs as oe,direct_orbits as do
from .epoch_checks import pin
from .catalog import write

DATA=OUT/'earlier_data'


def product(star,kind,preview,pins):
    if star['route']!='earlier':
        return pd.product(star,kind,False,pins)
    folder=(OUT/'smoke' if preview else OUT)/'earlier_input'
    with patch.object(oi,'DATA',DATA):
        return oe.lookup(star,kind,folder,pins)


def normalize(stars,pins,root,smoke):
    fresh=[s for s in stars if s['route']=='earlier']
    files={}
    with patch.object(oi,'DATA',DATA),oi.directory(root):
        assert not oi.tasks(fresh)
        if list(oi.eb.files()):
            oi.eb.normalize(False)
            meta=load(root/'checks.json')
            pins.update(meta['inputs'])
            files.update(meta['outputs'])
    records=[]
    status=Counter()
    for r in stars:
        sid=r['source_id']
        item=dict(source_id=sid,tic_id=r['tic_id'],route=r['route'],ready=True)
        for kind,_ in oi.PRODUCTS:
            flag=r[oi.ei.PRODUCTS[kind][2]]=='true'
            refs={}
            parent=product(r,kind,smoke,refs)
            assert bool(parent)==flag
            if not parent:
                status['not public']+=1
                continue
            data=load(parent/sid/(kind+'.request.json'))
            assert data['source_id']==sid and data['rows']
            for key,h in refs.items():
                if (ROOT/key).is_relative_to(root):
                    assert files[str((ROOT/key).relative_to(root))]==h
                else:
                    assert pins.setdefault(key,h)==h
            item[kind]=data['rows']
            item[kind+'_added']=parent==root
            status['added' if parent==root else 'reused']+=1
        records.append(item)
    file=(root if smoke else CAT)/'earlier_input.csv'
    write(file,records)
    files[file.name]=sha(file)
    stats=dict(stars=len(records),outside=len(fresh),status=status)
    print(stats,flush=True)
    dump(root/'checks.json',dict(files=files,inputs=pins,summary=stats))


def solve(task):
    with patch.object(do,'product',product):
        return do.run_job(task)


def refit(stars,tests,root,pins,opts):
    (root/'fits').mkdir(exist_ok=True,parents=True)
    pin(pins,FITS)
    pin(pins,CAT/'earlier_input.csv')
    tasks=[]
    for star in stars:
        for r in tests[star['source_id']]:
            data={k:r[k] for k in ('source_id','tic_id','test_id','sign','control_tic','no_nss_solution',
                  'new_source','kind','cycles','n_epochs','center_btjd','period_days','duration_days')}
            assert len(data['cycles'].split())==int(data['n_epochs'])
            tasks.append((star,data,root,False))
    files={}
    results=[]
    with ProcessPoolExecutor(opts.workers) as pool:
        for i,(r,refs,added) in enumerate(pool.map(solve,tasks[:opts.limit]),1):
            assert not files.keys()&added.keys()
            files.update(added)
            for key,h in refs.items():
                assert pins.setdefault(key,h)==h
            results.append(r)
            if i<=3 or i%10==0:
                print('Test',i,r['test_id'],r['status'],r.get('fixed_delta'),flush=True)
    path=(root if opts.smoke else CAT)/'earlier_orbits.csv'
    write(path,results)
    files[path.name]=sha(path)
    stats=dict(stars=len({q['source_id'] for q in results}),tests=len(results),
               measured=Counter(q['status'] for q in results),
               checked=sum(bool(q.get('timing_checked')) for q in results),
               constraints=Counter(q.get('constraint','missing') for q in results))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


def run(opts):
    assert not opts.preview or opts.check
    pins={}
    stars,tests=ep.inputs(pins,opts.preview)
    if opts.check or opts.fetch:
        assert opts.stage=='input' and not opts.smoke
        with patch.object(oi,'DATA',DATA):
            return oi.fetch([r for r in stars if r['route']=='earlier'],opts.check,opts.passes)
    root=(OUT/'smoke' if opts.smoke else OUT)/('earlier_'+opts.stage)
    root.mkdir(parents=True,exist_ok=True)
    if opts.stage=='input':
        return normalize(stars,pins,root,opts.smoke)
    assert not opts.limit or opts.smoke
    refit(stars,tests,root,pins,opts)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['input','orbits'])
    cli.add_argument('--passes',type=int,default=4)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--preview',action='store_true')
    mode=cli.add_mutually_exclusive_group()
    for flag in ('check','fetch','smoke'):
        mode.add_argument('--'+flag,action='store_true')
    run(cli.parse_args())
