"""A coverage-selected Gaia epoch sample for the missing DR4 NSS subset.

Use both directions of the photometric fluctuation in later tests. Selection
here uses the count of sampled conjunctions where multiple visits are in
the data and the nominal box height has quadrature S/N at least six.
It uses the estimated noise but never the measured sign or a pulse trigger.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
from itertools import zip_longest
import time
from unittest.mock import patch

from . import CAT,OUT,ROOT,load,dump
from .catalog import write
from .census import source
from .epoch_checks import pin
from . import epoch_inputs as ei,epoch_bundles as eb,direct_inputs as di

DATA=OUT/'opportunity'
N=632
PRODUCTS=(('epoch_astrometry',10),('epoch_rv',12))


def subset(pins):
    stars=[]
    for r in source(CAT/'census.csv.gz',pins):
        if r['control_tic'] or (r['no_nss_solution']=='True' and int(r['window_repeat6_draws'] or 0)>0):
            assert r['epoch_astrometry_flag']=='true' and int(r['total_sectors'])>0
            assert r['primary_scale']=='FLAME'
            stars.append(r)
    assert len(stars)==N+4==len({r['source_id'] for r in stars})
    assert sum(bool(r['control_tic']) for r in stars)==4
    assert sum(r['no_nss_solution']=='True' for r in stars)==N
    stars.sort(key=lambda r:(not r['control_tic'],int(r['flag_bits'])!=0,
                             -int(r['window_repeat6_draws'] or 0),int(r['source_id'])))
    return stars


@contextmanager
def directory(output):
    with patch.multiple(eb,ARCHIVE=DATA/'bundles',CHECK=DATA/'test',DEST=DATA,SPLITS=output):
        yield


def tasks(stars):
    done=Counter((kind,sid) for kind,_,x in eb.files() for sid in x['parameters']['ID'].split(','))
    assert all(count==1 for count in done.values())
    jobs=[]
    desired={}
    for kind,n in PRODUCTS:
        key=ei.PRODUCTS[kind][2]
        wanted=[r['source_id'] for r in stars if r[key]=='true' and not di.locate(r,kind)]
        desired[kind]=set(wanted)
        ids=[i for i in wanted if (kind,i) not in done]
        print(kind,'requested',len(wanted),'cached',len(wanted)-len(ids),'pending',len(ids),flush=True)
        jobs.append([(kind,ids[i:i+n]) for i in range(0,len(ids),n)])
    assert all(sid in desired[k] for k,sid in done)
    return [v for pair in zip_longest(*jobs) for v in pair if v]


def fetch(stars,check,passes):
    with directory(OUT/'opportunity_input'):
        work=tasks(stars)
        if check:
            return
        eb.ARCHIVE.mkdir(parents=True,exist_ok=True)
        for j in range(passes):
            if not work:
                return
            print('Batches',j,len(work),flush=True)
            retries=[]
            for i,(kind,ids) in enumerate(work):
                method='POST' if (j+i//2)%2==0 else 'GET'
                if not eb.get(kind,ids,method):
                    size=len(ids) if j<2 else (len(ids)+1)//2
                    retries.extend((kind,ids[k:k+size]) for k in range(0,len(ids),size))
                time.sleep(12.)
            work=retries
            if work:
                time.sleep(45.)
        if work:
            raise RuntimeError('missing batches '+str(Counter(k for k,_ in work)))


def locate(star,kind,folder):
    existing=di.locate(star,kind)
    if existing:
        return existing
    with patch.multiple(ei,CACHE=folder,OUT=DATA,DEST=DATA):
        return ei.locate(star['source_id'],kind)


def run(smoke=False,preview=False):
    assert smoke or not preview
    area=OUT/'smoke' if smoke else OUT
    folder=area/'opportunity_input'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    stars=subset(pins)
    with directory(folder):
        work=tasks(stars)
        assert preview or not work
        eb.normalize(False)
    output=folder/'checks.json'
    checks=load(output)
    pins.update(checks['inputs'])
    files=checks['outputs']
    old={q['source_id'] for q in source(CAT/'gaia_predictions.csv.gz',pins)}
    rows=[]
    missing=Counter()
    reused=Counter()
    seen=Counter()
    for r in stars:
        row={k:r[k] for k in ('source_id','tic_id','sample','flag_bits','control_tic',
                             'window_repeat6_draws','no_nss_solution','total_sectors')}
        row['prior_epoch_search']=r['source_id'] in old
        row['ready']=True
        for kind,_ in PRODUCTS:
            desired=r[ei.PRODUCTS[kind][2]]=='true'
            hit=locate(r,kind,folder)
            if hit is None:
                if desired:
                    missing[kind]+=1
                    row['ready']=False
                continue
            parent,req,product=hit
            meta=load(req)
            assert desired and meta['source_id']==r['source_id']
            if parent!=folder:
                pin(pins,req)
                pin(pins,product,meta['sha256'])
                reused[kind]+=1
            else:
                assert meta['sha256']==files[str(product.relative_to(folder))]
            row[kind]=meta['rows']
            row[kind+'_new']=parent==folder
            seen[kind]+=1
        rows.append(row)
    assert preview or not missing
    table=(folder if smoke else CAT)/'opportunity_input.csv'
    write(table,rows)
    from . import sha
    files[table.name]=sha(table)
    stats=dict(stars=len(stars),missing_nss=N,repeat_sample=sum(x['prior_epoch_search'] and
               not x['control_tic'] for x in rows),ready=sum(r['ready'] for r in rows),
               products=seen,added=checks['summary'],reused=reused,missing=missing)
    assert stats['repeat_sample']==133
    dump(output,dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--fetch',action='store_true')
    cli.add_argument('--passes',type=int,default=5)
    args=cli.parse_args()
    if args.fetch or args.check:
        assert not (args.smoke or args.preview)
        fetch(subset({}),args.check,args.passes)
    else:
        run(args.smoke,args.preview)
