"""Independent products for the lower-threshold, coherent repeat check.

Take every inspected alternate clock, every coherent-review row missing
a two-body astrometric solution, and all available positive controls.
Use the best positive term recorded before these checks. Preserve only
the visited sectors, including each trimmed maximum for leave-one-out tests.
"""
import argparse
from collections import Counter,defaultdict
from contextlib import contextmanager
import time
from unittest.mock import patch

from . import ROOT,load,sha


def activate(sample):
    if sample!='main':
        from .extension_singles import configure
        configure(sample)


def selected(r):
    return bool(r['control_tic'] or r['inspect']=='True' or r['no_astro_two_body']=='True')


def signals(pins):
    from . import CAT
    from .roster import index
    from .overview import rows
    from .epoch_checks import pin
    for k in ('targets.csv','coherent_review.csv','coherent_visits.csv.gz'):
        pin(pins,CAT/k)
    stars=index(CAT/'targets.csv')
    review=index(CAT/'coherent_review.csv')
    group={sid:q for sid,q in review.items() if selected(q)}
    visits=defaultdict(list)
    for row in rows(CAT/'coherent_visits.csv.gz'):
        sid=row['source_id']
        if sid in group and row['sign']=='up':
            visits[sid].append(row)
    assert group.keys()==visits.keys()
    def rank(s):
        r=group[s]
        return (r['no_nss_solution']!='True',r['inspect']!='True',r['dip_warning']=='True',-float(r['up_score']),int(s))
    for sid in sorted(group,key=rank):
        r=group[sid]
        t=stars[sid]
        assert all(t[k]==r[k] for k in ('source_id','sample','no_nss_solution','no_astro_two_body','control_tic'))
        entries=sorted(visits[sid],key=lambda v:float(v['tc']))
        assert len(entries)==int(r['up_cycles'])==len({v['cycle'] for v in entries})
        c,p=map(float,(r['up_center'],r['up_period']))
        assert all(abs((float(v['tc'])-c)/p-round((float(v['tc'])-c)/p))<1.e-6 for v in entries)
        assert abs(float(entries[0]['tc'])-c)<1.e-7
        assert all(v['tic_id']==r['tic_id'] for v in entries)
        yield r,t,entries


def locate(sid,name):
    from . import OUT
    from .image_visits import SOURCES
    for root in (*SOURCES,OUT/'single_images/imaging',OUT/'alternative/imaging'):
        p=root/sid/name
        if p.is_file():
            return p
    return None


def images(passes):
    from . import OUT,imaging
    from .roster import BATCHES
    imaging.FIELDS=OUT/'alternative/imaging'
    tasks=list(signals({}))
    for i in range(passes):
        pending=[]
        for j,(r,t,entries) in enumerate(tasks):
            sid=r['source_id']
            st=load(BATCHES[r['sample']]/'targets'/(sid+'.json'))['match']
            assert st['source_id']==sid and st['tic_id']==r['tic_id']
            needed=sorted({int(v['sector']) for v in entries
                           if locate(sid,f"s{int(v['sector']):04d}.json") is None})
            (imaging.FIELDS/sid).mkdir(parents=True,exist_ok=True)
            try:
                if needed:
                    imaging.collect(sid,BATCHES[r['sample']],sectors=needed)
                if locate(sid,'field.json') is None:
                    imaging.field(st)
                print('Checked',j+1,len(tasks),r['tic_id'],len(needed),flush=True)
            except Exception as exc:
                print('Incomplete',sid,repr(exc)[:200],flush=True)
                pending.append((r,t,entries))
        tasks=pending
        if not pending:
            break
        time.sleep(10)
    print('Unresolved',len(tasks),[v[0]['source_id'] for v in tasks],flush=True)
    if tasks:
        raise RuntimeError('Review incomplete sector requests')


@contextmanager
def storage():
    from . import OUT,epoch_bundles as bundles
    root=OUT/'alternative'
    with patch.multiple(bundles,OUT=root,DEST=root,ARCHIVE=root/'bundles',
                        SPLITS=root/'split',CHECK=root/'trial'):
        yield bundles


def acquire(passes):
    from . import epoch_inputs as source
    from .faint_epochs import batches
    tasks=list(signals({}))
    with storage() as bundle:
        bundle.ARCHIVE.mkdir(parents=True,exist_ok=True)
        complete={(sid,kind) for kind,p,r in bundle.files() for sid in r['parameters']['ID'].split(',')}
        pending=[]
        for kind,size in (('epoch_rv',30),('epoch_astrometry',12)):
            flag=source.PRODUCTS[kind][-1]
            ids=[t['source_id'] for _,t,_ in tasks if t[flag].lower()=='true'
                 and (t['source_id'],kind) not in complete and not source.locate(t['source_id'],kind)]
            pending.extend((kind,g) for g in batches(ids,size))
        print('Queued',Counter(k for k,g in pending),'total products',sum(len(g) for k,g in pending),flush=True)
        for i in range(passes):
            failures=[]
            for j,(kind,group) in enumerate(pending):
                if not bundle.get(kind,group,'GET' if (i+j)%2 else 'POST'):
                    if i>=2 and len(group)>1:
                        failures.extend((kind,g) for g in batches(group,(len(group)+1)//2))
                    else:
                        failures.append((kind,group))
                time.sleep(12)
            pending=failures
            if not pending:
                break
            time.sleep(30)
        print('Remaining',[(k,len(g)) for k,g in pending],flush=True)
        if pending:
            raise RuntimeError('Resolve outstanding requests first')


def run(sample,stage,smoke,passes):
    activate(sample)
    if stage=='epochs':
        return acquire(passes)
    if stage=='split':
        with storage() as bundle:
            bundle.normalize(smoke)
        return
    if stage=='images':
        return images(passes)
    selected_rows=list(signals({}))
    print(len(selected_rows),'sources',sum(len(q) for _,_,q in selected_rows),'visits',
          Counter(r['no_nss_solution'] for r,_,_ in selected_rows))
    print('Missing',sum(locate(sid,f's{s:04d}.json') is None for sid,s in
          {(r['source_id'],int(v['sector'])) for r,t,g in selected_rows for v in g}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample',choices=['main','faint','edge'])
    parser.add_argument('stage',choices=['check','images','epochs','split'])
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--passes',type=int,default=5)
    run(**vars(parser.parse_args()))
