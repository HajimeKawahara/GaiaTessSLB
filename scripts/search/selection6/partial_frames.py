"""Separate matched-aperture sensitivity test at image measurement gaps.

For missed epochs, ensemble stars and the long stack tests, permit incomplete
pulses while propagating the missing exposures through all controls.
Leave the primary eligibility and the earlier discoveries unchanged.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump,load
from . import partial_math as pm,direct_more,image_ensemble
from .catalog import write
from .census import source
from .epoch_checks import pin


def additional(pins,preview):
    from . import stack_frames,anchor_clocks,rank_follow
    for stage,provider in [('stack',stack_frames),('anchor',anchor_clocks),('rank',rank_follow)]:
        refs={}
        folder=OUT/'smoke'/(stage+'_red') if preview else CAT
        for r in source(folder/(stage+'_red_visits.csv.gz'),pins):
            k=r['test_id'],int(r['sector']),int(r['cycle'])
            assert k not in refs
            refs[k]=r
        jobs=provider.groups(stage,pins,preview) if stage=='rank' else provider.jobs(pins,preview)
        for star,level,tests,blocks,images in jobs:
            sid=star['source_id']
            for s,pack in blocks.items():
                epochs=[]
                for event,n,time in pack:
                    key=event['test_id'],s,n
                    if preview and key not in refs:
                        continue
                    q=refs.pop(key)
                    assert abs(time-float(q['center_btjd']))<1.e-7 and q['sign'] in ('1','-1')
                    if stage in ('anchor','rank') and q['status']=='measured':
                        continue
                    v={h:star[h] for h in ('source_id','tic_id','control_tic','no_nss_solution')}
                    v.update(stage=stage,test_id=key[0],sector=s,cycle=n,center_btjd=time,
                             period_days=event['period_days'],duration_days=event['duration_days'],
                             original=q['status'],original_pc4='',original_red=q['snr'],
                             sign=int(q['sign']))
                    epochs.append(v)
                if epochs:
                    r=images[s]
                    pin(pins,ROOT/r['file'],r['raw_sha256'])
                    yield star,r['file'],epochs
        assert not refs,stage


def tasks(pins,partial=False,preview=False):
    selection=('lia',) if partial else ('lia','direct')
    wanted=defaultdict(list)
    positions={}
    for stage in selection:
        file='lia_image_epochs.csv.gz' if stage=='lia' else 'direct_all_epochs.csv.gz'
        parent='lia_follow.csv' if stage=='lia' else 'direct_clocks.csv'
        targets={r['test_id']:r for r in source(CAT/parent,pins)}
        for q in source(CAT/file,pins):
            k=q['event_id']
            r=targets[k]
            sid=r['source_id']
            s=int(q['sector'])
            if q['status']=='measured' and not (r['control_tic'] or q['tic_id'] in image_ensemble.CASES):
                continue
            assert q['source_id']==sid and r['tic_id']==q['tic_id']
            v={h:q[h] for h in ('source_id','tic_id','sector','cycle','center_btjd','duration_days')}
            v.update(stage=stage,test_id=k,control_tic=r['control_tic'],no_nss_solution=r['no_nss_solution'],
                     period_days=r['period_days'],original=q['status'],original_pc4=q['pc4_snr'],sign=1)
            wanted[sid,s].append(v)
    ids={sid for sid,s in wanted}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in ids}
    for v in source(CAT/'detector_sectors.csv.gz',pins):
        key=v['source_id'],int(v['sector'])
        if key in wanted and v['status']=='measured':
            positions[key]=(v['file'],v['raw_sha256'])
    for (sid,s),visits in sorted(wanted.items()):
        star=stars[sid]
        if (sid,s) in positions:
            file,digest=positions[sid,s]
        else:
            meta=direct_more.locate(star,s)
            pin(pins,meta)
            r=load(meta)
            assert r['source_id']==sid and r['sector']==s
            file,digest=r['path'],r['sha256']
        pin(pins,ROOT/file,digest)
        yield star,file,visits
    if not partial or preview:
        yield from additional(pins,preview)


def measure(job):
    star,file,visits=job
    a=pm.extract(ROOT/file,float(star['ra']),float(star['dec']))
    events=[]
    comparisons=[]
    for v in visits:
        result=dict(v,file=file)
        if a is None:
            result['status']='no usable pixels'
        else:
            c,p,w=map(float,(v['center_btjd'],v['period_days'],v['duration_days']))
            stats,offset=pm.fit(a,c,p,w)
            result.update(a.info)
            result.update(stats)
            if stats['status']=='measured':
                result['signed_gap_snr']=v['sign']*stats['gap_snr']
            for q in offset:
                comparisons.append(dict(test_id=v['test_id'],sector=v['sector'],cycle=v['cycle'],**q))
        events.append(result)
    return clean((events,comparisons))


def run(smoke,lia,workers,preview):
    assert smoke or not (lia or preview)
    assert not (lia and preview)
    dest=(OUT/'smoke' if smoke else OUT)/'partial_frames'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=list(tasks(pins,lia or preview,preview))
    print('Frames',len(jobs),'visits',sum(len(q) for _,_,q in jobs),flush=True)
    events=[]
    samples=[]
    with ProcessPoolExecutor(workers) as pool:
        for j,(v,t) in enumerate(pool.map(measure,jobs),1):
            events+=v
            samples+=t
            if j<=3 or j%100==0:
                print('Completed',j,len(events),len(samples),flush=True)
    assert len(events)==len({(v['test_id'],v['sector'],v['cycle']) for v in events})
    files={}
    for name,items in [('epochs',events),('controls',samples)]:
        path=(dest if smoke else CAT)/('partial_'+name+'.csv.gz')
        write(path,items)
        files[path.name]=sha(path)
    counts=dict(fields=len(jobs),epochs=len(events),controls=len(samples),
            status=Counter(r['status'] for r in events),stages=Counter(r['stage'] for r in events),
            repeats=sum(r['original']=='measured' for r in events),
            extra=sum(r['status']=='measured' and r['original']!='measured' for r in events))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--lia',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
