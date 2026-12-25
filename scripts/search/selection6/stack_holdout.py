"""Refit long-period orbit-draw stacks after omitting sectors and seasons.

Repeat the same sign, duration, draw and support tests as the original
stack. Test exactly the winning draw, with exactly its winning width,
on the omitted images. No local realignment. Include non-detections
and cases where the training ephemeris misses all omitted exposures.
The selection of the stars and the full-data reference use all sectors.
Overlapping training sets make these diagnostics correlated.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,dump,sha
from . import direct_null as null,stack
from .catalog import write
from .epoch_checks import pin

SPLIT=80.


def materialize(blocks,eligible,width):
    # One image time series can include multiple conjunctions for short
    # draws. Keep a distinct row per occurrence, without merging cycles.
    rows=[]
    ids=[]
    for j,draws,idx,scores in null.local(blocks,eligible,width):
        z=np.full(len(eligible),np.nan)
        assert len(draws)==len(set(draws))
        z[draws]=scores[idx]
        ids.append(j)
        rows.append(z)
    return np.asarray(ids,int),np.array(rows).reshape(len(rows),len(eligible))


def split(blocks):
    yield 'full',0,[]
    order=np.argsort([v[1]['time'][0] for v in blocks])
    groups=[]
    prev=-np.inf
    for j in order:
        t=blocks[j][1]['time']
        if t[0]-prev>SPLIT:
            groups.append([])
        groups[-1].append(j)
        prev=t[-1]
        yield 'sector',int(blocks[j][0]['sector']),[j]
    for i,group in enumerate(groups,1):
        yield 'season',i,group


def choose(train,geo,sign,restricted):
    if not len(train):
        return
    counts=np.isfinite(train).sum(axis=0)
    values=train*sign
    positive=(values>0).sum(axis=0)
    ok=(counts>=2)&(positive>=np.ceil(.6*counts))
    if restricted:
        ok&=geo
    valid=np.flatnonzero(ok)
    if not len(valid):
        return
    n=counts[valid]
    y=values[:,valid]
    total=np.nansum(y,axis=0)
    largest=np.nanmax(y,axis=0)
    score=total/np.sqrt(n)
    other=(total-largest)/np.sqrt(n-1)
    strength=np.minimum(score/6.,other/np.where(n==2,4.5,3.))
    i=strength.argmax()
    k=valid[i]
    return dict(draw=int(k),observed=int(n[i]),positive=int(positive[k]),score=score[i],other=other[i],
                strength=strength[i],passed=strength[i]>=1.)


def compare(job):
    star,entry,used,provided,ref=job
    info={k:entry[k] for k in ('tic_id','source_id','sample','no_nss_solution','control_tic')}
    with np.load(ROOT/star['orbit_sample_path']) as a:
        z={k:a[k] for k in ['impact','detached','t0','period','branch','usable']}
    series=list(null.restore(star,entry,used,provided))
    blocks,counts=stack.windows(z,series)
    geo=(z['impact']<1)&z['detached']
    eligible=counts>=2
    assert int(eligible.sum())==ref['two_windows']
    material={}
    for ratio in (.65,1.,1.5):
        w=float(np.clip(float(star['duration_days'])*ratio,.06,1.5))
        material[w]=materialize(blocks,eligible,w)
    rows=[]
    visits=[]
    for label,hold,outside in split(blocks):
        sectors=' '.join(str(blocks[j][0]['sector']) for j in outside)
        for sign,role in [(1,'positive'),(-1,'negative')]:
            for restrict in (False,True):
                method=role+('_geometry' if restrict else '_all')
                common=dict(info,subset=method,partition=label,index=hold,held_sectors=sectors)
                full=ref.get(method)
                high=None
                for width,(ids,values) in material.items():
                    test=np.isin(ids,outside)
                    q=choose(values[~test],geo,sign,restrict)
                    if q is None or (high and q['strength']<=high['strength']):
                        continue
                    k=q['draw']
                    predicted=values[test,k]*sign
                    indexes=ids[test]
                    good=np.isfinite(predicted)
                    x=predicted[good]
                    high=dict(q,width=width,period=z['period'][k],center=z['t0'][k],branch=z['branch'][k],
                              transits=geo[k],compact=z['usable'][k],n_tested=len(x),n_positive=int((x>0.).sum()),
                              held_sum=x.sum(),held_score=(x.sum()/np.sqrt(len(x)) if len(x) else None))
                    if full:
                        high.update(same_draw=k==full['draw'],same_width=width==full['width'])
                    points=[dict(common,draw=k,width=width,sector=blocks[j][0]['sector'],test_score=v)
                            for j,v in zip(indexes[good],x,strict=True)]
                if label=='full':
                    assert bool(full)==bool(high)
                    if full:
                        assert all(np.isclose(full[k],high[k],atol=1.e-7,rtol=1.e-8)
                                   for k in ['strength','score','width','period','center','draw','positive','observed'])
                        assert high['same_draw'] and high['same_width']
                if high:
                    rows.append(dict(common,status='fitted',**high))
                    visits.extend(points)
                else:
                    rows.append(dict(common,status='no eligible training stack'))
    summary=[]
    for method in ('positive_all','positive_geometry','negative_all','negative_geometry'):
        whole=ref.get(method)
        for label in ['sector','season']:
            table=[v for v in rows if v['subset']==method and v['partition']==label]
            valid=[v for v in table if v['status']=='fitted']
            scores=[v['test_score'] for v in visits if v['subset']==method and v['partition']==label]
            assert sum(r['n_tested'] for r in valid)==len(scores)
            n=len(scores)
            data=dict(info,partition=label,subset=method,folds=len(table),fitted=len(valid),
                      above=sum(r['passed'] for r in valid),hits=sum(r['n_tested']>0 for r in valid),
                      tested=n,positive=sum(t>0 for t in scores),score=(sum(scores)/np.sqrt(n) if n else None))
            if whole:
                data.update(full_score=whole['score'],full_strength=whole['strength'],full_n=whole['observed'],
                            same_draw=sum(r['same_draw'] for r in valid),predicted_same=sum(r['same_draw'] and
                                     r['n_tested']>0 for r in valid))
            summary.append(data)
    return clean((summary,rows,visits))


def run(smoke,limit,workers):
    assert smoke or not limit
    dest=(OUT/'smoke' if smoke else OUT)/'stack_holdout'
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    pins={}
    jobs=list(null.jobs(pins,False))
    pin(pins,OUT/'local_snr.so')
    if limit:
        jobs=jobs[:limit]
    all_rows,tests,points=[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(a,b,c) in enumerate(pool.map(compare,jobs),1):
            all_rows+=a
            tests+=b
            points+=c
            if i%10==0 or i<=2:
                print(i,a[0]['tic_id'],len(b),len(c),a[0]['score'],a[1]['score'],flush=True)
    files={}
    for suffix,data in [('summary.csv',all_rows),('trials.csv.gz',tests),('visits.csv.gz',points)]:
        path=out/('stack_holdout_'+suffix)
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(jobs),rows=len(all_rows),tests=len(tests),status=Counter(r['status'] for r in tests),
               visits=len(points),positive=sum(1 for r in all_rows if r['partition']=='season' and
                           r['subset']=='positive_all' and r['tested']>=2 and r['score']>=3.))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
