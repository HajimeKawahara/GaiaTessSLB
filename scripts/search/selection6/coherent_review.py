"""Check the strongest term of the orbit-weighted experiment at its exact clock.

Positive shoulders on eclipses can score very highly with a local polynomial.
Compare raw and alternate fits, neighboring dips and both flanks on this phase.
The ranks are exploratory and do not replace any of the primary survey events.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import sidebands
from . import OUT,ROOT,CAT,load,dump,sha
from .roster import BATCHES
from .catalog import write
from .diagnose import sectors,period_check
from .review import eclipse,alternates,number
from .coherent import ASTEROID
from . import follow,window_rv
from .triage import rv_summary


def selected(r):
    return bool(r['status']=='evaluated' and r['up_score']>0. and
                (r['up_score']>=.01 or r['up_best_trimmed']>=4. or r['control_tic']))


def flanks(data,p,c,w):
    """Median center-minus-left and center-minus-right, without a fitted trend."""
    by_cycle={}
    for t,f,s,dt in data:
        first=int(np.ceil((t[0]-c)/p))
        last=int(np.floor((t[-1]-c)/p))
        for k in range(first,last+1):
            tc=c+k*p
            idx=np.searchsorted(t,tc+w*np.array([-1.65,-.65,-.5,.5,.65,1.65]))
            counts=idx[1::2]-idx[::2]
            if counts.min()<max(2,.55*w/dt):
                continue
            left,center,right=[1.e6*np.mean(f[u:v]) for u,v in zip(idx[::2],idx[1::2])]
            if k not in by_cycle or counts.min()>by_cycle[k][0]:
                by_cycle[k]=(counts.min(),center-left,center-right)
    if not by_cycle:
        return dict(flanks=0)
    n,a,b=np.array(list(by_cycle.values())).T
    return dict(flanks=len(n),left_ppm=np.median(a),right_ppm=np.median(b),
                both_above=int(sum((a>0)&(b>0))))


def robust(s):
    return bool(s['cycles']>=3 and s.get('snr',0)>=4. and number(s.get('other_snr'))>=3.
                and s['positive']>=.7*s['cycles'] and number(s.get('chi2dof'),10.)<=5.)


def flags(meas,short,side,compare,e,model):
    ok=robust(meas)
    alt=robust(short)
    tested=meas if ok else short
    matched=bool((ok or alt) and tested['ppm']+2*tested['err']>=.4*model
                 and tested['ppm']-2*tested['err']<=1.5*model)
    on_both=bool(compare['flanks']>=3 and min(compare['left_ppm'],compare['right_ppm'])>0.)
    good_side=bool(side['n']>=3 and side['positive']>=.7*side['n'] and
                   number(side.get('relative'))>=2.5 and side.get('ge',99)<=3)
    read=bool(matched and (good_side or (ok and alt)) and on_both)
    return dict(raw_repeat=ok,short_repeat=alt,within_scale=matched,
                both_sides=on_both,phase_test=good_side,inspect=read,
                dip_warning=e['negative_flag'])


def check(item):
    path,digest=item
    r=load(path)['source']
    if not selected(r):
        return None
    if digest:
        assert digest==sha(path)
    sid=r['source_id']
    base=BATCHES[r['sample']]
    target=base/'targets'/path.name
    ledger=OUT/'ledger/targets'/path.name
    assert sha(ledger)==load(path)['signature']
    checked=load(ledger)
    assert sha(target)==checked['source_sha256']
    t=load(target)
    star=t['match']
    assert star['source_id']==sid
    p,c,w,amp=[r['up_'+k] for k in ('period','center','width','predicted_ppm')]
    series=[]
    meta={v['sector']:v for v in checked['sectors']}
    for info,z in sectors(t,base):
        m=info['sector']
        reference=meta[m['sector']]
        assert reference['series_sha256']==sha(base/'processed'/(m['label']+'.npz'))
        if r['tic_id']=='63082902' and m['sector']==46:
            use=abs(z['time']-load(ASTEROID)['center_btjd'])>.35
            z={k:a[use] if a.shape==use.shape else a for k,a in z.items()}
        if len(z['time'])>=20:
            series.append((m,z))
    assert sha(ROOT/star['orbit_sample_path'])==star['sample_sha256']
    primary=period_check(star,series,c,w,p)
    data=[(z['time'],z['flux'],m['sector'],m['search_bin_days']) for m,z in series]
    sec=alternates(data,c,p,w)
    e=eclipse(data,c,p,w)
    side,_=sidebands(data,p,c,w)
    compare=flanks(data,p,c,w)
    assert side['n']==compare['flanks']
    decision=flags(primary['raw'],sec,side,compare,e,amp)
    q={k:r[k] for k in ('source_id','tic_id','sample','prior','no_nss_solution','no_astro_two_body',
          'control_tic','g_mag','flag_bits','up_score','up_shift_ge','up_draw','up_period',
          'up_center','up_width','up_predicted_ppm','up_factor','up_cycles','up_agree','up_ppm',
          'up_error','up_other_ppm','up_other_error','down_score','down_shift_ge')}
    q.update(decision,**compare,**e)
    for prefix,report in [('raw',primary['raw']),('short',sec),('sap',primary['sap'])]:
        for k in ('cycles','positive','ppm','err','snr','other_snr','chi2dof','early','late'):
            if k in report:
                q[prefix+'_'+k]=report[k]
    q.update({'side_'+k:v for k,v in side.items()})
    q.update(primary['orbit'])
    return clean(q)


def epochs(task):
    target,row,nss,available=task
    base=OUT/'coherent'
    sid=row['source_id']
    key=sid+'_coherent'
    file=target/'velocity/events'/(key+'.json')
    c,p,w=[row['up_'+k] for k in ('center','period','width')]
    measurements=load(base/'targets'/(sid+'.json'))
    centers=[v['tc'] for v in measurements['visits'] if v['sign']=='up']
    assert len(centers)==row['up_cycles']
    e=dict(event_id=key,kind='coherent',period_days=p,duration_days=w,center_btjd=c)
    window_rv.DEST=target/'velocity'
    window_rv.INPUTS=base/'followup'
    for attempt in range(3):
        if file.exists():
            prior=load(file)
            if prior.get('outcome')!='unavailable':
                break
        window_rv.examine((row['sample'],(sid,available,nss,[(e,centers)])))
    result=load(file)
    assert result['source_id']==sid and result['event_id']==key
    if 'fit' in result:
        r=result['fit']
        assert r['period']==p and r['duration']==w and r['centers']==sorted(centers)
        assert r['sha256']==sha(base/'followup'/sid/'epoch_rv.csv')
    return sid,dict(rv_summary(result),rv_record_sha256=sha(file),
                    rv_file_sha256=result['request'].get('sha256'))


def velocities(target,rows,workers):
    todo=[r for r in rows if r['inspect'] or r['control_tic']]
    jobs=[]
    for part,base in BATCHES.items():
        sources=[r for r in todo if r['sample']==part]
        if not sources:
            continue
        follow.OUT=base
        f,archive=follow.sources()
        for r in sources:
            sid=r['source_id']
            jobs.append((target,r,archive[sid],f[sid]['has_epoch_rv'].lower()=='true'))
    follow.OUT=OUT
    with ProcessPoolExecutor(min(2,workers)) as pool:
        info=dict(pool.map(epochs,jobs))
    assert len(info)==len(todo)
    for r in rows:
        r.update(info.get(r['source_id'],rv_summary(None)))


def run(smoke,workers):
    folder=OUT/'coherent'
    target=OUT/'smoke/coherent_review' if smoke else folder
    target.mkdir(exist_ok=True,parents=True)
    if smoke:
        tasks=[(p,None) for p in sorted((folder/'targets').glob('*.json'))]
    else:
        signatures=load(folder/'signatures.json')
        tasks=[(folder/'targets'/(k+'.json'),v[1]) for k,v in signatures.items()]
    with ProcessPoolExecutor(workers) as pool:
        rows=[r for r in pool.map(check,tasks,chunksize=16) if r is not None]
    velocities(target,rows,workers)
    csv=(target if smoke else CAT)/'coherent_review.csv'
    write(csv,sorted(rows,key=lambda r:(not r['inspect'],-r['up_score'])))
    counts=Counter()
    for r in rows:
        counts['checked']+=1
        counts[r['rv_outcome']]+=1
        counts['rv_tension']+=r['rv_tension']
        counts['reference']+=bool(r['control_tic'])
        for k in ('raw_repeat','short_repeat','both_sides','within_scale','phase_test','dip_warning','inspect'):
            counts[k]+=r[k]
        counts['clean_inspect']+=r['inspect'] and not r['dip_warning'] and not r['control_tic']
    dump(target/'review.json',dict(preliminary=smoke,counts=dict(counts),sha256=sha(csv)))
    print(len(tasks),'sources',dict(counts))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
