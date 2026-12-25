"""Where did the most important polarity-retest signals occur?

Use the sign-restored caution and weak rows, the lower term, and
positive image repeats with S/N > 4 and > 1.5 after omitting the best
visit. Compare two sideband distances in a common tangent plane. At
the three obvious dips separately localize the *negative* signal with
the same far sidebands. Grid maxima are not formal astrometry.
"""
import argparse
from collections import defaultdict, Counter

import numpy as np

from scripts.search.selection3_review import clean
from . import ROOT, CAT, OUT, dump, sha
from . import local_contrasts as lc, polarity_images as images, differential
from .catalog import write
from .census import source
from .epoch_checks import pin
from .inverted import grid
from .polarity_profiles import DIPS

LIMIT=60
STEP=2


def selected(r):
    if r['priority']!='screen':
        return True
    return float(r['pc4_snr'] or -99)>4 and float(r['pc4_other'] or -99)>1.5


def template(a,offsets):
    xy=a.center+offsets@np.linalg.inv(a.sky).T
    model=np.array([a.profile(loc) for loc in xy])@a.proj.T
    return model,np.sum(model**2,axis=1)


def locate(num,den,offsets,sign):
    score=sign*num/np.sqrt(np.maximum(den,1.e-18))
    i=len(offsets)//2
    assert np.sum(offsets[i]**2)==0
    j=int(np.argmax(score))
    if not den[i]>0 or (score[j]>0 and den[j]<=0):
        raise ValueError('zero response')
    q=dict(target_eps=num[i]/den[i])
    if score[j]>0:
        x,y=offsets[j]
        q.update(east=x,north=y,radius=np.hypot(x,y),edge=max(abs(x),abs(y))==LIMIT,
                 eps=num[j]/den[j],relative_response=score[i]/score[j])
    return q


def coefficients(t,c,w,kind,mask=None):
    side=lc.NEAR if kind=='near' else lc.FAR
    core=lc.CORE
    if kind=='dip':
        mid=.5*sum(mask)
        core=(mid-.22,mid+.22)
    _,ok,counts,_=lc.values(t,t[None,:],np.array([c]),w,core,side)
    if not ok[0]:
        return None
    weights=np.zeros(len(t))
    for (lo,hi),k,m in zip([core,(-side[1],-side[0]),side],counts[0],[1.,-.5,-.5]):
        l,r=np.searchsorted(t,c+np.array([lo,hi])*w)
        assert r-l==k and k>=2
        weights[l:r]=m/k
    assert abs(weights.sum())<1.e-8
    return weights


def measure(a,basis,offsets,epoch,mode,pair):
    c=float(epoch['center_btjd'])
    w=float(epoch['duration_days'])
    weights=coefficients(a.times,c,w,mode,DIPS.get(pair))
    if weights is None:
        return None
    k=1./(weights@weights)
    signal=weights@(a.pixels-a.ref)
    space,sq=basis
    num=(space@(a.proj@signal))*k
    den=sq*k
    sign=-1 if mode=='dip' else 1
    return locate(num,den,offsets,sign),k,num,den


def run(smoke):
    dest=OUT/('smoke/signed_positions' if smoke else 'signed_positions')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    signals={r['event_id']:r for r in source(CAT/'polarity_images.csv',pins) if selected(r)}
    timing=defaultdict(list)
    for r in source(CAT/'polarity_visits.csv.gz',pins):
        if r['event_id'] in signals:
            timing[r['event_id']].append(r)
    offsets=grid(LIMIT,STEP)
    visits=[]
    rows=[]
    for star,events,stamps in images.tasks(False,pins):
        wanted=[r for r in events if r['event_id'] in signals]
        if not wanted:
            continue
        cache={}
        for q in wanted:
            key=q['event_id']
            e=signals[key]
            pair=(e['tic_id'],e['kind'])
            mode_names=['near','far']+(['dip'] if pair in DIPS else [])
            for mode in mode_names:
                epoch_list=[]
                accepted={}
                origin={k:e[k] for k in ['event_id','tic_id','source_id','kind','priority','no_nss_solution']}
                origin.update(mode=mode,period_days=q['period_days'],duration_days=q['duration_days'])
                for epoch in timing[key]:
                    s=int(epoch['sector'])
                    n=int(epoch['cycle'])
                    row=dict(origin,cycle=n,sector=s,center_btjd=epoch['center_btjd'],selected=False)
                    epoch_list.append(row)
                    if s not in cache:
                        r=stamps[s]
                        pin(pins,ROOT/r['file'],r['raw_sha256'])
                        try:
                            a=differential.detector(star,r,pins)
                            cache[s]=(a,template(a,offsets))
                        except (ValueError,np.linalg.LinAlgError) as exc:
                            cache[s]=str(exc)
                    if isinstance(cache[s],str):
                        row.update(status=cache[s])
                        continue
                    result=measure(*cache[s],offsets,epoch,mode,pair)
                    if result is None:
                        row.update(status='sampling')
                        continue
                    loc,k,num,den=result
                    row.update(status='measured',effective_frames=k,**loc)
                    if n not in accepted or k>accepted[n][0]:
                        accepted[n]=(k,row,num,den)
                joint=dict(origin,visits=len(epoch_list),measured=len(accepted))
                if accepted:
                    sig=np.zeros(len(offsets))
                    weight=np.zeros(len(offsets))
                    for _,r,x,y in accepted.values():
                        r['selected']=True
                        sig+=x
                        weight+=y
                    joint.update(locate(sig,weight,offsets,-1 if mode=='dip' else 1))
                visits+=epoch_list
                rows.append(joint)
                if e['priority']!='weak':
                    print(e['tic_id'],e['kind'],mode,joint['measured'],
                          [round(joint.get(k,-99),2) for k in ('east','north','relative_response','target_eps')])
    assert {r['event_id'] for r in rows}==signals.keys()
    files={}
    for name,entries in [('signed_positions.csv',rows),('signed_epochs.csv.gz',visits)]:
        path=(dest if smoke else CAT)/name
        write(path,clean(entries))
        files[name]=sha(path)
    stats=dict(stars=len({q['source_id'] for q in rows}),signals=len(signals),positions=len(rows),
               epochs=len(visits),status=Counter(q['status'] for q in visits))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
