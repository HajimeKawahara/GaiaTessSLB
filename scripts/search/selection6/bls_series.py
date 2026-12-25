"""Reconstruct the positive BLS search, both photometry selections.

Freeze the phase and period grid in the null trials. For held data
refit on the other sectors and score only the prediction on the held
sectors. No previously fitted pulse parameters go into this prediction.
"""
from collections import defaultdict

import numpy as np

from scripts.common.pulse_search import BIN,bin_series,robust_sigma
from scripts.search.search_compact import harmonic_residual
from . import CAT,ROOT,phase_control as bls,prf
from .epoch_checks import pin
from .census import BATCH,source
from .roster import BATCHES

FOCUS=('193869596','440909981','398879802','408388950','332914134','7415956',
       '274625582','63082902','52869343','382044802')
MASK_OFFSET=90.
PHASES=256


def jobs(pins,tic=None,shortlist=False):
    direct={}
    for r in source(CAT/'direct_clocks.csv',pins):
        if r['kind']=='periodic' and r['branch']=='direct':
            assert r['source_id'] not in direct
            direct[r['source_id']]=r
    # The selected follow-up can switch to a predicted duration.
    # Reproduce the original BLS duration here, before any such switch.
    events={r['event_id']:r for r in source(CAT/'detector_events.csv.gz',pins) if r['kind']=='periodic'}
    targets={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)
             if r['source_id'] in direct or r['tic_id'] in FOCUS}
    if shortlist:
        targets={k:v for k,v in targets.items() if v['tic_id'] in FOCUS}
    if tic:
        targets={k:v for k,v in targets.items() if v['tic_id'] in tic}
    scores={r['source_id']:r for r in source(CAT/'detector_search.csv.gz',pins) if r['source_id'] in targets}
    inputs={r['source_id']:r for r in source(CAT/'detector_series.csv.gz',pins) if r['source_id'] in targets}
    assert inputs.keys()==scores.keys()
    phot=defaultdict(dict)
    for cat,base,_ in BATCH.values():
        for added,file in [(False,base/'ledger/sectors.csv.gz'),(True,cat/'field_recovery.csv')]:
            for q in source(file,pins):
                sid=q['source_id']
                if sid not in targets or (q['status']!='measured' if added else q['usable']!='True'):
                    continue
                s=int(q['sector'])
                folder=base/'field_search' if added else BATCHES.get(targets[sid]['sample'],base)
                f=folder/'processed'/(q['series']+'.npz')
                cadence=float(q['cadence'] if added else q['search_bin_days'])
                assert s not in phot[sid]
                phot[sid][s]=f,cadence,q['series_sha256'],added
    for sid,r in sorted(targets.items(),key=lambda q:(q[1]['tic_id'] not in FOCUS,int(q[0]))):
        assert len(phot[sid])==int(r['total_sectors'])
        if r['tic_id'] in FOCUS:
            obs={}
            for s,(path,dt,digest,extra) in phot[sid].items():
                if extra:
                    continue
                pin(pins,path,digest)
                obs[s]=path,dt
            assert int(r['searched'])==len(obs)
            yield r,'survey',obs,None,set(),dict(score=r['bls_peak'])
        if sid not in scores:
            continue
        d=scores[sid]
        assert d['bls'] and float(d['bls'])>0.
        primary=set(map(int,d['tested'].split()))
        assert len(primary)==int(d['direct'])
        obs={}
        for s,(path,dt,digest,_) in phot[sid].items():
            if s in primary:
                continue
            pin(pins,path,digest)
            obs[s]=path,dt
        assert len(obs)+len(primary)==int(d['all_sectors'])
        pin(pins,ROOT/inputs[sid]['file'],inputs[sid]['sha256'])
        agree=dict(score=d['bls'],dip=d['dip_bls'])
        if sid in direct:
            q=direct[sid]
            event=events[q['event_id']]
            assert event['fit_duration_days']==q['duration_days'] and event['source_id']==sid
            agree.update(period=q['period_days'],center=q['center_btjd'],width=event['duration_days'])
        yield r,'direct',obs,inputs[sid],primary,agree


def restore(job):
    star,kind,supplied,extra,selected,expected=job
    p,w=float(star['period_days']),float(star['duration_days'])
    assert p<50
    curves=[]
    for s,(f,cad) in supplied.items():
        with np.load(f,allow_pickle=False) as a:
            curves.append((a['time'],a['search_flux'],cad,s))
    if extra is not None:
        step=max(1/720,min(BIN,w/6.))
        with np.load(ROOT/extra['file'],allow_pickle=False) as a:
            for s in sorted(selected):
                data=a['s'+str(s)]
                t,x=bin_series(data[0],dict(flux=data[1]/float(extra['nominal_eps'])),step)
                dt=max(step,round(float(np.median(np.diff(t)))*86400)/86400)
                y,_=harmonic_residual(t,x['flux'],p)
                curves.append((t,y,dt,s))
    curves.sort(key=lambda z:z[3])
    return curves


def prepare(r,curves):
    t=np.concatenate([v[0] for v in curves])
    y=np.concatenate([v[1] for v in curves])
    cadence=np.median([v[2] for v in curves])
    assert np.isfinite(t+y).all()
    order=np.argsort(t)
    t,y=t[order],y[order]
    sigma=robust_sigma(np.diff(y))/np.sqrt(2)
    assert sigma>0
    p,dp,w=[float(r[k]) for k in ('period_days','period_error_days','duration_days')]
    grid=bls.grids(p,dp,w,cadence,np.ptp(t))
    return t,y,sigma,grid


def original(job,curves):
    r,label,_,_,_,expected=job
    t,y,sig,grid=prepare(r,curves)
    positive=bls.find(t,y,sig,grid)
    dip=bls.find(t,y,sig,grid,-1)
    for k,v in expected.items():
        val=dip['score'] if k=='dip' else positive[k]
        assert np.isclose(val,float(v),rtol=1.e-8,atol=1.e-8),(r['tic_id'],label,k,val,v)
    return (t,y,sig,grid),positive,dip


def groups(curves):
    """Omit each sector and each stretch of TESS observations separated by >90 d."""
    sector=np.array([z[3] for z in curves])
    start=np.array([t[0] for t,*_ in curves])
    stop=np.array([t[-1] for t,*_ in curves])
    assert np.all(np.diff(start)>0)
    season=1+np.cumsum(np.r_[False,start[1:]-stop[:-1]>MASK_OFFSET])
    for name,index in [('sector',sector),('season',season)]:
        labels=np.unique(index)
        if len(labels)<2:
            continue
        for k in labels:
            yield name,k,[v for j,v in zip(index,curves,strict=True) if j!=k],[
                         v for j,v in zip(index,curves,strict=True) if j==k]


def box(curve,clock,phases):
    """Unbinned exact box boundaries. Project one constant from each sector."""
    t,y,cad,_=curve
    p,c,w=(clock[k] for k in ('period','center','width'))
    u=(t-c)%p
    idx=np.argsort(u)
    phase=u[idx]
    sigma=robust_sigma(np.diff(y))/np.sqrt(2.)
    ordered=(y[idx]-np.mean(y))/sigma
    total=np.r_[0.,np.cumsum(np.tile(ordered,2))]
    z=np.r_[phase,phase+p]
    left=np.asarray(phases)*p-w/2
    a=left%p
    i=np.searchsorted(z,a,'right')
    j=np.searchsorted(z,a+w,'left')
    n=j-i
    denom=n*(1-n/len(t))/sigma**2
    value=(total[j]-total[i])/sigma
    return value,denom,n


def predict(curves,clock,reference,sign):
    """Estimate phase scatter on held data without optimizing the tested phase."""
    phases=np.arange(PHASES,dtype=float)/PHASES
    values=[box(q,clock,phases) for q in curves]
    numerator,weight,n=[np.sum(item,axis=0) for item in zip(*values,strict=True)]
    p,c,w=(clock[k] for k in ('period','center','width'))
    enough=(n>=2)&(weight>0)
    shifted=(np.minimum(phases,1.-phases)*p>=w)&enough
    r=dict(sampled=int(n[0]),shifts=int(shifted.sum()),observed=sum(v[2][0]>0 for v in values))
    cycles=set()
    for time,*_ in curves:
        sel=abs(prf.offset(time,c,p))<w/2
        cycles.update(np.rint((time[sel]-c)/p).astype(int).tolist())
    r['cycles']=len(cycles)
    if cycles:
        dt=prf.offset(c+np.array(sorted(cycles))*p,reference['center'],reference['period'])
        r['nearest']=np.min(abs(dt))
        r['farthest']=np.max(abs(dt))
        r['aligned']=np.sum(abs(dt)<=max(reference['width'],w)/2)
    if not enough[0]:
        return dict(r,status='sampling')
    score=sign*numerator[0]/np.sqrt(weight[0])
    r.update(formal=score,ppm=1.e6*numerator[0]/weight[0],err=1.e6/np.sqrt(weight[0]))
    if shifted.sum()<16:
        return dict(r,status='comparisons')
    tests=sign*numerator[shifted]/np.sqrt(weight[shifted])
    bias=np.median(tests)
    scale=max(1.,1.4826*np.median(abs(tests-bias)))
    return dict(r,status='measured',bias=bias,scatter=scale,snr=(score-bias)/scale,ge=np.sum(tests>=score))
