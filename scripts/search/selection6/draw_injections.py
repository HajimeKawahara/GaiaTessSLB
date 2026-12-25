"""Inject independently drawn positive OpenOrbit pulses into the TESS series.

The orbit used to add the signal is not in the search grid. Draw it again
using the original catalog covariance, stellar uncertainty and a different
seed. Hold the survey, polarity, binning, sector selection and input flux
calibration fixed. Refit the sector noise on each perturbed series.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
import math

from astropy.io import fits
import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,RAW,FITS,dump,load,sha
from . import draw_search as ds,draw_kernel as dk,orbits,opportunity_lens as ol
from . import clock_ranks
from .bright_boundary import AREA,ARCH
from .chord_test import chord,U
from .catalog import write
from .census import BATCH,source
from .epoch_checks import pin
from .roster import EXT,records

PER_GROUP=192
SEED=2017843
TRIALS=1023
MULTIPLIERS=(0.,.5,1.,2.)
STRATA=('repeat6','fainter_repeat','one')


def choose(pins,size):
    stars=ds.population(pins)
    chosen=[]
    for j,group in enumerate(STRATA):
        sample=[q for q in stars if ds.group(q)==group]
        indices=np.random.default_rng([SEED,j]).permutation(len(sample))[:size]
        chosen.extend(sample[k] for k in indices)
    assert len(chosen)==len({r['source_id'] for r in chosen})==size*len(STRATA)
    return chosen


def star_inputs(pins,chosen):
    ids={q['source_id'] for q in chosen}
    lookup={}
    for base in (OUT,EXT,BATCH['faint'][1],BATCH['edge'][1]):
        for r in source(base/'targets.csv',pins):
            if r['source_id'] in ids:
                assert r['source_id'] not in lookup
                lookup[r['source_id']]=int(r['row_index'])
    assert lookup.keys()==ids
    paths=[]
    inputs=[(OUT/'archive.json',OUT/'archive','responses','.csv'),
            (EXT/'extra_archive.json',EXT/'archive','extra_responses','.csv'),
            (AREA/'bright.json',ARCH,'responses','')]
    for path,folder,key,ext in inputs:
        pin(pins,path)
        paths.extend((folder/(stem+ext),digest) for stem,digest in load(path)[key].items())
    stellar={}
    for path,digest in paths:
        pin(pins,path,digest)
        for row in records(path):
            sid=row['source_id']
            if sid in ids:
                values={k:v for k,v in row.items() if k.startswith(('mass_flame','radius_flame'))}
                assert values==stellar.setdefault(sid,values)
    assert stellar.keys()==ids
    pin(pins,FITS,load(OUT/'archive.json')['fits_sha256'])
    pin(pins,RAW/'covariance_precision.csv')
    with fits.open(FITS,memmap=True) as h:
        table=h[1].data.view(np.recarray)
        assert tuple(h[1].header['CORRP%02d'%k] for k in range(12))==orbits.ORDER
        rows={sid:table[i].copy() for sid,i in lookup.items()}
    assert all(sid==str(data['source_id']) for sid,data in rows.items())
    return rows,stellar


class SeparateDraws:
    # Keep the original calculations, including any covariance corrections.
    # Only the entry point for the random-number generator changes.
    random=SimpleNamespace(default_rng=lambda seed:np.random.default_rng([*seed,SEED]))

    def __getattr__(self,name):
        return getattr(np,name)


def fresh(record,stellar,original):
    baseline=orbits.sample(record,stellar)
    for k in ds.KEYS:
        assert np.array_equal(original[k],baseline[k]),k
    with patch.object(orbits,'np',SeparateDraws()):
        trial=orbits.sample(record,stellar)
    assert not np.array_equal(trial['period'],baseline['period'])
    return trial


def model(t,cad,p,c,w,mu):
    phase=(t-c+p*.5)%p-p*.5
    return chord(phase,0.,w,cad,mu)


def windows(curves,p,c,w,mu):
    # No sign or measured flux enters this coverage test. Count each
    # cycle only once and use sampling alone to break ties.
    events={}
    for s,name,(t,_,_,cad,_) in curves:
        if len(t)<42 or w<1.5*cad:
            continue
        for n in range(math.ceil((t[0]-c)/p),math.floor((t[-1]-c)/p)+1):
            epoch=c+n*p
            i,j=np.searchsorted(t,epoch+np.array([-.5,.5])*(w+cad))
            if j-i<2:
                continue
            b=chord(t[i:j],epoch,w,cad,mu)
            fraction=b.sum()*cad*(1.-U+U*mu)/((1.-U+np.pi*U*mu*.25)*w)
            if .78<=fraction<=1.22 and sum(b>.05)>=2:
                row=dict(sector=s,product=name,cycle=n,center_btjd=epoch,coverage=fraction,
                         bins=j-i,cadence=cad)
                if n not in events or (cad,s)<(events[n]['cadence'],events[n]['sector']):
                    events[n]=row
    return [events[k] for k in sorted(events)]


def pick(star,z,curves):
    # Select uniformly among the fresh positive branch draws with
    # sufficient data. Flip a fair coin when both lens types apply.
    bank=dk.bank(z)
    need=1 if star['group']=='one' else 2
    rng=np.random.default_rng([SEED,int(star['source_id']),301])
    info=dict(need=need,positive=int(np.sum(z['usable'])),draws=len(z['period']),physical=len(bank.draw))
    if not len(bank.draw):
        return dict(info,status='no positive clock'),[]
    for j,d in enumerate(rng.permutation(np.unique(bank.draw)),1):
        slot=int(rng.choice(np.flatnonzero(bank.draw==d)))
        p,c,w,mu=bank.period[slot],bank.center[slot],bank.width[slot],bank.mu[slot]
        visits=windows(curves,p,c,w,mu)
        if len(visits)>=need:
            info.update(status='injected',draw=int(d),tried=j,model=('wd','point')[bank.model[slot]],
                        branch=z['branch'][d],impact=z['impact'][d],m2=z['m2'][d],mu=mu,
                        period_days=p,center_btjd=c,duration_days=w,peak=bank.amp[slot],
                        events=len(visits))
            return info,visits
    return dict(info,status='no covered clock',tried=j),[]


def perturb(curves,signal,scale):
    if scale==0.:
        return curves
    answer=[]
    for s,product,(t,a,u,cad,sigma) in curves:
        profile=scale*signal['peak']*model(t,cad,signal['period_days'],signal['center_btjd'],
                                           signal['duration_days'],signal['mu'])
        answer.append((s,product,(t,a+np.r_[0.,np.cumsum(profile)],u,cad,sigma)))
    return answer


def alignment(times,truth,width):
    # Give each injected cycle at most one match and require all but
    # 20 percent of both sets to agree within half the true duration.
    other=sorted(float(x['center_btjd']) for x in truth)
    count=0
    for t in sorted(times):
        if not other:
            break
        i=int(np.argmin(np.abs(np.array(other)-t)))
        if abs(other[i]-t)<=.5*width:
            count+=1
            other.pop(i)
    return count,count*5>=4*max(len(times),len(truth))


def refit(job,bank,original,signal,truth,scale,lib,trials):
    meta=job[0]
    curves=perturb(original,signal,scale)
    rates,states=ol.rates_for(curves,{},job[2])
    rng=np.random.default_rng(np.random.SeedSequence([ds.SEED,int(meta['source_id'])]))
    rolls={s:np.r_[0.,rng.random(trials)] for s in sorted(rates)}
    grids=list(dk.prepare(bank,rates))
    trial,n=dk.select(lib,grids,bank,rolls)
    col=1 if signal['need']==2 else 0
    summary=dict(scale=scale,rule=dk.CRITERIA[col],sectors=len(states),used=len(rates),
                 trials=trials,covered_models=int(sum(n>=col+1)),height=scale*signal['peak'])
    if trial is None or not np.isfinite(trial[0,0,col,0]):
        return dict(summary,status='no tested sample',match=False,trigger=False,recovered=False),[]
    score=trial[:,0,col,0]
    summary.update(clock_ranks.tail(score),score=score[0])
    _,k,option=trial[0,0,col]
    opt=grids[int(option)]
    which=opt.idx[int(k)]
    p=bank.period[which]
    c=bank.center[which]
    predicted=[dict(scale=scale,sector=opt.grids[h].sector,cycle=n,
                    center_btjd=c+p*n) for _,n,_,h,_,_ in opt.entries[opt.entries[:,0]==int(k)]]
    hits,match=alignment([r['center_btjd'] for r in predicted],truth,signal['duration_days'])
    trigger=summary['tail']<=(.05 if col else .01) and summary['score']>0.
    return dict(summary,status='tested',draw=bank.draw[which],period_days=p,center_btjd=c,
                duration_days=bank.width[which],model=('wd','point')[bank.model[which]],
                expected=bank.amp[which],found=len(predicted),hits=hits,match=match,
                trigger=trigger,recovered=trigger and match),predicted


def measure(task):
    job,reference,params,lib,trials=task
    meta,z,bank,curves=ds.read(job)
    row={k:meta[k] for k in ('source_id','tic_id','group','sample','g_mag','flag_bits','series')}
    injected=fresh(reference,params,z)
    signal,truth=pick(row,injected,curves)
    peaks=[]
    times=[]
    if truth:
        assert not np.any((bank.period==signal['period_days'])&(bank.center==signal['center_btjd']))
        # Fit the unperturbed data with the same procedure as the injected
        # data, including the smaller, predeclared number of rotations here.
        for scale in MULTIPLIERS:
            stats,predicted=refit(job,bank,curves,signal,truth,scale,lib,trials)
            stats.update(preexisting=peaks[0]['recovered'] if peaks else stats['recovered'])
            peaks.append(dict(row,**stats))
            times.extend(dict(row,**q) for q in predicted)
    return clean((dict(row,**signal),[dict(row,**v) for v in truth],peaks,times))


def summarize(stars,results):
    for group in STRATA:
        selected=sum(v['group']==group for v in stars)
        for scale in MULTIPLIERS:
            allrows=[q for q in results if q['group']==group and q['scale']==scale]
            sample=[q for q in allrows if not q['preexisting']]
            yield dict(group=group,scale=scale,selected=selected,injectable=len(allrows),
                       preexisting=len(allrows)-len(sample),trials=len(sample),
                       searched=sum(q['status']=='tested' for q in sample),
                       triggers=sum(q['trigger'] for q in sample),matches=sum(q['match'] for q in sample),
                       recovered=sum(q['recovered'] for q in sample))


def run(smoke,size,limit,trials,workers):
    assert 1<=size<=PER_GROUP and trials>=3 and (smoke or not (limit or size!=PER_GROUP or trials!=TRIALS))
    dest=(OUT/'smoke' if smoke else OUT)/'draw_injections'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    pin(pins,dk.SOURCE)
    lib=dk.build(dest)
    chosen=choose(pins,size)
    chosen.sort(key=lambda r:int(r['source_id']))
    refs,stars=star_inputs(pins,chosen)
    with patch.object(ds,'population',lambda _:chosen):
        jobs=ds.tasks(pins)
    work=[(job,refs[job[0]['source_id']],stars[job[0]['source_id']],lib,trials) for job in jobs]
    print('Prepared',len(work),'sources',len(pins),'inputs',flush=True)
    cases=[]
    events=[]
    results=[]
    predictions=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(row,a,q,v) in enumerate(pool.map(measure,work[:limit]),1):
            cases.append(row)
            events.extend(a)
            results.extend(q)
            predictions.extend(v)
            if i<=4 or i%10==0:
                print('Measured',i,len(events),len(results),len(predictions),flush=True)
    summary=list(summarize(cases,results))
    files={lib.name:sha(lib)}
    for key,data in [('cases',cases),('events',events),('results',results),('times',predictions),('summary',summary)]:
        path=(dest if smoke else CAT)/('draw_injection_'+key+'.csv')
        write(path,data)
        files[path.name]=sha(path)
    stats=dict(stars=len(cases),outcomes=Counter(v['status'] for v in cases),events=len(events),
               trials=trials,tests=len(results),predicted=len(predictions),entries=len(summary))
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)
    for r in summary:
        if r['scale']==1.:
            print(r,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--size',type=int,default=PER_GROUP)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
