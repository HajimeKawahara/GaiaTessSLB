"""Search at the preliminary Gaia DR4 LIA phases of OpenOrbit targets.

Use TDB days, retain the opposite conjunction and distinguish windows on
the nominal clock from a local time/period search. The clock grid does
not define a probability distribution. This test shares Gaia and TESS
data with the OpenOrbit searches and supplies no independent evidence.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.time import Time

from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, load, dump, sha
from . import dynamics, rv, windows
from .catalog import write
from .census import BATCH,source
from .coherent import ASTEROID
from .epoch_checks import pin
from .orbits import TCB_RATE
from .roster import BATCHES

BRANCH=('catalog','opposite')
TIMES=('nominal','local')


def inputs(pins,preview):
    table=(OUT/'smoke/lia_archive' if preview else CAT)/'lia_catalog.csv.gz'
    catalog={r['source_id']:r for r in source(table,pins)}
    ledger={}
    extras=defaultdict(list)
    inverted=defaultdict(set)
    for path in [CAT/'aperture_levels.csv.gz',CAT/'field_levels.csv']:
        for r in source(path,pins):
            if r['negative']=='True':
                inverted[r['source_id']].add(int(r['sector']))
    for cat,out,_ in BATCH.values():
        for r in source(out/'ledger/sources.csv',pins):
            if r['source_id'] in catalog:
                ledger[r['source_id']]=r
        for r in source(cat/'field_recovery.csv',pins):
            if r['source_id'] in catalog and r['status']=='measured':
                extras[r['source_id']].append(r)
    pin(pins,ASTEROID)
    assert ledger.keys()==catalog.keys()
    sources={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in catalog}
    assert sources.keys()==catalog.keys()
    def rank(k):
        r=sources[k]
        return (not bool(r['control_tic']),r['no_nss_solution']!='True',r['no_astro_two_body']!='True',int(k))
    for sid in sorted(catalog,key=rank):
        yield sources[sid],catalog[sid],ledger[sid],extras[sid],inverted[sid]


def read_series(task,raw_negative=None):
    """Check the per-source manifest and each binned light-curve digest."""
    star,row,coverage,added,flips=task
    sid=star['source_id']
    _,base,_=BATCH.get(star['sample'],BATCH['main'])
    root=BATCHES.get(star['sample'],base)
    f=base/'ledger/targets'/(sid+'.json')
    assert sha(f)==coverage['ledger_sha256']
    ledger=load(f)
    assert ledger['source_sha256']==coverage['source_sha256']
    assert row['tic_id']==star['tic_id']==coverage['tic_id']
    series=[]
    checked=set()
    records=[(r,root) for r in ledger['sectors'] if r['usable']]
    records.extend((e,base/'field_search') for e in added)
    assert len(records)==int(star['total_sectors'])
    for r,directory in records:
        s=int(r['sector'])
        assert s not in checked
        checked.add(s)
        file=directory/'processed'/(r['series']+'.npz')
        assert sha(file)==r['series_sha256']
        with np.load(file) as data:
            t,y=data['time'],data['flux']
            if raw_negative is not None:
                sap=data['sap']*(-1 if s in raw_negative else 1)
        if s in flips:
            y=-y
        if star['tic_id']=='63082902' and s==46:
            keep=abs(t-load(ASTEROID)['center_btjd'])>.35
            t,y=t[keep],y[keep]
            if raw_negative is not None:
                sap=sap[keep]
        assert np.isfinite(t+y).all() and np.all(np.diff(t)>=0.)
        step=float(r.get('search_bin_days') or r.get('cadence'))
        assert step>0
        if len(t)>=20:
            values=dict(time=t,flux=y)
            if raw_negative is not None:
                values['sap']=sap
            series.append((dict(sector=s,search_bin_days=step),values))
    return series


def elements(r):
    """The DR4 datamodel specifies a time relative to the source reference epoch."""
    p=float(r['period'])*TCB_RATE
    e=float(r['eccentricity'])
    w=np.radians(float(r['arg_periastron']))
    tp=float(r['t_periastron'])*TCB_RATE
    ref=Time(float(r['ref_epoch']),format='jyear',scale='tcb').tdb.jd-2457000.
    k=float(r['semi_amplitude_primary'])
    if k<0:
        w+=np.pi
    assert 0<=e<1 and p>0
    return p,e,w,ref+tp,abs(k)


def grid(p,dp,t0,width,baseline):
    """Use up to 32 trial periods and 17 common shifts on each of three widths.

    Keep a dense core around the imported clock. Add period offsets at
    1, 2 and 3 times the published period error subject to a 4% cap. For
    a broad uncertainty this is a sparse check, not full marginalization.
    """
    span=max(1.,baseline/p)
    error=min(.04*p,3*dp)
    cap=min(error,4*width/span)
    h=int(np.ceil(min(12.,3*cap*span/width)))
    radius=np.linspace(-cap,cap,2*h+1) if h else np.zeros(1)
    dp_grid=np.unique(np.r_[radius,0.,np.arange(-3,4)*error/3.])
    shift=np.arange(-8,9)*min(.018*p,.25*width)
    w=np.minimum(.199*p,np.array([.6,1.,1.4])*width)
    a,b,c=np.meshgrid(p+dp_grid,t0+shift,w)
    return a.ravel(),b.ravel(),c.ravel()


def observe(series,epochs,amp):
    p,c,w=epochs
    values=dict(period=p,t0=c,duration=w,amplitude=np.full_like(p,max(1.e-12,amp)),
                usable=np.ones(len(p),bool))
    return windows.observations(values,series)


def decide(data,n):
    if data is None:
        return None
    k,cycles,y,err,sectors=data
    idx,pos,count=np.unique(k,return_index=True,return_counts=True)
    z=np.clip(y/err,-8.,8.)
    selected={}
    for sign,label in [(1,'rise'),(-1,'dip')]:
        total=np.add.reduceat(sign*z,pos)
        top=np.maximum.reduceat(sign*z,pos)
        agree=np.add.reduceat((sign*z>0).astype(int),pos)
        score=total/np.sqrt(count)
        other=(total-top)/np.sqrt(np.maximum(1,count-1))
        merit=np.minimum(score/6.,other/np.where(count==2,4.5,3.))
        allowed=(agree>=.6*count)&(count>=2)
        use=np.flatnonzero(allowed)
        if len(use):
            j=use[np.argmax(merit[use])]
        else:
            j=np.argmax(score)
        l=pos[j]
        m=count[j]
        selected[label]=dict(index=int(idx[j]),start=int(l),number=int(m),score=score[j],
                             other=other[j] if m>1 else None,positive=agree[j],
                             triggered=bool(allowed[j] and merit[j]>=1.))
    assert all(0<=r['index']<n for r in selected.values())
    return selected



def result(inputs):
    star,row,coverage,added,inverted=inputs
    series=read_series(inputs)
    stats=dict(source_id=star['source_id'],tic_id=star['tic_id'],sample=star['sample'],
               no_nss_solution=star['no_nss_solution'],no_astro_two_body=star['no_astro_two_body'],
               control_tic=star['control_tic'],new_source=star['new_source'],
               positive_bls=star['positive_bls'],positive_stack=star['positive_stack'],
               positive_window=star['positive_window'],n_review=star['n_review'],n_caution=star['n_caution'],
               openorbit_days=star['period_days'],sectors=star['total_sectors'],usable=len(series),
               flipped=len(inverted),status='ok')
    keys=('period','eccentricity','arg_periastron','t_periastron','ref_epoch','semi_amplitude_primary')
    if not all(row[k] and np.isfinite(float(row[k])) for k in keys):
        return dict(stats,status='missing element'),[],[]
    p,e,w,tp,k=elements(row)
    dp=abs(float(row['period_error'] or 0.)*TCB_RATE)
    assert np.isfinite(dp)
    stats.update(lia_days=p,period_sigma_days=dp,t_peri_btjd=tp,k_kms=k,k_error=row['semi_amplitude_primary_error'],
                 relative_to_openorbit=p/float(star['period_days'])-1)
    if not series:
        return dict(stats,status='no series'),[],[]
    tmin=min(lc['time'][0] for _,lc in series)
    tmax=max(lc['time'][-1] for _,lc in series)
    dt=min(t['search_bin_days'] for t,lc in series)
    rows=[]
    visits=[]
    for j,branch in enumerate(BRANCH):
        om=w+j*np.pi
        center=tp+rv.fore(p,e,om)
        d={}
        if star['primary_mass_msun'] and star['primary_radius_rsun']:
            d=dynamics.scales(star,[p,k,e,om,tp,0.],0.)
        impact={}
        if d and row['inclination']:
            ci=np.cos(np.radians(float(row['inclination'])))
            if abs(ci)<.999:
                impact=dynamics.scales(star,[p,k,e,om,tp,0.],ci)
        tau=d.get('central_width_days') or float(star['duration_days'])
        width=min(.14*p,max(4*dt,tau))
        points=d.get('uniform_point_ppm',0.)
        info=dict(branch=branch,reference_btjd=center,width_days=width,central_days=d.get('central_width_days'),
                  inclination=row['inclination'],inclination_error=row['inclination_error'],
                  impact=impact.get('b'),nominal_duration=impact.get('duration_days'),
                  minimum_solar=d.get('companion_mass_msun'),point_ppm=d.get('uniform_point_ppm'),
                  wd_ppm=d.get('uniform_wd_ppm'),proxy_width=not bool(d))
        nominal=tuple(np.atleast_1d(x) for x in (p,center,width))
        local=grid(p,dp,center,width,max(abs(tmax-center),abs(tmin-center)))
        for clock,epochs in zip(TIMES,(nominal,local)):
            n=len(epochs[0])
            data=observe(series,epochs,points/1.e6)
            if data is None:
                rows.append(dict(stats,**info,clock=clock,trials=n,examined=0,repeated=0,
                                 sign='',triggered=False,number=0,positive=0))
                continue
            index,cycles,y,err,sectors=data
            counts=np.bincount(index,minlength=n)
            common=dict(stats,**info,clock=clock,trials=n,examined=np.count_nonzero(counts),
                        repeated=np.count_nonzero(counts>=2))
            for sign,best in decide(data,n).items():
                i=best['index']
                first=best.pop('start')
                sl=slice(first,first+best['number'])
                assert np.all(index[sl]==i)
                period,c,duration=(q[i] for q in epochs)
                trigger='.'.join([star['source_id'],branch,clock,sign])
                means=np.average(y[sl],weights=err[sl]**-2)
                sigma=1./np.sqrt(np.sum(err[sl]**-2))
                rec=dict(common,**best,test_id=trigger,sign=sign,period_days=period,center_btjd=c,
                         duration_days=duration,delta_btjd=c-center,delta_days=period-p,
                         ppm=1.e6*means,error_ppm=1.e6*sigma,
                         snr=means/sigma,cycles=' '.join(map(str,cycles[sl])))
                rows.append(rec)
                for a,b,u,v in zip(cycles[sl],sectors[sl],y[sl],err[sl]):
                    visits.append(dict(test_id=trigger,source_id=star['source_id'],tic_id=star['tic_id'],
                                       cycle=a,sector=b,center_btjd=c+a*period,
                                       ppm=u*1.e6,error_ppm=v*1.e6,snr=u/v))
    return stats,clean(rows),clean(visits)


def run(smoke,preview,limit,workers):
    assert smoke or not (limit or preview)
    dest=OUT/('smoke/lia_search' if smoke else 'lia_search')
    dest.mkdir(parents=True,exist_ok=True)
    output=dest if smoke else CAT
    pins={}
    tasks=list(inputs(pins,preview))
    print('Available',len(tasks),flush=True)
    if limit:
        tasks=tasks[:limit]
    targets,measures,visits=[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(s,rows,obs) in enumerate(pool.map(result,tasks,chunksize=4),1):
            targets.append(s)
            measures.extend(rows)
            visits.extend(obs)
            if i%500==0:
                print('Completed',i,'measures',len(measures),'visits',len(visits),flush=True)
    assert len(targets)==len({s['source_id'] for s in targets})
    assert sum(r['number'] for r in measures)==len(visits)
    triggers=[r for r in measures if r['triggered']]
    stars={r['source_id'] for r in triggers if r['sign']=='rise'}
    files={}
    for name,table in [('lia_sources',targets),('lia_measurements',measures),('lia_epochs',visits),('lia_triggers',triggers)]:
        file=output/(name+'.csv.gz')
        write(file,table)
        files[file.name]=sha(file)
    counts=Counter((r['clock']+'_'+r['branch']+'_'+r['sign']) for r in triggers)
    summary=dict(stars=len(targets),status=Counter(r['status'] for r in targets),
                 sectors=sum(r['usable'] for r in targets),rows=len(measures),epochs=len(visits),
                 triggered=len(triggers),counts=counts,rise_stars=len(stars),
                 no_nss=sum(r['source_id'] in stars and r['no_nss_solution']=='True' for r in targets),
                 controls={r['tic_id']:r['source_id'] in stars for r in targets if r['control_tic']})
    print(summary,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=summary))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
