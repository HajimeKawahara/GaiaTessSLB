"""Measure a fixed signed pulse on each archive light curve separately.

The four references use their original measured times. Retain the dense
union and fitted chord times for the earlier follow-up cases. All other
predictions come from the repeat solution with the full TESS data in the
WD or observing-opportunity panel. All clocks are specified before looking
at any of these alternate reductions. The same photons enter multiple
reductions, including those used to find the signals.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np
from astropy.io import fits
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump,load
from . import held_location,lens_curve as lc,lens_search as ls
from .catalog import write
from .census import source
from .epoch_checks import pin,ASTEROID

PARAMS=('center_btjd','period_days','duration_days','impact')


def clocks(targets,pins):
    timing={}
    def add(tic,label,r):
        c,p,w,b=[float(r[key]) for key in PARAMS]
        assert tic not in timing and 0<=b<1 and 0<w<.12*p and math.isfinite(c)
        timing[tic]=dict(tic_id=tic,source_id=targets[tic]['source_id'],clock=label,
                         center_btjd=c,period_days=p,duration_days=w,impact=b)
    for sid,group in held_location.panel(pins,False).items():
        for t in group.values():
            tic=t['tic_id']
            if tic in targets and targets[tic]['selection'] in ('forecast','near threshold') and t['sign']=='1':
                assert targets[tic]['source_id']==sid
                add(tic,t['test_id'],t)
    for r in source(CAT/'controls.csv',pins):
        assert targets[r['tic_id']]['source_id']==r['source_id']
        add(r['tic_id'],r['event_id'],dict(r,impact=.5))
    dense,=[r for r in source(CAT/'lead_grid_choices.csv.gz',pins)
            if r['method']=='union' and r['sign']=='1' and r['held']=='all']
    add('274625582',dense['test_id'],dense)
    chord=min((r for r in source(CAT/'chord_orbits.csv',pins) if r['index']=='0'),key=lambda r:float(r['chi2']))
    base=np.array([float(r['btjd'])-int(r['cycle'])*float(chord['period_days'])
                   for r in source(CAT/'chord_visits.csv.gz',pins) if r['index']=='0'])
    assert np.ptp(base)<1.e-6
    add('382302753','chord.0',dict(chord,impact=chord['b'],center_btjd=base[0]))
    assert timing.keys()==targets.keys()
    return timing


def channels(k,names):
    if k=='QLP':
        return ['SAP_FLUX','SYS_RM_FLUX' if 'SYS_RM_FLUX' in names else 'KSPSAP_FLUX']
    if k in ('SPOC','TESS-SPOC'):
        return ['SAP_FLUX','PDCSAP_FLUX']
    if k=='TGLC':
        return ['PSF_FLUX','CAL_PSF_FLUX','APERTURE_FLUX','CAL_APER_FLUX']
    if k=='GSFC-ELEANOR-LITE':
        return ['RAW_FLUX','CORR_FLUX']
    if k=='T16':
        return ['IRM2','TFA2']
    if k=='TASOC':
        return ['FLUX_RAW','FLUX_CORR']
    assert k=='TARS'
    return ['FLUX']


def units(time,values,col,good):
    # Preserve negative flux residuals, including real eclipses. The
    # magnitude products use 99 or 0 for non-measurements in some sectors.
    ok=good&np.isfinite(values)
    if col in ('IRM2','TFA2'):
        ok&=(values>0.)&(values<40.)
    t,idx=np.unique(time[ok],return_index=True)
    f=values[ok][idx]
    if not len(f):
        return t,f
    if col=='FLUX_CORR':
        return t,f-np.median(f)
    if col in ('IRM2','TFA2'):
        f=10**(-.4*(f-np.median(f)))
    mid=np.median(f)
    if mid<=0.:
        return np.empty(0),np.empty(0)
    return t,1.e6*(f/mid-1.)


def name(row,col):
    k=row['provenance']
    if k=='TASOC':
        k+='-TPF' if '_tpf_' in row['filename'] else '-FFI'
    if k=='SPOC' and 'fast-lc' in row['filename']:
        k+='-fast'
    return k+'_'+('corrected' if col in ('SYS_RM_FLUX','KSPSAP_FLUX') else col)


def data(r,asteroid):
    file=ROOT/r['path']
    k=r['provenance']
    s=int(r['sector'])
    with fits.open(file) as hd:
        tab=hd[1].data
        t=np.asarray(tab[r['time']],float)
        names=r['columns'].split()
        assert len(t)==int(r['samples']) and names==[n.upper() for n in tab.columns.names]
        times=np.unique(t[np.isfinite(t)])
        dt=np.median(np.diff(times))
        assert 0.<dt<.03,(file,dt)
        good=np.isfinite(t)
        for q in ('QUALITY','PIXEL_QUALITY','TESS_FLAGS','TGLC_FLAGS'):
            if q in names:
                good&=tab[q]==0
        before=good.sum()
        if r['tic_id']=='63082902' and s==46:
            good&=abs(t-asteroid)>.35
        for col in channels(k,names):
            if col=='FLUX_CORR':
                assert hd[1].columns[col].unit.lower()=='ppm',file
            x,y=units(t,np.asarray(tab[col],float),col,good)
            row=dict(filename=r['filename'],provenance=k,product=name(r,col),column=col,sector=s,
                     cadence_days=dt,raw=len(t),quality=int(before),masked=int(before-good.sum()),used=len(x))
            yield row,x,y


def observe(row,x,y,plan):
    base=dict(row,**plan)
    c=plan['center_btjd']
    p=plan['period_days']
    w=plan['duration_days']
    mu=math.sqrt(1.-plan['impact']**2)
    if len(x)<50:
        return dict(base,status='sampling',events=0),[]
    # Keep distinct predicted transits, even when P is below one sector.
    first=math.ceil((x[0]-.5*(w+row['cadence_days'])-c)/p)
    last=math.floor((x[-1]+.5*(w+row['cadence_days'])-c)/p)
    ns=range(first,last+1)
    base.update(start=x[0],stop=x[-1],events=len(ns))
    if not ns:
        return dict(base,status='outside'),[]
    info=dict(base)
    grid=None
    try:
        curve,noise=lc.make(np.column_stack((x,y,y)),row['cadence_days'])
        grid=lc.map_times(curve,row['sector'],w,mu,p)
        info.update(**noise)
        if grid is not None:
            info.update(scatter=grid.scatter,bias=grid.bias,comparison=len(grid.center))
            status='fit'
        else:
            status='no comparison'
    except ValueError as exc:
        if str(exc) not in ('training','zero dispersion'):
            raise
        status=str(exc)
    visits=[]
    for n in ns:
        t=c+n*p
        event=dict(tic_id=plan['tic_id'],source_id=plan['source_id'],product=row['product'],sector=row['sector'],
                   clock=plan['clock'],cycle=n,btjd=t)
        if grid is None:
            event.update(status=status)
        else:
            event.update(**lc.exact(grid,t))
        visits.append(event)
    return dict(info,status=status),visits


def measure(task):
    r,asteroid,plan=task
    return [observe(row,t,y,plan) for row,t,y in data(r,asteroid)]


def summarize(timing,rows,visits):
    groups=defaultdict(list)
    measured=defaultdict(list)
    for r in rows:
        groups[r['tic_id'],r['product']].append(r)
    for r in visits:
        measured[r['tic_id'],r['product']].append(r)
    summary=[]
    for (tic,product),records in sorted(groups.items()):
        events=measured[tic,product]
        assert len({r['sector'] for r in records})==len(records)
        seen=[r for r in events if r['status']=='measured']
        assert len(seen)==len({r['cycle'] for r in seen})
        summary.append(dict(timing[tic],product=product,products=len(records),visits=len(events),
                            cycles=' '.join(str(r['cycle']) for r in seen),
                            observed=' '.join(str(r['sector']) for r in seen),**ls.heights(events,1)))
    return summary


def run(smoke,preview,workers):
    assert not preview or smoke
    src=OUT/'smoke'/'pipeline_data' if preview else CAT
    root=(OUT/'smoke' if smoke else OUT)/'pipeline_photometry'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    candidates={r['tic_id']:r for r in source(src/'pipeline_candidates.csv',pins)}
    timing=clocks(candidates,pins)
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    tasks=[]
    for r in source(src/'pipeline_products.csv',pins):
        pin(pins,ROOT/r['path'],r['sha256'])
        tasks.append((r,asteroid,timing[r['tic_id']]))
    rows=[]
    visits=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,reductions in enumerate(pool.map(measure,tasks),1):
            for row,events in reductions:
                rows.append(row)
                visits.extend(events)
            if i%50==0:
                print(i,len(rows),len(visits),flush=True)
    summary=summarize(timing,rows,visits)
    files={}
    for name,data in [('timing',list(timing.values())),('series',rows),('visits',visits),('summary',summary)]:
        file=(root if smoke else CAT)/('pipeline_'+name+'.csv.gz')
        write(file,clean(data))
        files[file.name]=sha(file)
    stats=dict(targets=len(timing),products=len(tasks),series=len(rows),clocks=len(summary),visits=len(visits),
               measured=len({r['tic_id'] for r in visits if r['status']=='measured'}),
               status=Counter(r['status'] for r in visits),processing=Counter(r['status'] for r in rows))
    dump(root/'checks.json',dict(summary=stats,files=files,inputs=pins))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
