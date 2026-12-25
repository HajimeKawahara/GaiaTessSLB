"""Look for the occultation expected opposite a TIC 274625582 lens pulse.

A low upper envelope on the secondary light would support a faint
companion, conditional on the eclipse geometry and ephemeris. Retain
all fluxes, both Gaia velocity masks, identically timed products and
the original full light curves. Do not coadd products or select an
epoch from the secondary signal. Report extremes over local Gaia
profiles as sensitivity bounds without a coverage interpretation.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import mad
from . import CAT,OUT,dump,sha
from . import lead_binary,lead_grid,lead_dynamics,lead_products,occultation,lens_curve as lc
from .lead_map import SID,TIC
from .catalog import write
from .census import source

STEPS=48
CORE=('free.free_i','dense.free_i','dense.chord','lens.chord')
EDGES=('first','second','third','last')


def extract(preview,pins,steps,workers):
    base=OUT/'smoke/lead_dynamics' if preview else CAT
    models={r['model_id']:r for r in source(base/'lead_orbits.csv',pins)}
    q=lead_grid.setup(preview,pins)[0]
    al,vel,*_=lead_dynamics.gather(q,preview,pins)
    inputs=[]
    for mask,velocity in vel.items():
        for model in CORE:
            ref=models[mask+'.'+model]
            fix=lead_binary.Fit(al,velocity,float(q['parallax_bias']),float(q['primary_mass_msun']),
                                float(q['primary_radius_rsun']))
            inputs.append((fix,ref,steps))
    solutions=[]
    with ProcessPoolExecutor(workers) as pool:
        for data in pool.map(solve,inputs):
            print('Orbits',data[steps]['model_id'],data[steps]['sigma_h'],
                   min(d['phase'] for d in data),max(d['phase'] for d in data),flush=True)
            assert data[0]['delta']>9 and data[-1]['delta']>9
            solutions+=data
    return solutions


def solve(args):
    return clean(list(occultation.profiles(*args)))


def probe(args):
    item,profiles=args
    support,s,season,product,t,cad,y,pc,_=item
    row=dict(support=support,product=product,sector=s,season=season)
    curve,meta=lc.make(np.column_stack((t,y,y,pc)),cad)
    times=(t[-1]+t[0])*.5
    p,c=np.array([[v[k] for v in profiles] for k in ('period','back')])
    edges=np.array([[v[k] for k in EDGES] for v in profiles])
    n=np.rint((times-c)/p).astype(int)
    when=c+p*n
    assert max(t)-min(t)+2.*max(edges[:,3])<min(p)
    tested=occultation.evaluate(curve,when,edges)
    results=[]
    scales=[]
    factors={}
    for k,v in enumerate(profiles):
        if v['index']:
            continue
        span=edges[k,3]-edges[k,0]
        trial=np.arange(t[0],t[-1],max(span/4.,cad))
        ref=trial-when[k]
        phase=(ref+p[k]/2.)%p[k]-p[k]/2.
        front=(trial-v['front']+p[k]/2.)%p[k]-p[k]/2.
        off=trial[(abs(phase)>1.5)&(abs(front)>1.)]
        controls=occultation.evaluate(curve,off,np.tile(edges[k],(len(off),1)))
        data=controls[controls[:,3]>0.]
        assert len(data)>30
        z=data[:,0]/data[:,1]
        bias=float(np.median(z))
        scale=max(1.,float(mad(z)))
        factors[v['model_id']]=(bias,scale)
        scales.append(dict(row,model_id=v['model_id'],cadence=cad,bias=bias,scatter=scale,
                           controls=len(z),**meta))
    for j,model in enumerate(profiles):
        use=dict(row,model_id=model['model_id'],index=model['index'],cycle=n[j],btjd=when[j])
        raw,e,coverage,usable=tested[j]
        use['coverage']=coverage
        if usable:
            bias,scale=factors[model['model_id']]
            h=raw-e*bias
            err=e*scale
            use.update(status='measured',raw=raw,formal=e,ppm=h,error=err,z=h/err)
        else:
            lost=when[j]+edges[j,3]+cad/2.<t[0] or when[j]+edges[j,0]-cad/2.>t[-1]
            use.update(status='outside' if lost else 'gap')
        results.append(use)
    return clean((scales,results))


def combine(records,profiles):
    by=defaultdict(list)
    models={(q['model_id'],q['index']):q for q in profiles}
    for r in records:
        by[r['support'],r['product'],r['model_id'],r['index']].append(r)
    for (label,product,m,i),events in sorted(by.items()):
        v=models[m,i]
        a=dict(support=label,product=product,model_id=m,index=i,phase=v['phase'],delta=v['delta'])
        seq=[r for r in events if r['status']=='measured']
        a.update(available=len(events),visits=len(seq),selected=' '.join(str(r['sector']) for r in seq))
        if seq:
            assert len(seq)==len({r['cycle'] for r in seq})
            y=np.array([r['ppm'] for r in seq])
            e=np.array([r['error'] for r in seq])
            w=e**-2
            avg=np.average(y,weights=w)
            err=w.sum()**-.5
            worst=np.argmin(y/e)
            retain=np.arange(len(y))!=worst
            a.update(ppm=avg,error=err,z=avg/err,negative=np.sum(y<0.),chi2=w@((y-avg)**2),
                     low_sector=seq[worst]['sector'],two_sigma=max(0.,-avg)+2.*err)
            if retain.any():
                a['drop_low']=(w[retain]@y[retain])/np.sqrt(w[retain].sum())
        yield clean(a)


def summarize(data):
    per=defaultdict(list)
    for r in data:
        per[r['support'],r['product'],r['model_id']].append(r)
    for _,entries in sorted(per.items()):
        best,=[v for v in entries if not v['index']]
        for limit in (1.,4.,9.):
            same=[r for r in entries if r['delta']<=limit]
            use=[r for r in same if r['visits']>=3]
            v=dict(best,limit=limit,tried=len(same),tested=len(use),earliest=min(r['phase'] for r in same),
                   latest=max(r['phase'] for r in same),min_visits=min(r['visits'] for r in same))
            if use:
                v.update(min_z=min(r['z'] for r in use),max_z=max(r['z'] for r in use),
                         largest_bound=max(r['two_sigma'] for r in use))
            yield v


def run(smoke,preview,steps,workers):
    assert smoke or not (preview or steps!=STEPS)
    root=(OUT/'smoke' if smoke else OUT)/'lead_rear'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    orbit=extract(preview,pins,steps,workers)
    inputs=list(lead_products.series(preview,pins,[]))
    print('Products',len(inputs),flush=True)
    noise=[]
    visits=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,(meta,seq) in enumerate(pool.map(probe,((v,orbit) for v in inputs)),1):
            noise+=meta
            visits+=seq
            if i%40==0:
                print('Measured',i,len(visits),flush=True)
    scans=list(combine(visits,orbit))
    summary=list(summarize(scans))
    files={}
    for stage,tab in [('models',orbit),('noise',noise),('visits',visits),('scans',scans),('summary',summary)]:
        file=(root if smoke else CAT)/('lead_rear_'+stage+'.csv.gz')
        write(file,tab)
        files[file.name]=sha(file)
    counts=dict(models=len(orbit),products=len(inputs),measurements=len(visits),scans=len(scans),summary=len(summary),
                fits=Counter(r['status'] for r in visits))
    dump(root/'checks.json',dict(summary=counts,files=files,inputs=pins))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--steps',type=int,default=STEPS)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
