"""Test the nearby Gaia stars separately on ZTF science images.

The event times are selected on TESS. There is no attempt to measure
the saturated primary from the ground. The working alternative is a
pulse at the same time, with the same fractional amplitude as inferred
using Gaia RP and the TESS fit at that neighbor. It need not hold for a
chromatic source or an intermittent event. Residuals can also reflect
the bright primary. Clusters for uncertainty estimates are whole nights.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,sha,dump,direct_fields
from . import neighbor_frames as z,neighbor_psf as psf
from .catalog import write
from .census import source
from .chord_test import chord

SCENES=('halo','quadratic','core','wing','shift','absolute')
NMIN=4


def read(preview,pins):
    meta=z.files(pins)
    clocks=dict(z.clocks(preview,pins))
    data,orders,indices=z.select(meta,clocks)
    record=next(v for v in source(CAT/'census.csv.gz',pins) if v['source_id']==z.SID)
    field=direct_fields.read(record,pins)
    assert field[0]['source_id']==z.SID and field[2]['source_id']==z.NORTH
    assert len({r['source_id'] for r in field})==len(field)
    points=OUT/'smoke/lead_location' if preview else CAT
    hypotheses={}
    for r in source(points/'lead_location_points.csv.gz',pins):
        j=int(r['member'])
        if j and r['mode']=='original':
            assert r['gaia']==field[j]['source_id']
            hypotheses[j,r['subset']]=(float(r['rp_fraction']),float(r['error'])*1.e-6/float(r['rp_ratio']))
    assert set(hypotheses)=={(j,c) for j in (1,2) for c in clocks}
    tasks=[(z.cutout(meta[j],pins),data[j],field) for j in indices]
    return clocks,orders,hypotheses,tasks


def photometry(by_id,observations,band,position,method):
    """Normalize a field using only other stars, and comparison nights.

    Every target and every comparison star is left out of its own
    calibration. Flux or significance of the pulse plays no part in
    determining which observations to include.
    """
    base=observations
    form='halo' if method=='absolute' else method
    table={}
    for pid,entry in by_id.items():
        if base[pid]['filter']!=band:
            continue
        key=position,form
        if key not in entry:
            continue
        table[pid]=entry[key]
    norms={}
    for j in sorted({j for v in by_id.values() for j,s in v if j>2 and j!=position}):
        y=[v[j,'halo']['standard'] for pid,v in by_id.items() if base[pid]['filter']==band
            and (j,'halo') in v and base[pid]['off']]
        if len(y)>=8 and np.median(y)>0:
            norms[j]=np.median(y)
    result={}
    for pid,r in table.items():
        group=by_id[pid]
        ref=[group[j,'halo']['standard']/norm for j,norm in norms.items() if (j,'halo') in group]
        if method!='absolute' and len(ref)<2:
            continue
        scale=np.median(ref) if method!='absolute' else 1.
        if not .55<scale<1.65:
            continue
        result[pid]=dict(pid=pid,position=position,method=method,member=r['member'],
                       filter=band,comparisons=len(ref),correction=scale,
                       flux=r['standard']/scale,error=r['uncertainty']/scale)
    return result


def contrast(row,items,off,refs,label,clock):
    """Reference the current exposure to nearby nights in the same filter."""
    pid=row['pid']
    c,p,w,b=(clock[k] for k in ('center_btjd','period_days','duration_days','impact'))
    n=row[label+'_cycle']
    h=chord(row['btjd'],c+n*p,w,row['exptime']/86400.,np.sqrt(1.-b*b))
    assert h>0. and h<=1.+1.e-9
    control=[j for j in refs[pid] if j in items]
    if pid not in items or len(control)<NMIN:
        return
    item=items[pid]
    norm=np.median([v['flux'] for j,v in items.items() if j in off])
    assert np.isfinite(norm)
    if norm<=0:
        return
    back=[items[j]['flux'] for j in control]
    level=np.mean(back)
    sigma=np.hypot(item['error'],np.linalg.norm([items[j]['error'] for j in control])/len(back))
    return dict(item,clock=label,cycle=n,delay_hours=row[label+'_hours'],night=row['night'],btjd=row['btjd'],
           weight=h,baseline=level,reference=' '.join(str(j) for j in control),n_reference=len(control),
           difference=item['flux']-level,normalization=norm,fraction=(item['flux']-level)/norm,
           median_fraction=(item['flux']-np.median(back))/norm,noise=sigma/norm)


def summarize(obs,items,data,hypotheses):
    """Use unit weight per observed night. Remove shared reference nights as blocks.

    All measurements share their reference scale. The uncertainty
    calculations condition on the fitted spatial models, zero points,
    selection of control nights and off-event normalization.
    """
    a=obs[0]
    common={k:a[k] for k in ('position','member','clock','method','filter')}
    nights=Counter(x['night'] for x in obs)
    terms=[]
    norm=a['normalization']
    for q in obs:
        assert all(q[k]==v for k,v in common.items())
        assert norm==q['normalization']
        h=q['weight']
        w=1./nights[q['night']]
        refs=[int(j) for j in q['reference'].split()]
        terms.append((q,w*h,w*h*h,refs))
    denom=sum(v[2] for v in terms)
    estimate=sum(q['fraction']*w for q,w,_,_ in terms)/denom
    robust=sum(q['median_fraction']*w for q,w,_,_ in terms)/denom
    def fit(omit):
        A=B=0.
        for q,w,d,refs in terms:
            if q['night']==omit:
                continue
            keep=[t for t in refs if data[t]['night']!=omit]
            assert len(keep)>=NMIN-1
            A+=w*(q['flux']-np.mean([items[t]['flux'] for t in keep]))/norm
            B+=d
        return A/B
    sources={j for q,w,d,r in terms for j in r}
    compare={data[j]['night'] for j in sources}
    assert not set(nights)&compare
    assert np.isclose(fit(None),estimate)
    weights=defaultdict(float)
    for q,w,_,r in terms:
        weights[q['pid']]+=w/denom/norm
        for j in r:
            weights[j]-=w/denom/norm/len(r)
    formal=np.linalg.norm([items[t]['error']*w for t,w in weights.items()])
    assert np.isclose(sum(items[t]['flux']*w for t,w in weights.items()),estimate)
    assert np.isclose(sum(weights.values()),0.,atol=1.e-10)
    assert np.isclose(sum(weights[q['pid']]*q['weight']*norm for q,_,_,_ in terms),1.)
    omitted=[]
    jack=[]
    for tag,group in [('science',sorted(nights)),('comparison',sorted(compare))]:
        shifts=[fit(j) for j in group]
        jack.append(np.std(shifts)*np.sqrt(len(shifts)-1))
        omitted.extend(dict(common,role=tag,night=j,amplitude=u) for u,j in zip(shifts,group,strict=True))
    error=np.hypot(*jack)
    event_values=[x['amplitude'] for x in omitted if x['role']=='science']
    summary=dict(common,exposures=len(obs),nights=len(nights),cycles=len({v['cycle'] for v in obs}),
                 references=len(sources),comparison_nights=len(compare),normalization=norm,
                 measured=estimate,median_reference=robust,formal=formal,science_error=jack[0],comparison_error=jack[1],
                 error=error,low=min(event_values),high=max(event_values),
                 typical_snr=norm/np.median([q['error'] for q in obs]),
                 typical_reference=np.median([q['baseline'] for q in obs]))
    if a['position'] in (1,2):
        level,e=hypotheses[a['position'],a['clock']]
        summary.update(rp_level=level,rp_error=e,difference=estimate-level,
                       nominal_difference=(estimate-level)/np.hypot(max(formal,error),e))
    return summary,omitted


def reduce(results,observations,orders,clocks,hypotheses):
    by_id=defaultdict(dict)
    for q in results:
        label=q['position'],q['mode']
        assert label not in by_id[q['pid']]
        by_id[q['pid']][label]=q
    refs=defaultdict(list)
    for r in orders:
        refs[r['pid']].append(r['reference'])
    assert set(refs)=={j for j,a in observations.items() if a['selected']}
    off={j for j,v in observations.items() if v['off']}
    table,measurements,summary,omissions=[],[],[],[]
    for band in sorted({r['filter'] for r in observations.values()}):
        for j in sorted({q['position'] for q in results}):
            for method in (SCENES if j in (1,2) else ('halo',)):
                items=photometry(by_id,observations,band,j,method)
                table+=list(items.values())
                for label,clock in clocks.items():
                    obs=[]
                    for i,a in observations.items():
                        if i in items and a[label+'_inside']:
                            v=contrast(a,items,off,refs,label,clock)
                            if v:
                                obs.append(v)
                    if len({x['night'] for x in obs})<3:
                        continue
                    report,tests=summarize(obs,items,observations,hypotheses)
                    if j in (1,2):
                        print(label,j,method,band,report['exposures'],report['nights'],
                              *(round(report[k],4) for k in ('measured','error','formal','median_reference',
                                                           'low','high','rp_level','nominal_difference')),flush=True)
                    measurements+=obs
                    summary.append(report)
                    omissions+=tests
    return dict(calibrated=table,visits=measurements,summary=summary,omissions=omissions)


def process(item):
    return psf.analyze(*item)


def run(smoke,preview,workers):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'lead_neighbor'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    choices,orders,hypotheses,tasks=read(preview,pins)
    data={q['pid']:q for file,q,field in tasks}
    print('Exposures',len(tasks),'comparisons',len(orders),flush=True)
    assert len(data)==len(tasks)
    with ProcessPoolExecutor(workers) as pool:
        frames=[]
        details=[]
        for i,(record,measure) in enumerate(pool.map(process,tasks),1):
            frames.append(record)
            details+=measure
            if i%40==0:
                print('Measured',i,len(details),flush=True)
    tables=reduce(details,data,orders,choices,hypotheses)
    tables.update(images=list(data.values()),comparisons=orders,models=frames,rates=details)
    stats={k:len(v) for k,v in tables.items()}
    reports=tables['summary']
    stats.update(selected=sum(q['selected'] for q in data.values()),status=Counter(x['status'] for x in frames),
             controls=len({q['member'] for q in reports if q['position']>2}),north=z.NORTH)
    assert {q['clock'] for q in reports if q['position']==2 and q['method']=='halo' and q['filter']=='zr'}==set(choices)
    files={}
    for label,records in tables.items():
        p=(dest if smoke else CAT)/('lead_neighbor_'+label+'.csv.gz')
        write(p,clean(records))
        files[p.name]=sha(p)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
