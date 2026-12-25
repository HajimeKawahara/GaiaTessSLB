"""Compare TIC 274625582 bright and faint pulse templates in the same fits.

Require full coverage of *both* centers. The image and archived light
curves share exposures. Report each separately. This check conditions
on both selected clocks, and is not a detection probability.
"""
import argparse
from collections import Counter,defaultdict
import math
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,ROOT,sha,dump
from . import lead_two as two,repeat_test
from .catalog import write
from .census import source
from .epoch_checks import pin
from .lead_map import TIC,SID


def candidates(preview,pins):
    def read(stage,file):
        return source((OUT/'smoke'/stage if preview else CAT)/file,pins)
    q=next(r for r in read('rank_orbits','rank_orbits.csv') if r['source_id']==SID and r['sign']=='1')
    other=next(r for r in read('arc_scan','arc_clocks.csv') if r['source_id']==SID and r['sign']=='-1')
    search={int(r['sign']):r for r in read('lens_search','lens_fits.csv.gz')
            if r['source_id']==SID and r['rule']=='repeat'}
    dense={int(r['sign']):r for r in read('lead_grid','lead_grid_choices.csv.gz')
            if r['method']=='union' and r['held']=='all'}
    return q,other,search,dense


def schedules(q,other,search,dense):
    # Compare both the measured duration and the physical duration at the
    # astrometric best inclination for the same conjunction.
    for label in ('rank','fixed'):
        mu=1. if label=='rank' else math.sqrt(1.-float(q['fixed_b'])**2)
        width=float(q['duration_days'] if label=='rank' else q['fixed_duration'])
        level=float(q['central_wd_ppm'] if label=='rank' else q['fixed_wd_ppm'])
        u=two.U
        expected=level*(1.-u+u*mu)/(1.-u/3.)
        yield dict(model=label,origin=float(q['center_btjd']),period=float(q['period_days']),
                   width=width,mu=mu,wd=expected,dim_origin=float(other['center_btjd']),
                   dim_period=float(other['period_days']),dim_width=float(other['duration_days']),dim_mu=1.)
    for label,models in [('search',search),('dense',dense)]:
        bright,dim=models[1],models[-1]
        assert bright['model']=='wd'
        def chord(r):
            return math.sqrt(1.-float(r['impact'])**2)
        for suffix,low,mu in [('',dim,chord(dim)),('_wide',other,1.)]:
            yield dict(model=label+suffix,origin=float(bright['center_btjd']),period=float(bright['period_days']),
                       width=float(bright['duration_days']),mu=chord(bright),wd=float(bright['expected']),
                       dim_origin=float(low['center_btjd']),dim_period=float(low['period_days']),
                       dim_width=float(low['duration_days']),dim_mu=mu)


def products(preview,pins):
    before=OUT/'smoke' if preview else OUT
    times={int(r['sector']):int(r['season']) for r in
           source((before/'lead_folds' if preview else CAT)/'lead_fold_visits.csv.gz',pins)}
    assert len(times)==17
    images={int(v['sector']):v for v in source((before/'arc_rates' if preview else CAT)/'arc_rates.csv.gz',pins)
            if v['source_id']==SID and v['status']=='measured'}
    path=before/'arc_rates/series'/(SID+'.npz')
    pin(pins,path)
    with np.load(path) as bundle:
        assert images.keys()==set(map(int,bundle.files))
        for s,r in sorted(images.items()):
            a=bundle[str(s)]
            for j,product in enumerate(('image','joint'),1):
                yield s,times[s],product,(a[:,0],a[:,j],a[:,3:],float(r['cadence_days']))
    for r in source(OUT/'variants'/SID/'products.csv',pins):
        if int(r['sector']) not in images:
            continue
        pin(pins,ROOT/r['path'],r['sha256'])
        for s,label,t,y,cad,_ in repeat_test.reductions(r):
            if label.endswith('_relax'):
                continue
            yield s,times[s],label,(t,y,np.empty((len(t),0)),float(cad))


def clock(reference,c,p):
    return c+p*round((reference-c)/p)


def measure(data,forecasts):
    for s,season,tag,curve in data:
        t=curve[0]
        for info in forecasts:
            t1=clock((t[0]+t[-1])*.5,info['origin'],info['period'])
            t2=clock(t1,info['dim_origin'],info['dim_period'])
            pair=(t1,t2)
            values=two.measure(curve,pair,(info['width'],info['dim_width']),(info['mu'],info['dim_mu']))
            yield dict(source_id=SID,tic_id=TIC,sector=s,season=season,product=tag,**info,
                       up_btjd=t1,down_btjd=t2,separation_hours=24.*(t1-t2),**values)


def combine(individual):
    categories=defaultdict(list)
    for r in individual:
        categories[r['product'],r['model']].append(r)
    for (product,model),group in sorted(categories.items()):
        measured=[q for q in group if q['status']=='measured']
        assert len(group)==len({q['sector'] for q in group})
        for variant in ('raw','adj'):
            metadata=dict(source_id=SID,tic_id=TIC,product=product,model=model,errors=variant,
                          attempted=len(group),visits=len(measured),
                          sectors=' '.join(str(q['sector']) for q in measured))
            if not measured:
                yield metadata
                continue
            expected=measured[0]['wd']
            result=two.combine(measured,variant,expected)
            sign=[q[variant+'_up_z'] for q in measured]
            down=[q[variant+'_down_z'] for q in measured]
            metadata.update(brighter=int(sum(x>0. for x in sign)),dimmer=int(sum(x<0. for x in down)))
            if len(measured)>1:
                for k,j in [('up',np.argmax(sign)),('down',np.argmin(down))]:
                    hold=[v for i,v in enumerate(measured) if i!=j]
                    drop=two.combine(hold,variant,expected)
                    metadata[k+'_top']=measured[j]['sector']
                    metadata[k+'_drop']=drop[k+'_z']
            yield dict(metadata,**result)


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'lead_joint'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    forecasts=list(schedules(*candidates(preview,pins)))
    records=list(measure(products(preview,pins),forecasts))
    results=list(combine(records))
    assert 2*len(records)==sum(q['attempted'] for q in results)
    files={}
    for name,data in [('visits',records),('summary',results)]:
        path=(dest if smoke else CAT)/('lead_joint_'+name+'.csv')
        write(path,clean(data))
        files[path.name]=sha(path)
    stats=dict(windows=len(records),combinations=len(results),status=Counter(q['status'] for q in records))
    dump(dest/'checks.json',dict(inputs=pins,summary=stats,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
