"""Locate the broad brightening in TIC 274625582 at two photometric clocks.

Use the archived rates to check a weighted difference image at every
epoch. Repeat with the astrometric registration and alternative spatial
weighting. For spatial covariance estimation separate distant training times
from the local comparison and signal times.
All positions and clock choices are conditional on previous selections.
"""
import argparse
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT,CAT,ROOT,sha,load,dump
from . import lead_map as lm,lens_curve as lc,differential,direct_fields
from . import difference_map as sky,lens_image as li
from .lead_map import SID,TIC,GRID
from .catalog import write
from .census import source
from .epoch_checks import pin

TRIALS=4095
SEED=647124
SHRINK=.25
MODES=('original','registered','sky','covariance','derivatives')


def inputs(preview,pins):
    def read(stage,name):
        return source((OUT/'smoke'/stage if preview else CAT)/name,pins)
    star=next(r for r in source(CAT/'census.csv.gz',pins) if r['source_id']==SID)
    field=direct_fields.read(star,pins)
    gr=next(r for r in read('lead_grid','lead_grid_choices.csv.gz')
            if r['method']=='union' and r['held']=='all' and r['sign']=='1')
    lens=next(r for r in read('lens_search','lens_fits.csv.gz') if r['source_id']==SID and
                r['rule']=='repeat' and r['sign']=='1')
    clocks={'search':lens,'dense':gr}
    visits={}
    for name,stage,file in [('search','lens_search','lens_visits.csv.gz'),
                            ('dense','lead_grid','lead_grid_visits.csv.gz')]:
        visits[name]={int(r['sector']):r for r in read(stage,file) if r['test_id']==clocks[name]['test_id']}
        assert len(visits[name])==int(clocks[name]['measured']) and all(
               v['status']=='measured' for v in visits[name].values())
    stamps={int(r['sector']):r for r in read('arc_frames','arc_frames.csv.gz') if r['source_id']==SID}
    rates={int(r['sector']):r for r in read('arc_rates','arc_rates.csv.gz') if r['source_id']==SID}
    cal=OUT/'prf'/(SID+'_periodic')/'result.json'
    pin(pins,cal)
    ref={int(r['sector']):r for r in load(cal)['calibrations']}
    path=(OUT/'smoke' if preview else OUT)/'arc_rates/series'/(SID+'.npz')
    pin(pins,path)
    for s in set().union(*visits.values()):
        row=stamps[s]
        assert ref[s]['inputs'][row['file']]==row['raw_sha256']
        assert set(r['source_id'] for r in field[:3])<=set(rates[s]['members'].split())
        pin(pins,ROOT/row['file'],row['raw_sha256'])
    return star,field,clocks,visits,stamps,rates,ref,path


def evaluate(a,clock,row,models,curve,level):
    center=float(row['center_btjd'])
    p,w,b=[float(clock[k]) for k in ('period_days','duration_days','impact')]
    grid=lc.map_times(curve,a.sector,w,np.sqrt(1.-b**2),p)
    images,formal,expected=li.operator(curve,grid,center,a.pixels-a.ref)
    off=np.flatnonzero(abs(grid.center-center)>max(1.,4.*w))
    sel=off[::max(1,int(np.floor(.5*w/grid.step)))]
    assert len(sel)>50
    keep=1+sel
    raw=models['native'][0]
    reg=models['registered'][0]
    flat=li.flat(a)
    # Do not calibrate the regularized map with the very same images
    # used to estimate the spatial covariance. Reserve the nearest
    # comparison times and a guard band of more than two durations.
    distance=abs(grid.center[sel]-center)
    cut=np.quantile(distance,.4)
    local=keep[distance<=cut]
    train=keep[distance>cut+.65]
    assert len(local)>24 and len(train)>24 and .65>2.*w
    cov=li.regularized(images/formal[:,None],flat,train,SHRINK)
    alternatives=[(raw,a.proj),(reg,a.proj),(reg,flat),(reg,cov),(reg,models['derivatives'][2])]
    result={}
    for m,(profiles,proj) in zip(MODES,alternatives,strict=True):
        baseline=expected if m=='original' else None
        spatial=m=='covariance'
        info=li.calibrate(images,formal,profiles,level,proj,local if spatial else keep,baseline,spatial)
        info.trained=len(train) if spatial else 0
        if m=='original':
            for k in ('ppm','error','z'):
                assert np.isclose(li.terms(info)[k],float(row[k]),atol=1.e-5)
        result[m]=info
    return result


def run(preview,smoke,trials):
    assert smoke or (trials==TRIALS and not preview)
    folder=(OUT/'smoke' if smoke else OUT)/'lead_location'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    star,field,clocks,visits,stamps,rates,ref,path=inputs(preview,pins)
    results={}
    events=[]
    with np.load(path) as data:
        for s in sorted(set().union(*visits.values())):
            a=differential.detector(star,stamps[s],pins)
            curve,_=lc.make(data[str(s)],a.cad)
            assert np.array_equal(a.times,curve.t)
            delta,models=lm.basis(a,field,ref[s],GRID)
            for name,clock in clocks.items():
                if s not in visits[name]:
                    continue
                v=visits[name][s]
                items=evaluate(a,clock,v,models,curve,float(rates[s]['nominal_eps']))
                for m,info in items.items():
                    results[name,m,s]=info
                    line=dict(tic_id=TIC,source_id=SID,clock=name,mode=m,test_id=clock['test_id'],
                              trained=info.trained,sector=s,cycle=v['cycle'],center_btjd=v['center_btjd'],**li.terms(info))
                    for j in (1,2):
                        y,se,leak,rho=sky.residual(info,0,j)
                        line.update({f'east_{j}':delta[j,0],f'north_{j}':delta[j,1],
                                     f'corr_{j}':rho,f'leak_{j}':leak,
                                     f'null_{j}_ppm':y[0],f'null_{j}_error':se})
                    events.append(line)
            print('Sector',s,len(events),flush=True)
    rng=np.random.default_rng(SEED)
    rand={s:rng.random(trials) for s in sorted(set().union(*visits.values()))}
    tables=dict(visits=events,summary=[],points=[],pairs=[],grid=[])
    for name,clock in clocks.items():
        use=sorted(visits[name])
        for mode in MODES:
            slices=[results[name,mode,s] for s in use]
            idx=[np.r_[0,1+(rand[s]*(len(v.k)-1)).astype(int)] for s,v in zip(use,slices,strict=True)]
            head=dict(tic_id=TIC,source_id=SID,mode=mode,subset=name,trials=trials,n=len(use))
            st,members,pairs,pixels=lm.statistics(head,GRID,slices,idx,field,float(clock['expected']))
            tables['summary'].append(st)
            for r in members:
                # RP is a proxy for the TESS band. Convert the excess to
                # a fraction if this emitter supplied all of the signal.
                r['rp_ratio']=10.**(-.4*(r['rp']-members[0]['rp']))
                r['rp_fraction']=r['ppm']*1.e-6/r['rp_ratio']
                tables['points'].append(r)
            tables['pairs']+=pairs
            tables['grid']+=pixels
    files={}
    for key,data in tables.items():
        f=(folder if smoke else CAT)/('lead_location_'+key+'.csv.gz')
        write(f,clean(data))
        files[f.name]=sha(f)
    counts=dict(trials=trials,**{k:len(v) for k,v in tables.items()})
    dump(folder/'checks.json',dict(inputs=pins,files=files,summary=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--trials',type=int,default=TRIALS)
    run(**vars(cli.parse_args()))
