"""Localize the selected positive and negative pulses in TESS difference images.

Use the same linear operator on the data and every pixel. Compute the
response at the target, the nearest source and up to seven further
neighbors. Profile the changing position angle over all recorded
cycles. A second spatial fit uses a planar sky. Off-time draws test the
pointing precision conditional on the input time series. No new orbit
parameters enter these fits. Locations are tangent-plane arcseconds.
The fitted amplitude is positive in the selected direction.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import math

from astropy.time import Time
import numpy as np
from scripts.pixels.tic52869343 import catalog_positions
from scripts.search.selection3_review import clean
from . import OUT,CAT,ROOT,dump,sha
from . import pulse_panel,pulse_images as frames,detector_inputs,differential,scene_fit
from . import lens_image as li,lens_curve as lc,difference_map as sky
from .catalog import write
from .census import source
from .epoch_checks import pin

TRIALS=2047
SEED=946238
MODES=('original','sky')
GRID=np.array([(x,y) for y in range(-42,43,3) for x in range(-42,43,3)],float)


def field_members(field):
    close=[q for q in field[1:] if 3600.*float(q['separation_deg'])<=50.]
    nearby=close[:1]
    bright=sorted(close[1:],key=lambda q:scene_fit.magnitude(q)+.055*3600.*float(q['separation_deg']))
    return field[:1]+nearby+bright[:7]


def positions(a,stars):
    epoch=Time(2457000.,np.median(a.times),format='jd',scale='tdb').tcb.jyear
    points=catalog_positions(stars,epoch,a.wcs)
    xy=(points-points[0])@a.sky.T
    locations=np.vstack([points,points[0]+GRID@np.linalg.inv(a.sky).T])
    return xy,np.stack([a.profile(pos) for pos in locations])


def image(a,signal,curve,clock,row,level,profiles):
    p,c,w,b=[float(clock[k]) for k in ('period_days','center_btjd','duration_days','impact')]
    t=float(row['center_btjd'])
    signed=int(clock['sign'])
    x=lc.map_times(curve,int(row['sector']),w,math.sqrt(1.-b*b),p)
    diff,formal,forecast=li.operator(curve,x,t,signal)
    # Exclude all nominated transits from the off-time draws, preserving
    # the robust origin normalization used by the pulse measurement.
    off=np.flatnonzero(abs((x.center-c+.5*p)%p-.5*p)>1.25*w)
    if len(off)<20:
        return
    keep=1+off[np.linspace(0,len(off)-1,min(len(off),383),dtype=int)]
    results={}
    for label,project in [('original',a.proj),('sky',li.flat(a))]:
        baseline=forecast if label=='original' else None
        info=li.calibrate(diff,formal,profiles,level,project,keep,baseline)
        if label=='original':
            for k in ('ppm','error','z'):
                assert np.isclose(li.terms(info)[k],float(row[k]),atol=1.e-5)
        info.numerator*=signed
        info.d*=signed
        results[label]=info
    return results


def summary(clock,names,header,items,xy,indices):
    n=len(names)
    trials=header['trials']
    score,den,gain=sky.combine(items,indices)
    assert np.isfinite(score).all() and np.all(den>0)
    pos=score[:,n:]
    peak,high,radii=sky.locate(pos,GRID)
    assert np.allclose(pos[:,len(GRID)//2],score[:,0])
    sigma=1./np.sqrt(den)
    amp=score[0]*sigma
    expected=float(clock['expected'])
    st=dict(header,n=len(items),ppm=amp[0],error=sigma[0],z=score[0,0],
            ge=np.count_nonzero(score[1:,0]>=score[0,0]),best_z=high[0],
            grid_ge=np.count_nonzero(high[1:]>=high[0]),radius=radii[0],
            east=GRID[peak[0],0],north=GRID[peak[0],1],edge=max(abs(GRID[peak[0]]))==42.)
    for label,scale in [('nominal',expected),('fit',max(0.,amp[0]))]:
        _,_,r=sky.inject(pos[1:],GRID,gain[n:,0],scale)
        st.update({label+'_height':scale,label+'_r50':np.median(r),label+'_r90':np.quantile(r,.9),
                   label+'_ge':np.count_nonzero(r>=radii[0])})
    med=sky.robust(score[1:])
    members=[]
    pairs=[]
    for j,q in enumerate(names):
        projected=sum(info.h@info.h[j] for info in items)/np.sqrt(den)
        contrast=score[:,0]-score[:,j]
        ref=contrast[1:]+max(0.,amp[0])*(gain[0,0]-gain[j,0])
        alt=contrast[1:]+max(0.,amp[j])*(projected[0]-projected[j])
        row=dict(header,member=j,neighbor_id=q['source_id'],g=q['phot_g_mean_mag'],rp=q['phot_rp_mean_mag'],
                 separation=3600.*float(q['separation_deg']),east=xy[j,0],north=xy[j,1],
                 ppm=amp[j],error=sigma[j],z=score[0,j],off_mad=med[j],
                 ge=np.count_nonzero(score[1:,j]>=score[0,j]),delta=contrast[0],
                 corr=projected[0]*sigma[j],response=projected[0]*sigma[0],
                 target_le=np.count_nonzero(ref<=contrast[0]),neighbor_ge=np.count_nonzero(alt>=contrast[0]))
        if q['phot_rp_mean_mag'] and names[0]['phot_rp_mean_mag']:
            ratio=10.**(.4*(float(names[0]['phot_rp_mean_mag'])-float(q['phot_rp_mean_mag'])))
            row.update(rp_ratio=ratio,rp_fraction=amp[j]*1.e-6/ratio)
        if j:
            compatible=all(abs(h.h[j]@h.h[0])<.99999*np.sqrt(h.denominator[j]*h.denominator[0])
                           for h in items)
            row['separable']=compatible
            if compatible:
                for s,t in ((0,j),(j,0)):
                    pairs.append(dict(header,neighbor_id=q['source_id'],**sky.pair(items,indices,s,t)))
        members.append(row)
    pixels=[dict(header,east=x,north=y,z=score[0,k],error=sigma[k],off_mad=med[k],
                 response=gain[k,0]*sigma[k]) for k,(x,y) in enumerate(GRID,n)]
    assert len(peak)==trials+1
    return st,members,pairs,pixels


def work(task):
    star,clocks,path,stars,stamps,levels,visits,trials=task
    sid=star['source_id']
    by_sector=defaultdict(list)
    for r in visits:
        by_sector[int(r['sector'])].append(r)
    rng=np.random.default_rng([SEED,int(sid)])
    rolls={s:rng.random(trials) for s in sorted(by_sector)}
    pins={}
    output={k:[] for k in ('epochs','summary','points','pairs','grid')}
    slices=defaultdict(list)
    offsets=defaultdict(list)
    with np.load(path) as data:
        for s,measurements in sorted(by_sector.items()):
            r=stamps[s]
            try:
                a=differential.detector(star,r,pins)
            except ValueError:
                a=frames.arc_rates.border(star,r,pins)
            curve=lc.make(data[str(s)],a.cad)[0]
            ix=np.searchsorted(a.times,curve.t)
            assert np.array_equal(curve.t,a.times[ix])
            signal=a.pixels[ix]-a.ref
            xy,profiles=positions(a,stars)
            for v in measurements:
                name=v['test_id']
                clock=clocks[name]
                info=image(a,signal,curve,clock,v,levels[s],profiles)
                meta=dict(source_id=sid,tic_id=star['tic_id'],sector=s,cycle=v['cycle'],sign=clock['sign'],
                          center_btjd=v['center_btjd'],test_id=name)
                if not info:
                    output['epochs'].append(dict(meta,status='insufficient comparison'))
                    continue
                offsets[name].append(xy)
                for mode,z in info.items():
                    slices[name,mode].append((s,z))
                    output['epochs'].append(dict(meta,status='measured',mode=mode,**li.terms(z)))
    for (name,mode),items in slices.items():
        head=dict(source_id=sid,tic_id=star['tic_id'],test_id=name,mode=mode,sign=clocks[name]['sign'],
                  trials=trials)
        # Keep the same offset for multiple occurrences in a single sector.
        choices=[np.r_[0,1+(rolls[s]*(len(h.k)-1)).astype(int)] for s,h in items]
        st,members,pairs,grid=summary(clocks[name],stars,head,[h for _,h in items],
                                      np.median(offsets[name],axis=0),choices)
        output['summary'].append(st)
        output['points']+=members
        output['pairs']+=pairs
        output['grid']+=grid
    return clean(output),pins


def jobs(pins,preview,trials,tic,wd=False):
    base=OUT/'smoke' if preview else OUT
    def read(stage,f):
        return source((base/stage if preview else CAT)/f,pins)
    detector_inputs.grid(pins)
    stamps=defaultdict(dict)
    levels=defaultdict(dict)
    visits=defaultdict(list)
    if wd:
        from . import wd_clocks,wd_follow
        stars,clocks=wd_clocks.inputs(pins,preview)
        _,rates,paths=wd_follow.rates(preview,pins)
        groups={r['source_id']:r['route'] for r in stars}
        for group,(_,stage,_) in wd_follow.PARTS.items():
            step='opportunity_images' if group=='opportunity' else stage
            if preview and not (base/step/(step+'.csv.gz')).exists():
                continue
            for r in read(step,step+'.csv.gz'):
                if groups.get(r['source_id'])==group:
                    stamps[r['source_id']][int(r['sector'])]=r
        for sid in groups:
            levels[sid]={s:float(v['nominal_eps']) for s,v in rates[sid].items()}
        profiles=read('wd_profiles','wd_clock_visits.csv.gz')
    else:
        stars,clocks=pulse_panel.inputs(pins,preview)
        for r in read('pulse_images','pulse_images.csv.gz'):
            stamps[r['source_id']][int(r['sector'])]=r
        for r in read('pulse_images','pulse_rates.csv.gz'):
            levels[r['source_id']][int(r['sector'])]=float(r['nominal_eps'])
        profiles=read('pulse_profiles','pulse_visits.csv.gz')
    for r in profiles:
        if r['mode']=='projection' and r['used']=='True' and r['status']=='measured':
            visits[r['source_id']].append(r)
    for star in stars:
        sid=star['source_id']
        if tic and star['tic_id'] not in tic:
            continue
        selected={r['test_id']:r for r in clocks[sid] if r['primary']=='True'}
        chosen=[v for v in visits[sid] if v['test_id'] in selected]
        if not chosen:
            continue
        path=paths[sid] if wd else base/'pulse_images/series'/(sid+'.npz')
        pin(pins,path)
        for v in chosen:
            r=stamps[sid][int(v['sector'])]
            pin(pins,ROOT/r['file'],r['raw_sha256'])
        store=frames.pulse_input.WD/'imaging' if star.get('route')=='wd' else frames.STORE
        field=field_members(frames.field(star,pins,store))
        yield star,selected,path,field,stamps[sid],levels[sid],chosen,trials


def run(smoke,preview,tic,workers,trials,wd=False):
    prefix='wd_' if wd else 'pulse_'
    assert smoke or not (tic or preview or trials!=TRIALS)
    out=(OUT/'smoke' if smoke else OUT)/(prefix+'location')
    out.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(pins,preview,trials,tic,wd))
    tables=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for i,(result,inputs) in enumerate(pool.map(work,tasks)):
            for k,h in inputs.items():
                assert pins[k]==h
            for key,rows in result.items():
                tables[key]+=rows
            print(i,tasks[i][0]['tic_id'],len(result['epochs']),len(result['summary']),flush=True)
    files={}
    for name,data in tables.items():
        f=(out if smoke else CAT)/(prefix+'location_'+name+'.csv.gz')
        write(f,data)
        files[f.name]=sha(f)
    stats=dict(stars=len(tasks),trials=trials,**{k:len(v) for k,v in tables.items()},
               status=Counter(q['status'] for q in tables['epochs']))
    dump(out/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--wd',action='store_true')
    run(**vars(cli.parse_args()))
