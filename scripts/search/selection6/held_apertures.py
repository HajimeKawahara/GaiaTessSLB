"""Sum fixed circular apertures at the positive times checked for motion.

Measure the actual FFI exposures without whitening, scene inversion, image
derivatives or time components. Remove a planar sky using the exterior pixels
only. Calibrate each spatial integral on a unit target PRF. The target flux
scale is the same nominal count rate as in the search. Nearby stars can still
leak into either aperture. Difference the calibrated aperture light curves
before fitting to diagnose deviations from a fixed target PRF. The analysis reports the same two baseline
estimates as held_context, on the same visits, without reselecting times.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from astropy.time import Time
import numpy as np

from scripts.pixels.tic52869343 import catalog_positions
from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import differential,held_motion,held_location,wide_bias as robust
from .catalog import write
from .census import source

RADII={'small':1.25,'large':2.25}
OUTER=3.1
SUB=12


def integrate(shape,center,prf,noise,radius):
    """Fractional pixel weights plus a linear exterior sky subtraction."""
    yy,xx=np.indices(shape).reshape(2,-1)
    x,y=xx-center[0],yy-center[1]
    sky=np.hypot(x,y)>OUTER
    if sky.sum()<10:
        raise ValueError('insufficient sky')
    offset=(np.arange(SUB)+.5)/SUB-.5
    mask=((x[:,None,None]+offset[:,None])**2+(y[:,None,None]+offset)**2<=radius**2).mean(axis=(1,2))
    assert mask.sum()>0 and not mask[sky].any()
    design=np.column_stack([np.ones(len(x)),x,y])
    fit=np.linalg.pinv(design[sky]/noise[sky,None],rcond=1.e-10)
    weights=mask.copy()
    weights[sky]-=(mask@design)@fit/noise[sky]
    response=weights@prf
    assert response>.1 and np.max(abs(weights@design))<1.e-8
    weights/=response
    assert np.isclose(weights@prf,1.)
    return weights,dict(radius=radius,area=mask.sum(),sky=int(sky.sum()),throughput=response,
                        unit=weights@prf,planar=max(abs(weights@design)),noise_eps=np.linalg.norm(weights*noise))


def batch(pins,tic=None):
    wanted=held_motion.clocks(pins)
    for r in source(CAT/'held_location_clocks.csv.gz',pins):
        if r['control_tic'] and r['sign']=='1':
            wanted[r['test_id']]=dict(r,cause='reference')
    assert len(wanted)==17
    selected={sid:clocks for sid,clocks in held_location.panel(pins,False).items() if wanted.keys()&clocks.keys()}
    assert len(selected)==len(wanted)
    for star,clocks,path,field,stamps,_,visits in held_location.jobs(pins,selected):
        chosen=[q for k,q in wanted.items() if k in clocks]
        if not chosen or tic and star['tic_id'] not in tic:
            continue
        q,=chosen
        by_s=defaultdict(list)
        for v in visits:
            if v['test_id']==q['test_id']:
                by_s[int(v['sector'])].append(v)
        assert sum(map(len,by_s.values()))==int(q['measured'])
        yield star,q,path,field,{s:stamps[s] for s in by_s},by_s


def work(job):
    star,clock,path,field,stamps,visits=job
    meta={k:clock[k] for k in ('test_id','source_id','tic_id','sign','cause','control_tic','period_days',
                                  'center_btjd','duration_days','expected')}
    m=defaultdict(list)
    profiles=[]
    stamps_used=[]
    pins={}
    with np.load(path) as series:
        for sector,r in sorted(stamps.items()):
            a=differential.detector(star,r,pins)
            epoch=Time(2457000.,np.median(a.times),scale='tdb',format='jd').tcb.jyear
            pos=catalog_positions(field,epoch,a.wcs)
            prfs=np.array([a.profile(x) for x in pos])
            ref=series[str(sector)]
            t=ref[:,0]
            ix=np.searchsorted(a.times,t)
            assert np.array_equal(t,a.times[ix])
            scale=1.e6/float(r['nominal_eps'])
            images=(a.pixels[ix]-a.ref)*scale
            filters={k:integrate(a.shape,pos[0],prfs[0],a.noise,v) for k,v in RADII.items()}
            diff=filters['small'][0]-filters['large'][0]
            assert abs(diff@prfs[0])<1.e-8
            filters['difference']=diff,dict(unit=diff@prfs[0],noise_eps=np.linalg.norm(diff*a.noise))
            for product,(op,details) in filters.items():
                coupling=prfs@op
                row={k:meta[k] for k in ('test_id','source_id','tic_id')}
                stamps_used.append(dict(row,product=product,sector=sector,exposures=len(t),removed=len(a.times)-len(t),
                        x=pos[0,0],y=pos[0,1],file=r['file'],raw_sha256=r['raw_sha256'],nominal_eps=r['nominal_eps'],
                        nearest=field[1]['source_id'] if len(field)>1 else '',
                        nearest_response=coupling[1] if len(field)>1 else '',
                        maximum_leak=max(abs(coupling[1:]),default=0.),**details))
                curve=images@op
                for v in visits[sector]:
                    visit=robust.visit(clock,dict(v,product=product,**row),(t,curve,a.cad))
                    m[product].append(visit)
                    # A direct view with no local polynomial subtraction.
                    dt=(t-float(v['center_btjd']))/float(clock['duration_days'])
                    near=(abs(dt)>1.5)&(abs(dt)<3.25)
                    if near.sum()<10:
                        continue
                    level=np.median(curve[near])
                    for j in range(-12,12):
                        use=(dt>=j/4.)&(dt<(j+1)/4.)
                        if use.any():
                            profiles.append(dict(row,sector=sector,cycle=v['cycle'],product=product,
                                   index=j,phase=(j+.5)/4.,n=use.sum(),reference=near.sum(),
                                   ppm=np.median(curve[use])-level))
    tests=[dict(meta,product=k,search_z=clock['z'],**robust.combine(v)) for k,v in m.items()]
    data=dict(tests=tests,visits=sum(m.values(),[]),profiles=profiles,frames=stamps_used)
    return clean(data),pins


def run(smoke,tic,workers):
    assert smoke or not tic
    root=(OUT/'smoke' if smoke else OUT)/'held_apertures'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(batch(pins,tic))
    print('Targets',len(jobs),flush=True)
    tables=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for job,(result,used) in zip(jobs,pool.map(work,jobs),strict=True):
            assert all(pins[k]==v for k,v in used.items())
            for k,v in result.items():
                tables[k]+=v
            print(job[0]['tic_id'],len(result['visits']),len(result['profiles']),flush=True)
    files={}
    for k,v in tables.items():
        output=(root if smoke else CAT)/('held_aperture_'+k+'.csv.gz')
        write(output,v)
        files[output.name]=sha(output)
    info=dict(stars=len(jobs),**{k:len(v) for k,v in tables.items()},
              status=Counter(q['status'] for q in tables['visits']))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=info))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--tic',nargs='+')
    run(**vars(cli.parse_args()))
