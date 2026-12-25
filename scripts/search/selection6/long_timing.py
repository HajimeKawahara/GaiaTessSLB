"""Probe how well three inspected visits can specify a local linear clock.

The nominal epochs and period are fixed before this check. A finite box in
the first and last timing residuals defines a local alias only. At each epoch
we hold the fitting sample fixed across trial times. We measure the behavior
of the estimator on artificial pulses in the *same* sectors. This omits the
cost of finding a clock, stellar/PRF uncertainties and all other aliases.
"""
import argparse
from collections import defaultdict
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.coordinates import SkyCoord, get_body_barycentric
from astropy.constants import c as lightspeed
from astropy.time import Time
import astropy.units as u

from scripts.pixels.tic52869343 import mad, contrast, pulse
from scripts.search.selection3_review import clean
from . import OUT, CAT, ROOT, dump, load, sha, prf, crossings
from .catalog import write
from .roster import records
from .repeat_images import prepare
from .image_visits import find
from .reselect import pin

PLACE = OUT/'long_timing'
PERTURB = np.linspace(-.625,.625,101)
SEED = 585690
TRIALS = 4000


def visits():
    for r in records(CAT/'long_visits.csv'):
        if r['mode']=='central' and r['tic_id']!='272090787':
            yield dict(source_id=r['source_id'],tic_id=r['tic_id'],event_id=r['event_id'],
                       sector=r['sector'],center_btjd=r['visit_btjd'],duration_days=r['width'],sample='primary')


def sources():
    stars = {r['event_id']:r for r in records(CAT/'long_profiles.csv') if r['mode']=='central'}
    group = defaultdict(list)
    for r in records(CAT/'long_visits.csv'):
        if r['mode']=='central' and r['tic_id']!='272090787':
            group[r['event_id']].append(r)
    for k,v in group.items():
        assert len(v)==3 and len({e['sector'] for e in v})==3
        yield stars[k], sorted(v,key=lambda e:int(e['cycle']))


def load_visit(r):
    sid = r['source_id']
    info = OUT/'targets'/(sid+'.json')
    cat = find(sid,'field.json')
    cube = find(sid,f"s{int(r['sector']):04d}.json")
    assert load(cat)['sha256']==sha(cat.with_suffix('.csv'))
    members = sorted(records(cat.with_suffix('.csv')),key=lambda e:e['source_id']!=sid)
    assert members[0]['source_id']==sid==load(cube)['source_id']
    c,p,w = (float(r[k]) for k in ['center_btjd','period_days','width'])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',RuntimeWarning)
        a = prf.calibrate(cube,members,c,p,w)
    for warning in caught:
        if not (not len(a.t) and str(warning.message) in
                ('Mean of empty slice','invalid value encountered in scalar divide')):
            warnings.warn(str(warning.message),warning.category)
    html = ROOT/f'data/raw/prf/start_s0004_cam{a.cam}_ccd{a.ccd}.html'
    files = pin([info,cat,cat.with_suffix('.csv'),cube,html])
    files.update(a.cal['inputs'])
    known = load(OUT/'long_profiles/checks.json')['inputs']
    assert a.s==int(r['sector'])>=4 and all(known[k]==h for k,h in files.items())
    prepare(a)
    return a, members, files


def sample(a,t,w,half,pc,order=2):
    """Fixed local design across nearby shifts. Calibrate against off times."""
    m,counts = contrast(a.times,t,a.cad,w,half,order=order)
    if not m:
        return None
    x = a.components[m.sl,:pc]
    x = x/np.maximum(np.linalg.norm(x,axis=0),1.e-15)
    design = np.column_stack([m.base,x])
    q,s,_ = np.linalg.svd(design,full_matrices=False)
    q = q[:,s>1.e-10*s[0]]
    y = a.flux[m.sl]
    d = m.dt[:,None]-w*PERTURB
    h = pulse(d,w,a.cad)
    hp = h-q@(q.T@h)
    power = (hp**2).sum(axis=0)
    ok = (power>.002*(h*h).sum(axis=0))&((np.abs(d)<w/2).sum(axis=0)>=max(3,.7*w/a.cad))
    k = len(PERTURB)//2
    if not ok[k]:
        return None
    root = np.sqrt(power)
    proj = hp/np.maximum(root,1.e-30)
    sensitivity = m.h@proj
    assert np.isclose(sensitivity[k],root[k])
    return np.array([y@proj,root,sensitivity,ok])


def profiles(a,r,w,pc):
    t,c,p = (float(r[j]) for j in ['visit_btjd','center_btjd','period_days'])
    half = 2.5*w
    original = sample(a,t,w,half,pc)
    off = []
    for z in np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,w/5)):
        if abs(prf.offset(z,c,p/2))<min(.20*p,half+w/2):
            continue
        s = sample(a,z,w,half,pc)
        if s is not None:
            off.append(s)
    assert len(off)>=25
    k = len(PERTURB)//2
    y = np.array([a[0,k] for a in off])
    bias,scale = np.median(y),mad(y)
    assert scale>0 and original is not None
    # Maps data projected on the unit template to S/N. The response to
    # an injected unit central pulse is known analytically at every lag.
    d = np.array([original,*off])
    d[:,0] -= bias
    d[:,:3] /= scale
    assert np.allclose(d[:,1,k],d[:,2,k])
    if pc==4:
        assert np.isclose(d[0,0,k],float(r['snr'])) and np.isclose(1/d[0,1,k],float(r['error']))
    return d


def geometry(cycles):
    """Map endpoint lags to a sub-grid linear interpolation for every epoch."""
    u,v = np.meshgrid(np.arange(len(PERTURB)),np.arange(len(PERTURB)))
    q = ((cycles-cycles[0])/(cycles[-1]-cycles[0]))[:,None]
    a = ((1-q)*u.ravel()+q*v.ravel()).clip(0,len(PERTURB)-1)
    i = np.minimum(np.floor(a).astype(int),len(PERTURB)-2)
    return u.ravel(),v.ravel(),i,a-i


def solve(series,layout,amp=None):
    """Profile a positive common amplitude and a locally linear period."""
    u,v,i,d = layout
    sums = np.zeros((len(series[0]),len(u)))
    weights = np.zeros_like(sums)
    valid = np.ones(sums.shape,dtype=bool)
    each = []
    for j,g in enumerate(series):
        snr,norm,response,keep = np.moveaxis(g,1,0)
        y = snr if amp is None else snr+amp*response
        ok = keep.astype(bool)
        valid &= ((d[j]==1)|ok[:,i[j]]) & ((d[j]==0)|ok[:,i[j]+1])
        num = y*norm
        var = norm**2
        sums += num[:,i[j]]*(1-d[j])+num[:,i[j]+1]*d[j]
        weights += var[:,i[j]]*(1-d[j])+var[:,i[j]+1]*d[j]
        each.append(np.max(np.where(ok,y,-np.inf),axis=1))
    assert np.all(valid.any(axis=1))
    positive = np.maximum(0.,sums)
    value = np.where(valid,positive/np.sqrt(np.maximum(weights,1.e-24)),-np.inf)
    best = np.argmax(value,axis=1)
    axis = np.arange(len(best))
    j = axis,best
    return dict(first=PERTURB[u[best]],last=PERTURB[v[best]],peak=value[j],
                ppm=positive[j]/weights[j],err=weights[j]**-.5,
                zero=np.max(value[:,(PERTURB[u]==0)&(PERTURB[v]==0)],axis=1),single=np.array(each).T,
                valid_count=valid.sum(axis=1))


def forecast(first,last,w,cycles,n):
    return w*(first+(last-first)*(n-cycles[0])/(cycles[-1]-cycles[0]))


def geocentric(t,star):
    """Geocentric UTC for light arriving at the barycenter at BTJD=t."""
    days = 0.
    for _ in range(3):
        stamp = Time(2457000,t-days,format='jd',scale='tdb')
        days = (get_body_barycentric('earth',stamp).dot(star.cartesian)/lightspeed).to_value(u.day)
    stamp.precision = 0
    return stamp.utc.isot,days


def system(args):
    (star,rows),trials = args
    rng = np.random.default_rng(SEED+int(star['tic_id']))
    cycles = np.array([int(e['cycle']) for e in rows])
    layout = geometry(cycles)
    c,p,w,model = [float(star[k]) for k in ['center_btjd','period_days','width','central_wd_ppm']]
    pins = {}
    grid,perturb,epochs,details = [],[],[],{}
    sid,key = star['source_id'],star['event_id']
    m = load(OUT/'targets'/(sid+'.json'))['match']
    coord = SkyCoord(float(m['ra']),float(m['dec']),unit='deg')
    images = []
    for r in rows:
        a,_,files = load_visit(r)
        images.append(a)
        pins.update(files)
    next_cycle = int(np.ceil((Time('2026-12-24',scale='tdb').jd-2457000-c)/p))
    for pc in [0,4,8]:
        data = [profiles(a,r,w,pc) for a,r in zip(images,rows)]
        nominal = [x[:1] for x in data]
        result = solve(nominal,layout)
        first,last = result['first'][0],result['last'][0]
        prefix = dict(event_id=key,tic_id=star['tic_id'],source_id=sid,pc=pc)
        origin = c+w*first + (0-cycles[0])*w*(last-first)/(cycles[-1]-cycles[0])
        period = p+w*(last-first)/(cycles[-1]-cycles[0])
        grid.append(dict(prefix,period=period,center_btjd=origin,delta_first=first*w,delta_last=last*w,
                         width=w,filled=result['valid_count'][0],points=len(layout[0]),
                         best_snr=result['peak'][0],nominal_snr=result['zero'][0],
                         at_limit=max(abs(first),abs(last))==PERTURB[-1],
                         best_ppm=result['ppm'][0],err=result['err'][0],next_cycle=next_cycle,
                         next_btjd=origin+next_cycle*period,nominal_btjd=c+next_cycle*p))
        details[str(pc)] = {}
        for a,g in zip(images,data):
            y,norm,response,ok = g[0]
            details[str(pc)][str(a.s)] = dict(controls=len(g)-1,snr=y.tolist(),valid=ok.tolist(),
                                              norm=norm.tolist(),response=response.tolist())
        print(star['tic_id'],pc,clean(grid[-1]),flush=True)
        if pc!=4:
            continue
        # Resample actual off-pulse contrasts independently between sectors.
        # Injection is made before projection with the design held fixed.
        draws = [x[rng.integers(1,len(x),trials)] for x in data]
        for mode,amp in [('zero',0.),('central',model),('measured',float(star['ppm']))]:
            fits = []
            for i in range(0,trials,32):
                fits.append(solve([x[i:i+32] for x in draws],layout,amp))
            out = {k:np.concatenate([b[k] for b in fits]) for k in fits[0]}
            for i in range(trials):
                perturb.append(dict(prefix,draw=i,hypothesis=mode,injected=amp,
                                    first=w*out['first'][i],last=w*out['last'][i],snr=out['peak'][i],
                                    nominal_snr=out['zero'][i],ppm=out['ppm'][i],error=out['err'][i]))
            for n in (next_cycle,next_cycle+1):
                dt = forecast(out['first'],out['last'],w,cycles,n)
                center = origin+n*period
                low,med,high = np.quantile(dt,[.05,.50,.95])
                broad = np.quantile(abs(dt),.9)
                stamp,delay = geocentric(center,coord)
                nominal_utc,_ = geocentric(c+n*p,coord)
                epochs.append(dict(prefix,ra_deg=m['ra'],dec_deg=m['dec'],cycle=n,hypothesis=mode,
                                   injected=amp,trials=trials,nominal_btjd=c+n*p,local_btjd=center,
                                   nominal_utc_geocenter=nominal_utc,local_utc_geocenter=stamp,
                                   barycentric_correction_days=delay,
                                   error_05_days=low,error_50_days=med,error_95_days=high,
                                   absolute_90_days=broad,width_days=w,
                                   on_edge=sum(np.maximum(abs(out['first']),abs(out['last']))==PERTURB[-1]),
                                   zero_ge=sum(out['zero']>=result['zero'][0]),
                                   best_ge=sum(out['peak']>=result['peak'][0])))
    return clean(dict(profiles=details,grid=grid,draws=perturb,epochs=epochs,inputs=pins))


def run(smoke,workers,trials,fetch):
    crossings.DEST = OUT/'long_profiles'
    if fetch:
        for v in visits():
            f,close,_ = crossings.inspect(v,True)
            print(f['tic_id'],f['sector'],f['objects_in_field'],close,flush=True)
        return
    assert trials>0 and (smoke or trials==TRIALS)
    work = OUT/'smoke/long_timing' if smoke else PLACE
    work.mkdir(exist_ok=True,parents=True)
    tables = work if smoke else CAT
    files = [CAT/'long_profiles.csv',CAT/'long_visits.csv',OUT/'long_profiles/checks.json']
    inputs = pin(files)
    planets,grid,draws,epochs,details = [],[],[],[],{}
    for v in visits():
        info,_,paths = crossings.inspect(v,False)
        planets.append(info)
        inputs.update(paths)
    tests = [(q,trials) for q in sources()]
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(system,tests):
            grid.extend(result['grid'])
            epochs.extend(result['epochs'])
            draws.extend(result['draws'])
            details[result['grid'][0]['event_id']] = result['profiles']
            for k,h in result['inputs'].items():
                assert inputs.setdefault(k,h)==h
    assert len(planets)==len(grid)==6 and len(draws)==6*trials
    paths = [tables/'long_timing.csv',tables/'long_extrapolation.csv',tables/'long_minor_planets.csv',work/'draws.csv.gz']
    for f,rr in zip(paths,[grid,epochs,planets,draws],strict=True):
        write(f,rr)
    dump(work/'checks.json',dict(inputs=inputs,results=details,lag=PERTURB.tolist(),seed=SEED,
         files={p.name:sha(p) for p in paths}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--trials',type=int,default=TRIALS)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--fetch',action='store_true')
    run(**vars(cli.parse_args()))
