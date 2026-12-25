"""Measure two long-period stacks and a known reference at all phase offsets.

These targets were selected after inspecting earlier measurements. Compare
the same set of periods at fixed width on a fine phase grid. Counts of
overlapping phases describe these light curves, not a detection probability.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import traceback
import warnings
import math

import numpy as np

from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from scripts.pixels.tic52869343 import contrast
from . import OUT, ROOT, CAT, load, dump, sha, prf, rv
from .catalog import write
from .roster import records, index
from .image_visits import find
from .repeat_images import prepare, background

FOLDER = OUT/'long_profiles'
TRIAL = OUT/'smoke/long_profiles'
KEYS = ('5213080743808714112_stack_geometry','1421967331295575424_stack_all',
        '1368960803433708160_stack_all')
STEPS = 16


def component(q):
    if 'joint' in q:
        g = q['joint']['valid']['fits']['edge_on']
        return g['central_width_days'], g['crossing_wd_peak_ppm'], g['delta']
    g = q['fixed_clock']['central']
    s = g['scales']
    return s['central_width_days'],s['crossing_wd_peak_ppm'],g['delta']


def model_velocity(star,q,inputs):
    if 'joint' in q:
        return {}
    sid = star['source_id']
    if not q['valid_rv']:
        return dict(rv_n=0)
    rv.FOLDER = OUT/'followup'
    for k in ('epoch_rv.csv','epoch_rv.request.json'):
        path = rv.FOLDER/sid/k
        inputs[str(path.relative_to(ROOT))] = sha(path)
    t,y,error,_ = rv.read_velocity(sid)
    g = q['fixed_clock']['central']
    p,e = g['p'],g['e']
    m1,m2 = float(star['primary_mass_msun']),g['dark_mass']
    amp = (m2**3*(1-g['ci']**2)**1.5/((m1+m2)**2*1.036149e-7*p*(1-e*e)**1.5))**(1./3)
    r = rv.rv([p,amp,e,g['omega'],g['tp'],0.],t)
    def cost(z):
        gamma = np.average(y-z,weights=error**-2)
        return np.sum(((y-z-gamma)/error)**2)
    return dict(rv_n=len(t),expected_k=amp,rv_model_chi2=cost(r),rv_constant_chi2=cost(0.))


def shifts(first,last,c,p,n):
    """Yield integer grid index and cycle with shifts in [-P/2,P/2)."""
    lo = math.ceil((first-c)*n/p)
    hi = math.floor((last-c)*n/p)
    for k in range(lo,hi+1):
        cycle,phase = divmod(k+n//2,n)
        phase -= n//2
        yield phase,cycle,c+cycle*p+phase*p/n


def visit(a,ctrl,t,w,half,show=False):
    m,_ = contrast(a.times,t,a.cad,w,half)
    if m is None:
        return
    x = a.components[m.sl,:4]
    x = x/np.maximum(np.linalg.norm(x,axis=0),1.e-15)
    design = np.column_stack((m.base,x))
    h = m.h-design@np.linalg.lstsq(design,m.h,rcond=1.e-10)[0]
    if h@h<.002*(m.h@m.h):
        return
    power = np.linalg.norm(h)
    height = h@a.flux[m.sl]/(h@h)
    value = (height-ctrl['bias'][1]/power,ctrl['scale'][1]/power)
    info = dict(amplitude_ppm=value[0], error_ppm=value[1])
    if show:
        x = design
        coeff = np.linalg.lstsq(x,a.flux[m.sl]-m.h*height,rcond=1.e-10)[0]
        series = a.flux[m.sl]-x@coeff-m.h*(height-value[0])
        idx = np.floor(m.dt/max(a.cad,w/16))
        info.update(phase=[[np.mean(x[idx==j]) for x in (m.dt/w,series,m.h)]
                           for j in np.unique(idx[abs(m.dt)<1.65*w])])
    return info


def field(record):
    sid = record['source_id']
    star = OUT/'targets'/(sid+'.json')
    meta = load(star)['match']
    ledger = OUT/'ledger/targets'/(sid+'.json')
    q = OUT/'draw_checks/orbits'/(record['event_id']+'.json')
    grid = load(q)
    f = find(sid,'field.json')
    inputs = {str(p.relative_to(ROOT)):sha(p) for p in [star,ledger,q,f,f.with_suffix('.csv')]}
    assert sha(f.with_suffix('.csv'))==load(f)['sha256']
    rows = sorted(records(f.with_suffix('.csv')),key=lambda t:t['source_id']!=sid)
    assert rows[0]['source_id']==sid==meta['source_id']==grid['source_id']
    assert meta['tic_id']==grid['tic_id']==record['tic_id']
    clock = component(grid)
    files = []
    for s in load(ledger)['sectors']:
        if not s['usable']:
            continue
        name = f"s{int(s['sector']):04d}.json"
        cube = find(sid,name)
        if not cube.is_file():
            cube = FOLDER/'imaging'/sid/name
        m = load(cube)
        assert m['sector']==s['sector'] and m['source_id']==sid
        inputs[str(cube.relative_to(ROOT))] = sha(cube)
        inputs[m['path']] = m['sha256']
        files.append(cube)
    return rows,files,inputs,clock,model_velocity(meta,grid,inputs)


def reduce_series(record,rows,cubes,inputs,w):
    p,c = float(record['period_days']),float(record['center_btjd'])
    n = math.ceil(p*STEPS/w)
    half = min(.39*p,max(.75,2.5*w))
    phases,miss = defaultdict(dict),{}
    checks = {}
    for file in cubes:
        s = int(file.stem[1:])
        orig = prf.get_prf
        def model(cam,chip,sector,*args):
            item = orig(cam,chip,sector,*args)
            path = ROOT/f'data/raw/prf/{item[2]}_cam{cam}_ccd{chip}.html'
            inputs[str(path.relative_to(ROOT))] = sha(path)
            for psf in item[1]:
                inputs[psf['path']] = psf['sha256']
            return item
        try:
            with patch.object(prf,'get_prf',model), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',RuntimeWarning)
                a = prf.calibrate(file,rows,c,p,w)
            # The optional displacement-filtered aperture can be empty.
            # All measurements here use the pre-filter native images.
            for warning in caught:
                if not (not len(a.t) and str(warning.message) in
                        ('Mean of empty slice','invalid value encountered in scalar divide')):
                    warnings.warn(str(warning.message),warning.category)
            prepare(a)
            ctrl = background(a,c,p,w,half)
        except AssertionError as exc:
            if traceback.extract_tb(exc.__traceback__)[-1].name!='scene':
                raise
            miss[str(s)] = 'scene fit failed'
            continue
        except (ValueError,np.linalg.LinAlgError) as exc:
            miss[str(s)] = str(exc)
            continue
        checks[str(s)] = dict(n=len(ctrl['time']),stable=len(a.t),native=len(a.times),bias=ctrl['bias'][1],scale=ctrl['scale'][1])
        for k,cy,t in shifts(a.times[0],a.times[-1],c,p,n):
            result = visit(a,ctrl,t,w,half,show=k==0)
            if result is None:
                continue
            old = phases[k].get(cy)
            if old is None or old['error_ppm']>result['error_ppm']:
                phases[k][cy] = dict(result,cycle=cy,center_btjd=t,sector=s)
    return phases,n,checks,miss


def scores(record,pool,n,w):
    p = float(record['period_days'])
    scans = []
    for k in sorted(pool):
        tests = sorted(pool[k].values(),key=lambda v:v['cycle'])
        u = summary(tests)
        assert u['cycles']==len(tests)
        kept = {j:u[j] for j in ['cycles','positive','ppm','err','snr','other_snr','chi2dof']}
        scans.append(dict(step=k,shift_days=k*p/n,**kept))
    chosen = next(r for r in scans if r['step']==0)
    # Omit the neighborhood of the inspected center from the comparison.
    near = min(.39*p,max(.75,2.5*w))+w/2
    eligible = [r for r in scans if r['cycles']>=chosen['cycles'] and abs(r['shift_days'])>near]
    assert chosen['cycles']>=2 and eligible
    result = dict(**chosen,grid=n,observed=len(scans),exclusion_days=near,controls=len(eligible),
        ge=sum(r['snr']>=chosen['snr'] for r in eligible),
        le=sum(r['snr']<=-abs(chosen['snr']) for r in eligible),
        both_ge=sum(r['snr']>=chosen['snr'] and r['other_snr']>=chosen['other_snr'] for r in eligible))
    return result,scans


def system(record):
    rows,cubes,inputs,clock,velocity = field(record)
    results,windows,grids,details = [],[],[],{}
    key = record['event_id']
    for mode,w in [('selected',float(record['fit_duration_days'])),('central',clock[0])]:
        a = {k:record[k] for k in ('source_id','tic_id','event_id','period_days','center_btjd')}
        a.update(mode=mode,width=w)
        pool,n,checks,miss = reduce_series(record,rows,cubes,inputs,w)
        result,scans = scores(record,pool,n,w)
        grids.extend([dict(event_id=key,mode=mode,**q) for q in scans])
        results.append(dict(a,**result,**velocity,central_delta=clock[2],central_wd_ppm=clock[1],
                            sectors=len(cubes),measurable=len(checks)))
        details[mode] = dict(skipped=miss,calibrations=checks,curves={})
        for i,v in sorted(pool[0].items()):
            details[mode]['curves'][str(i)] = v.pop('phase')
            windows.append(dict(a,visit_btjd=v['center_btjd'],cycle=i,sector=v['sector'],
                           ppm=v['amplitude_ppm'],error=v['error_ppm'],snr=v['amplitude_ppm']/v['error_ppm']))
        print(record['tic_id'],mode,n,len(cubes),len(miss),clean(result),flush=True)
    return clean(dict(rows=results,visits=windows,grid=grids,details=details,inputs=inputs))


def run(smoke,workers,keys):
    assert not keys or smoke
    events = index(CAT/'repeated.csv','event_id')
    query = [events[k] for k in (keys or KEYS)]
    dest = TRIAL if smoke else CAT
    work = TRIAL if smoke else FOLDER
    work.mkdir(exist_ok=True,parents=True)
    data = {str((CAT/'repeated.csv').relative_to(ROOT)):sha(CAT/'repeated.csv')}
    checks,tests,visits,all_scores = {},[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for r,q in zip(query,pool.map(system,query),strict=True):
            checks[r['event_id']] = q['details']
            tests.extend(q['rows'])
            visits.extend(q['visits'])
            all_scores.extend(q['grid'])
            for k,h in q['inputs'].items():
                assert data.setdefault(k,h)==h
    files = [dest/'long_profiles.csv',dest/'long_visits.csv',work/'scans.csv.gz']
    for file,table in zip(files,[tests,visits,all_scores],strict=True):
        write(file,table)
    dump(work/'checks.json',dict(inputs=data,results=checks,files={f.name:sha(f) for f in files}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('keys',nargs='*')
    run(**vars(cli.parse_args()))
