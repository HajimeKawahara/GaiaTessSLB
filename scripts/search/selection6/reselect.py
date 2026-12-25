"""Apply the actual orbit-stack search to displaced conjunction grids.

Re-run both signs at all three survey widths with the original correlations
between orbital elements. A common fraction of each period is added to the
reference epochs, keeping the relative spacing of the two node hypotheses.
The nominal all-draw winner agrees with the geometry winner for SLB5.

The second, measurement-only stage uses a frozen image calibration and fixed
central duration per star. These comparisons do not emulate target selection,
the physical fits or the choice to inspect these objects.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import warnings

import numpy as np
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary

from . import ROOT, OUT, CAT, dump, load, sha, prf, stack, diagnose
from .catalog import write
from .roster import records, index
from .long_profiles import field, visit, KEYS
from .repeat_images import prepare, background

DEST = OUT/'reselect'
STEPS = 4096


def pin(paths):
    return {str(path.relative_to(ROOT)):sha(path) for path in paths}


def source_data(record):
    sid = record['source_id']
    path = OUT/'targets'/(sid+'.json')
    screen = OUT/'screen/targets'/(sid+'.json')
    t = load(path)
    expected = load(screen)
    assert t['complete'] and expected['signature']==sha(path)
    match = t['match']
    sample = ROOT/match['orbit_sample_path']
    assert match['sample_sha256']==sha(sample)
    with np.load(sample) as f:
        z = dict(f)
    files = [path,screen,sample,OUT/'local_snr.so']
    files.extend(sorted((OUT/'sectors').glob(sid+'_s*.json')))
    series = []
    for r,data in diagnose.sectors(t,OUT):
        files.append(OUT/'processed'/(r['sector']['label']+'.npz'))
        series.append((r['sector'],data))
    assert len(series)==t['searched_sectors']
    return series, z, float(match['duration_days']), expected['stack'], pin(files)


def image_series(record):
    rows,cubes,files,clock,_ = field(record)
    w = clock[0]
    c,p = float(record['center_btjd']),float(record['period_days'])
    half = min(.39*p,max(.75,2.5*w))
    seen = load(OUT/'long_profiles/checks.json')['inputs']
    series = []
    for file in cubes:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',RuntimeWarning)
            a = prf.calibrate(file,rows,c,p,w)
        for warning in caught:
            if not (not len(a.t) and str(warning.message) in
                    ('Mean of empty slice','invalid value encountered in scalar divide')):
                warnings.warn(str(warning.message),warning.category)
        files.update(a.cal['inputs'])
        path = ROOT/f"data/raw/prf/{'start_s0001' if a.s<4 else 'start_s0004'}_cam{a.cam}_ccd{a.ccd}.html"
        files.update(pin([path]))
        prepare(a)
        ctrl = background(a,c,p,w,half)
        # Retain only the arrays used for the template fit.
        for name in ['raw','y','model','lcs']:
            delattr(a,name)
        series.append((a,ctrl))
    assert all(seen[k]==h for k,h in files.items())
    return series,c,p,w,half,files


def evaluate(images,chosen,sign):
    series,c,p,w,half,_ = images
    hits = {}
    t0,period = chosen['center'],chosen['period']
    overlap = False
    for a,ctrl in series:
        j = int(np.ceil((a.times[0]-t0)/period))
        while t0+j*period<=a.times[-1]:
            t = t0+j*period
            # Discard an entire control if any of its windows could include
            # an inspected pulse, even if the contrast subsequently fails.
            if abs(prf.offset(t,c,p))<=half+w/2:
                overlap = True
            r = visit(a,ctrl,t,w,half)
            if r is not None and (j not in hits or hits[j]['error_ppm']>r['error_ppm']):
                r['amplitude_ppm'] *= sign
                hits[j] = dict(r,cycle=j,sector=a.s)
            j += 1
    obs = summary(list(hits.values()))
    result = dict(overlap=overlap,central_width=w)
    for name in ('cycles','positive','ppm','err','snr','other_snr','chi2dof'):
        result['pc4_'+name] = obs.get(name)
    return result


def diagnostics(rows,reference):
    """Counts with separate denominators for grid winners and measured visits."""
    raw = [r for r in rows if not r['overlap']]
    eligible = [r for r in raw if r['pc4_cycles']>=reference['pc4_cycles']]
    triggered = [r for r in eligible if r['strength']>=1]
    def exceeds(r):
        return r['pc4_snr']>=reference['pc4_snr']
    def both(r):
        return exceeds(r) and r['pc4_other_snr']>=reference['pc4_other_snr']
    return dict(winners=len(rows),disjoint=len(raw),
                survey_pass=sum(r['strength']>=1 for r in raw),
                strength_ge=sum(r['strength']>=reference['strength'] for r in raw),
                enough=len(eligible),pc4_ge=sum(map(exceeds,eligible)),both_ge=sum(map(both,eligible)),
                pass_enough=len(triggered),pass_ge=sum(map(exceeds,triggered)),pass_both=sum(map(both,triggered)),
                best_pc4=max((r['pc4_snr'] for r in eligible),default=None),
                best_pass_pc4=max((r['pc4_snr'] for r in triggered),default=None))


def check(arg):
    record,steps = arg
    key = record['event_id']
    series,z,width,expected,pins = source_data(record)
    images = image_series(record)
    pins.update(images[-1])
    cache = {}
    slow = stack.scan
    def cached(time,y,centers,w,dt):
        token = (id(time),id(y),centers[0],centers[-1],len(centers),w,dt)
        if token not in cache:
            cache[token] = slow(time,y,centers,w,dt)
        return cache[token].copy()
    winners = []
    with patch.object(stack,'scan',cached):
        for i in range(steps):
            f = (i if i<steps/2 else i-steps)/steps
            result = stack.pool(dict(z,t0=z['t0']+f*z['period']),series,width)
            if not i:
                assert clean(result)==expected
                fit = result['positive_all']
                assert fit['period']==float(record['period_days']) and fit['center']==float(record['center_btjd'])
            for name,sign in [('positive_all',1),('negative_all',-1)]:
                if name not in result:
                    continue
                fit = result[name]
                row = dict(event_id=key,sign=sign,step=i,fraction=f,**fit,**evaluate(images,fit,sign))
                winners.append(row)
            if not i%256:
                print(key,'grid',i,steps,flush=True)
    ref = winners[0]
    assert ref['step']==0 and ref['sign']==1 and ref['overlap']
    assert all(np.isclose(ref['pc4_'+k],float(record[k]),rtol=1.e-8)
               for k in ['cycles','positive','ppm','err','snr','other_snr'])
    data = []
    for sign in [1,-1]:
        tests = [r for r in winners if r['step'] and r['sign']==sign]
        info = diagnostics(tests,ref)
        r = dict(event_id=key,source_id=record['source_id'],tic_id=record['tic_id'],sign=sign,
                 shifts=steps-1,draws=len(z['period']),strength=ref['strength'],cycles=ref['pc4_cycles'],
                 snr=ref['pc4_snr'],other=ref['pc4_other_snr'],**info)
        data.append(r)
        print(clean(r),flush=True)
    return clean(dict(summary=data,grid=winners,inputs=pins))


def run(smoke,workers,keys,steps):
    assert 2<=steps<=STEPS
    assert smoke or (not keys and steps==STEPS)
    place = OUT/'smoke/reselect' if smoke else DEST
    place.mkdir(exist_ok=True,parents=True)
    table = place if smoke else CAT
    input_files = [CAT/'long_profiles.csv',OUT/'long_profiles/checks.json']
    pins = pin(input_files)
    allstars = {r['event_id']:r for r in records(input_files[0]) if r['mode']=='central'}
    tests = [(allstars[k],steps) for k in (keys or KEYS)]
    result,grid = [],[]
    with ProcessPoolExecutor(workers) as pool:
        for q in pool.map(check,tests):
            for k,h in q['inputs'].items():
                assert pins.setdefault(k,h)==h
            result.extend(q['summary'])
            grid.extend(q['grid'])
    f,g = table/'reselection.csv',place/'winners.csv.gz'
    write(f,result)
    write(g,grid)
    dump(place/'checks.json',dict(inputs=pins,rows=len(result),grid=len(grid),steps=steps,
                                  table=sha(f),winners=sha(g)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--steps',type=int,default=STEPS)
    cli.add_argument('keys',nargs='*')
    run(**vars(cli.parse_args()))
