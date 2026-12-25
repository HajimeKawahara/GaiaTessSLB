"""Independent visits for the short single on the unresolved TIC 293339885 pair.

Work with each sector's target-response projection and an unchanged
photometric duration. Preserve the exact clock and test shifts on a common
grid. The discovery visit is used only as an amplitude and timing reference.
These are conditional checks selected after inspecting the single.
"""
import argparse
import warnings

import numpy as np

from scripts.pixels.tic52869343 import contrast
from scripts.search.selection3_review import clean
from . import ROOT, load, dump, sha
from .extension_singles import configure

TIC = '293339885'
COMPANION = '2743862985448756608'
HALF = .75
N_PERIOD = 481
N_EPOCH = 9
TRIALS = {42: (-1, 0), 70: (55, 56)}


def spatial(a, ids):
    """Noise-weighted similarity after projecting out the spatial nuisances."""
    profile = np.vstack([a.model(a.xyz[i]) for i in ids])
    matrix = profile@a.proj['prf'].T
    matrix /= np.linalg.norm(matrix,axis=1)[:,None]
    correlation = float(matrix[0]@matrix[1])
    return dict(shift_pix=np.linalg.norm(a.xyz[ids[1]]-a.xy), similarity=correlation,
                error_multiplier=(1.-correlation**2)**(-.5))


def shifted(a, ctrl, tc, width):
    """Variable statistical weight accounts for gaps and detrending loss."""
    from .repeat_images import regression
    profile, _ = contrast(a.times,tc,a.cad,width,HALF)
    if profile is None:
        return np.nan, np.nan
    amp = regression(profile,a.flux,a.components)
    if amp is None:
        return np.nan, np.nan
    fitted, power = amp[1]
    return fitted-ctrl['bias'][1]/power, ctrl['scale'][1]/power


def recover(ctrl, power, signal):
    """Conditional recovery with the same noise draws and fixed regressors.

    At a given information, inserting a pulse of this exact shape shifts
    the response by its amplitude. A target-PRF injection leaves orthogonal
    components unchanged. Use the scatter in projected off-phase windows.
    """
    residual = ctrl['values'][:,1]-ctrl['bias'][1]
    significance = (residual+power*signal)/ctrl['scale'][1]
    return float(np.mean(significance>=5.))


def series(a, ctrl, tc, width):
    from .repeat_images import regression
    profile, _ = contrast(a.times,tc,a.cad,width,HALF)
    amp, power = regression(profile,a.flux,a.components)[1]
    design = np.column_stack((profile.base,a.components[profile.sl,:4]))
    y = a.flux[profile.sl]
    trend = design@np.linalg.lstsq(design,y-amp*profile.h,rcond=1.e-10)[0]
    corrected = y-trend-ctrl['bias'][1]/power*profile.h
    return [dict(days=t,ppm=f,h=v,stable=m) for t,f,v,m in
            zip(profile.dt,corrected,profile.h,a.stable[profile.sl],strict=True) if abs(t)<.10]


def scan(rows, epochs, periods, nominal):
    """Use only the other visits. Do not combine maxima at different periods."""
    ordered = sorted(rows)
    amp, err = np.stack([rows[k] for k in ordered],axis=0).transpose(3,0,1,2)
    assert np.all(np.isfinite(amp)) and np.all(np.isfinite(err)) and np.min(err)>0.
    ivar = err**(-2)
    mean = np.sum(amp*ivar,axis=0)/np.sum(ivar,axis=0)
    sigma = np.sum(ivar,axis=0)**(-.5)
    cost = np.sum(((amp-nominal)/err)**2,axis=0)
    best = np.unravel_index(np.argmax(mean/sigma),mean.shape)
    tests = []
    for i,e in enumerate(epochs):
        for j,p in enumerate(periods):
            r = dict(epoch_btjd=e, period_days=p, other_ppm=mean[i,j],other_error=sigma[i,j],
                     other_snr=mean[i,j]/sigma[i,j], cost_vs_detection=cost[i,j])
            for k,cycle in enumerate(ordered):
                prefix = 'cycle_'+str(cycle)
                r[prefix+'_ppm'] = amp[k,i,j]
                r[prefix+'_error'] = err[k,i,j]
            tests.append(r)
    return tests,dict(grid=len(tests),max_other=mean[best]/sigma[best],
                      max_epoch=epochs[best[0]],max_period=periods[best[1]],
                      min_cost=np.min(cost), max_prior_snr=np.max(amp[0]/err[0]),
                      max_prior_ppm=np.max(amp[0]))


def run(smoke,preview):
    assert smoke or not preview
    configure('faint')
    from . import prf, repeat_images as rep, OUT, CAT
    from .epoch_checks import pin, lightcurves
    from .roster import records
    from .catalog import write
    from .single_images import inputs
    dest = OUT/('smoke/short_single' if smoke else 'short_single')
    dest.mkdir(exist_ok=True,parents=True)
    table = dest if smoke else CAT
    path = OUT/'smoke/extension_singles' if preview else CAT
    pins, files = {}, {}
    def one(file):
        pin(pins,file)
        result, = [r for r in records(file) if r['tic_id']==TIC]
        return result
    record = one(path/'single_epochs.csv')
    assert record['group']=='queue' and record['status']=='measured'
    sid, key = record['source_id'],record['event_id']
    star = next(r for r in records(CAT/'targets.csv') if r['source_id']==sid)
    pin(pins,CAT/'targets.csv')
    pair = next(r for r in records(OUT/'other_nss.csv') if r['source_id']==sid)
    pin(pins,OUT/'other_nss.csv')
    assert pair['paired_with']==COMPANION and pair['non_single_star']=='8'
    target, _, field, _ = inputs(record)
    pin(pins,target)
    pin(pins,field)
    pin(pins,field.with_suffix('.csv'),load(field)['sha256'])
    members = sorted(records(field.with_suffix('.csv')),key=lambda m:m['source_id']!=sid)
    i, = [i for i,r in enumerate(members) if r['source_id']==COMPANION]
    assert members[0]['source_id']==sid and i>0
    separation = float(members[i]['separation_deg'])*3600.
    c,p,w = [float(record[k]) for k in ['center_btjd','period_days','duration_days']]
    p_err = float(star['period_error_days'])
    amp = float(record['pc4_ppm'])
    small = amp-2.*float(record['pc4_error'])
    assert small>0. and p_err>0.
    periods = p+p_err*np.linspace(-3.,3.,N_PERIOD)
    epochs = c+np.linspace(-.25,.25,N_EPOCH)*w
    observed = lightcurves(sid,'faint',TIC,pins)
    assert {m['sector'] for m,_ in observed}==TRIALS.keys()
    grid,visits,display = {},[],[]
    for m,z in observed:
        s = m['sector']
        lo,hi = z['time'][0],z['time'][-1]
        cycles = range(int(np.ceil((lo-c)/p)),int(np.floor((hi-c)/p))+1)
        assert tuple(cycles)==TRIALS[s]
        cube = OUT/'imaging'/sid/f's{s:04d}.json'
        pin(pins,cube)
        meta = load(cube)
        assert meta['source_id']==sid and meta['sector']==s
        pin(pins,ROOT/meta['path'],meta['sha256'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',RuntimeWarning)
            a = prf.calibrate(cube,members,c,p,w)
        for msg in caught:
            if len(a.t) or str(msg.message) not in ('Mean of empty slice','invalid value encountered in scalar divide'):
                warnings.warn(str(msg.message),msg.category)
        pin(pins,ROOT/f'data/raw/prf/start_s0004_cam{a.cam}_ccd{a.ccd}.html')
        for k,h in a.cal['inputs'].items():
            pin(pins,ROOT/k,h)
        rep.prepare(a)
        ctrl = rep.background(a,c,p,w,HALF)
        match = spatial(a,[0,i])
        for n in cycles:
            tc = c+n*p
            meta = dict(tic_id=TIC,source_id=sid,event_id=key,sector=s,cycle=n,
                        period_days=p,center_btjd=tc,duration_days=w,companion=COMPANION,
                        distance_arcsec=separation,**match)
            v, _ = rep.one(a,meta,ctrl,w,HALF)
            assert v['status']=='measured'
            check, sigma = shifted(a,ctrl,tc,w)
            assert np.allclose((check,sigma),(v['pc4_ppm'],v['pc4_error']))
            v.update(cadence_days=a.cad, frames=len(a.times),stable_frames=int(sum(a.stable)))
            if n==0:
                assert np.isclose(amp,v['pc4_ppm'],rtol=1.e-7)
            else:
                v.update(recovered_at_peak=recover(ctrl,v['pc4_power_root'],amp),
                         recovered_lower=recover(ctrl,v['pc4_power_root'],small))
                q = np.array([[shifted(a,ctrl,e+n*period,w) for period in periods] for e in epochs])
                assert np.allclose(q[N_EPOCH//2,N_PERIOD//2],(check,sigma))
                grid[n] = q
            display.extend(dict(sector=s,cycle=n,**d) for d in series(a,ctrl,tc,w))
            visits.append(v)
            print(s,n,round(check,1),round(sigma,1),v.get('recovered_lower'),flush=True)
    trials, stats = scan(grid,epochs,periods,amp)
    fixed = trials[len(trials)//2]
    assert fixed['epoch_btjd']==c and fixed['period_days']==p
    stats.update(events=1,visits=len(visits),other=len(grid),points=len(display),
                 discovery_ppm=amp,lower=small,separation_arcsec=separation,
                 fixed_ppm=fixed['other_ppm'],fixed_error=fixed['other_error'],fixed_snr=fixed['other_snr'])
    for f,vals in [('short_single.csv',visits), ('short_clocks.csv.gz',trials),
                   ('short_profiles.csv',display)]:
        write(table/f,clean(vals))
        files[f] = sha(table/f)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=clean(stats)))
    print(clean(stats),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
