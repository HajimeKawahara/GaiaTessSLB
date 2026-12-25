"""A cadence-aware repeat test for TIC 101774986.

The 30-minute observations in S10 have too few in-pulse frame centers
for the blind image test. Here allow a partially sampled pulse with
strong exposure-averaged coverage, retain the same threshold in controls,
and keep the simultaneous moving source separate. No period search.
"""
import argparse
import math
from types import SimpleNamespace

import numpy as np
from scripts.pixels.tic52869343 import mad, pulse
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import ROOT, dump, load, sha
from .extension_singles import configure

TARGET = '6193036111447842304'
NEIGHBOR = '6193036115743609472'
EXPECTED = {10:(0,1),37:(46,47),64:(92,93)}
MAXIMUM = 93
HALF = .75


def fit(t, center, cad, width, half=HALF):
    """Require at least 85% of the integral and a baseline on both sides."""
    lo,hi = np.searchsorted(t,[center-half,center+half])
    sl = slice(lo,hi)
    d = t[sl]-center
    h = pulse(d,width,cad)
    norm = 0.4+0.15*math.pi
    coverage = h.sum()*cad/(norm*width)
    count = np.count_nonzero(abs(d)<width/2)
    support = np.count_nonzero(h>.02)
    if min(np.count_nonzero(sign*d>width/2) for sign in [-1,1])<max(6,.20/cad):
        return None
    if not (.85<=coverage<=1.15) or support<2:
        return None
    base = np.vander(d/half,3,increasing=True)
    u = h-base@np.linalg.lstsq(base,h,rcond=None)[0]
    if u@u<.2:
        return None
    return SimpleNamespace(sl=sl,h=h,dt=d,w=u/(u@u),base=base,
                           n=count,support=support,coverage=coverage)


def reference(a, c, p, width):
    from . import prf
    from .repeat_images import regression
    controls = []
    for t in np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,width/5)):
        if abs(prf.offset(t,c,p/2)) < min(.20*p,HALF+width/2):
            continue
        m = fit(a.times,t,a.cad,width)
        if m is not None:
            q = regression(m,a.flux,a.components)
            if q is not None:
                controls.append(q[:,0]*q[:,1])
    assert len(controls)>=25
    a0 = np.asarray(controls)
    return np.median(a0,axis=0),np.array([mad(v) for v in a0.T]),a0


def visit(a, c, p, n, width, mode, ctrl):
    from .repeat_images import regression
    center = c+p*n
    m = fit(a.times,center,a.cad,width)
    row = dict(tic_id='101774986',source_id=TARGET,sector=a.s,cycle=n,center_btjd=center,
               contaminated=n==MAXIMUM,cadence_min=1440*a.cad,scale=mode,duration_days=width)
    if m is None:
        return dict(row,status='insufficient sampling'),[]
    values = regression(m,a.flux,a.components)
    assert values is not None
    zero,noise,controls = ctrl
    row.update(status='measured',core=m.n,illuminated=m.support,coverage=m.coverage,
               controls=len(controls),stable_core=sum(a.stable[m.sl]&(abs(m.dt)<width/2)))
    for j,key in enumerate(('native','pc4','pc8')):
        y,k = values[j]
        row[key+'_height'] = y
        row[key+'_ppm'] = y-zero[j]/k
        row[key+'_error'] = noise[j]/k
        row[key+'_snr'] = row[key+'_ppm']/row[key+'_error']
        row[key+'_ge'] = sum(controls[:,j]>=y*k)
    z = np.column_stack((m.base,a.components[m.sl,:4]))
    b = np.linalg.lstsq(z,a.flux[m.sl]-values[1,0]*m.h,rcond=1.e-10)[0]
    flux = a.flux[m.sl]-z@b
    curve = [dict(sector=a.s,cycle=n,scale=mode,hours=dt*24,ppm=y,h=h)
             for dt,y,h in zip(m.dt,flux,m.h,strict=True) if abs(dt)<.21]
    return row,curve


def combine(rows):
    totals = []
    for mode in ('periodic','isolated'):
        for label in ('native','pc4','pc8'):
            for name in ('original','original_without_peak','early','all','without_peak'):
                use = [r for r in rows if r['scale']==mode and r['status']=='measured' and
                       ('without_peak' not in name or r['cycle']!=MAXIMUM) and
                       (not name.startswith('original') or r['sector']!=10) and
                       (name!='early' or r['sector']==10)]
                values = [dict(amplitude_ppm=r[label+'_ppm'],error_ppm=r[label+'_error'],
                               cycle=r['cycle'],sector=r['sector']) for r in use]
                q = summary(values)
                rec = dict(scale=mode,method=label,subset=name,**q)
                if name=='without_peak':
                    [peak] = [r for r in rows if r['scale']==mode and r['cycle']==MAXIMUM]
                    rec['peak_ppm'] = peak[label+'_ppm']
                    rec['peak_error'] = peak[label+'_error']
                    rec['difference_snr'] = (rec['ppm']-rec['peak_ppm'])/np.hypot(rec['err'],rec['peak_error'])
                totals.append(rec)
    return totals


PERIOD_STEPS = 1201
SHIFTS = 4095
SEED = 241224


def score_curve(a, centers, width, ctrl):
    from .repeat_images import regression
    zero,scale,_ = ctrl
    values = np.full((2,len(centers)),np.nan)
    for j,t in enumerate(centers):
        m = fit(a.times,t,a.cad,width)
        if m is not None:
            fitted = regression(m,a.flux,a.components)
            if fitted is not None:
                y,k = fitted[1]
                value,err = y-zero[1]/k,scale[1]/k
                values[:,j] = value/err**2,1./err**2
    return values


def snr(pair):
    return pair[0]/np.sqrt(pair[1])


def scan(values, periods, fixed, exact):
    """Conditional on the last peak. Slide the period functions, by sector.

    Keep the two responses in each sector together and preserve their
    coverage, correlated scores and weights. This is a sensitivity check
    after selection. Translations of these functions are not independent
    draws from a physical null distribution.
    """
    a,b,d = [values[i] for i in EXPECTED]
    z = snr(a+b+d)
    z_late = snr(b+d)
    assert np.isclose(z[-1], exact,atol=1e-6)
    assert periods[-1]==fixed
    hi = int(np.nanargmax(z[:-1]))
    late = int(np.nanargmax(z_late[:-1]))
    all_rows = [dict(period_days=p,selected_period=j==len(periods)-1,s10=snr(a)[j],
                     s37=snr(b)[j],s64=snr(d)[j],late=z_late[j],combined=z[j])
                for j,p in enumerate(periods)]
    x,y,r = a[:,:-1],b[:,:-1],d[:,:-1]
    rng = np.random.default_rng(SEED)
    count = len(periods)-1
    sims = []
    for i,j in rng.integers(0,count,size=(SHIFTS,2)):
        shifted = np.roll(x,i,axis=1)+np.roll(y,j,axis=1)+r
        u = snr(shifted)
        sims.append(dict(s10=int(i),s37=int(j),valid=int(np.isfinite(u).sum()),best=np.nanmax(u)))
    peaks = np.array([r['best'] for r in sims])
    assert np.isfinite(peaks).all()
    stats = dict(points=count,valid=int(np.isfinite(z[:-1]).sum()),fixed=exact,max_snr=z[hi],
                 max_period=periods[hi],later_max=z_late[late],later_period=periods[late],
                 early_at_later=snr(a)[late],trials=len(sims),above_fixed=sum(peaks>=exact),
                 above_max=sum(peaks>=z[hi]),median=np.median(peaks),q95=np.quantile(peaks,.95),
                 seed=SEED)
    return all_rows,sims,stats


def run(smoke, preview):
    assert smoke or not preview
    configure('faint')
    from . import OUT,CAT,prf
    from .image_visits import find
    from .epoch_checks import pin
    from .catalog import write
    from .roster import records
    from .overview import rows
    from .repeat_images import prepare
    from .short_single import spatial
    inputs,files = {},{}
    root = OUT/'smoke/catalog' if preview else CAT
    dest = OUT/('smoke/six_visits' if smoke else 'six_visits')
    dest.mkdir(exist_ok=True,parents=True)
    out = dest if smoke else CAT
    for f in [root/'repeated.csv',root/'events.csv.gz',root/'image_visits.csv.gz',OUT/f'ledger/targets/{TARGET}.json']:
        pin(inputs,f)
    [e] = [r for r in records(root/'repeated.csv') if r['source_id']==TARGET]
    [single] = [r for r in rows(root/'events.csv.gz') if r['source_id']==TARGET and r['kind']=='single']
    original = {int(r['cycle']):r for r in rows(root/'image_visits.csv.gz') if r['event_id']==e['event_id']}
    assert set(original)=={46,47,92,93} and max(original,key=lambda n:float(original[n]['pc4_snr']))==MAXIMUM
    c,p,w = [float(e[k]) for k in ('center_btjd','period_days','fit_duration_days')]
    assert e['tic_id']==single['tic_id']=='101774986'
    assert abs(float(single['center_btjd'])-(c+MAXIMUM*p))<w/2
    dims = dict(periodic=w,isolated=float(single['duration_days']))
    ledger = load(OUT/f'ledger/targets/{TARGET}.json')
    present = {s['sector']:tuple(range(int(np.ceil((s['first_btjd']-c)/p)),
               int(np.floor((s['last_btjd']-c)/p))+1)) for s in ledger['sectors'] if s['usable']}
    assert present==EXPECTED
    field = find(TARGET,'field.json')
    pin(inputs,field)
    f = field.with_suffix('.csv')
    pin(inputs,f,load(field)['sha256'])
    stars = sorted(records(f),key=lambda r:r['source_id']!=TARGET)
    neighbor = next(i for i,r in enumerate(stars) if r['source_id']==NEIGHBOR)
    checks,curves,cal = [],[],{}
    pivot = c+MAXIMUM*p
    gaia,sigma = float(e['gaia_period_days']),float(e['period_error_days'])
    assert abs(p-gaia)<3*sigma
    periods = np.r_[gaia+sigma*np.linspace(-3.,3.,PERIOD_STEPS),p]
    scores = {s:np.zeros((2,len(periods))) for s in present}
    for sector,numbers in EXPECTED.items():
        cube = find(TARGET,f's{sector:04d}.json')
        pin(inputs,cube)
        a = prf.calibrate(cube,stars,c,p,w)
        prepare(a)
        for file,h in a.cal['inputs'].items():
            pin(inputs,ROOT/file,h)
        pin(inputs,ROOT/f'data/raw/prf/start_s0004_cam{a.cam}_ccd{a.ccd}.html')
        cal[str(sector)] = dict(reference_eps=a.level,**spatial(a,[0,neighbor]))
        for mode,width in dims.items():
            ctrl = reference(a,c,p,width)
            for n in numbers:
                r,profile = visit(a,c,p,n,width,mode,ctrl)
                if mode=='periodic' and n in original:
                    assert abs(r['center_btjd']-float(original[n]['center_btjd']))<1e-7
                    assert r['status']==original[n]['status']=='measured'
                    assert np.isclose(r['pc4_height'],float(original[n]['pc4_height']),atol=.01,rtol=1.e-5)
                if mode=='periodic' and n!=MAXIMUM:
                    scores[sector] += score_curve(a,pivot+(n-MAXIMUM)*periods,width,ctrl)
                checks.append(r)
                curves.extend(profile)
    totals = combine(checks)
    [z] = [r['snr'] for r in totals if (r['scale'],r['method'],r['subset'])==('periodic','pc4','without_peak')]
    grid,tests,d = scan(scores,periods,p,z)
    print('Period scan',d,flush=True)
    for name,data in [('six_visits.csv',checks),('six_profiles.csv',curves),('six_contrasts.csv',totals),
                      ('six_periods.csv',grid),('six_scrambles.csv.gz',tests)]:
        write(out/name,clean(data))
        files[name] = sha(out/name)
    stats = dict(tic_id=e['tic_id'],source_id=TARGET,event_id=e['event_id'],peak_id=single['event_id'],
                 period=p,center=c,durations=dims,grid=d,detected_cycle=MAXIMUM,sectors=len(present),
                 positions=cal,separation_arcsec=float(stars[neighbor]['separation_deg'])*3600.,
                 neighbor_rp=float(stars[neighbor]['phot_rp_mean_mag']),target_rp=float(stars[0]['phot_rp_mean_mag']),
                 visits=sum(r['scale']=='periodic' and r['status']=='measured' for r in checks))
    dump(dest/'checks.json',clean(dict(inputs=inputs,files=files,summary=stats)))
    for r in checks:
        print(r['scale'],r['cycle'],*[round(r.get(k,0.),3) for k in ('coverage','pc4_ppm','pc4_error','pc4_snr')])
    for r in totals:
        if r['method']=='pc4':
            print(r['scale'],r['subset'],r['cycles'],*[round(r.get(k,0.),3) for k in ('ppm','err','snr','other_snr','difference_snr')])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
