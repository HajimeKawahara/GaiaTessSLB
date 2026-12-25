"""Audit possible crossings outside the standard selection channels.

Use all remaining rows in the original query without an astrometric
two-body solution. Also audit the old bright WD geometry that was outside
the log g cut. Select on the catalog alone, before measuring light curves.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,load,dump,sha
from .bright_boundary import AREA,ARCH
from .epoch_checks import pin
from .roster import records
from .catalog import write
from . import prepare,orbits
from .prior import LEDGERS,baseline


def archive(pins,partial):
    parent = OUT/'parent.csv'
    pin(pins,parent,load(OUT/'selection.json')['parent_sha256'])
    files = [OUT/'selection.json',OUT/'archive.json',CAT/'targets.csv',CAT/'faint/targets.csv']
    for path in files:
        pin(pins,path)
    excluded = {r['source_id'] for f in files[2:] for r in records(f)}
    assert len(excluded)==74240
    pending = {r['source_id']:dict(row_index=int(r['row_index']),reason=r['outcome'])
               for r in records(parent) if r['nss_astro']=='False' and r['source_id'] not in excluded}
    paths = [(OUT/'archive'/(k+'.csv'),h) for k,h in load(OUT/'archive.json')['responses'].items()]
    if not partial:
        path = AREA/'bright.json'
        pin(pins,path)
        info = load(path)
        bright = AREA/'bright.csv'
        pin(pins,bright,info['table'])
        low_g = {q['source_id']:dict(row_index=int(q['row_index']),reason='bright_gravity')
                 for q in records(bright) if q['source_id'] not in excluded}
        assert pending.keys().isdisjoint(low_g)
        pending.update(low_g)
        paths += [(ARCH/k,h) for k,h in info['responses'].items()]
    groups = defaultdict(list)
    for f,h in paths:
        pin(pins,f,h)
        for row in records(f):
            if row['source_id'] in pending:
                groups[row['source_id']].append(row)
    assert groups.keys()==pending.keys()
    return pending,groups


def task(item):
    sid,base,flags,prior,star = item
    r = prepare.TABLE[base['row_index']]
    assert str(r['source_id'])==sid
    f = int(r['flag_bits'])
    g = float(r['phot_g_mean_mag'])
    p = float(r['period_days'])*orbits.TCB_RATE
    m,R = [float(star[k] or 0) for k in ('mass_flame','radius_flame')]
    recover = base['reason']=='bright_gravity'
    a = dict(base,**flags,**prior,source_id=sid,g_mag=g,period_days=p,flag_bits=f,
             inclination_deg=float(r['inclination_deg']),sigma_deg=float(r['sigma_inclination_deg']),
             primary_mass_msun=m or None,primary_radius_rsun=R or None,chosen=False)
    if recover:
        if not (.3<m<3 and .2<R<3):
            return dict(a,outcome='wd_stellar_bounds')
    elif not (.3<m<30 and .2<R<20):
        return dict(a,outcome='no_stellar_scale')
    mass = prepare.mass(float(r['mass_function_msun']),m)
    a.update(m2_dark=mass)
    if mass>200:
        return dict(a,outcome='extreme_mass')
    try:
        z = orbits.sample(r,star)
    except ValueError as ex:
        if 'Insufficient physical draws' not in str(ex):
            raise
        return dict(a,outcome='insufficient_draws')
    good = z['usable']
    a.update(wd_draws=sum(z['usable_wd']),massive_draws=sum(z['usable_nsbh']),
             physical_draws=len(good),positive=good.sum(),fraction=good.mean())
    if not good.any():
        return clean(dict(a,outcome='no_crossing'))
    w,amplitude = np.median(z['duration'][good]),np.median(z['amplitude'][good])
    snr = amplitude/(.0004*10**(.2*(g-10.5)))*np.sqrt(w*48*max(1.,50/p))
    original = .5<m<2.5 and .4<R<3.
    # Retain a favorable white-dwarf draw throughout the low-gravity
    # boundary where the historic primary limits pass. Elsewhere require
    # a clean catalog solution and either a detectable amplitude or >=1%
    # positive crossings. Apply no new TESS selection on flux or coverage.
    if recover:
        chosen = bool(a['wd_draws'] and (original or not flags['nss_astro']))
        tag = 'bright_wd' if original else 'bright_wd_relaxed'
    else:
        assert not flags['nss_astro']
        chosen = bool(not f and (snr>=3 or a['fraction']>=.01))
        tag = 'outside_channel'
    a.update(outcome=tag if chosen else 'screen',chosen=chosen,width=w,amplitude_ppm=amplitude*1.e6,
             nominal_snr=snr)
    return clean(a)


def run(smoke,partial,workers):
    assert smoke or not partial
    dest = AREA/'smoke' if smoke else AREA
    dest.mkdir(exist_ok=True,parents=True)
    pins = {}
    pending,groups = archive(pins,partial)
    for k in LEDGERS:
        pin(pins,ROOT/k)
    old = baseline()
    tasks = []
    for sid,base in pending.items():
        rows = groups[sid]
        assert all(q['ref_epoch']=='2017.5' and q['mass_flame']==rows[0]['mass_flame'] and
                   q['radius_flame']==rows[0]['radius_flame'] for q in rows)
        history = old.get(int(sid),dict(prior=0,prior_searched=0,prior_tic='',prior_period_days=None))
        tasks.append((sid,base,prepare.nss(rows),history,rows[0]))
    print('Rows',len(tasks),flush=True)
    with ProcessPoolExecutor(workers,initializer=prepare.initialize) as pool:
        rows = list(pool.map(task,tasks,chunksize=24))
    assert set(pending)=={r['source_id'] for r in rows}
    chosen = [r for r in rows if r['chosen']]
    stats = dict(evaluated=len(rows),outcomes=Counter(r['outcome'] for r in rows),
                 kinds=Counter(r['reason'] for r in rows),
                 selected=len(chosen),prior=Counter(str(r['prior']) for r in chosen),
                 nss=Counter(r['nss_class'] for r in chosen))
    print(stats,flush=True)
    path = dest/'boundaries.csv'
    write(path,rows)
    dump(dest/'boundaries.json',dict(inputs=pins,summary=stats,table=sha(path)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--partial',action='store_true')
    run(**vars(cli.parse_args()))
