"""Selection 6. Cross-match by source and screen both foreground branches."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse
import csv

import numpy as np
from astropy.io import fits

from scripts.search.selection3_review import clean, write_table
from scripts.search.selection4_parent import ASTRO
from . import ROOT, BATCH, OUT, FITS, SAMPLES, CONTROL, dump, load, sha
from .fetch import ARC, parent, QUERY
from .orbits import DRAWS, ORDER, TCB_RATE, sample
from .prior import baseline, LEDGERS


def nss(rows):
    """Separate DR4 two-body, acceleration and multiple entries from the historical ledgers."""
    types = {row[k] for row in rows for k in ('solution_type', 'supp_type') if row[k]}
    accel = any(row[k] for row in rows for k in ('acc_type','acc_supp_type'))
    multiple = any(row[k] for row in rows for k in ('multiple_type','multiple_supp_type'))
    astro = bool(types & ASTRO)
    if astro:
        state = 'astrometric'
    elif multiple:
        state = 'multiple'
    elif accel:
        state = 'acceleration'
    elif types:
        state = 'other_two_body'
    else:
        state = 'none'
    return dict(nss_class=state,nss_two_body='|'.join(sorted(types)),nss_astro=astro,
                nss_acceleration=accel,nss_multiple=multiple,
                other_types='|'.join(sorted(t for t in types if 'Eclipsing' in t)))


def records(d, ids, past):
    """Identify eligible channels before sampling the uncertainty in geometry."""
    info = load(OUT/"archive.json")
    assert info['query']==QUERY and sha(OUT/'rows.npy')==info['row_index_sha256']
    selected = np.load(OUT/'rows.npy')
    assert np.array_equal(selected,np.flatnonzero(parent(d)))
    indices = {int(ids[i]):int(i) for i in selected}
    for group,digest in info['responses'].items():
        path = ARC/(group+'.csv')
        assert sha(path)==digest
        grouped = defaultdict(list)
        with path.open() as stream:
            for row in csv.DictReader(stream):
                grouped[int(row['source_id'])].append(row)
        for sid,rows in grouped.items():
            index = indices.pop(sid)
            star = rows[0]
            assert all(x['ref_epoch']=='2017.5' and all(x[key]==star[key] for key in
                       ['mass_flame','radius_flame']) for x in rows)
            s = d.view(np.recarray)[index]
            meta = dict(source_id=str(sid),row_index=index,**nss(rows))
            meta.update(past.get(sid,dict(prior=0,prior_searched=0,prior_tic='',prior_period_days=None)))
            meta.update(g_mag=float(s['phot_g_mean_mag']),period_days=float(s['period_days'])*TCB_RATE,
                        flag_bits=int(s['flag_bits']),inclination_deg=float(s['inclination_deg']),
                        inclination_error_deg=float(s['sigma_inclination_deg']))
            yield meta,star
    assert not indices


def mass(f, m):
    # The positive root is unique. Start at a strict upper bound.
    x = f + 2*m
    for _ in range(32):
        y = x - (x**3-f*(m+x)**2)/(3*x*x-2*f*(m+x))
        if abs(x-y)<1e-10*x:
            break
        x = y
    return y


def initialize():
    global TABLE
    hdus = fits.open(FITS, memmap=True)
    assert tuple(hdus[1].header[f'CORRP{i:02d}'] for i in range(12))==ORDER
    # Use numeric fields only. Skip expensive conversion of unrelated FITS strings.
    TABLE = hdus[1].data.view(np.recarray)


def select(data):
    base,star = data
    sid = base['source_id']
    s = TABLE[base['row_index']]
    assert sid==str(s['source_id'])
    def reject(reason):
        return dict(base,outcome=reason),None
    p = float(s['period_days'])
    g = base['g_mag']
    f = float(s['mass_function_msun'])
    i = abs(base['inclination_deg']-90)
    err = base['inclination_error_deg']
    edge = i < 10 and err < 5
    # Missing a two-body astrometric orbit: keep the near-edge-on systems
    # even when the mass or positive-transit proxy is uninformative.
    supplement = (not base['nss_astro'] and g<14 and p<=1000 and
                  (edge or (i<10 and (p<50 or i<=3*err))))
    ap = bool(star['mass_flame'] and star['radius_flame'])
    valid_ap = ap and .3<float(star['mass_flame'])<30 and .2<float(star['radius_flame'])<20
    if not valid_ap:
        if not supplement:
            return reject('stellar_bounds' if ap else 'missing_flame')
        # This scale chooses a filter width. It is never an inferred stellar parameter.
        star = dict(mass_flame=1.,radius_flame=1.)
    m = float(star['mass_flame'])
    r = float(star['radius_flame'])
    base.update(primary_scale='FLAME' if valid_ap else 'solar_filter_only')
    m2 = mass(f,m)
    base.update(m2_dark=m2,primary_mass_msun=m,primary_radius_rsun=r)
    strong = s['parallax_over_error']>10 and s['a0_over_error']>10
    wd = valid_ap and 50<=p<=1000 and edge and m<3 and r<3
    point = valid_ap and strong and m2 >= .8
    short = valid_ap and p < 50 and edge
    if g<14:
        loose = valid_ap and p<50 and i<10 and err<10 and not edge and m2>=.45
        if not (wd or point or short or loose or supplement):
            return reject('channel')
    else:
        loose = False
        if not (short or wd or point):
            return reject('channel')
    # No dark-mass classification far outside the grid. Keep bright edge-on controls.
    if m2 > 200 and not (wd or (short and g<14) or supplement):
        return reject('extreme_mass')
    z = sample(s,star)
    good = z['usable']
    n_wd = np.count_nonzero(z['usable_wd'])
    n_point = np.count_nonzero(z['usable_nsbh'])
    base.update(white_draws=int(n_wd),massive_draws=int(n_point))
    geom = z['detached'] & (z['impact']<1)
    ordinary = bool((wd and n_wd) or (point and n_point) or short or (loose and geom.any()))
    if not (ordinary or supplement):
        return reject('draw_screen')
    fallback = not good.any() or not valid_ap
    if not valid_ap:
        z['usable'][:] = False
        z['usable_wd'][:] = False
        z['usable_nsbh'][:] = False
        base.update(white_draws=0,massive_draws=0,m2_dark=None,
                    primary_mass_msun=None,primary_radius_rsun=None)
    if not fallback:
        width = np.median(z['duration'][good])
        amp = np.median(z['amplitude'][good])
    else:
        width = np.median(z['duration_central'][z['detached']] if z['detached'].any()
                          else z['duration_central'])
        amp = 0.
    # With pathological photocentre masses a dynamical width can be far
    # below one exposure. Use a stellar-scale filter for that diagnostic.
    if fallback and m2>200:
        width = p/np.pi * r*.00465046726/((m+1.2)*(p/365.25)**2)**(1/3)
    prob = good.mean()
    noise = .0004*10**(.2*(g-10.5))
    snr = amp/noise*np.sqrt(width*48*max(1,50/p))
    base.update(rough_repeated_snr=snr,transit_positive_fraction=prob)
    assert width > 0 and np.isfinite(snr)
    channel = 'short' if short or loose else 'wd' if (wd and n_wd) else 'massive'
    # Out-of-range extension. Keep unflagged short-period and high expected signal
    # targets. Accept flagged bright short-period orbits as diagnostics, too.
    if g >= 14:
        if not (base['flag_bits']==0 and
                ((p<50 and g<16.5) or (snr>=3 and prob>=.01 and i<=3))):
            return reject('faint_screen')
        channel = 'faint_'+channel
    elif not ordinary:
        channel = 'no_astro'
    elif loose and not edge and not (point and n_point):
        channel = 'short_wide'
    score = float(prob*min(1,50/p)*min(1,(snr/8)**2))
    path = SAMPLES/(sid+'.npz')
    np.savez(path,**z)
    target = dict(base,ra=float(s['ra']),dec=float(s['dec']),mode='OpenOrbit',
                  catalogue='OpenOrbit v2.4',solution_type='Orbital',channel=channel,
                  period_error_days=float(s['sigma_period_days'])*TCB_RATE,
                  eccentricity=float(s['eccentricity']),primary_logg=float(s['logg']),
                  parallax_snr=float(s['parallax_over_error']),a0_snr=float(s['a0_over_error']),
                  mass_function_msun=f, m2_min_msun='',lens_hypothesis='WD or massive dark lens',
                  physical_draw_fraction=len(good)/(DRAWS*2),gaia_geometry_fraction=geom.mean(),
                  duration_fallback=fallback,duration_days=width,pulse_ppm=amp*1e6,
                  preliminary_score=score,orbit_key=sid,orbit_sample_path=str(path.relative_to(ROOT)),
                  sample_sha256=sha(path),control_tic=CONTROL.get(int(sid),''))
    return dict(base,outcome=channel),clean(target)


def run(workers):
    assert not (OUT/'run_manifest.json').exists()
    SAMPLES.mkdir(parents=True,exist_ok=True)
    with fits.open(FITS,memmap=True) as h:
        d = h[1].data
        ids = d['source_id'].astype(np.int64)
        history = baseline()
        common = []
        by_id = {k:n for n,k in enumerate(ids) if int(k) in history}
        for sid in sorted(by_id):
            x = d.view(np.recarray)[by_id[sid]]
            old = history[sid]
            period = float(x['period_days'])*TCB_RATE
            common.append(dict(source_id=str(sid),**old,period_days=period,
                               relative_change=period/old['prior_period_days']-1,
                               flag_bits=int(x['flag_bits'])))
        assert len(common)==40313
        write_table(OUT/'prior_overlap.csv',common)
        tasks = list(records(d,ids,history))
    parent_rows = []
    selected = []
    with ProcessPoolExecutor(workers,initializer=initialize) as pool:
        for k,(record,target) in enumerate(pool.map(select,tasks,chunksize=96),1):
            parent_rows.append(record)
            if target:
                selected.append(target)
            if k%10000==0:
                print('rank',k,len(selected),sum(not r['prior'] for r in selected),flush=True)
    assert len(parent_rows)==len({r['source_id'] for r in parent_rows})==load(OUT/'archive.json')['tap_sources']
    assert len(selected)==len({r['source_id'] for r in selected})
    assert set(CONTROL) <= {int(r['source_id']) for r in selected}
    parent_rows.sort(key=lambda r:int(r['source_id']))
    selected.sort(key=lambda r:(not bool(r['control_tic']),r['period_days']>=50,
                               -r['preliminary_score'],int(r['source_id'])))
    write_table(OUT/'parent.csv',parent_rows)
    write_table(OUT/'targets.csv',selected)
    def tally(rows):
        return dict(total=len(rows),prior=Counter(r['prior'] for r in rows),
                    nss=Counter(r['nss_class'] for r in rows),channels=Counter(r['channel'] for r in rows),
                    flagged=sum(r['flag_bits']!=0 for r in rows),
                    short=sum(r['period_days']<50 for r in rows),
                    faint=sum(r['g_mag']>=14 for r in rows))
    info = dict(batch=BATCH,targets=len(selected),targets_sha256=sha(OUT/'targets.csv'),
                selection=tally(selected),new=tally([r for r in selected if not r['prior']]),
                outcomes=Counter(r['outcome'] for r in parent_rows),draws=DRAWS,
                prior=Counter(v['prior'] for v in history.values()),
                prior_photometry=sum(x['prior_searched']>0 for x in history.values()),
                overlap=Counter(v['prior'] for v in common),
                overlap_searched=sum(x['prior_searched']>0 for x in common),
                ledgers={f:sha(ROOT/f) for f in LEDGERS},archive_sha256=sha(OUT/'archive.json'),
                parent_sha256=sha(OUT/'parent.csv'),prior_sha256=sha(OUT/'prior_overlap.csv'))
    dump(OUT/'selection.json',info)
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=12)
    run(cli.parse_args().workers)
