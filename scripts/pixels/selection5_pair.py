"""Focused diagnostics of TIC 260476144 and TIC 178968052, with fixed discovery windows.

Run from the repository root with python -m scripts.pixels.selection5_pair.
Use the existing survey products and cached public Gaia and TESS inputs.
No writes to the survey or to the adopted joint models.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.optimize import least_squares
from scripts.common.archive import ROOT, RAW
from scripts.pixels.tic52869343 import (SKY, catalog_positions, contrast, dump, get_prf,
                                      mad, obj, scene, sha, table)
from scripts.search import selection4_epoch as epochs

RUN = ROOT/'results/selection5_search_20261219'
EXTRA = RAW/'selection5_pair_20261220'
OUT = ROOT/'results/selection5_pair_20261220'
SIDS = {'260476144': '5482986934049276928', '178968052': '4893470340159951488'}
INPUTS = set()


def track(path):
    INPUTS.add(path)
    return path


def read_csv(path):
    with track(path).open() as f:
        return list(csv.DictReader(f))


def screen(tic):
    return obj(track(RUN/'screen/targets'/f'{SIDS[tic]}.json'))


def catalog(tic):
    name = 'pair_main_13_14' if tic == '260476144' else 'astro_main_13_14_s8_a'
    with track(RUN/'archive'/f'{name}.csv').open() as f:
        row, = [r for r in csv.DictReader(f) if r['source_id'] == SIDS[tic]]
    return row


def extract(a):
    """Reject displaced images and measure the target against plane and jitter terms."""
    q, _ = np.linalg.qr(np.column_stack([SKY, a.prf]))
    other = (a.y-a.ref)@(np.eye(81)-q@q.T)
    keep = np.linalg.norm(other, axis=1) <= .12*a.level*np.linalg.norm(a.prf)
    a.raw = a.t, a.y
    a.t, a.y = a.t[keep], a.y[keep]
    a.cal['masked'] = int(sum(~keep))
    a.units = 1.e6/a.level
    a.proj, a.op, a.lcs = {}, {}, {}
    for key, basis in [('plain', SKY), ('prf', np.column_stack([SKY, a.motion]))]:
        q, _ = np.linalg.qr(basis/a.noise[:, None])
        a.proj[key] = (np.eye(81)-q@q.T)/a.noise[None, :]
        design = np.column_stack([a.prf, basis])
        a.op[key] = np.linalg.pinv(design/a.noise[:, None])/a.noise[None, :]
        assert np.allclose(a.op[key]@design, np.eye(design.shape[1]))
        a.lcs[key] = (a.y-a.ref)@a.op[key][0]*a.units
    rad = np.linalg.norm(SKY[:, 1:]+4-a.xy, axis=1)
    bg = np.median(a.y[:, rad > 3], axis=1)
    for radius in (1.1, 1.6, 2.1):
        f = np.sum(a.y[:, rad < radius]-bg[:, None], axis=1)
        a.lcs[f'ap{radius}'] = (f/np.median(f)-1)*1.e6


def read_cutout(s, cycle=None):
    tic = '178968052' if cycle is None else '260476144'
    field = RAW/f'candidate_{tic}_pixel_neighbors.csv'
    rows = read_csv(field)
    assert rows[0]['source_id'] == SIDS[tic]
    if cycle is None:
        info = next((r for r in screen(tic)['singles'] if r['sector'] == s), None)
    else:
        info = screen(tic)['periodic']
        info['center_btjd'] += cycle*info['period_days']
    a = SimpleNamespace(s=s, event=info)
    root = RAW/'tesscut' if s == 108 else EXTRA
    ra = '69.548739' if cycle is None else '96.193639'
    path, = root.glob(f'tess-s{s:04d}-*{ra}_*_9x9_astrocut.fits')
    with fits.open(track(path)) as h:
        hdr = h[1].header
        a.cam, a.ccd, a.cad = hdr['CAMERA'], hdr['CCD'], hdr['TIMEDEL']
        assert hdr['SECTOR'] == s and hdr['TIMESYS'] == 'TDB'
        d = h[1].data
        g = (d['QUALITY'] == 0) & np.isfinite(d['TIME'])
        for key in ['FLUX', 'FLUX_ERR']:
            g &= np.isfinite(d[key]).all(axis=(1, 2))
        g &= (d['FLUX'] != 0).any(axis=(1, 2)) & (d['FLUX_ERR'] > 0).all(axis=(1, 2))
        a.t = d['TIME'][g].astype(float)
        a.ffi = d['FFI_FILE'][g].astype(str)
        a.y = d['FLUX'][g].astype(float).reshape(-1, 81)
        a.noise = np.median(d['FLUX_ERR'][g].astype(float), axis=0).ravel()
        a.wcs = WCS(h[2].header)
        col, row = hdr['1CRV4P'], hdr['2CRV4P']
    assert (np.diff(a.t) > 0).all()
    a.year = Time(2457000+np.median(a.t), format='jd', scale='tdb').jyear
    xy = catalog_positions(rows[:1], a.year, a.wcs)[0]
    prf, refs, _ = get_prf(a.cam, a.ccd, s, col+xy[0], row+xy[1])
    INPUTS.update(ROOT/r['path'] for r in refs)
    a.model = lambda z: prf.locate(*z, (9, 9)).ravel()
    if cycle is not None:
        p = info['period_days']
        reference = a.y[abs((a.t-info['center_btjd']+p/2) % p-p/2) > .75]
    else:
        reference = a.y if info is None else a.y[abs(a.t-info['center_btjd']) > 1.5]
    a.ref = np.median(reference, axis=0)
    scene(a, rows)
    extract(a)
    a.cal['nearest_other_gaia_arcsec'] = float(rows[1]['separation_deg'])*3600
    return a


def velocities(tic):
    folder = EXTRA/SIDS[tic]
    meta = obj(track(folder/'epoch_rv.request.json'))
    assert meta['complete'] and meta['sha256'] == sha(folder/'epoch_rv.csv')
    data = read_csv(folder/'epoch_rv.csv')
    assert len({r['transit_id'] for r in data}) == len(data) == meta['rows']
    assert all(r['source_id'] == SIDS[tic] for r in data)
    good = [r for r in data if r['rv_validity_flag'].lower() == 'true'
            and int(r['rv_invalid_reason']) == 0 and all(r[k] and np.isfinite(float(r[k]))
            for k in ('obs_time_rv', 'radial_velocity', 'radial_velocity_error'))
            and float(r['radial_velocity_error']) > 0]
    def column(k):
        return np.array([float(r[k] or 0) for r in good])
    t = Time(2455197.5, column('obs_time_rv'), format='jd', scale='tcb').tdb.jd-2457000
    return t, column('radial_velocity'), column('radial_velocity_error'), column('outlier_status')


def rv_short():
    tic = '260476144'
    sid = SIDS[tic]
    rec = dict(screen(tic)['periodic'], kind='periodic')
    source = catalog(tic)
    velocities(tic)
    # Use the same validation and +/- half-duration end constraints as the survey.
    # Stage the inputs privately to leave the active search and review untouched.
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        path = root/'followup'/sid
        path.mkdir(parents=True)
        (root/'screen/targets').mkdir(parents=True)
        for name in ('epoch_rv.csv', 'epoch_rv.request.json'):
            shutil.copyfile(EXTRA/sid/name, path/name)
        shutil.copyfile(RUN/'screen/targets'/f'{sid}.json', root/'screen/targets'/f'{sid}.json')
        old = epochs.OUT
        try:
            epochs.OUT = root
            epochs.test(source, rec)
        finally:
            epochs.OUT = old
        return obj(path/'rv_phase_check.json')


def rv_long():
    tic = '178968052'
    r = catalog(tic)
    t, y, sigma, flag = velocities(tic)
    p = float(r['period'])*epochs.TCB_RATE
    tp = Time(2451545.+(float(r['ref_epoch'])-2000)*365.25+float(r['t_periastron']),
              format='jd', scale='tcb').tdb.jd-2457000
    e, w = float(r['eccentricity']), np.deg2rad(float(r['arg_periastron']))
    tc = next(a['center_btjd'] for a in screen(tic)['singles'] if a['sector'] == 108)
    basis = epochs.rv([p, 1., e, w, tp, 0.], t)
    out = dict(period_days=p, periastron_btjd=tp, eccentricity=e, omega_rad=w,
               branch_event_minus_conjunction_days=[
                   (tc-tp-epochs.fore(p, e, om)+p/2) % p-p/2 for om in [w, w+np.pi]])
    for label, sel in [('valid', np.ones(len(y), bool)), ('status_zero', flag == 0)]:
        x = np.column_stack([basis[sel], np.ones(sum(sel))])/sigma[sel, None]
        b = y[sel]/sigma[sel]
        fit = np.linalg.lstsq(x, b, rcond=None)[0]
        cov = np.linalg.inv(x.T@x)
        chi = np.sum((b-x@fit)**2)
        out[label] = dict(n=sum(sel), signed_K_kms=fit[0], error_kms=np.sqrt(cov[0, 0]),
                          gamma_kms=fit[1], chi2=chi, delta_chi2_vs_constant=fit[0]**2/cov[0, 0])
    return out


def short_curves():
    products = {'TARS': [], 'QLP_SAP': [], 'QLP_corrected': []}
    for root in (RAW/'lightcurves', EXTRA/'qlp'):
        for path in sorted(root.glob('hlsp_*_tess_ffi_s*-0000000260476144_tess_v01_*lc.fits')):
            with fits.open(track(path)) as h:
                d = h[1].data
                t = d['TIME'].astype(float)
                s = int(path.name.split('_ffi_s')[1][:4])
                good = np.isfinite(t)
                if '_qlp_' in path.name:
                    assert h[0].header['TICID'] == 260476144
                    good &= d['QUALITY'] == 0
                    cols = {'QLP_SAP': 'SAP_FLUX', 'QLP_corrected':
                            'DET_FLUX' if 'DET_FLUX' in d.columns.names else 'KSPSAP_FLUX'}
                else:
                    assert '_tars_' in path.name
                    cols = {'TARS': 'FLUX'}
                for label, k in cols.items():
                    y = d[k].astype(float)
                    valid = good & np.isfinite(y)
                    ti = t[valid]
                    if len(ti) < 5:
                        continue
                    assert (np.diff(ti) > 0).all()
                    flux = 1.e6*(y[valid]/np.median(y[valid])-1)
                    products[label].append(SimpleNamespace(
                        t=ti, y=flux, s=s, cad=np.median(np.diff(ti)), noise=mad(np.diff(flux))/np.sqrt(2)))
    for series in products.values():
        series.sort(key=lambda a: a.s)
        assert len(set(a.s for a in series)) == len(series)
    return products


def stack(series, zero, period, width, half=.75, order=2, box=False, profile=False):
    """Fixed phase, no refitting of width or epoch. One slope/curvature per transit."""
    fits_by_cycle = {}
    for a in series:
        for k in range(int(np.ceil((a.t[0]-zero)/period)), int(np.floor((a.t[-1]-zero)/period))+1):
            tc = zero+k*period
            m, _ = contrast(a.t, tc, a.cad, width, half, order, box)
            if m is None:
                continue
            y = a.y[m.sl]
            amp = m.w@y
            row = dict(cycle=k, sector=a.s, center_btjd=tc, peak_ppm=amp, white_ppm=m.norm*a.noise)
            if profile:
                trend = m.base@np.linalg.lstsq(m.base, y-amp*m.h, rcond=None)[0]
                row['profile'] = (m.dt, y-trend, a.noise)
            if k not in fits_by_cycle or row['white_ppm'] < fits_by_cycle[k]['white_ppm']:
                fits_by_cycle[k] = row
    return list(fits_by_cycle.values())


def summary(rows):
    a, s = np.array([(r['peak_ppm'], r['white_ppm']) for r in rows]).T
    sector = np.array([r['sector'] for r in rows])
    weight = s**-2
    mu = np.average(a, weights=weight)
    loo = np.array([np.average(a[sector != k], weights=weight[sector != k]) for k in np.unique(sector)])
    return dict(cycles=len(rows), sectors=len(loo), positive=int(sum(a > 0)), mean_ppm=mu,
                median_ppm=np.median(a), white_ppm=1/np.sqrt(sum(weight)),
                jackknife_ppm=np.std(loo)*np.sqrt(len(loo)-1), leave_sector_out_ppm=[loo.min(), loo.max()])


def short_review(curves, rv, path):
    r = screen('260476144')['periodic']
    p, tc = r['period_days'], r['center_btjd']
    full, nominal = r['duration_days'], r['expected_duration_days']
    ephem = rv['results']['valid']['free']['theta']
    other = ephem[4]+epochs.fore(ephem[0], ephem[2], ephem[3])
    reports, cycles, shifts, profiles = {}, [], [], []
    for label, series in curves.items():
        item = reports[label] = dict(available_sectors=[a.s for a in series])
        for name, width, extras in [('measured', full, {}), ('nominal', nominal, {}),
                                    ('box', full, dict(box=True)), ('linear', full, dict(order=1)),
                                    ('narrow_window', full, dict(half=.5)), ('wide_window', full, dict(half=1.2))]:
            rows = stack(series, tc, p, width, **extras, profile=name == 'measured')
            stat = item[name] = summary(rows)
            if name == 'measured':
                stat['exclude_67_69'] = summary([r for r in rows if r['sector'] not in (67, 69)])
                stat['exclude_38_67_69'] = summary([r for r in rows if r['sector'] not in (38, 67, 69)])
                for era, select in [('S01_39', lambda s: s <= 39), ('S61_98', lambda s: s >= 61)]:
                    stat[era] = summary([r for r in rows if select(r['sector'])])
                samples = [row.pop('profile') for row in rows]
                dt, f, wt = np.hstack([np.array([d*24, v, np.full(len(d), n**-2)])
                                       for d, v, n in samples])
                for h in np.arange(-11.75, 12, .5):
                    g = abs(dt-h) < .25
                    profiles.append(dict(product=label, hour=h, flux_ppm=np.average(f[g], weights=wt[g]),
                                         white_ppm=1/np.sqrt(sum(wt[g]))))
            if name not in ('measured', 'nominal'):
                continue
            cycles.extend(dict(product=label, width=name, **row) for row in rows)
            controls = []
            for delta in np.arange(1, 201)*p/201:
                if min(delta, p-delta) <= .75+full/2:
                    continue
                q = summary(stack(series, tc+delta, p, width))
                shifts.append(dict(product=label, width=name, dt_days=delta, **q))
                controls.append(q['mean_ppm'])
            controls = np.array(controls)
            stat['phase_controls'] = dict(count=len(controls), median_ppm=np.median(controls),
                                          mad_ppm=mad(controls), higher=int(sum(controls >= stat['mean_ppm'])),
                                          abs_ge=int(sum(abs(controls) >= abs(stat['mean_ppm']))))
            item[name+'_rv_only'] = summary(stack(series, other, ephem[0], width))
    table(path/'cycles.csv', cycles)
    table(path/'shifts.csv', shifts)
    table(path/'profiles.csv', profiles)
    return reports


def overlap(tic, z):
    s = screen(tic)
    event = s['periodic'] or next(r for r in s['singles'] if r['sector'] == 108)
    fits, = [v['fits'] for v in s['repeated_local_fits'] if v['event_id'] == event['event_id']]
    centers = np.array([r['center_btjd'] for r in fits if r['series'] == 'raw'])
    p = z['period']
    width = event['duration_days']
    def offset(t):
        return abs((t-z['t0']+p/2) % p-p/2)
    start = offset(event['center_btjd'])
    # Each trial uses the same orbit at every observed cycle, including negative fits.
    worst = np.maximum.reduce([offset(t) for t in np.unique([centers.min(), centers.max()])])
    if len(centers) > 1:
        k = np.rint((centers-centers.min())/event['period_days'])
        assert max(abs(centers-centers.min()-k*event['period_days'])) < 1.e-6
        assert np.all(abs(p-event['period_days'])*max(k) < p/2)
    out = dict(draws=len(p), epochs=len(centers), first_btjd=centers.min(), last_btjd=centers.max())
    geo = z['detached'] & (z['impact'] < 1)
    for name, mask in [('geometry', geo), ('positive', z['usable'])]:
        window = (width+np.maximum(.02, z['duration']))/2
        ok = mask & (worst < window)
        item = out[name] = dict(total=int(sum(mask)), at_discovery=int(sum(mask & (start < window))),
                                all_epochs=int(sum(ok)), center_inside=int(sum(mask & (worst < width/2))))
        if not ok.any():
            continue
        item['branch1'] = np.count_nonzero(z['branch'][ok])
        for k, v in [('duration_hr', 24*z['duration']), ('mass_solar', z['m2']),
                     ('uniform_ppm', 1.e6*z['amplitude']), ('point_ppm', 1.e6*z['amplitude_point'])]:
            item[k+'_p05_p50_p95'] = np.quantile(v[ok], [.05, .5, .95])
            item[k+'_max'] = np.max(v[ok])
        limb = (.4+.6*np.sqrt(np.maximum(0, 1-z['impact'][ok]**2)))/.8
        peak = limb*z['amplitude'][ok]*1.e6
        item['limb_peak_ppm_p05_p50_p95'] = np.quantile(peak, [.05, .5, .95])
        item['limb_peak_ppm_max'] = np.max(peak)
        item['peak_ge_screen_raw'] = np.count_nonzero(peak >= event['raw_local_fit']['amplitude_ppm'])
    return out


def orbit_checks(tic, n=262144):
    from scripts.search.selection3_orbits import sample_orbit as paired
    from scripts.search.expand_compact import sample_orbit as orbital
    row = catalog(tic)
    def generate(size):
        if tic == '260476144':
            return paired(row, n=size)[0]
        z = orbital(row, 'WD', n=size)[0]
        point = orbital(row, 'NS_BH', n=size)[0]
        assert np.array_equal(point['t0'], z['t0'])
        z['amplitude_point'] = point['amplitude']
        return z
    with np.load(track(ROOT/'data'/RUN.name/f'{SIDS[tic]}.npz')) as z:
        old = overlap(tic, z)
        check = generate(4096)
        for key in ('t0', 'period', 'duration', 'usable', 'amplitude', 'amplitude_point', 'branch'):
            np.testing.assert_allclose(z[key], check[key], rtol=1.e-10, atol=1.e-11)
    return dict(saved=old, increased_n_per_branch=n, increased=overlap(tic, generate(n)))


def astrometric_profile(tic, orbit):
    """Fixed Kepler elements, free node, scale and five astrometric parameters."""
    from astropy.table import Table
    from scipy.optimize import minimize_scalar
    folder = EXTRA/SIDS[tic]
    meta = obj(track(folder/'epoch_astrometry.request.json'))
    file = track(folder/'epoch_astrometry.vot')
    assert meta['complete'] and meta['sha256'] == sha(file)
    tab = Table.read(file, format='votable')
    ccd = []
    for i, row in enumerate(tab):
        assert str(row['source_id']) == SIDS[tic]
        for j in range(1, 10):
            vals = [row[k][j] for k in ('obs_time_tcb', 'scan_pos_angle', 'centroid_pos_al',
                                        'centroid_pos_error_al')]
            if row['used_by_agis_al'][j] and np.all(np.isfinite(vals)) and vals[3] > 0:
                ccd.append((i, (int(vals[0])+int(row['obs_time_bary_corr']))/86400e9,
                            *vals[1:], row['parallax_factor_al']))
    idx, days, angle, y, sig, pf = np.array(ccd).T
    t = Time(2455197.5, days, format='jd', scale='tcb').tdb.jd-2457000
    p, e, w, tp = orbit
    M = 2*np.pi*((t-tp+p/2) % p-p/2)/p
    E = M.copy()
    for _ in range(10):
        E -= (E-e*np.sin(E)-M)/(1-e*np.cos(E))
    x, v = np.cos(E)-e, np.sqrt(1-e*e)*np.sin(E)
    f = x*np.cos(w)-v*np.sin(w)
    g = x*np.sin(w)+v*np.cos(w)
    u, b = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    dt = (t-900.)/365.25
    design = np.column_stack([u, b, u*dt, b*dt, pf, f*u, f*b, -g*b, g*u, y])/sig[:, None]
    normal = np.array([design[idx == i].T@design[idx == i] for i in np.unique(idx)])
    def fit(cosi, mat, full=False):
        R = np.eye(10)[:, [0, 1, 2, 3, 4, 5, 6, 9]]
        R[7, 5] = R[8, 6] = cosi
        q = R.T@mat@R
        coef = np.linalg.solve(q[:7, :7], q[:7, 7])
        return coef if full else q[7, 7]-q[7, :7]@coef
    def best(mat):
        sol = minimize_scalar(fit, args=(mat,), bounds=(-1., 1.), method='bounded')
        assert sol.success
        return sol.x
    mat = normal.sum(axis=0)
    ci = best(mat)
    coeff = fit(ci, mat, True)
    rng = np.random.default_rng(int(tic))
    bootstrap = [best(normal[rng.integers(len(normal), size=len(normal))].sum(axis=0))
                 for _ in range(600)]
    return dict(n_transits=len(normal), n_ccd=len(y), axis_mas=np.hypot(*coeff[5:]),
                inclination_deg=np.degrees(np.arccos(ci)),
                transit_bootstrap_sd_deg=np.std(np.degrees(np.arccos(bootstrap))),
                chi2=fit(ci, mat), dchi2_edge_on=fit(0., mat)-fit(ci, mat),
                fixed_p_e_omega_tp=orbit)


def astrometry(tic, rv):
    if tic == '260476144':
        cases = {k: [v['theta'][j] for j in (0, 2, 3, 4)]
                 for k, v in rv['results']['valid'].items() if k in ('free', 'foreground')}
    else:
        p, e, w, tp = (rv[k] for k in ('period_days', 'eccentricity', 'omega_rad', 'periastron_btjd'))
        cases = dict(catalog=[p, e, w, tp],
                     shift_periastron_to_s108=[p, e, w, tp+rv['branch_event_minus_conjunction_days'][1]])
    return {k: astrometric_profile(tic, orbit) for k, orbit in cases.items()}


SHORT_CYCLES = {11: 13, 38: 49, 63: 83, 67: 89, 69: 91}
CONTROLS = ['4893463571291507200', '4893457558337343104', '4893515213978372352',
            '4893467827601698560', '4893516004252249728']


def position_check(a, change, halves, tc, width, half):
    """Calibrate a plane + moving point fit against stationary insertions in real frames."""
    amplitude = a.op['prf'][0]@change
    images = [[change, *halves]]
    for center in np.arange(a.t[0], a.t[-1], .10):
        if abs(center-tc) <= half+width/2:
            continue
        m, counts = contrast(a.t, center, a.cad, width, half)
        if not m or counts['core'] < .90*counts['expected']:
            continue
        hh = np.column_stack([m.h*(m.dt < 0), m.h*(m.dt >= 0)])
        op = np.linalg.pinv(np.column_stack([hh, m.base]))[:2]
        data = a.y[m.sl]-a.ref
        images.append(np.vstack([m.w, op])@data+amplitude*a.prf)
    grid = np.mgrid[-20:21, -20:21].reshape(2, -1).T/10.
    kernels = np.array([a.proj['plain']@a.model(a.xy+d) for d in grid])
    kernels /= np.linalg.norm(kernels, axis=1, keepdims=True)
    scores = (np.array(images)@a.proj['plain'].T)@kernels.T
    assert np.min(np.max(scores, axis=-1)) > 0
    positions = grid[np.argmax(scores, axis=-1)]
    offset = np.linalg.norm(positions[:, 0], axis=1)
    motion = np.linalg.norm(positions[:, 1]-positions[:, 2], axis=1)
    return dict(n=len(images)-1, injected_ppm=amplitude*a.units, grid_pixel=.1,
                observed_offset_pixel=offset[0], observed_motion_pixel=motion[0],
                offset_p95_pixel=np.quantile(offset[1:], .95), motion_p95_pixel=np.quantile(motion[1:], .95),
                offset_ge=np.count_nonzero(offset[1:] >= offset[0]-1.e-7),
                motion_ge=np.count_nonzero(motion[1:] >= motion[0]-1.e-7))


def comparison_series(a, sid, row):
    if sid == SIDS['178968052']:
        no, y = a.ffi, a.raw[1]
        pos = a.xy
    else:
        with fits.open(track(EXTRA/f'control_{sid}.fits')) as h:
            hdr = h[1].header
            assert (hdr['SECTOR'], hdr['CAMERA'], hdr['CCD']) == (a.s, a.cam, a.ccd)
            d = h[1].data
            sel = (d['QUALITY'] == 0) & np.isfinite(d['TIME']) & np.isfinite(d['FLUX']).all(axis=(1, 2))
            sel &= (d['FLUX'] != 0).any(axis=(1, 2))
            no, y = d['FFI_FILE'][sel].astype(str), d['FLUX'][sel].astype(float).reshape(-1, 81)
            pos = catalog_positions([row], a.year, WCS(h[2].header))[0]
    center = np.array(np.unravel_index(np.argmax(np.median(y, axis=0)), (9, 9)))[::-1]
    assert np.linalg.norm(center-pos) < 1.1 and (no[1:] > no[:-1]).all()
    rad = np.linalg.norm(SKY[:, 1:]+4-center, axis=1)
    bg = np.median(y[:, rad > 3], axis=1)
    def aperture(radius):
        return (y[:, rad < radius]-bg[:, None]).sum(axis=1)
    return no, np.column_stack([bg, aperture(.5), aperture(1.6), aperture(2.1)])


def common_field(a, path):
    """Same native exposures and aperture areas. Compare absolute flux before normalization."""
    sources = [SIDS['178968052']]+CONTROLS
    rows = {r['source_id']: r for r in read_csv(RAW/'candidate_178968052_controls_s108.csv')}
    data = [comparison_series(a, sid, rows[sid]) for sid in sources]
    no = data[0][0]
    for ids, _ in data[1:]:
        no = np.intersect1d(no, ids)
    t = a.raw[0][np.searchsorted(a.ffi, no)]
    values = np.stack([v[np.searchsorted(ids, no)] for ids, v in data], axis=1)
    tc, width = a.event['center_btjd'], a.event['duration_days']
    half = 2.5*width
    m, counts = contrast(t, tc, a.cad, width, half)
    amps = np.einsum('i,ijk->jk', m.w, values[m.sl])
    levels = np.median(values, axis=0)
    measurements = []
    for j, sid in enumerate(sources):
        r = rows[sid]
        rec = dict(source_id=sid, separation_arcsec=float(r['separation_deg'])*3600,
                   G=float(r['phot_g_mean_mag']), sky_change_e_s_pixel=amps[j, 0])
        for k, name in enumerate(['core', 'square3', 'cross13'], 1):
            rec[name+'_level_e_s'] = levels[j, k]
            rec[name+'_change_e_s'] = amps[j, k]
            rec[name+'_ppm'] = amps[j, k]/levels[j, k]*1.e6
        measurements.append(rec)
    table(path/'comparison_stars.csv', measurements)
    def contrasts(m):
        f = m.w@values[m.sl, :, 2]
        return np.array([f[0], np.median(f[1:]), f[0]-np.median(f[1:]), f[0]-np.mean(f[1:]),
                         f[0]-np.median(f[1:4]), f[0]/levels[0, 2]-np.median(f[1:]/levels[1:, 2])])
    scales = np.r_[np.full(5, 1.e6/levels[0, 2]), 1.e6]
    control = []
    for t0 in np.arange(t[0], t[-1], .10):
        b, _ = contrast(t, t0, a.cad, width, half)
        if abs(t0-tc) > half+width/2 and b is not None:
            control.append(contrasts(b))
    names = ['target', 'median_comparisons_on_target_scale', 'subtract_median',
             'subtract_mean', 'subtract_faint3_median', 'subtract_fractional_median']
    stats = {k: dict(ppm=v, off_event_mad_ppm=d, off_event_median_ppm=q)
             for k, v, d, q in zip(names, contrasts(m)*scales,
                                   np.apply_along_axis(mad, 0, np.array(control))*scales,
                                   np.median(control, axis=0)*scales)}
    # For display only, show the arithmetic mean of the five simultaneous curves.
    series = values[m.sl, :, 2]
    trend = m.base@np.linalg.lstsq(m.base, series-m.h[:, None]*amps[:, 2], rcond=None)[0]
    y = series-trend
    profiles = []
    for x in np.arange(-1.46, 1.5, .08):
        sel = abs(m.dt-x) < .04
        if not sel.any():
            continue
        f = np.mean(y[sel], axis=0)
        profiles.append(dict(dt_days=x, star_e_s=f[0], mean_control_e_s=np.mean(f[1:]),
                             residual_e_s=f[0]-np.mean(f[1:]),
                             sky_e_s_pixel=np.mean(values[m.sl][sel, 0, 0])))
    table(path/'common_mode.csv', profiles)
    return dict(cadences=len(t), counts=counts, n_shifted=len(control), stars=measurements, stats=stats)


def fit_source(a, image):
    """Fit a positive point source plus a plane, without projecting out translations."""
    q = a.proj['plain']
    y = q@image
    def residual(d):
        v = q@a.model(a.xy+d)
        return y-v*max(0., (v@y)/(v@v))
    fits = [least_squares(residual, start, bounds=(-2., 2.))
            for start in ([0., 0.], [.6, .6], [-.6, -.6], [-.6, .6], [.6, -.6])]
    return min(fits, key=lambda r: r.cost).x


def spatial(a, half, path):
    """Descriptive PRF and motion diagnostics. No source classification threshold."""
    tc, width = a.event['center_btjd'], a.event['duration_days']
    m, counts = contrast(a.t, tc, a.cad, width, half)
    u, raw_counts = contrast(a.raw[0], tc, a.cad, width, half)
    result = dict(sector=a.s, tc=tc, width_days=width, calibration=a.cal, counts=counts, raw_counts=raw_counts)
    if u:
        raw = u.w@a.raw[1][u.sl]
        result.update(raw_sky_change_e_s_pixel=np.median(raw), raw_prf_ppm=a.op['prf'][0]@raw*a.units)
    if not m:
        result['reason'] = 'Insufficient clean core or flanking cadences.'
        return result
    amps = {l: m.w@lc[m.sl] for l, lc in a.lcs.items()}
    controls = []
    for center in np.arange(a.t[0], a.t[-1], max(.05, width/8)):
        if abs(tc-center) <= half+width/2:
            continue
        b, _ = contrast(a.t, center, a.cad, width, half)
        if b:
            controls.append(b.w@a.lcs['prf'][b.sl]*m.norm/b.norm)
    result.update(peak_ppm=amps, prf_control_mad_ppm=mad(np.array(controls)), n_control=len(controls))
    change = m.w@(a.y[m.sl]-a.ref)
    co = a.op['prf']@change
    fit = np.column_stack([a.prf, SKY, a.motion])@co
    result['sky_change_e_s_pixel'] = co[1]
    result['resid_to_fitted_star_norm'] = np.linalg.norm(change-fit)/np.linalg.norm(a.prf*co[0])
    if a.s != 108:
        return result
    # Fit separate early/late coefficients jointly with the trend. Use the same baseline.
    hh = np.column_stack([m.h*(m.dt < 0), m.h*(m.dt >= 0)])
    op = np.linalg.pinv(np.column_stack([hh, m.base]))[:2]
    halves = op@(a.y[m.sl]-a.ref)
    offsets = np.array([fit_source(a, im) for im in (change, *halves)])
    result.update(plain_xy_offsets_full_early_late=offsets,
                  separation_halves_pixels=np.linalg.norm(offsets[1]-offsets[2]),
                  half_peaks_ppm=halves@a.op['prf'][0]*a.units)
    result['position_check'] = position_check(a, change, halves, tc, width, half)
    result['sensitivity'] = []
    for scale in (1.5, 2.5, 3.85):
        b, _ = contrast(a.t, tc, a.cad, width, scale*width)
        result['sensitivity'].append(dict(half_days=scale*width, **{k: b.w@lc[b.sl] for k, lc in a.lcs.items()}))
    source = change-fit+co[0]*a.prf
    table(path/'s108_pixels.csv', [dict(x=i % 9, y=i//9, change_e_s=change[i],
          detrended_e_s=source[i], prf_e_s=co[0]*a.prf[i], residual_e_s=change[i]-fit[i],
          early_e_s=halves[0, i], late_e_s=halves[1, i]) for i in range(81)])
    return result


def short_pixels(path, curves):
    r = screen('260476144')['periodic']
    tc, p, w = r['center_btjd'], r['period_days'], r['duration_days']
    sectors = sorted({a.s for rows in curves.values() for a in rows})
    assert len(sectors) == 44
    details, series, baseline, checks, cal = [], [], [], [], []
    for s in sectors:
        a = read_cutout(s, 0)
        cal.append(a.cal)
        ctrl = []
        for t0 in np.arange(a.t[0], a.t[-1], .05):
            if abs((t0-tc+p/2) % p-p/2) < .75+w/2:
                continue
            m, _ = contrast(a.t, t0, a.cad, w, .75)
            if m:
                delta = m.w@(a.y[m.sl]-a.ref)
                ctrl.append([v/m.norm for v in [*(m.w@y[m.sl] for y in a.lcs.values()),
                                                a.op['prf'][1]@delta]])
        assert len(ctrl) > 20
        sigma = dict(zip(a.lcs, np.apply_along_axis(mad, 0, np.array(ctrl))))
        sky_controls = np.array(ctrl)[:, -1]
        series.append(SimpleNamespace(t=a.t, y=a.lcs['prf'], s=s, cad=a.cad, noise=sigma['prf']))
        raw = (a.raw[1]-a.ref)@a.op['prf'][0]*a.units
        baseline.append(SimpleNamespace(t=a.raw[0], y=raw, s=s, cad=a.cad, noise=sigma['prf']))
        for k in np.unique(np.rint((a.raw[0]-tc)/p).astype(int)):
            t0 = tc+k*p
            m, counts = contrast(a.t, t0, a.cad, w, .75)
            raw_m, before = contrast(a.raw[0], t0, a.cad, w, .75)
            if not before['core']:
                continue
            row = dict(sector=s, cycle=k, btjd=t0, used=m is not None, unmasked_core=before['core'], **counts)
            details.append(row)
            if raw_m:
                row['unmasked_prf_ppm'] = raw_m.w@raw[raw_m.sl]
            if k == SHORT_CYCLES.get(s):
                a.event['center_btjd'] = t0
                checks.append(spatial(a, .75, path))
            if not m:
                continue
            for key, y in a.lcs.items():
                row[key] = m.w@y[m.sl]
                row[key+'_error'] = sigma[key]*m.norm
            delta = (m.w@(a.y[m.sl]-a.ref))
            row['sky_e_s_pixel'] = a.op['prf'][1]@delta
            row['sky_z'] = (row['sky_e_s_pixel']/m.norm-np.median(sky_controls))/mad(sky_controls)
            assert abs((a.op['prf'][0]@delta)*a.units-row['prf']) < 1.e-6
    table(path/'pixel_calibration.csv', cal)
    table(path/'pixel_windows.csv', details)
    selected = [r for r in details if r['used']]
    assert len(set(r['cycle'] for r in selected)) == len(selected)
    out = dict(sectors=len(cal), sampled=len(details), usable=len(selected), examples=checks)
    for key in a.lcs:
        # Here the scale is from shifted windows, replacing the adjacent-exposure proxy.
        out[key] = summary([dict(peak_ppm=x[key], white_ppm=x[key+'_error'], sector=x['sector'])
                            for x in selected])
    out['raw'] = summary(stack(baseline, tc, p, w))
    out['quiet_sky'] = summary([dict(peak_ppm=x['prf'], white_ppm=x['prf_error'], sector=x['sector'])
                               for x in selected if abs(x['sky_z']) < 3])
    out['expected_width'] = summary(stack(series, tc, p, r['expected_duration_days']))
    out['linear'] = summary(stack(series, tc, p, w, order=1))
    out['exclude_38_67_69'] = summary(stack([a for a in series if a.s not in (38, 67, 69)], tc, p, w))
    for era, data in [('S01_39', [a for a in series if a.s <= 39]), ('S61_98', [a for a in series if a.s >= 61])]:
        out[era] = summary(stack(data, tc, p, w))
    checks = []
    for offset in np.arange(1, 201)*p/201:
        if min(offset, p-offset) <= .75+w/2:
            continue
        checks.append(dict(offset=offset, **summary(stack(series, tc+offset, p, w))))
    table(path/'pixel_shifts.csv', checks)
    heights = np.array([q['mean_ppm'] for q in checks])
    out['shift_test'] = dict(n=len(heights), higher=np.count_nonzero(heights >= out['prf']['mean_ppm']),
                             median_ppm=np.median(heights), mad_ppm=mad(heights))
    return out


def long_pixels(path):
    out = {}
    for s in [106, 107, 108, 109]:
        a = read_cutout(s)
        if s == 109:
            # Only a control at the extrapolated time. The other intervals are unequal.
            previous = [q['center_btjd'] for q in screen('178968052')['singles'] if q['sector'] >= 106]
            c = max(previous)+(max(previous)-min(previous))/2
            a.event = dict(center_btjd=c, duration_days=out['108']['width_days'])
        item = out[str(s)] = spatial(a, 2.5*a.event['duration_days'], path)
        item['extrapolated'] = s == 109
        if s == 108:
            item['common_field'] = common_field(a, path)
    return out


def analyze(path):
    INPUTS.clear()
    path.mkdir(parents=True, exist_ok=True)
    short, long = SIDS
    result = dict(batch=RUN.name, units='BTJD, days, ppm, km/s, e-/s, mas', targets={})
    for tic, rv_fn in [(short, rv_short), (long, rv_long)]:
        s = screen(tic)
        r = s['periodic'] or next(q for q in s['singles'] if q['sector'] == 108)
        entry = result['targets'][tic] = dict(source_id=SIDS[tic], trigger=r['event_id'],
                                              screen_center_btjd=r['center_btjd'],
                                              period_days=r.get('period_days'),
                                              width_days=r['duration_days'],
                                              prediction_days=r['expected_duration_days'],
                                              screen_raw_ppm=r['raw_local_fit']['amplitude_ppm'])
        entry['rv'] = rv_fn()
        entry['astrometry'] = astrometry(tic, entry['rv'])
        entry['orbit_overlap'] = orbit_checks(tic)
        print('Gaia checks complete', tic, flush=True)
    curves = short_curves()
    result['targets'][short]['pixels'] = short_pixels(path, curves)
    result['targets'][long]['pixels'] = long_pixels(path)
    print('Image checks complete', flush=True)
    result['targets'][short]['photometry'] = short_review(curves, result['targets'][short]['rv'], path)
    for tic in SIDS:
        track(RAW/f'candidate_{tic}_pixel_neighbors.request.json')
    track(RAW/'candidate_178968052_controls_s108.request.json')
    for f in ['pixels/selection5_pair.py', 'pixels/tic52869343.py', 'pixels/inspect_382044802_pixels.py',
              'pixels/inspect_prf_centroids.py', 'search/selection3_orbits.py',
              'search/selection4_epoch.py', 'search/expand_compact.py', 'search/selection3_review.py']:
        track(ROOT/'scripts'/f)
    table(path/'inputs.csv', [dict(file=str(f.relative_to(ROOT)), sha256=sha(f)) for f in sorted(INPUTS)])
    dump(path/'summary.json', result)
    return result


def diagnostics(path, data):
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    navy, teal, orange = '#143452', '#007970', '#c55519'
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': navy, 'axes.edgecolor': '#94a5b7', 'text.color': navy,
                         'xtick.color': navy, 'ytick.color': navy, 'axes.titleweight': 'bold',
                         'axes.titlelocation': 'left', 'axes.titlepad': 10, 'axes.titlesize': 11})
    def get(file):
        with (path/file).open() as f:
            return list(csv.DictReader(f))
    def column(rows, key):
        return np.array([float(r[key]) for r in rows])
    def page(tic, desc):
        f = plt.figure(figsize=(9.6, 10.8))
        f.text(.085, .962, 'SELECTION 5    /    TESS + GAIA DR4                                      20 DEC 2026',
               color=teal, weight='bold', size=10)
        f.text(.085, .923, 'TIC '+tic, size=22, weight='bold')
        f.text(.085, .893, desc, size=10)
        return f
    def save(f, tic, note):
        f.text(.085, .033, note, size=8.5, color=navy)
        pdf.savefig(f)
        f.savefig(path/f'TIC{tic}.png', dpi=140)
        plt.close(f)
    with PdfPages(path/'pair_review.pdf', metadata={'CreationDate': None, 'ModDate': None}) as pdf:
        tic = '260476144'
        t = data['targets'][tic]
        s = t['pixels']
        f = page(tic, 'P = 20.302756 d   /   Discovery width 5.22 h   /   Predicted width 2.61 h   /   44 TESS sectors')
        ax = f.add_axes([.105, .646, .84, .187])
        rows = [r for r in get('pixel_windows.csv') if r['used'] == 'True']
        quiet = abs(column(rows, 'sky_z')) < 3
        for mask, col, label in [(quiet, teal, 'Quiet sky'), (~quiet, orange, 'Large background change')]:
            ax.errorbar(column(rows, 'cycle')[mask], column(rows, 'prf')[mask],
                        column(rows, 'prf_error')[mask], fmt='o', ms=4, color=col, lw=.9, label=label)
        ax.axhline(0, color=navy, lw=.8)
        ax.axhline(s['prf']['mean_ppm'], color=teal, ls='--', lw=1)
        ax.legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
        ax.set(title='A   |   Individual PRF measurements at the discovery times',
               xlabel='Cycle from BTJD 1344.63699', ylabel='Peak (ppm)')
        ax.margins(y=.23)
        ax = f.add_axes([.103, .383, .363, .171])
        profiles = get('profiles.csv')
        for k, label, c in [('TARS', 'TARS', teal), ('QLP_corrected', 'QLP corrected', orange)]:
            rows = [r for r in profiles if r['product'] == k]
            ax.plot(column(rows, 'hour').reshape(-1, 2).mean(1),
                    column(rows, 'flux_ppm').reshape(-1, 2).mean(1), '.-', color=c, label=label, lw=1.2)
        ax.axhline(0, color=navy, lw=.6)
        ax.axvspan(-2.612, 2.612, color=teal, alpha=.11)
        ax.legend(frameon=False, fontsize=8, loc='lower left', ncol=2)
        ax.set(xlim=(-12, 12), ylim=(-850, 800), xlabel='Time from center (h)', ylabel='Flux (ppm)',
               title='B   |   TARS and QLP folded profiles')
        ax = f.add_axes([.596, .383, .348, .171])
        a = column(get('pixel_shifts.csv'), 'mean_ppm')
        ax.hist(a, bins=20, color='#8dbcb8', edgecolor='white')
        ax.axvline(s['prf']['mean_ppm'], color=orange, lw=2, label='Discovery phase')
        ax.legend(frameon=False, fontsize=8)
        ax.set(title='C   |   184 fixed-period controls', xlabel='Shifted PRF peak (ppm)', ylabel='Count')
        ax = f.add_axes([.25, .117, .69, .177])
        labels = ['QLP corrected', 'TARS', 'PRF', 'PRF, quiet sky', 'PRF, 2.61 h', 'Aperture, 1.6 px']
        tests = [t['photometry'][k]['measured'] for k in ('QLP_corrected', 'TARS')]
        tests += [s[k] for k in ('prf', 'quiet_sky', 'expected_width', 'ap1.6')]
        ax.axvline(0, color=navy, lw=.8)
        for j, row in enumerate(tests):
            ax.errorbar(row['mean_ppm'], j, xerr=row['jackknife_ppm'], color=teal if j >= 2 else orange,
                        fmt='o', capsize=3)
            ax.text(855, j, f"{row['mean_ppm']:.0f} ± {row['jackknife_ppm']:.0f}", va='center', fontsize=8)
        ax.set(yticks=range(len(labels)), yticklabels=labels, ylim=(5.5, -.5), xlim=(-200, 1090),
               xlabel='Peak ± sector jackknife (ppm)', title='D   |   Reduction and window sensitivity')
        save(f, tic, 'PRF uncertainties in A use shifted windows. The survey selected the period and width. Panel C gives no global false-alarm rate.')
        tic = '178968052'
        s = data['targets'][tic]['pixels']['108']
        f = page(tic, 'Sector 108   /   BTJD 4307.79365   /   Discovery width 18.70 h   /   Five simultaneous comparison stars')
        rows = get('common_mode.csv')
        ax = f.add_axes([.104, .643, .835, .19])
        ax.axvspan(-s['width_days']/2, s['width_days']/2, color=teal, alpha=.09)
        ax.axhline(0, color=navy, lw=.6)
        for key, color, label in [('star_e_s', teal, 'Target'), ('mean_control_e_s', orange, 'Mean of five stars')]:
            ax.plot(column(rows, 'dt_days'), column(rows, key), '.-', color=color, label=label)
        ax.legend(frameon=False, loc='upper right')
        ax.set(xlabel='Time from center (days)', ylabel='Change (electrons/s)', xlim=(-1.5, 1.5),
               title='A   |   Simultaneous changes in equal 3 × 3 pixel apertures')
        rows = s['common_field']['stars']
        ax = f.add_axes([.105, .383, .362, .171])
        ax.bar(range(6), [r['square3_change_e_s'] for r in rows], color=[teal]+[orange]*5)
        ax.axhline(np.median([r['square3_change_e_s'] for r in rows[1:]]), ls='--', color=navy, lw=1)
        ax.set(xticks=range(6), xticklabels=['TIC', 'C1', 'C2', 'C3', 'C4', 'C5'], ylim=(0, 6.1),
               title='B   |   Fitted changes', ylabel='Electrons/s')
        ax = f.add_axes([.593, .383, .35, .171])
        stats = s['common_field']['stats']
        for j, name in enumerate(['target', 'subtract_median', 'subtract_mean', 'subtract_faint3_median',
                                  'subtract_fractional_median']):
            row = stats[name]
            ax.errorbar(j, row['ppm']/1000, yerr=row['off_event_mad_ppm']/1000,
                        fmt='o', capsize=3, color=teal if j == 0 else orange)
        ax.axhline(0, color=navy, lw=.7)
        ax.set(xticks=range(5), xticklabels=['Raw', 'Med.', 'Mean', 'Faint 3', 'Frac.'], xlim=(-.55, 4.55),
               ylabel='Peak (1,000 ppm)', title='C   |   After comparison subtraction')
        pix = get('s108_pixels.csv')
        for j, (key, title) in enumerate([('detrended_e_s', 'D   |   Difference'), ('prf_e_s', 'E   |   Target PRF'),
                                           ('residual_e_s', 'F   |   Residual')]):
            ax = f.add_axes([.072+.293*j, .111, .234, .204])
            im = ax.imshow(column(pix, key).reshape(9, 9), origin='lower', cmap='RdBu_r', vmin=-1., vmax=1.)
            ax.plot(s['calibration']['ref_x'], s['calibration']['ref_y'], '+', color='black', ms=11)
            ax.set(title=title, xticks=[0, 4, 8], yticks=[0, 4, 8])
        color = f.colorbar(im, cax=f.add_axes([.902, .111, .014, .204]))
        color.set_label('Electrons/s per pixel')
        save(f, tic, 'In C the first three subtractions use absolute flux. Frac. uses fractional flux. Error bars show scatter across shifted windows.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    results = analyze(args.output)
    diagnostics(args.output, results)


if __name__ == '__main__':
    main()
