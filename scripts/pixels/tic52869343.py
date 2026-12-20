"""Native TESS difference imaging and repeatability checks for TIC 52869343.

Run with python -m scripts.pixels.tic52869343 from the repository root.
The saved Selection 5 measurements fix the ephemeris and nominal width.
The field catalogue, QLP light curves and PRF files are fetched if missing.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import version

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.optimize import least_squares, nnls
from scipy.ndimage import map_coordinates
from scripts.common.archive import ROOT, RAW, tap, http
from scripts.pixels.inspect_382044802_pixels import get_prf
from scripts.pixels.inspect_prf_centroids import sky_matrix

SID = '5583084926455785728'
RUN = ROOT / 'results/selection5_search_20261219'
SRC = RUN / 'followup' / SID
DEST = ROOT / 'results/tic52869343_pixels_20261219'
FIELD = 'candidate_52869343_pixel_neighbors'
QUERY = """SELECT source_id,ra,dec,ref_epoch,pmra,pmdec,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag,
DISTANCE(POINT('ICRS',ra,dec),POINT('ICRS',102.07364220091273,-33.017858286790904)) AS separation_deg
FROM gaiadr4.gaia_source
WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',102.07364220091273,-33.017858286790904,0.05))
ORDER BY separation_deg"""
SEED = 52869343
# Fixed before fitting any difference image. Width is the central crossing time.
T0, P, WIDTH = 1469.3464637803809, 16.61875157533705, 0.14256336347789314
HALF = .75
YY, XX = np.indices((9, 9)).reshape(2, -1)
SKY = np.stack([np.ones(81), XX-4, YY-4], axis=1)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plain(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def dump(path, data):
    path.write_text(json.dumps(data, default=plain, allow_nan=False, indent=2)+'\n')


def table(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def obj(path):
    return json.loads(path.read_text())


def mad(v):
    return 1.4826*np.median(abs(v-np.median(v)))


def phase(t, period=P, zero=T0):
    return (t-zero+period/2) % period-period/2


def pulse(dt, duration, cadence, box=False):
    """Exact exposure average of the unit-peak central template or a box."""
    def integral(x):
        u = np.clip(x, -1, 1)
        if box:
            return u
        return .4*u + .3*(u*np.sqrt(np.maximum(0., 1-u*u))+np.arcsin(u))
    return (integral((2*dt+cadence)/duration)-integral((2*dt-cadence)/duration))*duration/(2*cadence)


def contrast(t, tc, cadence, width=WIDTH, half=HALF, order=2, box=False):
    """Return the linear weights of a pulse fit after projecting out a local trend."""
    lo, hi = np.searchsorted(t, [tc-half, tc+half])
    sl = slice(lo, hi)
    dt = t[sl]-tc
    inside = abs(dt) < width/2
    n = int(inside.sum())
    side = min(.20, (half-width/2)*.65)
    sides = [int(((dt*k > width/2) & (dt*k < half)).sum()) for k in [-1, 1]]
    counts = dict(core=n, expected=width/cadence, before=sides[0], after=sides[1])
    if n < max(3, .70*width/cadence) or min(sides) < max(order+1, side/cadence):
        return None, counts
    h = pulse(dt, width, cadence, box)
    b = np.vander(dt/half, order+1, increasing=True)
    hp = h-b@np.linalg.lstsq(b, h, rcond=None)[0]
    if hp@hp < .2:
        return None, counts
    w = hp/(hp@hp)
    assert np.max(abs(w@b)) < 1e-8 and abs(w@h-1) < 1e-8
    return SimpleNamespace(sl=sl, w=w, dt=dt, base=b, h=h, norm=np.linalg.norm(w)), counts


def catalog_positions(rows, years, wcs):
    ra, dec = [], []
    for row in rows:
        dt = years-float(row['ref_epoch'])
        d = float(row['dec'])
        ra.append(float(row['ra'])+dt*float(row['pmra'] or 0)/3.6e6/np.cos(np.deg2rad(d)))
        dec.append(d+dt*float(row['pmdec'] or 0)/3.6e6)
    return np.array(wcs.world_to_pixel_values(ra, dec)).T


def scene(a, rows):
    """Measure a common WCS translation on the reference with a nonnegative field."""
    pos = catalog_positions(rows, a.year, a.wcs)
    indices = [0]
    for j, r in enumerate(rows[1:], 1):
        mag = float(r['phot_rp_mean_mag'] or r['phot_g_mean_mag'] or 99)
        if mag < 17.5 and np.max(abs(pos[j]-4)) < 5.1 and min(np.linalg.norm(pos[indices]-pos[j], axis=1)) > .55:
            indices.append(j)
    stars = pos[indices]
    # A 1% model floor on the median image reduces the leverage of the bright cores.
    err = np.hypot(.6, .01*np.maximum(a.ref-np.median(a.ref), 0))
    sky = SKY/err[:, None]
    q, _ = np.linalg.qr(sky)
    proj = (np.eye(81)-q@q.T)/err[None, :]
    def design(offset):
        return np.column_stack([a.model(xy) for xy in stars+offset])
    def fit(offset, full=False):
        m = design(offset)
        coeff = nnls(proj@m, proj@a.ref)[0]
        resid = a.ref-m@coeff
        if full:
            return coeff, resid-SKY@np.linalg.lstsq(sky, resid/err, rcond=None)[0]
        return proj@resid
    sol = least_squares(fit, [0., 0.], bounds=(-.5, .5), diff_step=None)
    assert sol.success and max(abs(sol.x)) < .49
    flux, residual = fit(sol.x, True)
    assert flux[0] > 0
    a.xy = pos[0]+sol.x
    a.xyz = pos+sol.x
    a.level = flux[0]
    a.sky = sky_matrix(a.wcs, a.xy)
    a.prf = a.model(a.xy)
    a.scene_resid = residual
    a.motion = np.column_stack([(design(sol.x+step)-design(sol.x-step))@flux/(.08*a.level)
                                for step in .04*np.eye(2)])
    a.cal = dict(sector=a.s, year=a.year, camera=a.cam, ccd=a.ccd, n=len(a.t),
                 cadence_s=a.cad*86400, reference_e_s=a.level, n_fit=len(indices),
                 ref_x=a.xy[0], ref_y=a.xy[1], dx=sol.x[0], dy=sol.x[1],
                 residual_rms_e_s=np.sqrt(np.mean(residual**2)),
                 core_abs_max_e_s=max(abs(residual[a.prf>.03])))


def load(meta, rows, inputs):
    path = ROOT/meta['cutout_path']
    inputs.add(path)
    a = SimpleNamespace(s=int(meta['sector']))
    with fits.open(path) as h:
        hdr = h[1].header
        a.cam, a.ccd, a.cad = hdr['CAMERA'], hdr['CCD'], hdr['TIMEDEL']
        assert hdr['SECTOR'] == a.s and hdr['TIMESYS'] == 'TDB'
        d = h[1].data
        g = (d['QUALITY']==0) & np.isfinite(d['TIME'])
        for name in ['FLUX', 'FLUX_ERR']:
            g &= np.isfinite(d[name]).all(axis=(1, 2))
        g &= np.any(d['FLUX'] != 0, axis=(1, 2)) & np.all(d['FLUX_ERR']>0, axis=(1, 2))
        a.t = d['TIME'][g].astype(float)
        a.y = d['FLUX'][g].astype(float).reshape(-1, 81)
        a.noise = np.median(d['FLUX_ERR'][g].astype(float), axis=0).ravel()
        a.wcs = WCS(h[2].header)
        col, row = hdr['1CRV4P'], hdr['2CRV4P']
    assert (np.diff(a.t)>0).all()
    a.year = Time(2457000+np.median(a.t), format='jd', scale='tdb').jyear
    xy = catalog_positions(rows[:1], a.year, a.wcs)[0]
    prf, refs, _ = get_prf(a.cam, a.ccd, a.s, col+xy[0], row+xy[1])
    inputs.update(ROOT/r['path'] for r in refs)
    a.model = lambda z: prf.locate(*z, (9, 9)).ravel()
    a.ref = np.median(a.y[(abs(phase(a.t))>.35) & (abs(phase(a.t-P/2))>.35)], axis=0)
    scene(a, rows)
    return a

def prepare(a, inputs, bad):
    """Remove gross image displacement without cutting on the target flux."""
    q, _ = np.linalg.qr(np.column_stack([SKY, a.prf]))
    mismatch = (a.y-a.ref)@(np.eye(81)-q@q.T)
    mismatch = np.linalg.norm(mismatch, axis=1)/(a.level*np.linalg.norm(a.prf))
    ok = mismatch <= .12
    for t, value in zip(a.t[~ok], mismatch[~ok]):
        bad.append(dict(sector=a.s, btjd=t, relative_residual=value, dt_days=phase(t)))
    a.raw = a.t, a.y
    a.t, a.y = a.t[ok], a.y[ok]
    a.cal['masked'] = int(sum(~ok))
    a.units = 1e6/a.level
    a.proj = {}
    a.op = {}
    for name, basis in [('plain', SKY), ('prf', np.column_stack([SKY, a.motion]))]:
        q, _ = np.linalg.qr(basis/a.noise[:, None])
        a.proj[name] = (np.eye(81)-q@q.T)/a.noise[None, :]
        design = np.column_stack([a.prf, basis])
        a.op[name] = np.linalg.pinv(design/a.noise[:, None])/a.noise[None, :]
        assert np.allclose(a.op[name]@design, np.eye(design.shape[1]))
    # Retain aperture photometry as a reduction check without a motion fit.
    a.lcs = {k:(a.y-a.ref)@op[0]*a.units for k, op in a.op.items()}
    rad = np.hypot(XX-a.xy[0], YY-a.xy[1])
    sky = np.median(a.y[:, rad>3.0], axis=1)
    for size in (1.1, 1.6, 2.1):
        ap = np.sum(a.y[:, rad<size]-sky[:, None], axis=1)
        a.lcs[f'ap{size}'] = (ap/np.median(ap)-1)*1e6
    a.tars = None
    if a.s in (6, 7, 33, 34, 87):
        path = RAW/'lightcurves'/f'hlsp_tars_tess_ffi_s{a.s:04d}-0000000052869343_tess_v01_lc.fits'
        inputs.add(path)
        data = fits.getdata(path, 1)
        valid = np.isfinite(data['TIME']) & np.isfinite(data['FLUX'])
        a.tars = data['TIME'][valid].astype(float), (data['FLUX'][valid].astype(float)-1)*1e6


def controls(a):
    """Sample shifted windows away from either conjunction at the same cadence."""
    ts, noise, pixels, values = [], [], [], []
    for tc in np.arange(a.t[0], a.t[-1], .05):
        if min(abs(phase(tc)), abs(phase(tc-P/2))) < HALF+.15:
            continue
        m, _ = contrast(a.t, tc, a.cad)
        if m is None:
            continue
        ts.append(tc)
        noise.append(m.norm)
        pixels.append(m.w@(a.y[m.sl]-a.ref)*a.units)
        values.append([m.w@lc[m.sl] for lc in a.lcs.values()])
    a.times = np.array(ts)
    a.norms = np.array(noise)
    a.ctrl = np.array(pixels)
    a.sigma = {k:mad(v/a.norms) for k, v in zip(a.lcs, np.transpose(values))}
    a.cal.update(n_control=len(ts), control_med_ppm=np.median(a.ctrl@a.op['prf'][0]),
                 control_mad_ppm=mad(a.ctrl@a.op['prf'][0]))
    assert len(ts) > 100 and a.sigma['prf'] > 0
    if a.tars:
        tt, flux = a.tars
        residual = []
        for tc in ts:
            b, _ = contrast(tt, tc, a.cad)
            if b is not None:
                residual.append(b.w@flux[b.sl]/b.norm)
        a.sigma['tars'] = mad(np.asarray(residual))


def events(aa, offset=0., period=P, width=WIDTH, half=HALF, order=2, box=False,
           raw=False, keep_images=False):
    out = []
    for a in aa:
        t, y = a.raw if raw else (a.t, a.y)
        for cycle in np.unique(np.rint((t-T0-offset)/period).astype(int)):
            tc = T0+offset+cycle*period
            m, counts = contrast(t, tc, a.cad, width, half, order, box)
            if counts['core']==0:
                continue
            row = dict(sector=a.s, cycle=int(cycle), center_btjd=tc, **counts,
                       used=m is not None)
            if m is None:
                out.append(row)
                continue
            row.update(norm=m.norm, error=m.norm*a.sigma['prf'])
            if raw:
                row['prf'] = m.w@((y[m.sl]-a.ref)@a.op['prf'][0])*a.units
            else:
                for k, lc in a.lcs.items():
                    row[k] = m.w@lc[m.sl]
                    row[k+'_error'] = m.norm*a.sigma[k]
            if keep_images:
                delta = m.w@(y[m.sl]-a.ref)*a.units
                row['_delta'] = delta
                coef = a.op['prf']@delta
                assert abs(coef[0]-row['prf']) < 1e-6
                row.update(bg_e_s=coef[1]/a.units, dx_mpix=coef[4]/1000, dy_mpix=coef[5]/1000)
                for j, k in enumerate(['bg_e_s', 'dx_mpix', 'dy_mpix']):
                    v = a.ctrl@a.op['prf'][[1, 4, 5][j]]/a.norms
                    row[k+'_z'] = (coef[[1, 4, 5][j]]/m.norm-np.median(v))/mad(v)
                if a.tars:
                    tt, flux = a.tars
                    b, _ = contrast(tt, tc, a.cad, width, half, order, box)
                    if b is not None:
                        row['tars'] = b.w@flux[b.sl]
                        row['tars_error'] = b.norm*a.sigma['tars']
            out.append(row)
    return out


def stack(rows, key='prf', scale=1.):
    rows = [r for r in rows if r['used'] and key in r]
    if not rows:
        return dict(n=0)
    y = np.array([r[key] for r in rows])
    w = np.array([(r.get(key+'_error', r['error'])*scale)**-2 for r in rows])
    mean = np.average(y, weights=w)
    se = w.sum()**-.5
    return dict(n=len(rows), positive=int(sum(y>0)), height=mean, error=se, snr=mean/se,
                chi2=w@(y-mean)**2)


def sensitivity(aa, good):
    checks = {k:stack(good, k) for k in (*aa[0].lcs, 'tars')}
    checks['prf_on_tars_sectors'] = stack([r for r in good if 'tars' in r])
    checks['quiet_sky'] = stack([r for r in good if abs(r['bg_e_s_z']) < 3])
    checks['quiet_images'] = stack([r for r in good if max(abs(r[x+'_z']) for x in
                                  ('bg_e_s','dx_mpix','dy_mpix')) < 2])
    for name, kw in [('without_extra_mask', dict(raw=True)), ('linear', dict(order=1)),
                     ('half_0.40d', dict(half=.4)), ('half_1.50d', dict(half=1.5)),
                     ('box', dict(box=True)), ('width_2.70h', dict(width=2.70/24)),
                     ('width_5.39h', dict(width=.22475173628694922)),
                     ('opposite', dict(offset=P/2))]:
        checks[name] = stack(events(aa, **kw))
    for name, sub in [('pre108', [r for r in good if r['sector']<108]),
                      ('108plus', [r for r in good if r['sector']>=108]),
                      ('previous_11', [r for r in good if r['sector']!=7]),
                      ('full_core', [r for r in good if r['core']>=.95*r['expected']])]:
        checks[name] = stack(sub)
    for a in aa:
        checks['omit_S'+str(a.s)] = stack([r for r in good if r['sector']!=a.s])
    for r in good:
        checks['omit_cycle_'+str(r['cycle'])] = stack([s for s in good if s is not r])
    return checks


def setup():
    inputs = {SRC/'diagnostics.json', RUN/'targets'/(SID+'.json'), RAW/(FIELD+'.csv'),
              RAW/(FIELD+'.request.json'), RAW/'mast'/('tic_'+SID+'.json')}
    d = obj(SRC/'diagnostics.json')
    assert (d['source_id'], d['epoch_btjd'], d['period_days'], d['rv']['central_duration_days']) == (SID, T0, P, WIDTH)
    rows = tap(FIELD, QUERY)
    assert rows[0]['source_id']==SID and len(rows)==175
    assert sha(RAW/(FIELD+'.csv'))==obj(RAW/(FIELD+'.request.json'))['sha256']
    meta = {}
    for f in sorted((SRC/'pixels').glob(SID+'_s*.json')):
        inputs.add(f)
        x = obj(f)
        assert x['source_id']==SID and x['complete']
        assert meta.setdefault(x['sector'], x)['cutout_path']==x['cutout_path']
    assert list(meta)==[6, 7, 33, 34, 87, 108, 109, 110]
    bad, aa = [], []
    for m in meta.values():
        a = load(m, rows, inputs)
        prepare(a, inputs, bad)
        controls(a)
        aa.append(a)
    return aa, rows, inputs, bad

def artificial_stacks(a, selected, rng, draws):
    """Use a common phase offset within each sector, keeping the actual cycle spacing."""
    # The within-sector contrast at each control phase is measured on real pixels.
    # Normalize each control error to that of its corresponding conjunction.
    v = np.zeros_like(a.ctrl)
    valid = np.ones(len(a.times), dtype=bool)
    for row in selected:
        dt = (row['cycle']-selected[0]['cycle'])*P
        if dt == 0:
            data = a.ctrl/a.norms[:, None]
        else:
            data = np.zeros_like(a.ctrl)
            for j, tc in enumerate(a.times+dt):
                b, _ = contrast(a.t, tc, a.cad)
                if b is None:
                    valid[j] = False
                else:
                    data[j] = b.w@(a.y[b.sl]-a.ref)*a.units/b.norm
        v += data*row['norm']/row['error']**2
    a.cal['matched_controls'] = int(valid.sum())
    assert valid.sum()>15
    return v[rng.choice(np.flatnonzero(valid), size=draws)]


def combine(aa, good, rng, draws):
    for a in aa:
        sub = [r for r in good if r['sector']==a.s]
        a.weight = sum(r['error']**-2 for r in sub)
        a.observed = sum(r['_delta']/r['error']**2 for r in sub)
        a.mock = artificial_stacks(a, sub, rng, draws)
        a.null = a.mock@a.op['prf'][0]
    null = sum(a.null for a in aa)/sum(a.weight for a in aa)
    return null


def localize(aa, good, rows, key, n=2000):
    """Common positive flux variable, offset in the tangent plane in arcseconds.

    Profile out a per-image sky and (for prf) the two motion terms. Each event
    is rescaled so that its fixed-source error agrees with the local controls.
    """
    # Native PRFs enter the objective directly. Reprojected images are display only.
    coarse = np.arange(-63., 63.1, 2.1)
    fine = np.arange(-14., 14.1, .5)
    grid = lambda axis: np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    xy = np.concatenate([grid(coarse), grid(fine)])
    ng = len(xy)
    near = [r for r in rows if float(r['separation_deg'])*3600 <= 64.]
    assert len(near)>6
    size = ng+len(near)
    # Second dimension is trial position, last entries are propagated Gaia sources.
    power = np.zeros(size)
    numerator = np.zeros(size)
    mocks = np.zeros((n, size), dtype=np.float32)
    injected = np.zeros(size)
    pieces = []
    for a in aa:
        z = np.vstack([a.xy+xy@np.linalg.inv(a.sky).T, a.xyz[:len(near)]])
        psf = np.array([a.model(p) for p in z])
        proj = a.proj[key]
        spatial = psf@proj.T
        # Common normalization permits grouping by sector.
        norm = spatial[ng]@spatial[ng]
        cc = (spatial@proj)/norm
        raw = np.sum(spatial**2, axis=1)/norm
        power += raw*a.weight
        numerator += cc@a.observed
        mocks += (a.mock[:n].astype(np.float32)@cc.astype(np.float32).T)
        injected += (cc@a.prf)*a.weight
        pieces.append((a, cc, raw))
    assert np.all(power>0)
    root = np.sqrt(power)
    score = numerator/root
    best = np.argmax(score[:ng])
    assert abs(score[ng]-stack(good)['snr']) < .001 if key=='prf' else True
    strength = numerator[ng]/power[ng]
    null_fit = mocks[:, ng]/power[ng]
    # For a fixed linear contrast, adding to the contrast image is exactly
    # equivalent to adding the exposure-integrated pulse to the entire cube.
    # These controls are conditional on the observed mask, calibration and error.
    mocks += (strength*injected).astype(np.float32)
    mocks /= root.astype(np.float32)
    indices = np.argmax(mocks[:, :ng], axis=1)
    points = xy[indices]
    distance = np.linalg.norm(points, axis=1)
    radius = np.linalg.norm(xy[best])
    assert np.allclose(mocks[:, ng]/root[ng], strength+null_fit, rtol=1e-5, atol=.01)
    def loss(s):
        return np.maximum(0., s)**2
    gaia = []
    for j, r in enumerate(near):
        k = ng+j
        gaia.append(dict(source_id=r['source_id'], separation_arcsec=float(r['separation_deg'])*3600,
                         east_arcsec=3600*(float(r['ra'])-float(rows[0]['ra']))*
                         np.cos(np.deg2rad(float(rows[0]['dec']))),
                         north_arcsec=3600*(float(r['dec'])-float(rows[0]['dec'])),
                         G=r['phot_g_mean_mag'], RP=r['phot_rp_mean_mag'],
                         amp_target_ppm=numerator[k]/power[k], score=score[k],
                         loss_vs_target=loss(score[ng])-loss(score[k]),
                         wins_in_target_injections=int(sum(mocks[:, k]>mocks[:, ng]))))
    off = []
    subsets = [('all', aa), ('pre108', [a for a in aa if a.s<108]),
               ('108plus', [a for a in aa if a.s>=108]),
               ('no_S87_S110', [a for a in aa if a.s not in (87, 110)])]
    subsets += [(f'omit_S{a.s}', [b for b in aa if b is not a]) for a in aa]
    for name, chosen in subsets:
        nums = sum(c@a.observed for a, c, p in pieces if a in chosen)
        den = sum(p*a.weight for a, c, p in pieces if a in chosen)
        obj = nums/np.sqrt(den)
        k = np.argmax(obj[:ng])
        off.append(dict(subset=name, east=xy[k, 0], north=xy[k, 1],
                        score=obj[k], target_score=obj[ng]))
    maps = (score[:len(coarse)**2].reshape(len(coarse), -1), coarse, points)
    result = dict(east_north_arcsec=xy[best], radius_arcsec=radius, target_score=score[ng],
                  best_score=score[best], best_amplitude_ppm=numerator[best]/power[best],
                  injection_ppm=strength, injections=n, along_axis_16_50_84_arcsec=np.percentile(points,[16,50,84],axis=0),
                  radial_50_68_90_95_arcsec=np.percentile(distance, [50, 68, 90, 95]),
                  at_least_as_far=int(sum(distance>=radius)), edge_hits=int(sum(np.max(abs(points),axis=1)>62.9)),
                  positive_recoveries=int(sum(mocks[np.arange(n),indices]>0)))
    return result, gaia, off, maps

def gaia(aa, inputs, rng):
    from astropy.table import Table
    from scipy.optimize import brentq, minimize_scalar
    from scripts.search.selection4_epoch import fore, TCB_RATE

    inputs.add(ROOT/'scripts/search/selection4_epoch.py')
    inputs.add(ROOT/'scripts/search/selection3_orbits.py')
    f = RUN/'archive/astro_main_13_14_s8_b_b.csv'
    inputs.add(f)
    with f.open() as stream:
        star, = [x for x in csv.DictReader(stream) if x['source_id']==SID]
    val = lambda k: float(star[k])
    pc = val('period')*TCB_RATE
    tp = Time(2451545.+(val('ref_epoch')-2000)*365.25+val('t_periastron'),
              format='jd', scale='tcb').tdb.jd-2457000
    offset = phase(tp+fore(pc, val('eccentricity'), np.deg2rad(val('arg_periastron'))), pc)
    cat = stack(events(aa, offset, pc))
    cat.update(t0=T0+offset, period=pc, inclination=val('inclination'),
               i_error=val('inclination_error'), e=val('eccentricity'), e_error=val('eccentricity_error'),
               late_offset_h=24*(offset+174*(pc-P)))
    for stem, suffix in [('epoch_rv', '.csv'), ('epoch_astrometry', '.vot')]:
        path = SRC/(stem+suffix)
        request = SRC/(stem+'.request.json')
        inputs.update((path, request))
        assert sha(path)==obj(request)['sha256']
    with (SRC/'epoch_rv.csv').open() as data:
        rv = np.array([[float(row[k]) for k in ('obs_time_rv', 'radial_velocity', 'radial_velocity_error')]
                       for row in csv.DictReader(data) if row['rv_validity_flag']=='true'
                       and row['rv_invalid_reason']=='0' and float(row['radial_velocity_error'])>0])
    t = Time(2455197.5, rv[:, 0], format='jd', scale='tcb').tdb.jd-2457000
    def residual(x):
        v, k, epoch, p = x
        return (rv[:, 1]-v+k*np.sin(2*np.pi*(t-epoch)/p))/rv[:, 2]
    free = least_squares(residual, [-14, 62, T0, P], x_scale='jac')
    forced = least_squares(lambda z:residual([*z,T0,P]), free.x[:2])
    v, k, epoch, p = free.x
    cov = np.linalg.inv(free.jac.T@free.jac)
    vel = stack(events(aa, epoch-T0, p))
    vel.update(n_rv=len(t), gamma=v, K=k, t0=epoch, period=p,
               errors_gamma_K_t0_period=np.sqrt(np.diag(cov)), chi2_rv=2*free.cost,
               chi2_forced=2*forced.cost, dof_forced=len(t)-2,
               late_offset_h=24*(epoch-T0+174*(p-P)), late_sigma_h=24*np.sqrt(
                   np.array([1., 174.])@cov[2:, 2:]@np.array([1., 174.])))
    # Use the circular RV-only fit and the FLAME primary for the scales below.
    m1, r1 = val('mass_flame'), val('radius_flame')
    fmass = 1.036149e-7*p*k**3
    m2 = brentq(lambda m:m**3/(m+m1)**2-fmass, .01, 10.)
    axis = ((m1+m2)*(p/365.25)**2)**(1/3)
    limit = r1*.00465047/axis
    point = 3650.5*m2*axis/r1**2
    geometry = dict(primary_mass=m1, primary_radius=r1, mass_function=fmass, minimum_mass=m2,
                    axis_au=axis, crossing_half_angle_deg=np.degrees(np.arcsin(limit)),
                    central_width_h=p*24/np.pi*np.arcsin(limit), uniform_ppm=point,
                    limb_u06_peak_ppm=point/.8,
                    illustrative_R2_0005_Rsun_peak_ppm=(point-1e6*(.005/r1)**2)/.8)
    # Fit the circular sky ellipse *at the measured conjunction phase*.
    # A rotation of the sky node at a given cos(i) is linear in two coefficients.
    tab = Table.read(SRC/'epoch_astrometry.vot', format='votable')
    data = []
    for i, row in enumerate(tab):
        for j in range(1, 10):
            z = [row[name][j] for name in ('obs_time_tcb','scan_pos_angle','centroid_pos_al',
                                          'centroid_pos_error_al')]
            if row['used_by_agis_al'][j] and np.all(np.isfinite(z)) and z[3]>0:
                data.append((i,(int(z[0])+int(row['obs_time_bary_corr']))/86400e9,
                             *z[1:],row['parallax_factor_al']))
    idx, tc, angle, y, err, pf = np.array(data).T
    ta = Time(2455197.5, tc, format='jd', scale='tcb').tdb.jd-2457000
    x = (ta-900)/365.25
    s, c = np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))
    phi = 2*np.pi*(ta-T0)/P
    mat = np.column_stack([s,c,x*s,x*c,pf,np.sin(phi)*s,np.sin(phi)*c,np.cos(phi)*s,np.cos(phi)*c])
    obs = np.column_stack([mat,y])/err[:,None]
    normal = np.array([obs[idx==i].T@obs[idx==i] for i in np.unique(idx)])
    def solve(cosi, M, full=False):
        transform = np.eye(10)[:, [0,1,2,3,4,5,6,9]]
        transform[7,6], transform[8,5] = -cosi, cosi
        Q = transform.T@M@transform
        b = np.linalg.solve(Q[:7,:7], Q[:7,7])
        return b if full else Q[7,7]-Q[7,:7]@b
    def best(M):
        sol = minimize_scalar(solve, args=(M,), bounds=(-1.,1.), method='bounded')
        assert sol.success
        b = solve(sol.x,M,True)
        return np.array([np.degrees(np.arccos(sol.x)),np.hypot(*b[5:]),b[4]])
    M = normal.sum(axis=0)
    inc, a0, plx = best(M)
    ci = np.cos(np.deg2rad(inc))
    sim = np.array([best(normal[rng.integers(len(normal), size=len(normal))].sum(axis=0))
                    for _ in range(1500)])
    ast = dict(n_transits=len(normal), n_ccd=len(data), inclination=inc, axis_mas=a0,
               parallax_mas=plx, bootstrap_sd_i_a_plx=sim.std(axis=0),
               chi2=solve(ci,M), nominal_dof=len(data)-8,
               dchi2_grazing=solve(np.clip(ci,-limit,limit),M)-solve(ci,M),
               dchi2_edge_on=solve(0.,M)-solve(ci,M),
               rv_projected_axis_mas=k*p*86400/(2*np.pi*149597870.7)*plx)
    return dict(catalog=cat, circular_rv=vel, circular_astrometry=ast, scales=geometry), (t,rv[:,1],rv[:,2])

def scan(aa, good):
    # Shift all sectors together at fixed P. Adjacent positions are correlated.
    curve = [dict(shift_days=t, **stack(events(aa, offset=t)))
             for t in np.linspace(-P/2, P/2, 833, endpoint=True)[:-1]]
    off = [r for r in curve if abs(r['shift_days'])>.35 and r['n']>=8]
    heights = np.array([r['snr'] for r in off])
    peak = max(curve, key=lambda r:r.get('snr',-np.inf))
    controls = dict(n=len(off), min=heights.min(), max=heights.max(), sd=heights.std(),
                    max_at=max(off, key=lambda r:r['snr'])['shift_days'],
                    above=int(sum(heights>=stack(good)['snr'])), peak=peak)
    # All widths below use identical cadences, trends and noise scale for each event.
    # The score is descriptive. It is not a white-noise likelihood for the width.
    shapes, lcs, adjacent = [], [], []
    for a in aa:
        for r in (x for x in good if x['sector']==a.s):
            tc = r['center_btjd']
            m, _ = contrast(a.t,tc,a.cad)
            flux = a.lcs['prf'][m.sl]
            trend = m.base@np.linalg.lstsq(m.base,flux-r['prf']*m.h,rcond=None)[0]
            for t, y, h in zip(m.dt,flux-trend,m.h):
                lcs.append(dict(sector=a.s, cycle=r['cycle'], hours=t*24, ppm=y,
                                template=h, noise=a.sigma['prf']))
            side = [abs(m.dt)<WIDTH/2, (m.dt>=-1.5*WIDTH)&(m.dt<-WIDTH/2),
                    (m.dt>WIDTH/2)&(m.dt<1.5*WIDTH)]
            w = sum(sign*mask/mask.sum() for sign,mask in zip([1.,-.5,-.5],side))
            adjacent.append(dict(used=True, prf=w@flux, error=np.linalg.norm(w)*a.sigma['prf']))
            for hours in np.unique(np.append(np.arange(1., 8.01, .1), WIDTH*24)):
                h = pulse(m.dt,hours/24,a.cad)
                hp = h-m.base@np.linalg.lstsq(m.base,h,rcond=None)[0]
                w = hp/(hp@hp)
                shapes.append(dict(hours=hours, used=True, prf=w@flux,
                                   error=np.linalg.norm(w)*a.sigma['prf']))
    profile = [dict(hours=t, **stack([r for r in shapes if r['hours']==t]))
               for t in sorted(set(x['hours'] for x in shapes))]
    nominal = next(r for r in profile if r['hours']==WIDTH*24)
    assert np.isclose(nominal['height'], stack(good)['height'])
    return curve, controls, profile, lcs, stack(adjacent)


def registered(a, img, axis):
    e, n = np.meshgrid(axis,axis)
    pix = np.linalg.solve(a.sky,np.stack([e.ravel(),n.ravel()]))+a.xy[:,None]
    return map_coordinates(img.reshape(9,9),pix[::-1],order=1,mode='constant',
                           cval=np.nan).reshape(e.shape)


def maps_and_rows(aa, good):
    axis = np.arange(-56.,57.,2.)
    w, frames, predicted, refs = [], [], [], []
    for r in good:
        a = next(x for x in aa if x.s==r['sector'])
        delta = r['_delta']
        nuisance = np.column_stack([SKY,a.motion])@(a.op['prf']@delta)[1:]
        r['_clean'] = delta-nuisance
        r['_residual'] = r['_clean']-a.prf*stack(good)['height']
        r['_reference'] = a.ref
        r['_center'] = a.xy
        r['_prf'] = a.prf
        w.append(r['error']**-2)
        frames.append(registered(a,r['_clean'],axis))
        predicted.append(registered(a,a.prf*stack(good)['height'],axis))
        refs.append(registered(a,(a.ref-np.median(a.ref))/a.level,axis))
    def mean(cubes):
        x = np.array(cubes)
        return np.nansum(x*np.array(w)[:,None,None],axis=0)/np.einsum('ijk,i->jk',np.isfinite(x),w)
    return axis, mean(refs), mean(frames), mean(predicted)


def qlp(aa, good, inputs):
    """Audit an independently reduced product from the same exposures."""
    from urllib.parse import quote
    catalog = RAW/'mast/observations_tic_52869343.json'
    inputs.add(catalog)
    uris = {r['sequence_number']:r['dataURL'] for r in obj(catalog)['data']
            if r['provenance_name']=='QLP'}
    assert sorted(uris)==[6,7,33,34,87]
    measures = []
    for a in aa:
        if a.s not in uris:
            continue
        uri = uris[a.s]
        path = RAW/'candidate_52869343_qlp'/uri.split('/')[-1]
        if not path.exists():
            temp = path.with_suffix('.part')
            status = http('https://mast.stsci.edu/api/v0.1/Download/file?uri='+quote(uri,safe=''),
                          temp,max_time=120)
            if status['http_status']!='200' or status['curl_exit']:
                raise RuntimeError(status)
            assert fits.getval(temp,'SECTOR')==a.s
            temp.replace(path)
        inputs.add(path)
        assert fits.getval(path,'SECTOR')==a.s and '52869343_' in path.name
        d = fits.getdata(path,1)
        corrected = 'KSPSAP_FLUX' if 'KSPSAP_FLUX' in d.names else 'DET_FLUX'
        for name,k in [('sap','SAP_FLUX'),('detrended',corrected)]:
            ok = (d['QUALITY']==0)&np.isfinite(d['TIME'])&np.isfinite(d[k])
            t, y = d['TIME'][ok],d[k][ok].astype(float)
            assert np.all(np.diff(t)>0)
            y = (y/np.median(y)-1)*1e6
            ctrl = []
            for tc in a.times:
                b, _ = contrast(t,tc,a.cad)
                if b is not None:
                    ctrl.append(b.w@y[b.sl]/b.norm)
            assert len(ctrl)>80
            for r in good:
                if r['sector']!=a.s:
                    continue
                b, _ = contrast(t,r['center_btjd'],a.cad)
                item = dict(sector=a.s, cycle=r['cycle'], extraction=name, column=k, used=b is not None)
                if b is not None:
                    item.update(prf=b.w@y[b.sl],error=b.norm*mad(np.array(ctrl)))
                measures.append(item)
    return measures


def run(dest):
    dest.mkdir(parents=True,exist_ok=True)
    aa, rows, inputs, bad = setup()
    trials = events(aa, keep_images=True)
    good = [r for r in trials if r['used']]
    assert len(trials)==13 and len(good)==12 and len(set(r['cycle'] for r in good))==12
    assert [r['cycle'] for r in trials if not r['used']]==[132]
    # Repeat the later image cut and its unmasked counterpart in the saved record.
    unmasked = events(aa,raw=True)
    for r in trials:
        if r['used']:
            r['unmasked'] = next(x['prf'] for x in unmasked if x['cycle']==r['cycle'])
    rng = np.random.default_rng(SEED)
    null = combine(aa,good,rng,20000)
    primary = stack(good)
    report = dict(tic='52869343', source_id=SID, period=P, t0=T0, width_hours=24*WIDTH,
                  primary=primary, sensitivity=sensitivity(aa,good),
                  sector_resampling=dict(n=len(null), mean=np.mean(null), sd=np.std(null),
                        q=np.percentile(null,[.5,2.5,16,50,84,97.5,99.5]), maximum=max(null),
                        at_least_observed=int(sum(null>=primary['height']))))
    report['gaia'], rv = gaia(aa, inputs, rng)
    measurements = qlp(aa,good,inputs)
    table(dest/'qlp.csv',[dict(sector=r['sector'],cycle=r['cycle'],used=r['used'],
                                column=r['column'], ppm=r.get('prf'),error=r.get('error'))
                          for r in measurements])
    for name in ('sap','detrended'):
        report['sensitivity']['qlp_'+name] = stack([r for r in measurements if r['extraction']==name])
    curve, report['phase_shifts'], profile, lcs, report['adjacent'] = scan(aa,good)
    report['width_peak'] = max(profile,key=lambda r:r['snr'])
    report['localization'] = {}
    maps = {}
    for key in ('prf','plain'):
        loc, gaia_rows, subsets, maps[key] = localize(aa,good,rows,key)
        mags = {str(x['GAIA']):float(x['Tmag']) for x in obj(RAW/'mast'/('tic_'+SID+'.json'))['data']}
        for r in gaia_rows:
            if r['source_id'] in mags:
                r['Tmag'] = mags[r['source_id']]
                r['required_fractional_change'] = r['amp_target_ppm']*1e-6*10**(.4*(r['Tmag']-mags[SID]))
        report['localization'][key] = loc
        table(dest/f'sources_{key}.csv',gaia_rows)
        table(dest/f'positions_{key}.csv',subsets)
    axis, ref, delta, expected = maps_and_rows(aa,good)
    table(dest/'masked.csv',bad)
    table(dest/'events.csv',[{k:v for k,v in r.items() if not k.startswith('_')} for r in trials])
    table(dest/'sectors.csv',[a.cal for a in aa])
    table(dest/'lightcurve.csv', lcs)
    table(dest/'phase.csv', curve)
    table(dest/'width.csv', profile)
    table(dest/'sensitivity.csv', [dict(test=k, **v) for k,v in report['sensitivity'].items()])
    np.savez_compressed(dest/'images.npz', axis=axis, reference=ref, delta=delta, predicted=expected,
                        map_axis=maps['prf'][1], score=maps['prf'][0], positions=maps['prf'][2],
                        plain_score=maps['plain'][0], plain_positions=maps['plain'][2],
                        null=null, rv=np.array(rv), cycles=np.array([r['cycle'] for r in good]),
                        **{k[1:]+'_native':np.array([r[k] for r in good]) for k in good[0] if k.startswith('_')})
    report['scope'] = ('Exploratory reanalysis of discovery exposures. The errors use the dispersion of '
                       'out-of-conjunction measurements per sector. Shifted windows overlap. No survey '
                       'trials correction, PRF systematics calibration or companion identification.')
    dump(dest/'summary.json',report)
    inputs.update(ROOT/p for p in [
        'scripts/pixels/tic52869343.py','scripts/pixels/plot_tic52869343.py',
        'scripts/pixels/inspect_prf_centroids.py',
        'scripts/pixels/inspect_382044802_pixels.py','scripts/common/archive.py'])
    dump(dest/'inputs.json',dict(sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(inputs)},
                                 versions={x:version(x) for x in
                                           ['numpy','scipy','astropy','matplotlib','TESS_PRF']},
                                 seed=SEED))
    print(json.dumps({k:v for k,v in report.items() if k not in ('sensitivity','gaia')}, default=plain))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=DEST)
    run(parser.parse_args().outdir)
