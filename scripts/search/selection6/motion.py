"""Test whether a moving Solar System source explains a candidate pulse.

Use the independently identified object and its JPL Horizons positions as
seen from TESS. At every time project out the fixed star before estimating
the moving flux. Estimate the contribution to a fixed-star pulse extraction
from this one constant brightness and the frozen trajectory. Use time shifts
on the same sector to measure the scatter of the estimators.
"""
import argparse
from datetime import datetime, timezone
import numpy as np
from astropy.io import fits
from astropy.time import Time
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import contrast, mad
from . import CAT, OUT, ROOT, load, sha, dump
from .roster import BATCHES, records
from .prf import calibrate
from .catalog import write

CASES = {119558: ('14287041_s0044_2519.104918', '2001 VS42'),
         71543: ('63082902_s0046_2561.273900', '2000 CM120'),
         1026: ('422679971_s0004_1414.605500', 'Ingrid'),
         28368: ('422679971_s0097_3958.365456', '1999 GW18')}
TRACK_DAYS = .25
BASELINE_DAYS = .70


def trajectory(root, number):
    meta = load(root / f'{number}.json')
    path = root / f'horizons_{number}.json'
    assert sha(path) == meta['sha256']
    s = load(path)['result']
    assert f'Target body name: {number} ' in s and 'TESS (spacecraft) (-95)' in s
    assert 'Date__(UT)' in s and 'R.A.' in s and 'ICRF' in s
    rows = [x.split(',') for x in s.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()]
    utc = [datetime.strptime(r[0].strip(), '%Y-%b-%d %H:%M:%S') for r in rows]
    time = Time(utc, scale='utc').tdb.jd - 2457000.
    assert np.all(np.diff(time) > 0)
    return time, np.array([r[3:6] for r in rows], float).T


def positions(file, a, time, track, ra_dec_v):
    d = fits.getdata(ROOT / load(file)['path'], 1)
    good = np.isfinite(d['TIME']) & np.isfinite(d['TIMECORR'])
    corr = np.interp(time, d['TIME'][good], d['TIMECORR'][good])
    # The spacecraft receives the photons before adding a field-dependent
    # light travel time. Horizons times refer to the observer.
    local = time - corr
    assert np.min(local) >= track[0] and np.max(local) <= track[-1]
    ra, dec, v = [np.interp(local, track, x) for x in ra_dec_v]
    xy = np.array(a.wcs.world_to_pixel_values(ra, dec)).T + [a.cal['dx'], a.cal['dy']]
    return xy, v, local


def spatial(projection, source):
    """An arbitrary brightness variation of the fixed target has zero response."""
    q = projection @ source
    out = projection - np.outer(q, q @ projection)/(q @ q)
    assert np.max(abs(out @ source)) < 1.e-9
    return out


def coefficients(projection, profiles, t):
    # An unknown constant and drift per pixel are also nuisance parameters.
    h = profiles @ projection.T
    basis = np.column_stack((np.ones(len(t)), t - np.mean(t)))
    v = h - basis @ np.linalg.lstsq(basis, h, rcond=None)[0]
    result = (v @ projection) / np.sum(v*v)
    assert np.isclose(np.sum(result*profiles), 1.)
    return result


def fit_image(a, file, track, center, w):
    t, y = a.raw
    # Restrict to quality-zero native cadences, before any displacement
    # rejection which would censor the asteroid itself.
    data = (y - a.ref) * a.units
    half = BASELINE_DAYS
    m, cnt = contrast(t, center, a.cad, w, half)
    assert m is not None, cnt
    local = t[m.sl]
    path, mag, corrected = positions(file, a, local, *track)
    radius = np.linalg.norm(path - a.xy, axis=1)
    near = np.flatnonzero(abs(local - center) < TRACK_DAYS)
    assert len(near) >= 12
    minimum = int(np.argmin(radius))
    mid = int(np.argmin(abs(local - center)))
    # Exposure integration is especially important for 30 minute cadence.
    samples = np.zeros((len(local), 81))
    def model(xy):
        # No overlap between the tabulated 13 pixel PRF and the 9 pixel stamp.
        center_pixel = np.floor(xy + .5)
        if (center_pixel < -6).any() or (center_pixel > 14).any():
            return np.zeros(81)
        return a.model(xy)
    for dx in (np.arange(5) - 2)*a.cad/5:
        x, _, _ = positions(file, a, local[near]+dx, *track)
        samples[near] += np.stack([model(xy) for xy in x])/5
    assert np.max(samples) > 0 and np.isfinite(samples).all()
    proj = spatial(a.proj['prf'], a.prf)
    k = coefficients(proj, samples[near], local[near])
    rev = coefficients(proj, samples[near][::-1], local[near])
    assert np.max(abs(k @ a.prf)) < 1.e-9
    # Map the moving sky source back onto exactly the fixed target estimator.
    operation = a.op['prf'][0]
    coupling = samples @ operation
    response = m.w @ coupling
    star = data @ operation
    def measure(j):
        times = local - center + j
        pos = np.searchsorted(t, times)
        hi, lo = np.minimum(len(t)-1, pos), np.maximum(pos-1, 0)
        idx = np.where(abs(t[hi]-times) < abs(t[lo]-times), hi, lo)
        valid = abs(t[idx]-times) < .52*a.cad
        if not np.all(valid[near]) or np.mean(valid) < .97:
            return None
        cut = data[idx[near]]
        f, r = np.sum(k*cut), np.sum(rev*cut)
        # The weights and time sampling stay fixed across control trials.
        fixed = m.w @ star[idx]
        return np.array([f, r, fixed, fixed-f*response])
    observed = measure(center)
    assert observed is not None
    shifts = []
    for tc in np.arange(t[0]+half, t[-1]-half, max(.06, 2*a.cad)):
        if abs(tc-center) > 2*half:
            b = measure(tc)
            if b is not None:
                shifts.append(b)
    assert len(shifts) >= 15, (len(shifts), cnt)
    offsets = np.array(shifts)
    data_out = {}
    for col, tag in enumerate(('moving', 'reversed', 'target', 'corrected')):
        u = offsets[:, col]
        data_out[tag+'_ppm'] = observed[col]
        data_out[tag+'_error'] = mad(u)
        data_out[tag+'_ge'] = int(sum(u >= observed[col]))
        data_out[tag+'_baseline'] = np.median(u)
    # Per-frame values displayed against a common baseline.
    baseline = np.vander(m.dt/half, 3, increasing=True)
    fixed_curve = star[m.sl]
    predicted = observed[0]*coupling
    residual = fixed_curve - predicted
    beta = np.linalg.lstsq(baseline, residual - observed[3]*m.h, rcond=None)[0]
    trend = baseline @ beta
    relative = t[m.sl] - center
    assert np.isclose(m.w @ (fixed_curve-trend), observed[2])
    assert np.isclose(m.w @ (residual-trend), observed[3])
    # Stamps before, during, and after closest approach. Remove the fitted
    # sky and pointing terms while preserving the flux in the target PRF.
    stamps = []
    # The display reference is local to this visit. Fit a line to each
    # pixel using only the two flanks outside the trajectory window.
    flank = abs(relative) > TRACK_DAYS
    design = np.column_stack((np.ones(len(relative)), relative))
    ref = design @ np.linalg.lstsq(design[flank], data[m.sl][flank], rcond=None)[0]
    distance_rate = np.median(np.linalg.norm(np.diff(path, axis=0), axis=1)/np.diff(relative))
    delay = min(.067, 2.5/distance_rate)
    for offset in (-delay, 0., delay):
        use = abs(relative - (relative[minimum]+offset)) <= max(1.1*a.cad, .019)
        if not use.any():
            use[np.argmin(abs(relative - (relative[minimum]+offset)))] = True
        image = np.mean((data[m.sl]-ref)[use], axis=0)
        nuisance = np.eye(81) - a.noise[:, None]*a.proj['prf']
        corrected_image = (image - nuisance @ image).reshape(9, 9)
        stamps.append(dict(image=corrected_image.tolist(), hour=np.mean(relative[use])*24,
                           xy=np.mean(path[use], axis=0).tolist()))
    row = dict(n=len(near), controls=len(shifts), center_pixels=radius[mid],
               minimum_pixels=radius[minimum], nearest_btjd=local[minimum],
               V=mag[mid], response=response, implied_ppm=observed[0]*response, **data_out)
    raw = dict(xy=path.tolist(), target=a.xy.tolist(), local_tdb=corrected.tolist(), time=local.tolist(),
               target_ppm=(fixed_curve-trend).tolist(), modeled_ppm=predicted.tolist(),
               corrected_ppm=(residual-trend).tolist(), offsets=offsets.tolist(), stamps=stamps)
    return row, raw


def analyze(number, name, tag, base, smoke):
    folder = OUT / 'skybot' / tag
    meta = load(folder / 'query.json')
    sid, sector = meta['source_id'], meta['sector']
    assert sha(folder / 'response.json') == meta['sha256']
    if (folder/'jpl_id.json').exists():
        choices = load(folder/'jpl_id.json')['reply']['data_second_pass']
        assert str(number) in {a[0].split()[0] for a in choices}
        origin = 'JPL'
    else:
        assert number in {a.get('Num') for a in load(folder / 'response.json')}
        origin = 'SkyBoT'
    sources = [f for f in folder.glob('*.json')]
    path = base / 'sectors' / f'{sid}_s{sector:04d}.json'
    search = load(path)
    near = [r for r in search['events'] if r['score'] >= 6 and abs(r['center_btjd'] - meta['btjd']) < .03]
    assert len(near) == 1
    hit = near[0]
    c, w = hit['center_btjd'], hit['duration_days']
    star = base/'targets'/(sid + '.json')
    t = load(star)['match']
    source = base / 'imaging' / sid
    field = source / 'field.csv'
    members = sorted(records(field), key=lambda r: r['source_id'] != sid)
    assert members[0]['source_id'] == sid and sha(field) == load(source / 'field.json')['sha256']
    file = source / f's{sector:04d}.json'
    a = calibrate(file, members, c, float(t['period_days']), w)
    row, image = fit_image(a, file, trajectory(folder, number), c, w)
    key = f"{hit['label']}_t{c:.6f}_d{w:.6f}"
    row = dict(event_id=key, source_id=sid, tic_id=t['tic_id'], sector=sector, detection_btjd=c,
               width=w, number=number, designation=name, identification=origin,
               survey_score=hit['score'], survey_ppm=hit['amplitude_ppm'], **row)
    sources += [path, star, field, source/'field.json', file]
    pins = {str(f.relative_to(ROOT)): sha(f) for f in sources}
    pins.update(a.cal['inputs'])
    out = OUT / ('smoke/motion' if smoke else 'motion')
    dump(out / f'{number}.json', clean(dict(measurement=row, calibration=a.cal, inputs=pins, **image)))
    print(t['tic_id'], sector, number, 'epochs', row['n'], row['controls'],
          'min px', round(row['minimum_pixels'], 2), 'moving flux', round(row['moving_ppm']),
          round(row['moving_error']), 'fixed', round(row['target_ppm']), round(row['target_error']),
          'residual', round(row['corrected_ppm']), round(row['corrected_error']), flush=True)
    return row


def figures(directory, dest, rows, smoke):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.lines import Line2D

    ink, blue, red, teal = '#163044', '#1e659b', '#ac461c', '#007466'
    mpl.rcParams.update({'font.family':'DejaVu Sans', 'text.color':ink, 'axes.labelcolor':ink,
                         'axes.spines.right':False, 'axes.spines.top':False, 'axes.edgecolor':'#b2c3d3',
                         'xtick.color':ink, 'ytick.color':ink, 'xtick.labelsize':8.5, 'ytick.labelsize':8.5,
                         'pdf.fonttype':42})
    with PdfPages(dest/'asteroids.pdf', metadata={'Title':'TESS and Solar System objects',
                   'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)}) as pdf:
        for page in range(0, len(rows), 2):
            fig = plt.figure(figsize=(10.6, 11.7))
            tx = fig.text
            tx(.057, .968, 'SELECTION 6     /     TESS DIFFERENCE IMAGES', fontsize=9,
               weight='bold', color=teal)
            tx(.945, .968, f'{page//2+1:02d}    /    {(len(rows)+1)//2:02d}', ha='right', fontsize=9)
            title = 'One star, two different asteroids' if rows[page]['number'] == 1026 else 'Motion across a pulse window'
            tx(.055, .929, title, fontsize=22, weight='bold')
            tx(.057, .905, 'Circles follow JPL Horizons from TESS. Crosses mark Gaia positions. Red shows excess flux above a local baseline.',
               fontsize=9.6)
            for i, r in enumerate(rows[page:page+2]):
                q = load(directory / f"{r['number']}.json")
                height = .868 - i*.392
                fig.add_artist(Line2D([.057,.945],[height+.012]*2, transform=fig.transFigure,
                                      lw=.9, color='#adc0cb'))
                tx(.057, height-.016, f"TIC {r['tic_id']}    /    Sector {r['sector']}", fontsize=14, weight='bold')
                label = f"({r['number']}) {r['designation']}"
                tx(.945, height-.015, label, ha='right', fontsize=13, color=red, weight='bold')
                x0, y0 = q['target']
                limit = max(abs(np.asarray(b['image'])).max() for b in q['stamps'])
                for j, b in enumerate(q['stamps']):
                    ax = fig.add_axes([.05+j*.151, height-.176, .144, .128])
                    ax.imshow(b['image'], origin='lower', vmin=-limit*.85, vmax=limit*.85,
                              cmap='RdBu_r', interpolation='nearest')
                    ax.plot(*b['xy'], 'o', mfc='none', mec='#07344f', mew=1.35, ms=16)
                    ax.plot(x0, y0, '+', c='white', ms=12, mew=3.5)
                    ax.plot(x0, y0, '+', c='#1e5266', ms=11, mew=1.6)
                    ax.set(xlim=(-.5,8.5), ylim=(-.5,8.5), xticks=[], yticks=[])
                    ax.set_xlabel(f"{b['hour']:+.1f} h", fontsize=9.2, labelpad=4)
                    for spine in ax.spines.values():
                        spine.set_visible(False)
                tx(.535, height-.061, f"Pulse center     BTJD {r['detection_btjd']:.5f}", fontsize=10.8, weight='bold')
                tx(.535, height-.088, f"Closest separation     {r['minimum_pixels']:.2f} pixel      ·      V {r['V']:.1f}", fontsize=10.4)
                for j, (label, field, color) in enumerate([('Target fit','target',blue),
                                                           ('After subtraction','corrected',teal)]):
                    ypos = height-.124-.031*j
                    tx(.535, ypos, label, fontsize=10, color=color)
                    tx(.94, ypos, f"{r[field + '_ppm']:+,.0f}  ±  {r[field + '_error']:,.0f} ppm", fontsize=11.2,
                       color=color, ha='right', weight='bold')
                tx(.535, height-.187, f"Empirical scatter from {r['controls']} shifted windows", fontsize=9, color='#5c7181')
                ax = fig.add_axes([.12, height-.331, .818, .115])
                t = (np.array(q['time'])-r['detection_btjd'])*24
                ax.axvspan(-12*r['width'], 12*r['width'], facecolor='#dceaf4', alpha=.52, zorder=-1)
                ax.axhline(0.,color='#899daa',lw=.65)
                for field, color in [('target_ppm', blue),('corrected_ppm',teal)]:
                    y = np.array(q[field])
                    show = abs(t)<6
                    step = max(.22, np.median(np.diff(t))*1.1)
                    groups = np.arange(-6,6,step)
                    agg = []
                    for g in groups:
                        use = (t >= g) & (t < g+step) & show
                        if np.any(use):
                            agg.append([np.mean(t[use]), np.mean(y[use])])
                    tx0, h0 = np.array(agg).T
                    ax.plot(tx0, h0, '.', ms=5.5, color=color, alpha=.9)
                ax.plot(t, q['modeled_ppm'], color=red, lw=1.6)
                ax.set(xlim=(-5.9,5.9), ylabel='ppm', xlabel='Hours from the fitted center')
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
                ax.grid(axis='y', lw=.45, color='#d3dfea')
            legend = [Line2D([0],[0], color=c, marker='o' if j != 1 else '', ms=5,
                              lw=0 if j != 1 else 2) for j,c in enumerate([blue,red,teal])]
            fig.legend(legend, ['Target extraction','Moving contribution','After subtraction'], ncol=3,
                       loc='lower left', bbox_to_anchor=(.046,.052), frameon=False, fontsize=10)
            msg = ('The positive control TIC 63082902 has a known overlap. Its contaminated visit stays masked in the repeat check.'
                   if page == 0 else 'Two distinct asteroids crossed the same field about 21 orbital cycles apart. Neither event yields a repeat after subtraction.')
            tx(.057,.042,msg,fontsize=8.8)
            tx(.057,.025,'Moving flux uses only image components orthogonal to the target. Errors exclude trajectory, scene and PRF systematics.',
               fontsize=8.8,color='#5c7181')
            pdf.savefig(fig,dpi=150)
            if smoke:
                fig.savefig(directory / f'page{page//2+1}.png', dpi=100)
            plt.close(fig)


def run(smoke):
    rows = [analyze(number, name, tag, OUT, smoke) for number, (tag, name) in CASES.items()]
    dest = OUT / 'smoke/motion' if smoke else CAT
    write(dest / 'asteroids.csv', clean(rows))
    directory = dest if smoke else OUT / 'motion'
    figures(directory, dest, rows, smoke)
    dump(directory / 'summary.json', dict(events=len(rows), objects=len(CASES),
         individual={str(r['number']):sha(directory / f"{r['number']}.json") for r in rows},
         figures=sha(dest / 'asteroids.pdf'), results=sha(dest / 'asteroids.csv')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
