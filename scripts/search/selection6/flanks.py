"""Test whether a neighboring recurring dip biases the apparent pulse height.

Freeze the event clock and width. Estimate a possible dimming phase from all
other cycles and refit a signed pulse together with the shifted template on
the held-out cycle. This check reuses the selected photometric epochs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

from scripts.pixels.tic52869343 import pulse
from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, load, sha, dump
from .catalog import write
from .opposition import ASTEROID, summaries
from .roster import BATCHES, records


GRID = np.array([(side*offset, width) for side in (-1, 1)
                 for offset in np.arange(10, 39)/20
                 for width in (.20, .30, .45, .65, 1.)])
EXAMPLES = ['4648057553837309184_window', '5702891905305530368_window',
            '1419782601691058304_periodic', '540151652837171072_periodic']


def measure(time, flux, cadence, visit, period):
    """Residualize the trial dimming with respect to trend and central pulse."""
    width, center = visit['duration_days'], visit['center_btjd']
    half = min(.43*period, max(.8, 2.5*width))
    if not (0 < width < half):
        return None
    selected = (abs(time-center) < half) & np.isfinite(flux)
    t = time[selected]-center
    if min(sum(t < -.5*width), sum(t > .5*width)) < 5 or sum(abs(t) < .5*width) < 4:
        return None
    y = 1e6*flux[selected]
    y -= np.median(y)
    noise = visit['noise_ppm']
    assert noise > 0
    basis = np.polynomial.polynomial.polyvander(t/half, 2)
    q, _ = np.linalg.qr(basis)
    h = pulse(t, width, cadence)
    h0 = h - q@(q.T@h)
    hh = h0@h0
    if hh < 1.e-8:
        return None
    height = y@h0/hh
    trial = GRID*width
    phase, duration = trial.T
    g = pulse(t[:, None]-phase, duration, cadence)
    hp = (h0@g)/hh
    g0 = g - q@(q.T@g) - h0[:, None]*hp
    gg = np.sum(g0*g0, axis=0)
    good = ((duration >= 2.0*cadence) & (gg > .2)
            & (abs(phase)+.5*duration < half)
            & ((g > .2).sum(axis=0) >= .65*duration/cadence))
    depth = np.divide(-y@g0, gg, out=np.zeros(len(gg)), where=good)
    scores = depth*np.sqrt(gg)/noise
    naive_err = noise/np.sqrt(hh)
    # Dimming is -depth times a positive template, so the correction adds hp*depth.
    return dict(tc=center, sector=visit['sector'], cycle=visit['cycle'], height=height, error=naive_err,
                noise=noise, hp=hp, depth=depth, good=good, dip_norm2=gg, score=scores,
                t=t, y=y, basis=basis, h=h, width=width, cadence=cadence)


def train(values):
    """A passing grid point needs measurements in at least two training visits."""
    z_raw = np.stack([d['score'] for d in values])
    # A hard cap leaves ties for very deep eclipses at several adjacent shifts.
    score = 8.*z_raw/np.hypot(8., z_raw)
    valid = np.stack([d['good'] for d in values]).astype(int)
    n = valid.sum(axis=0)-valid
    z = (score.sum(axis=0)-score)/np.sqrt(np.maximum(1, n))
    z[n < max(2, .6*(len(values)-1))] = -np.inf
    return [int(np.argmax(a)) if np.max(a) > 0 else None for a in z]


def combine(data, label, error):
    x = np.array([v[label] for v in data])
    err = np.array([v[error] for v in data])
    w = 1/err**2
    return {label:np.average(x, weights=w), error:1/np.sqrt(w.sum()),
            label+'_snr':w@x/np.sqrt(w.sum()), label+'_positive':int(sum(x > 0))}


def assess(values, plot=False):
    details = []
    panels = []
    if len(values) < 3:
        return {}, [], panels
    for r, idx in zip(values, train(values), strict=True):
        if idx is None or not r['good'][idx]:
            continue
        offset, duration = GRID[idx]*r['width']
        dip_err = r['noise']/np.sqrt(r['dip_norm2'][idx])
        height = r['height']
        depth = r['depth'][idx]
        scale = r['hp'][idx]
        h2 = height+scale*depth
        err2 = np.hypot(r['error'], scale*dip_err)
        details.append(dict(sector=r['sector'], cycle=r['cycle'], btjd=r['tc'],
                            offset=offset, dip_width=duration, depth=depth, depth_err=dip_err,
                            before=height, before_err=r['error'], after=h2, after_err=err2,
                            coupling=scale))
        if plot:
            d = pulse(r['t']-offset, duration, r['cadence'])
            delta = r['y'] - r['h']*h2 + depth*d
            baseline = r['basis']@np.linalg.lstsq(r['basis'], delta, rcond=None)[0]
            panels.append(np.array([r['t'], r['y']-baseline, r['y']-baseline+depth*d]))
    if not details:
        return {}, [], panels
    stats = dict(offset_median=np.median([x['offset'] for x in details]),
                 dip_width_median=np.median([x['dip_width'] for x in details]))
    for k in ('before','depth','after'):
        stats.update(combine(details, k, k+'_err'))
    dip = np.array([x['depth']/x['depth_err'] for x in details])
    stats['dip_trimmed'] = (np.clip(dip,-8,8).sum()-np.clip(dip.max(),-8,8))/np.sqrt(max(1,len(dip)-1))
    return clean(stats), clean(details), panels


def job(args):
    case, epoch, plot = args
    sid, tic, key = (case[k] for k in ('source_id','tic_id','event_id'))
    base = BATCHES[case['sample']]
    name = sid+'.json'
    if case['kind'] == 'window':
        path = OUT/'windows/targets'/name
        detail = load(path)['detail']
    else:
        path = base/'screen/targets'/name
        detail = next(r for r in load(path)['detail'] if r['key'] == key)
    assert detail['key'] == key
    preferred = case['preferred_width']
    fits = detail['expected' if preferred == 'pred' else 'measured']['fits']
    _, visits, desc = summaries(fits, tic, epoch)
    data = {}
    inputs = {str(path.relative_to(ROOT)):sha(path)}
    values = []
    for v in visits:
        assert v['series'] == 'raw' and np.isclose(v['duration_days'], float(case['fit_duration_days']))
        sec = v['sector']
        if sec not in data:
            sector_path = base/'sectors'/f'{sid}_s{sec:04d}.json'
            meta = load(sector_path)['sector']
            assert meta['source_id'] == sid and meta['sector'] == sec
            photometry = base/'processed'/(meta['label']+'.npz')
            with np.load(photometry) as z:
                data[sec] = (z['time'], z['flux'], float(meta['search_bin_days']))
            for f in (sector_path, photometry):
                inputs[str(f.relative_to(ROOT))] = sha(f)
        r = measure(*data[sec], v, float(case['period_days']))
        if r:
            values.append(r)
    stats, detail, panels = assess(values, plot)
    result = dict(event_id=key, tic_id=tic, source_id=sid, kind=case['kind'],
                  priority=case['priority'], preferred_width=preferred, width=float(case['fit_duration_days']),
                  removed=desc['removed'], visits=len(visits), measured=len(values), held=len(detail), **stats)
    result['near_dip'] = bool(len(detail) >= 3 and stats['depth_positive'] >= .7*len(detail)
                              and stats['depth_snr'] >= 5 and stats['dip_trimmed'] >= 3)
    result['sensitive'] = bool(result['near_dip'] and stats['before_snr'] >= 4
                               and (stats['after_snr'] < 3 or stats['after'] < .5*stats['before']))
    return result, [dict(event_id=key, **r) for r in detail], inputs, panels


def figures(path, display, samples, smoke):
    from .overview import text, line, INK, BLUE, CLAY, SEA, MUTED, GRID, plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator

    with PdfPages(path, metadata={'Title':'Selection 6 · nearby dimmings',
                                  'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)}) as pdf:
        for page, group in enumerate(display, 1):
            fig = plt.figure(figsize=(8.27,11.69))
            text(fig,.065,.953,'SELECTION 6    /    PROFILE CHECK',9,SEA,bold=True,jp=False)
            text(fig,.93,.953,f"{page:02d}    /    {len(display):02d}",9,MUTED,'right',jp=False)
            text(fig,.065,.906,['隣の減光は、増光にどう影響するか','既知の4天体でも同じ検査を実施'][page-1],18)
            text(fig,.065,.867,'各周期を順に外し、他の周期で見つけた減光の時刻と幅を使って、外した周期の増光を測り直しました。',8.7)
            line(fig,.84)
            text(fig,.26,.816,'局所トレンドを除いた測光値',10,BLUE,'center')
            text(fig,.724,.816,'隣の変動も同時に当てはめた残差 ＋ 増光',10,SEA,'center')
            for i, key in enumerate(group):
                if key not in samples:
                    assert smoke
                    continue
                r, data = samples[key]
                top = .779-i*.166
                text(fig,.065,top,f"TIC {r['tic_id']}    /    {r['held']} visits",10,INK,bold=True,jp=False)
                if not data:
                    text(fig,.94,top,'比較可能な観測なし',8.5,MUTED,'right')
                    continue
                change = f"{r['before']:+,.0f} ± {r['before_err']:,.0f}   →   {r['after']:+,.0f} ± {r['after_err']:,.0f} ppm"
                text(fig,.935,top,'増光の推定値   '+change,9,CLAY if r['sensitive'] else INK,'right')
                dt,before,after = np.hstack(data)
                x = dt/r['width']
                idx = abs(x) < 2.01
                edges = np.linspace(-2,2,69)
                lines = []
                for y in (before,after):
                    bins = np.digitize(x,edges)
                    lines.append(np.array([np.median(y[bins==j]) if np.any(bins==j) else np.nan
                                           for j in range(1,len(edges))]))
                height = max(100., 1.17*np.nanmax(abs(np.array(lines))))
                for j,(col,values) in enumerate(zip((BLUE,SEA),(before,after),strict=True)):
                    ax = fig.add_axes([.095+.46*j, top-.124, .383, .099])
                    ax.axvspan(-.5,.5,color=GRID,alpha=.48)
                    ax.axhline(0,c=MUTED,lw=.7,alpha=.5)
                    ax.plot(x[idx], values[idx], '.',color=col,ms=1.55,alpha=.15,rasterized=True)
                    ax.plot(.5*(edges[1:]+edges[:-1]),lines[j],color=col,lw=1.45)
                    ax.set(xlim=(-2,2),ylim=(-height,height),xticks=[-2,-1,0,1,2])
                    ax.ticklabel_format(style='plain',axis='y')
                    ax.tick_params(axis='both',labelsize=7)
                    ax.yaxis.set_major_locator(MaxNLocator(4,symmetric=True))
            line(fig,.112)
            text(fig,.065,.090,'横軸は増光中心からの時間を採用した幅で割った値。縦軸は相対光度（ppm）。線はビンごとの中央値です。',8.6)
            text(fig,.065,.066,'両図で同じ局所二次式を引き、右だけ隣の成分を差し引きました。薄い帯は増光の幅です。',8.6,MUTED)
            text(fig,.065,.044,'数値は二次式を各モデルで当てはめた結果。誤差は他の周期から決めた位相や幅の不確かさを含みません。',8.6,MUTED)
            pdf.savefig(fig, dpi=150)
            plt.close(fig)


def run(smoke, workers):
    root = OUT/'smoke/catalog' if smoke else CAT
    dest = OUT/'smoke/flanks' if smoke else OUT/'flanks'
    dest.mkdir(parents=True, exist_ok=True)
    controls = [c['event_id'] for c in records(root/'controls.csv')]
    assert len(controls) == 4
    plot_keys = set(EXAMPLES+controls)
    table = {c['event_id']:c for c in records(root/'repeated.csv')}
    if smoke:
        if (OUT/'preview/focus.csv').is_file():
            for a in records(OUT/'preview/focus.csv'):
                if a['event_id'] in EXAMPLES:
                    table[a['event_id']] = a
        table = {k:v for k,v in table.items() if k in plot_keys}
    else:
        assert plot_keys <= table.keys()
    epoch = load(ASTEROID)['center_btjd']
    todo = [(r,epoch,key in plot_keys) for key,r in sorted(table.items())]
    rows, tests, inputs, panels = [], [], {}, {}
    with ProcessPoolExecutor(workers) as pool:
        for r, detail, pins, curves in pool.map(job,todo):
            rows.append(r)
            tests.extend(detail)
            for f,h in pins.items():
                assert inputs.setdefault(f,h) == h
            if r['event_id'] in plot_keys:
                panels[r['event_id']] = r, curves
                print(r,flush=True)
            if len(rows)%50 == 0:
                print('Assessed',len(rows),flush=True)
    write(root/'flanks.csv',rows)
    write(root/'flank_visits.csv.gz',tests)
    dump(dest/'inputs.json',inputs)
    figures(root/'flanks.pdf',[EXAMPLES,controls],panels,smoke)
    counts = dict(preliminary=smoke, events=len(rows), held=len(tests), tested=sum(r['held'] >= 3 for r in rows),
                  near_dip=sum(r['near_dip'] for r in rows), sensitive=sum(r['sensitive'] for r in rows),
                  controls=controls, examples=EXAMPLES, inputs=sha(dest/'inputs.json'),
                  files={f:sha(root/f) for f in ['flanks.csv','flank_visits.csv.gz','flanks.pdf']})
    dump(dest/'summary.json',counts)
    print({k:v for k,v in counts.items() if isinstance(v,int)})


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    run(**vars(parser.parse_args()))
