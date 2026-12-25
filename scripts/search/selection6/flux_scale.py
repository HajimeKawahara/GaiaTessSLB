"""Compare fixed-aperture differences to the total light expected from each TIC.

Use the literature TESS zero point to put the contrast in e-/s on the
same scale as each target. This is a sensitivity diagnostic. TIC
magnitudes, unresolved blends, varying sky, aperture losses and the dark
photocenter interpretation limit comparisons to the conditional 99.5th
percentile of the point-lens scale. Retain failed visits in the output.

https://tess.mit.edu/public/tesstransients/pages/readme.html
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip

from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
import numpy as np

from scripts.pixels.tic52869343 import catalog_positions
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import ROOT, load, sha, dump

ZERO = 20.44
SKIES = ('median', 'fixed')


def expected(mag):
    return 10.**(.4*(ZERO-mag))


def convert(visit):
    """Scale the net variable aperture counts by the expected full flux."""
    base = dict(visit)
    if visit['reason'] != 'measured':
        return base
    for sky in SKIES:
        level = visit[sky+'_baseline_eps']
        amp = visit[sky+'_ppm']*level
        error = visit[sky+'_error']*level
        assert level > 0 and error > 0
        base[sky+'_delta_eps'] = amp/1.e6
        base[sky+'_sigma_eps'] = error/1.e6
        if visit['tmag'] is None:
            continue
        rate = expected(visit['tmag'])
        base[sky+'_total_ratio'] = level/rate
        base[sky+'_target_ppm'] = amp/rate
        base[sky+'_target_error'] = error/rate
    return base


def extract(args):
    from . import image_gaps
    from .epoch_checks import pin
    from .roster import index
    sid, s, field, cube, tasks = args
    table = field.with_suffix('.csv')
    pins = {}
    pin(pins, field)
    pin(pins, table, load(field)['sha256'])
    pin(pins, cube)
    meta = load(cube)
    assert meta['source_id'] == sid and meta['sector'] == s
    path = ROOT/meta['path']
    pin(pins, path, meta['sha256'])
    star = index(table)[sid]
    rows = []
    with fits.open(path) as h:
        head = h[1].header
        assert head['SECTOR'] == s and head['TIMESYS'] == 'TDB'
        unit = h[1].columns['FLUX'].unit
        assert unit in ('e-/s','electron/s','electrons/s'), unit
        cad = float(head['TIMEDEL'])
        wcs = WCS(h[2].header)
        data = h[1].data
        t = data['TIME'].astype(float)
        pixels = data['FLUX'].astype(float)
        use = np.isfinite(t) & (data['QUALITY']==0) & np.any(np.isfinite(pixels)&(pixels!=0),axis=(1,2))
        t, frames = t[use], pixels[use]
    assert np.all(np.diff(t)>0)
    for event in tasks:
        c, w, p = (event[k] for k in ['center_btjd','duration_days','period_days'])
        pos, = catalog_positions([star], Time(2457000+c,format='jd',scale='tdb').jyear, wcs)
        assert max(abs(pos-4.)) < 4.
        a = image_gaps.aperture(t, frames, pos, c, w, p, cad)
        rows.append(convert(dict(event, x=pos[0], y=pos[1], **a)))
    return clean(rows), pins


def request(cat, singles, inputs):
    from .single_images import inputs as locate
    from .epoch_checks import pin
    from .roster import records, index
    from .image_visits import find
    for f in (singles, cat/'image_visits.csv.gz', cat/'repeated.csv'):
        pin(inputs, f)
    signed = index(cat/'repeated.csv','event_id')
    with gzip.open(cat/'image_visits.csv.gz', 'rt') as f:
        repeated = list(csv.DictReader(f))
    assert {r['event_id'] for r in repeated} == signed.keys()
    jobs, clocks = defaultdict(list), {}
    for kind, rows in [('single', list(records(singles))), ('repeat', repeated)]:
        for r in rows:
            sid, key, tic = (r[q] for q in ('source_id','event_id','tic_id'))
            source = r if kind=='single' else signed[key]
            s = int(r['sector'])
            assert source['source_id']==sid and source['tic_id']==tic
            if key not in clocks:
                target, star, _, _ = locate(dict(source,sector=s))
                pin(inputs, target)
                tmag = float(star['tmag']) if star.get('tmag') else None
                if tmag is not None and not np.isfinite(tmag):
                    tmag = None
                sample = ROOT/star['orbit_sample_path']
                pin(inputs, sample, star['sample_sha256'])
                with np.load(sample) as z:
                    good = z['detached'] & (z['impact']<1.) & (z['amplitude_point']>0.)
                    amp = z['amplitude_point'][good]*1.e6
                q = np.quantile(amp, .995) if len(amp) and star['primary_scale']=='FLAME' else None
                clocks[key] = dict(event_id=key, source_id=sid, tic_id=tic, sample=source['sample'],
                                  kind=source.get('kind') or 'single', group=kind,
                                  tmag=tmag, tic_match=star['tic_match'], expected_eps=expected(tmag) if tmag else None,
                                  period_days=float(source['period_days']), geometry_draws=len(amp), point_q995_ppm=q)
            if kind=='single':
                _, _, field, cube = locate(r)
            else:
                assert r['omitted_asteroid']=='False' and r['width']==source['preferred_width']
                field, cube = find(sid,'field.json'), find(sid,f's{s:04d}.json')
            job = dict(clocks[key], sector=s, cycle=int(r['cycle']), center_btjd=float(r['center_btjd']),
                       duration_days=float(r['duration_days']), prf_status=r['status'])
            jobs[sid,s,field,cube].append(job)
    return clocks, [(*k,v) for k,v in jobs.items()]


def combine(clock, visits):
    result = dict(clock, visits=len(visits))
    good = [v for v in visits if v['reason']=='measured']
    result['measured'] = len(good)
    if not good or clock['tmag'] is None:
        return result
    for sky in SKIES:
        vals = [dict(sector=v['sector'],cycle=v['cycle'],amplitude_ppm=v[sky+'_target_ppm'],
                     error_ppm=v[sky+'_target_error']) for v in good]
        z = summary(vals)
        result.update({sky+'_'+k:z[k] for k in ['ppm','err','snr','positive','other_snr','chi2dof']})
        result[sky+'_total_ratio'] = np.median([v[sky+'_total_ratio'] for v in good])
        q = clock['point_q995_ppm']
        if q:
            result[sky+'_relative'] = z['ppm']/q
            # Diagnostic only. Allow a target 0.5 mag brighter and subtract
            # two local errors without asserting a statistical confidence level.
            result[sky+'_stress'] = (z['ppm']-2.*z['err'])/(q*10.**.2)
    if clock['point_q995_ppm']:
        result['both_high'] = min(result[s+'_stress'] for s in SKIES)>1.
    return result


def run(sample, smoke, workers, preview):
    if sample!='main':
        from .extension_singles import configure
        configure(sample)
    from . import CAT, OUT
    from .catalog import write
    assert not preview or (sample!='main' and smoke)
    dest = OUT/('smoke/flux_scale' if smoke else 'flux_scale')
    dest.mkdir(exist_ok=True,parents=True)
    root = dest if smoke else CAT
    source = OUT/'smoke/catalog' if preview else CAT
    single = (OUT/'smoke/extension_singles' if preview else CAT)/'single_images.csv'
    pins, files, visits, values = {}, {}, [], defaultdict(list)
    clocks, jobs = request(source, single, pins)
    print('Clocks',len(clocks),'cutouts',len(jobs),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i,(rows,reads) in enumerate(pool.map(extract,jobs,chunksize=4),1):
            for k,h in reads.items():
                assert pins.setdefault(k,h) == h
            visits.extend(rows)
            for r in rows:
                values[r['event_id']].append(r)
            if i%100==0:
                print(i,'cutouts',len(visits),'visits',flush=True)
    assert values.keys()==clocks.keys()
    assert len(visits)==len({(r['event_id'],r['sector'],r['cycle']) for r in visits})
    data = [combine(v,values[k]) for k,v in clocks.items()]
    for f,rows in [('flux_scale.csv',data),('flux_visits.csv.gz',visits)]:
        write(root/f, clean(rows))
        files[f] = sha(root/f)
    info = dict(events=len(data),visits=len(visits),stars=len({r['source_id'] for r in data}),
                by_method=Counter(r['group'] for r in data),status=Counter(r['reason'] for r in visits),
                measured=sum(r['measured']>0 for r in data),both_high=sum(r.get('both_high',False) for r in data),
                missing_mag=sum(r['tmag'] is None for r in data),zero_point=ZERO)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=clean(info)))
    print(info,flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['main','faint','edge'])
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
