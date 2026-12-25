"""Freeze 30-minute measurements from the local Selection 6 archive.

Run with the archival checkout on PYTHONPATH. The public follow-up starts
at the resulting NPZ and does not need the large FITS or survey caches.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
from astropy.io import fits
from astropy.time import Time

from scripts.pixels.tic52869343 import catalog_positions
from scripts.search.selection6 import CAT, OUT, ROOT, sha, load
from scripts.search.selection6 import lead_map as lm, repeat_test, scene_fit


def group(t, cadence, values):
    n = round(1 / (48 * cadence))
    assert n in (1, 3, 9, 15)
    # Never wrap a downlink gap into an exposure. Small changes in the
    # barycentric correction are much shorter than half a cadence.
    ix = np.rint((t - t[0]) / cadence).astype(int)
    assert np.all(np.diff(ix) > 0)
    groups = ix // n
    start, count = np.unique(groups, return_index=True, return_counts=True)[1:]
    ok = count * 2 > n
    assert np.max(t[start + count - 1] - t[start]) < 1 / 48.
    def average(x):
        v = np.add.reduceat(x, start, axis=0)
        return (v.T / count).T[ok]
    return average(t), count[ok].astype('u1'), average(values).astype('f4')


def stellar_times(cut, pipe, time, cad):
    left, right = [fits.getdata(ROOT / name, 1) for name in (cut, pipe)]
    i = np.searchsorted(left['TIME'], time)
    assert np.allclose(left['TIME'][i], time, atol=1e-8, rtol=0.)
    obs = time - left['TIMECORR'][i]
    t = right['TIME'] - right['TIMECORR']
    use = np.flatnonzero(np.isfinite(t))
    j = np.searchsorted(t[use], obs).clip(1, len(use)-1)
    j -= abs(t[use[j-1]] - obs) < abs(t[use[j]] - obs)
    j = use[j]
    assert np.max(abs(t[j] - obs)) < .25 * cad and np.min(np.diff(j)) > 0
    values = [right[k][j].astype(float) for k in
              ('SAP_BKG','POS_CORR1','POS_CORR2','MOM_CENTR1','MOM_CENTR2')]
    return right['TIME'][j].astype(float), np.column_stack([right['QUALITY'][j]==0,*values])


def extract(dest):
    dest.mkdir(parents=True, exist_ok=True)
    pins = {}
    star, clock, _, _, field, ref, _ = lm.inputs(False, pins)
    eps = float(clock['nominal_eps'])
    folder = OUT / 'imaging' / lm.SID
    table = OUT / 'variants' / lm.SID / 'products.csv'
    paths = defaultdict(dict)
    products = defaultdict(list)
    with table.open() as f:
        for row in csv.DictReader(f):
            s = int(row['sector'])
            assert row['source_id'] == lm.SID
            pins[row['path']] = row['sha256']
            paths[s][row['provenance']] = row['path']
            products[s].extend(repeat_test.reductions(row))
    grid = np.array([(x,y) for y in range(-30,31,3) for x in range(-30,31,3)])
    data = {'grid':grid, 'sectors':np.array(sorted(ref))}
    meta = {}
    for s in sorted(ref):
        record = load(folder / f's{s:04d}.json')
        path = record['path']
        assert ref[s]['inputs'][path] == record['sha256']
        pins[path] = record['sha256']
        a = lm.df.detector(star, dict(sector=s, file=path, raw_sha256=record['sha256']), pins)
        key = f's{s}_'
        t, aux = stellar_times(path, paths[s]['TESS-SPOC'], a.times, a.cad)
        epoch = Time(2457000.,np.median(t), format='jd', scale='tdb').tcb.jyear
        xy = catalog_positions(field[:3], epoch, a.wcs) + [ref[s]['dx'], ref[s]['dy']]
        delta = (xy - xy[0]) @ a.sky.T
        loc = np.vstack((xy, xy[0] + grid @ np.linalg.inv(a.sky).T))
        profiles = np.stack([a.profile(p) for p in loc])
        pcs = scene_fit.fit(a, profiles[:3].T)[0].components[:,:4]
        frame = (a.pixels - a.ref) * (1e6 / eps)
        u, n, v = group(t, a.cad, np.column_stack((frame, pcs, aux)))
        assert a.shape == (9,9)
        data.update({key+'time':u, key+'count':n, key+'pixels':v[:,:81], key+'pc':v[:,81:85],
                     key+'aux':v[:,85:],
                     key+'proj':a.proj, key+'profiles':profiles.astype('f4'), key+'ref':a.ref,
                     key+'sky':a.sky, key+'positions':xy, key+'offset':delta})
        counts = {}
        raw = [fits.getdata(ROOT / paths[s][k],1) for k in ('QLP','TESS-SPOC')]
        for _, label, times, y, cadence, _ in products[s]:
            if label.endswith('_relax'):
                continue
            if label.startswith('QLP'):
                # TIME in the two products can differ for the same exposure.
                quick, pipe = raw
                i = np.searchsorted(quick['TIME'], times)
                assert np.all(quick['TIME'][i] == times)
                c = quick['CADENCENO'][i]
                j = np.searchsorted(pipe['CADENCENO'], c)
                assert np.all(pipe['CADENCENO'][j] == c)
                times = pipe['TIME'][j].astype(float)
                keep = np.isfinite(times)
                times, y = times[keep], y[keep]
            if label == 'TARS_flux':
                i = np.searchsorted(a.times, times)
                assert np.allclose(a.times[i], times, atol=1e-8, rtol=0.)
                times = t[i]
            x, num, flux = group(times, cadence, y)
            data[key+label] = np.stack([x, num*cadence, flux])
            counts[label] = [len(y),len(x)]
        meta[s] = dict(cadence=float(a.cad), frames=len(t), bins=len(u),
                       source_rates=[eps,ref[s]['reference_e_s']], counts=counts)
        print(s, len(t), len(u), counts['TESS-SPOC_PDC'], flush=True)
    with gzip.open(CAT/'lead_rear_models.csv.gz','rt') as f:
        rear = [r for r in csv.DictReader(f) if r['model_id']=='valid.dense.chord']
    fields = 'index delta phase period front back first second third last'.split()
    data['rear'] = np.array([[float(r[j]) for j in fields] for r in rear])
    with gzip.open(CAT/'lead_grid_choices.csv.gz','rt') as f:
        grid_fits = [{k:float(r[k]) for k in ['sign','period_days','center_btjd','duration_days','ppm','error']}
                     for r in csv.DictReader(f) if r['method']=='union' and r['held']=='all']
    with (CAT/'lead_orbits.csv').open() as f:
        best = next(r for r in csv.DictReader(f) if r['model_id']=='valid.dense.chord')
    assert len(grid_fits)==2 and len(rear)==97
    held_file = CAT/'lead_grid_held.csv.gz'
    with gzip.open(held_file,'rt') as f:
        held = [r for r in csv.DictReader(f) if r['method']=='union']
    files = [table, OUT/'prf'/(lm.SID+'_periodic')/'result.json', folder/'field.csv',
             CAT/'lead_grid_choices.csv.gz', CAT/'lead_rear_models.csv.gz', CAT/'lead_orbits.csv',
             held_file]
    pins.update({str(f.relative_to(ROOT)):sha(f) for f in files})
    np.savez_compressed(dest/'series.npz',**data)
    result = dict(tic_id=lm.TIC, source_id=lm.SID, epochs=grid_fits, pulse=best,
                  rear_columns=fields, stars=field[:3], sectors=meta, held=held,
                  aux_columns=['TESS_SPOC_good_fraction','SAP_BKG','POS_CORR1','POS_CORR2',
                               'MOM_CENTR1','MOM_CENTR2'],
                  series_sha256=sha(dest/'series.npz'), inputs=dict(sorted(pins.items())))
    (dest/'inputs.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    extract(parser.parse_args().destination)
