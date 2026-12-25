"""Repeat the catalog centroid test at each of the twelve selected pulse epochs.

Run from the survey checkout with PYTHONPATH=.:docs. The TESScut images
and detector calibration are the original survey inputs. The standard
catalog field reader requests the 2MASS J cutout if it is missing.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import csv
import json

import numpy as np

import fields
import freeze
import localize
from targets import ROOT, CACHE, read

CAT = ROOT / 'catalogs/tic274625582'
TIC = '274625582'


def measure():
    meta = json.loads((CAT / 'inputs.json').read_text())
    star, pulse = meta['stars'][0], meta['pulse']
    assert meta['tic_id'] == TIC and pulse['model_id'] == 'valid.dense.chord'
    jobs = []
    for v in read(ROOT / 'catalogs/selection6/lead_orbit_visits.csv'):
        if v['model_id'] != pulse['model_id'] or v['status'] != 'measured':
            continue
        s = int(v['sector'])
        path, = [p for p in meta['inputs'] if f'tess-s{s:04d}-' in p and p.endswith('astrocut.fits')]
        assert freeze.sha(ROOT / path) == meta['inputs'][path]
        jobs.append((star, (TIC, f'{TIC}-pulse-s{s}', s, float(v['btjd']),
                            float(pulse['width']), float(pulse['ppm']), path)))
    assert len(jobs) == 12
    localize.DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(partial(localize.fit, reference_radius=2.5), jobs))
    records = []
    for _, (_, key, s, t, width, ppm, path) in jobs:
        m = json.loads((localize.DIR / (key+'.json')).read_text())
        assert (m['sector'], m['center'], m['width'], m['injection_ppm'], m['sha256']) == (
            s, t, width, ppm, meta['inputs'][path])
        records.append(m)
    return records, star


def freeze_positions(dest):
    records, star = measure()
    dest.mkdir(exist_ok=True, parents=True)
    assert fields.field((TIC, star)) == (TIC, True)
    raw_field = CACHE / 'fields' / f'{TIC}.fits'
    arrays = {'field': freeze.field_image(TIC)}
    pins = {'url': fields.field_url(star), 'field_sha256': freeze.sha(raw_field),
            'cutouts': {}, 'calibration': {}}
    rows = []
    for i, m in enumerate(records):
        assert m['success'] and len(m['mocks']) == 67 and all(x[3] for x in m['mocks'])
        assert np.linalg.norm(m['reference_arcsec']) < 4 and m['reference_radius'] == 2.5
        pins['cutouts'][m['path']] = m['sha256']
        for f in m['prf']:
            assert freeze.sha(ROOT / f['path']) == f['sha256']
            pins['calibration'][f['path']] = f['sha256']
        mock = np.array([v[1:3] for v in m['mocks']])
        arrays['mock'+str(i)] = mock
        arrays['epochs'+str(i)] = np.array([v[0] for v in m['mocks']])
        for k in ['difference', 'reference_xy', 'excess_xy']:
            arrays[k+str(i)] = np.array(m[k])
        east, north = m['offset_arcsec']
        radius = np.hypot(east, north)
        limit = np.quantile(np.linalg.norm(mock, axis=1), .95)
        rows.append(dict(tic_id=TIC, sector=m['sector'], center_btjd=m['center'],
                         width_days=m['width'], east_arcsec=east, north_arcsec=north,
                         radius_arcsec=radius, injection_p95_arcsec=limit, inside_p95=int(radius<=limit),
                         mock_count=len(mock), injection_ppm=m['injection_ppm'],
                         mock_boundary=sum(v[4] for v in m['mocks']), boundary=int(m['boundary']),
                         supplemental=int(m['supplemental']), n_in=m['counts'][0],
                         n_before=m['counts'][1], n_after=m['counts'][2],
                         reference_east_arcsec=m['reference_arcsec'][0],
                         reference_north_arcsec=m['reference_arcsec'][1]))
    np.savez_compressed(dest/'positions.npz', **arrays)
    (dest/'sources.json').write_text(json.dumps(pins, indent=2)+'\n')
    with (dest/'positions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), 'visits, outside 95th percentile in',
          [r['sector'] for r in rows if not r['inside_p95']])


if __name__ == '__main__':
    freeze_positions(CAT / 'pulse')
