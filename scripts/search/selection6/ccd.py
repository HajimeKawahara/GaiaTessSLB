"""Check simultaneous residuals in other Selection 6 stars on the same CCD.

The historical comparison ledger has no Sector 111. Use a second reference
ensemble with in-survey coverage for all tested epochs. Do not count the
two ensembles as independent evidence.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from pathlib import Path
import numpy as np
from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_review import clean

from . import OUT, ROOT, CAT, load, sha, dump
from .camera import summarize
from .catalog import write
from .roster import BATCHES, records

LIMIT = 96
MIN_SEPARATION = 120.
DEST = OUT / 'ccd'


def vector(row):
    ra, dec = np.radians([float(row['ra']), float(row['dec'])])
    return [np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)]


def peak_id(e):
    return f"{e['event_id']}_s{int(e['sector']):04d}_t{float(e['btjd']):.7f}"


def flags(scores, side):
    if scores['n'] < 12:
        return False
    n = scores['pos'] if side > 0 else scores['neg']
    return bool(side*scores['median'] >= .65 or n/scores['n'] >= .16)


def choose(target, refs, xyz):
    """Nearest distinct TICs outside two arcminutes, on the same detector."""
    if not refs:
        return []
    ids = set([target['tic_id']]) if target['tic_id'] else set()
    sep = np.linalg.norm(xyz - target['xyz'], axis=1)
    sep = np.degrees(2*np.arcsin(np.clip(.5*sep, 0., 1.)))*3600.
    chosen = []
    for j in np.argsort(sep, kind='stable'):
        x = refs[j]
        k = x['tic_id'] or 'gaia' + x['source_id']
        if sep[j] <= MIN_SEPARATION or x['source_id'] == target['source_id'] or k in ids:
            continue
        ids.add(k)
        chosen.append((x, float(sep[j])))
        if len(chosen) == LIMIT:
            break
    return chosen


def detector(args):
    group, entries, refs = args
    xyz = np.array([m['xyz'] for m in refs])
    values = {}
    rows, sources = [], {}

    def series(x):
        label = x['series']
        if label not in values:
            path = BATCHES[x['sample']] / 'processed' / (label + '.npz')
            assert sha(path) == x['series_sha256']
            with np.load(path) as z:
                values[label] = (z['time'], z['flux'])
            sources[str(path.relative_to(ROOT))] = x['series_sha256']
        return values[label]

    all_fits = []
    for m in entries:
        tc, w = m['btjd'], m['width']
        used = choose(m, refs, xyz)
        on, pipeline, fits = [], [], []
        for comp, sep in used:
            time, flux = series(comp)
            fit = fit_pulse(time, flux, tc, w, bin_days=comp['cadence'])
            if not fit:
                continue
            value = fit['local_snr'], fit['amplitude_ppm']
            on.append(value)
            if comp['provenance'] == m['provenance']:
                pipeline.append(value)
            fits.append([comp['source_id'], comp['series'], sep, *value])
        all_fits.append(dict(key=m['key'], fits=fits))
        row = {k: v for k, v in m.items() if k != 'xyz'}
        row['selected'] = len(used)
        a, b = summarize(on), summarize(pipeline)
        row['bright'] = flags(a, 1) or flags(b, 1)
        row['dim'] = flags(a, -1) or flags(b, -1)
        for prefix, score in [('ccd_', a), ('product_', b)]:
            for k, v in score.items():
                row[prefix + k] = v
        rows.append(row)
    dest = DEST / 'detectors' / ('s%04d_%d_%d.json' % group)
    dump(dest, clean(dict(rows=rows, inputs=sources, records=all_fits)))
    return str(dest.relative_to(ROOT)), sha(dest), len(entries)


def field_rows(smoke, sectors):
    if smoke:
        for p in sorted((OUT/'ledger/targets').glob('*.json')):
            for row in load(p)['sectors']:
                if row['usable'] and (not sectors or row['sector'] in sectors):
                    yield row
        return
    path = OUT / 'ledger/sectors.csv.gz'
    assert sha(path) == load(OUT / 'ledger/summary.json')['sectors_sha256']
    with gzip.open(path, 'rt', newline='') as f:
        for row in csv.DictReader(f):
            if row['usable'] == 'True':
                yield row


def epochs(smoke, selected, coordinates):
    legacy = OUT / 'comparison'
    folder = OUT / 'smoke/weak_singles' if smoke else CAT
    weak = list(records(folder / 'weak_singles.csv'))
    missing = {(x['source_id'], int(x['sector'])) for x in weak
               if not selected or int(x['sector']) in selected}
    groups = defaultdict(list)
    for r in field_rows(smoke, selected):
        sid, s = r['source_id'], int(r['sector'])
        source = coordinates[sid]
        key = s, int(r.get('camera') or 0), int(r.get('ccd') or 0)
        x = dict(source_id=sid, tic_id=r['tic_id'], xyz=source['xyz'], sample=source['sample'],
                 series=r['series'], series_sha256=r['series_sha256'],
                 cadence=float(r['search_bin_days']), provenance=r['provenance'])
        if key[1] and key[2]:
            groups[key].append(x)
        if (sid, s) in missing:
            source.setdefault('weak', {})[s] = key, x
    work = defaultdict(list)
    count = 0
    for p in sorted((legacy/'epochs').glob('*.json')):
        e = load(p)['summary']
        s, sid = int(e['sector']), e['source_id']
        if selected and s not in selected:
            continue
        key = s, int(e.get('cam') or 0), int(e.get('detector') or 0)
        assert p.stem == peak_id(e)
        item = dict(key=p.stem, source_id=sid, tic_id=e['tic_id'], event_id=e['event_id'],
                    sector=s, cam=key[1], ccd=key[2], provenance=e['provenance'], kind=e['kind'],
                    btjd=e['btjd'], width=e['width'], xyz=coordinates[sid]['xyz'],
                    previous=e['common_positive'], previous_ccd_n=e['ccd_n'])
        work[key].append(item)
        count += 1
    if not smoke:
        assert count == load(legacy/'summary.json')['epochs']
    for e in weak:
        sid, s = e['source_id'], int(e['sector'])
        if (sid, s) not in missing:
            continue
        key, x = coordinates[sid]['weak'][s]
        item = dict(key=e['event_id'], source_id=sid, tic_id=e['tic_id'], event_id=e['event_id'],
                    sector=s, cam=key[1], ccd=key[2], provenance=x['provenance'],
                    kind='weak_' + e['direction'], xyz=coordinates[sid]['xyz'],
                    btjd=float(e['center_btjd']), width=float(e['duration_days']))
        work[key].append(item)
    for key in sorted(work):
        yield key, work[key], sorted(groups.get(key, []), key=lambda r: r['source_id'])


def run(smoke, sectors, workers):
    global DEST
    if smoke:
        DEST = OUT / 'smoke/ccd'
    (DEST / 'detectors').mkdir(exist_ok=True, parents=True)
    positions = {r['source_id']: dict(xyz=vector(r), sample=r['sample']) for r in records(CAT/'targets.csv')}
    for sid, value in load(OUT/'bh_outside_fits/results.json').items():
        assert sid not in positions
        positions[sid] = dict(xyz=vector(value['target']), sample='outside_fits')
    pins, rows = {}, []
    with ProcessPoolExecutor(workers) as pool:
        for file, digest, n in pool.map(detector, epochs(smoke, sectors, positions)):
            assert sha(ROOT / file) == digest
            pins[file] = digest
            records_out = load(ROOT / file)['rows']
            assert len(records_out) == n
            rows.extend(records_out)
            if len(pins) % 100 == 0:
                print('Detectors', len(pins), 'epochs', len(rows), flush=True)
    assert len({r['key'] for r in rows}) == len(rows)
    normal = [r for r in rows if not r['kind'].startswith('weak_')]
    down = [r for r in rows if r['kind'] == 'weak_down']
    up = [r for r in rows if r['kind'] == 'weak_up']
    stats = dict(preliminary=smoke, epochs=len(rows), legacy=len(normal),
                 sources=len({r['source_id'] for r in rows}), fits=sum(r['ccd_n'] for r in rows),
                 few=sum(r['ccd_n'] < 12 for r in rows),
                 previously_few=sum(r['previous_ccd_n'] < 12 for r in normal),
                 newly_covered=sum(r['previous_ccd_n'] < 12 <= r['ccd_n'] for r in normal),
                 newly_flagged=sum(r['bright'] and not r['previous'] for r in normal),
                 bright_count=sum(r['bright'] for r in normal),
                 dim_count=sum(r['dim'] for r in normal),
                 weak_up=len(up), weak_up_bright=sum(r['bright'] for r in up),
                 weak_down=len(down), weak_down_dim=sum(r['dim'] for r in down))
    path = (DEST if smoke else CAT) / 'ccd.csv.gz'
    write(path, rows)
    dump(DEST / 'signatures.json', pins)
    dump(DEST / 'summary.json', dict(**stats, signatures=sha(DEST / 'signatures.json'), sha256=sha(path)))
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--sectors', type=int, nargs='+')
    args = parser.parse_args()
    if args.sectors and not args.smoke:
        parser.error('Only use subsets with --smoke')
    run(**vars(args))
