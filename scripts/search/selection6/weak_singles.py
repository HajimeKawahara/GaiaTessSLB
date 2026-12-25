"""Lower-scoring single events in the long-period sample without an NSS astrometric orbit.

Keep this separate from all main trigger counts. At fixed signed peaks,
integrate the number of compatible draws over a uniform phase shift of each
orbit. The result is the expected number of coincident peaks, conditional on
the archived peaks and the assumed phase distribution. It is not a p-value.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np

from scripts.search.selection3_review import clean, local_fit
from . import ROOT, CAT, OUT, dump, load, sha
from .roster import BATCHES, records
from .catalog import write

DEST = OUT / 'weak_singles'


def phase_volume(center, radius):
    """Measure phase intervals covered by exactly n arcs for every n.

    All draws for an event rotate together through one cycle. Integrating
    means even very narrow windows survive without phase-grid aliasing.
    """
    assert len(center) and np.all((radius > 0) & (radius < .5))
    left, right = (center - radius) % 1., (center + radius) % 1.
    edges = np.concatenate(([0.], left, right, [1.]))
    delta = np.repeat([0, 1, -1, 0], [1, len(left), len(right), 1])
    j = np.argsort(edges, kind='stable')
    n = int((left > right).sum()) + np.cumsum(delta[j])[:-1]
    size = np.diff(edges[j])
    mask = size > 0
    lengths = np.bincount(n[mask], weights=size[mask], minlength=len(left) + 1)
    assert math.isclose(lengths.sum(), 1.)
    assert math.isclose(lengths @ np.arange(len(lengths)), 2*radius.sum(), rel_tol=1.e-8, abs_tol=1.e-11)
    return lengths


def relevance(snr, number, total):
    # Ranking only. Neither the empirical S/N nor this statistic is Gaussian.
    return np.round(snr**2 + 2.*np.log(number/total), 8)


def consensus(z, center, width, height, err):
    """Each draw must predict a crossing at the measured width and scale."""
    def scale(model):
        h = model * 1.e6
        return (1.5*h >= height - 2*err) & (.4*h <= height + 2*err)
    d = z['duration']
    white = z['usable_wd'] & scale(z['amplitude_wd'])
    massive = z['usable_nsbh'] & scale(z['amplitude_point'])
    ok = ((white | massive) & (d >= .5*width) & (d <= 2.*width)
          & (d < .3*z['period']) & (width < .5*z['period']))
    if not ok.any():
        return None
    p = z['period'][ok]
    phase = ((center - z['t0'][ok])/p + .5) % 1. - .5
    radius = .5*width/p
    near = np.abs(phase) < radius
    aligned = np.zeros_like(ok)
    aligned[ok] = near
    return aligned, white, massive, phase_volume(phase, radius)


def test(event, meta, lc, z):
    c, w = event['center_btjd'], event['duration_days']
    sign = int(np.sign(event['score']))
    raw = local_fit(lc['time'], lc['flux'], c, w, meta['search_bin_days'])
    if not raw or sign*raw['local_snr'] < 4:
        return None
    shape = raw.get('inside_residual_rms_over_noise')
    if shape is None or shape > 2:
        return None
    fit = consensus(z, c, w, sign*raw['amplitude_ppm'], raw['error_ppm'])
    if fit is None:
        return None
    aligned, white, massive, volume = fit
    core = int(aligned.sum())
    total = len(z['period'])
    strength = min(abs(event['score']), sign*raw['local_snr'])
    counts = np.flatnonzero(volume[1:]) + 1
    distribution = relevance(strength, counts, total)
    if core == 0:
        return None, distribution, volume[counts]
    field = 'up' if sign == 1 else 'down'
    key = f"{meta['label']}_t{c:.6f}_d{w:.6f}_{field}"
    data = dict(event_id=key, sector=meta['sector'], center_btjd=c, duration_days=w,
                product=meta['provenance'], direction=field, score=event['score'],
                raw_snr=raw['local_snr'], raw_ppm=raw['amplitude_ppm'], raw_err=raw['error_ppm'],
                shape=shape, sap_snr=event.get('sap_local_snr'), core=core, total=total,
                white=int((aligned & white).sum()), massive=int((aligned & massive).sum()),
                mass_median=float(np.median(z['m2'][aligned])),
                period_median=float(np.median(z['period'][aligned])),
                raw_width_median=float(np.median(z['duration'][aligned])),
                fraction=core/total, phase_fraction_ge=float(volume[core:].sum()),
                rank=float(relevance(strength, core, total)))
    return data, distribution, volume[counts]


def evaluate(row):
    sid = row['source_id']
    base = BATCHES[row['sample']]
    path = OUT / 'ledger/targets' / (sid + '.json')
    audit = load(path)
    source = base / 'targets' / path.name
    assert sha(source) == audit['source_sha256']
    t = load(source)['match']
    assert t['source_id'] == audit['coverage']['source_id'] == sid
    counters = Counter(sources=1, searched=int(audit['coverage']['searched'] > 0))
    records, shifts = [], {1: [], -1: []}
    if not counters['searched'] or not (int(row['white_draws']) + int(row['massive_draws'])):
        return sid, sha(path), counters, records, shifts
    counters['searched_positive_model'] += 1
    samples = ROOT / t['orbit_sample_path']
    assert sha(samples) == audit['sample_sha256']
    z = None
    for sec in audit['sectors']:
        if not sec['usable'] or max(sec['max_negative'], sec['max_positive']) < 4:
            continue
        f = base / 'sectors' / f"{sid}_s{sec['sector']:04d}.json"
        assert sha(f) == sec['sector_sha256']
        m = load(f)
        peaks = [e for e in m['events'] if 4 <= abs(e['score']) < 6]
        if not peaks:
            continue
        if z is None:
            with np.load(samples) as source:
                z = {k: source[k] for k in ('duration', 'period', 't0', 'm2', 'amplitude_point',
                                          'amplitude_wd', 'usable_nsbh', 'usable_wd')}
        product = base / 'processed' / (sec['series'] + '.npz')
        assert sha(product) == sec['series_sha256']
        with np.load(product) as data:
            lc = {k: data[k] for k in ('time', 'flux')}
        for e in peaks:
            s = int(np.sign(e['score']))
            name = 'up' if s == 1 else 'down'
            counters['tested_' + name] += 1
            result = test(e, m['sector'], lc, z)
            if result is None:
                continue
            counters['scale_match_' + name] += 1
            item, score, volume = result
            shifts[s].append((score, volume))
            if item is not None:
                common = {key: row[key] for key in ('source_id', 'sample', 'prior', 'no_nss_solution',
                              'no_nss_solution_or_multiplicity', 'nss_class', 'period_days', 'g_mag', 'flag_bits')}
                records.append(dict(**common, tic_id=t['tic_id'], **item))
    return sid, sha(path), counters, records, shifts


def expected(distribution):
    if not distribution:
        return np.empty(0), np.zeros(1)
    ranks = np.concatenate([a for a, b in distribution])
    volumes = np.concatenate([b for a, b in distribution])
    seq = np.argsort(ranks)
    return ranks[seq], np.r_[np.cumsum(volumes[seq][::-1])[::-1], 0.]


def run(workers, smoke):
    path = OUT / 'smoke/weak_singles' if smoke else DEST
    path.mkdir(parents=True, exist_ok=True)
    target = [t for t in records(CAT / 'targets.csv') if t['no_astro_two_body'] == 'True'
              and float(t['period_days']) >= 50 and t['primary_scale'] == 'FLAME']
    assert len(target) == 25015
    if smoke:
        exists = {f.stem for f in (OUT / 'ledger/targets').glob('*.json')}
        target = [r for r in target if r['source_id'] in exists]
    prior = {x['source_id']: x for x in target}
    pins, tally = {}, Counter()
    rows, null = [], {1: [], -1: []}
    subgroup = {1: [], -1: []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sid, digest, stats, events, shifts in pool.map(evaluate, target, chunksize=8):
            assert sid in prior and sid not in pins
            pins[sid] = digest
            tally.update(stats)
            rows.extend(events)
            for sign in shifts:
                null[sign].extend(shifts[sign])
                if prior[sid]['no_nss_solution'] == 'True':
                    subgroup[sign].extend(shifts[sign])
            if len(pins) % 2000 == 0:
                print(len(pins), len(rows), flush=True)
    assert prior.keys() == pins.keys()
    rows.sort(key=lambda v: (-v['rank'], v['event_id']))
    assert len({x['event_id'] for x in rows}) == len(rows)
    totals = {}
    for s, direction in ((1, 'up'), (-1, 'down')):
        for label, sample in (('all', null), ('no_nss', subgroup)):
            x, integral = expected(sample[s])
            use = [r for r in rows if r['direction'] == direction
                   and (label == 'all' or r['no_nss_solution'] == 'True')]
            info = dict(observed=len(use), shifted=float(integral[0]), sources=len({r['source_id'] for r in use}))
            for r in use:
                r['expected_ge_' + label] = float(integral[np.searchsorted(x, r['rank'])])
            for cut in (0, 5, 10, 15, 20):
                info['above_' + str(cut)] = dict(observed=sum(r['rank'] >= cut for r in use),
                    shifted=float(integral[np.searchsorted(x, cut)]))
            totals[label + '_' + direction] = info
    dest = (path if smoke else CAT) / 'weak_singles.csv'
    write(dest, clean(rows))
    dump(path / 'signatures.json', pins)
    stats = dict(preliminary=smoke, counts=tally, compared=totals, targets=len(target),
                 no_nss=sum(t['no_nss_solution'] == 'True' for t in target),
                 candidates_sha256=sha(dest), signatures_sha256=sha(path / 'signatures.json'))
    dump(path / 'summary.json', stats)
    print(tally, totals, flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--smoke', action='store_true')
    run(**vars(cli.parse_args()))
