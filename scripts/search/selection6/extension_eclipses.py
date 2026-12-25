"""Check the large local contrast in TIC 142135797 beside its primary eclipses.

Measure both eclipse clocks from the survey series, since independent
aperture photometry is absent in S88. Never substitute survey flux for
missing aperture measurements. Hold the nominal positive clock fixed.
"""
import argparse
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import dump, load, sha
from .extension_singles import configure
from .extension_masks import RepeatArchive

# Starting points from the aperture and survey dimmings, in BTJD and days.
EPHEMERIDES = {
    'primary': (1493.227, 6.05845, .030, .105, .54),
    'secondary': (1490.206, 6.05845, .009, .080, .54),
}
RADII = (.095, .11, .125)
HALVES = (.60, .75, .90)


def light_curves(star, folder, pins):
    from .epoch_checks import pin
    sid = star['source_id']
    target = folder/'targets'/(sid+'.json')
    pin(pins, target)
    row = load(target)
    sectors = set(row['coverage']['footprint_sectors'])
    sectors.update(map(int, row['match'].get('supplied_sector_numbers', '').split()))
    assert len(sectors) == row['requested_sectors']
    flux, aperture = {}, {}
    for s in sorted(sectors):
        source = folder/'sectors'/f'{sid}_s{s:04d}.json'
        pin(pins, source)
        product = load(source)
        if not product['complete']:
            continue
        meta = product['sector']
        assert meta['sector'] == s and meta['source_id'] == sid
        path = folder/'processed'/(meta['label']+'.npz')
        pin(pins, path)
        with np.load(path) as z:
            t, f, ap = z['time'], z['flux'], z['sap']
        assert np.isfinite(t+f).all()
        flux[s] = dict(time=t, flux=f, sap=ap, cad=meta['search_bin_days'])
        # clock() uses the sap key as its input flux. Set that field on
        # an independent view for timing only. Preserve both original series.
        if np.isfinite(ap).all():
            aperture[s] = True
        else:
            assert not np.isfinite(ap).any()
            aperture[s] = False
    return flux, aperture


def run(smoke):
    configure('edge')
    from . import CAT, OUT, deep_eclipses as dips
    from .catalog import write
    from .epoch_checks import pin
    from .roster import records
    dest = OUT/('smoke/extension_eclipses' if smoke else 'extension_eclipses')
    dest.mkdir(parents=True, exist_ok=True)
    root = dest if smoke else CAT
    pins = {}
    pin(pins, CAT/'repeated.csv')
    event, = (r for r in records(CAT/'repeated.csv') if r['tic_id'] == '142135797')
    assert event['negative_flag'] == 'True'
    flux, aperture = light_curves(event, OUT, pins)
    survey = {s: dict(r, sap=r['flux']) for s, r in flux.items()}
    times, clocks = [], []
    for name, start in EPHEMERIDES.items():
        timing = dips.clock(dict(source_id=event['source_id'], tic_id=event['tic_id'], series='survey'),
                            survey, name, start)
        times.extend(timing)
        clocks.append((timing[0]['t0_btjd'], timing[0]['period_days']))
        print(name, len(timing), *clocks[-1], float(np.median([r['depth_ppm'] for r in timing])), flush=True)
    original = dips.measure

    def measure(v, lc, a, clocks, offsets, mask, half, images):
        if images or aperture[int(v['sector'])]:
            return original(v, lc, a, clocks, offsets, mask, half, images)
        # The survey operator is independent of the second column.
        with patch.object(dips, 'CHANNELS', ('survey',)):
            signal, = original(v, lc, a, clocks, offsets, mask, half, images)
        missing = {k: v for k, v in signal.items() if k not in
                   ('snr','ge','amplitude_ppm','error_ppm','retained','controls')}
        missing.update(estimator='sap', usable=False, absent_sap=True, controls=0)
        return [signal, missing]

    archive = RepeatArchive(OUT/'edge_repeats')
    with patch.object(dips, 'OUT', archive), patch.object(dips, 'WINDOWS', HALVES), \
         patch.object(dips, 'MASKS', RADII), patch.object(dips, 'measure', measure):
        trials = dips.checks(event, flux, clocks, pins)
    by_case, table = defaultdict(list), []
    for row in trials:
        by_case[row['mask'], row['half'], row['estimator']].append(row)
    for (mask, half, name), data in by_case.items():
        z = summary([v for v in data if v['usable']])
        info = {k: data[0][k] for k in ('source_id','tic_id','event_id','mask','half','estimator')}
        table.append(dict(info, attempted=len(data), **z))
        if half == .75 and mask == .11:
            print(name, z, flush=True)
    assert len(table) == len(HALVES)*len(RADII)*5
    files = {}
    for path, data in [('deep_eclipses.csv', times), ('eclipse_wings.csv', table), ('eclipse_trials.csv.gz', trials)]:
        write(root/path, clean(data))
        files[path] = sha(root/path)
    stats = dict(dips=len(times), complete=sum(r['full'] for r in times), tests=len(table),
                 checks=len(trials), usable=sum(v['usable'] for v in trials),
                 missing_aperture=[s for s, ok in aperture.items() if not ok])
    dump(dest/'checks.json', dict(inputs=pins, files=files, summary=stats))
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    run(**vars(parser.parse_args()))
