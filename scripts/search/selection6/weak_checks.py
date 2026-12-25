"""Localized follow-up for individual subthreshold coincidences.

Use the actual selected sector and its fixed time and duration. Revisit
observed opportunities with the periods that matched that same event. Treat
the additional image fits and conditional periods as dependent checks.
"""
import argparse
import warnings
import numpy as np

from scripts.search.selection3_review import clean
from . import OUT, ROOT, CAT, sha, dump, load
from . import rv, dynamics, solo
from .catalog import write
from .roster import BATCHES, records
from .weak_singles import consensus
from .recurrence import repeats
from .diagnose import sectors


def examine(row, output):
    key, sid = row['event_id'], row['source_id']
    base = BATCHES[row['sample']]
    sector = int(row['sector'])
    source = base / 'targets' / (sid + '.json')
    data = load(source)
    star = data['match']
    assert star['source_id'] == sid and star['tic_id'] == row['tic_id']
    assert row['direction'] == 'up' and star['primary_scale'] == 'FLAME'
    c, w, p = (float(row[k]) for k in ('center_btjd', 'duration_days', 'period_days'))
    record = dict(source_id=sid, starts=rv.starts(star, []), centers=[c], duration=w, period=p)
    event = dict(raw_ppm=float(row['raw_ppm']), center_btjd=c, duration_days=w)
    samples = ROOT / star['orbit_sample_path']
    assert sha(samples) == star['sample_sha256']
    with np.load(samples) as archive:
        z = dict(archive)
    aligned, _, _, _ = consensus(z, c, w, event['raw_ppm'], float(row['raw_err']))
    assert aligned.sum() == int(row['core'])
    series = [(a['sector'], b) for a, b in sectors(data, base)]
    rec, other = repeats(event, z, aligned, series, dict(raw_error=float(row['raw_err'])))
    rv.FOLDER = dynamics.FOLDER = base / 'followup'
    al = dynamics.astrometric_epochs(sid)
    velocity = rv.read_velocity(sid)
    orbit = solo.fit(star, record, al, velocity)
    raw = dict(event_id=key, source_id=sid, tic_id=row['tic_id'], gaia=orbit,
               target_sha256=sha(source), recurrence=rec, other_measurements=other)
    if velocity[3].sum() >= 9 and not velocity[3].all():
        clean_velocity = tuple(v[velocity[3]] for v in velocity)
        raw['status_zero'] = solo.fit(star, record, al, clean_velocity)
    summary = {k: row[k] for k in ('event_id', 'source_id', 'tic_id', 'sector', 'no_nss_solution',
                'score', 'rank', 'expected_ge_all', 'core', 'center_btjd', 'duration_days', 'raw_ppm')}
    f = orbit['fits']
    summary.update(with_other=rec['with_other'], weak_other=rec['weak_other'], supported=rec['supported'],
              other_snr=rec.get('observed_other_snr'), al_transits=orbit['transits'],
              valid_rv=orbit['valid_rv'], used_rv=orbit['used_rv'], free_dof=orbit['free_dof'],
              chi2=f['free']['chi2'], period=f['free']['period'], b=f['free'].get('b'),
              offset=f['free']['shift'], point_ppm=f['free'].get('point_ppm'),
              within_delta=f['within']['delta'], exact_delta=f['exact']['delta'],
              central_delta=f['central']['delta'],
              converged=all(v['converged'] for v in f.values()))
    if 'status_zero' in raw:
        summary['clean_within_delta'] = raw['status_zero']['fits']['within']['delta']
    print(sid, summary, flush=True)
    dest = output / key
    detail = dict(recurrence=rec, period_error_days=star['period_error_days'], sector=sector)
    try:
        # The generic extractor computes optional aperture fluxes on a
        # displacement mask. The solo check uses native quality-zero frames
        # with fitted pointing and sky columns, including in crowded fields.
        with warnings.catch_warnings(record=True) as notices:
            warnings.simplefilter('always', RuntimeWarning)
            images = solo.image_checks(dest, record, base, orbit, detail)
        if notices:
            raw['image_warnings'] = sorted({str(w.message) for w in notices})
            for notice in notices:
                if str(notice.message) not in ('Mean of empty slice', 'invalid value encountered in scalar divide'):
                    warnings.warn(str(notice.message), notice.category)
    except StopIteration:
        # No direct contrast at this time with the same quality and coverage mask.
        summary['image_status'] = 'no_usable_contrast'
        raw['image_status'] = summary['image_status']
    else:
        position = images['position']
        paired = images['deblend']
        visit = next(r for r in images['fits'] if r['sector'] == sector and r['used'] and r['cycle'] == 0)
        raw['images'] = images
        cal = next(a for a in images['calibrations'] if a['sector'] == sector)
        assert cal['n'] >= cal['masked']
        summary.update(image_status='native_only' if cal['masked'] == cal['n'] else 'measured',
                       native_frames=cal['n'], rejected_by_motion_mask=cal['masked'],
                       prf_ppm=visit['prf'], prf_error=visit['prf_error'],
                       target_score=position['target_score'], best_score=position['best_score'],
                       offset_arcsec=position['radial_offset'], injected_ge=position['as_far'],
                       injections=position['injections'], controls=paired['controls'],
                       any_neighbor_ge=paired.get('any_neighbor_ge'))
        if paired['others']:
            neighbor = max(paired['others'], key=lambda v: v['relative_score'])
            summary.update(other_id=neighbor['source_id'], other_sep=neighbor['arcsec'],
                           relative_score=neighbor['relative_score'], corrected_ppm=neighbor['target_ppm'],
                           corrected_error=neighbor['target_error'])
    dump(dest / 'result.json', clean(raw))
    print(row['tic_id'], summary['image_status'], summary.get('prf_ppm'), summary.get('prf_error'),
          summary.get('offset_arcsec'), summary.get('any_neighbor_ge'), flush=True)
    return summary


def run(smoke, events):
    root = OUT / 'smoke/weak_singles' if smoke else CAT
    dest = OUT / ('smoke/weak_checks' if smoke else 'weak_checks')
    dest.mkdir(parents=True, exist_ok=True)
    checks = [r for r in records(root / 'weak_singles.csv') if r['event_id'] in events]
    assert len(checks) == len(set(events)) == len(events)
    summary = [examine(r, dest) for r in checks]
    write(root / 'weak_checks.csv', clean(summary))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('events', nargs='+')
    run(**vars(cli.parse_args()))
