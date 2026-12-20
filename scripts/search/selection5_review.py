"""Review Selection 5 in an isolated workspace, including the point-lens supplement.

Run python -m scripts.search.selection5_review measure, then inspect the sheets
and run the export step. Search checkpoints and other selections are read-only.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import shutil

import numpy as np

# Set survey paths before loading the shared screening code.
from scripts.search.selection5_run import OUT
from scripts.search import selection4_review as review
from scripts.search import selection4_checks as checks
from scripts.search.selection4_supplement import selected
from scripts.search.selection4_parent import ROOT, sha
from scripts.search.selection3_review import clean

BASE = ROOT/'results/selection5_review_20261220'
CAT = ROOT/'catalogs/selection5'
FRAMES = BASE/'frames'
FOLDS = BASE/'folds'
PIX = BASE/'pixels'
SLC = {'52869343': '5583084926455785728', '63082902': '668547707285277440'}
assert checks.OUT == review.OUT == OUT and OUT.name == 'selection5_search_20261219'
review.BASE, review.FRAMES, review.FOLDS = BASE, FRAMES, FOLDS
checks.PIX = checks.pixel_vet.PIX = PIX


def get(path):
    return json.loads(path.read_text())


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False)+'\n')


def write(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def pixels(row):
    from scripts.search import selection12_single_frames as images
    from scripts.search.selection12_single_metrics import camera
    key = row['event_id']
    m = review.meta(row['source_id'], row['sector'])
    assert m['source_id'] == row['source_id'] and m['label'] in key
    cam, ccd = camera(ROOT/m['path'])
    images.PIX, images.FRAMES = PIX, FRAMES
    meas = images.measure(dict(row, review_id=key))
    return dict(tic_id=row['tic_id'], sector=row['sector'], camera=cam, ccd=ccd,
                product=m['provenance'], flux_column=m['flux_column'], lc_uri=m['uri'], **meas)


def diagnostic(event):
    key = event['event_id']
    dst = BASE/'checks'/(key+'.json')
    src = OUT/'checks'/(key+'.json')
    for path in [src, dst]:
        if not path.exists():
            continue
        r = get(path)
        assert r['event_id'] == key and r['source_id'] == event['source_id']
        if r.get('pixel_error'):
            continue
        if event['kind'] == 'single':
            origin = OUT/'pixels' if path == src else PIX
            if not all((origin/(key+x)).is_file() for x in ('.json', '.npz')):
                continue
            if origin != PIX:
                for suffix in ('.json', '.npz'):
                    shutil.copyfile(origin/(key+suffix), PIX/(key+suffix))
        break
    else:
        r = checks.check(event)
    save(dst, r)
    return dict(queue=event['queue'], **r)


def candidates():
    status = get(OUT/'screen/summary.json')
    rows = []
    counts = Counter()
    for f in sorted((OUT/'screen/targets').glob('*.json')):
        scan = get(f)
        for event in scan['singles']+([scan['periodic']] if scan['periodic'] else []):
            kind = 'single' if 'score' in event else 'periodic'
            counts[kind] += 1
            if event['review_priority'] != 'high' and not selected(event):
                continue
            rows.append(dict(source_id=f.stem, tic_id=event['tic_id'], event_id=event['event_id'],
                             kind=kind, queue='priority' if event['review_priority']=='high' else 'supplement'))
    assert len(rows) == len({r['event_id'] for r in rows})
    print('Scanned', counts, 'selected', Counter((r['queue'], r['kind']) for r in rows), flush=True)
    if status['automated_diagnostics_complete']:
        assert counts == dict(single=status['singles'], periodic=status['periodic'])
        assert {r['event_id'] for r in rows if r['queue']=='priority'} == {
            r['event_id'] for r in read(OUT/'screen/priority.csv')}
    return rows


def measure(workers):
    for folder in [FOLDS, FRAMES, PIX, BASE/'checks']:
        folder.mkdir(parents=True, exist_ok=True)
    todo = candidates()
    # Keep repeated windows from a given TIC on the same process for cutout caching.
    known = [e for e in todo if (OUT/'checks'/(e['event_id']+'.json')).is_file()]
    new = [e for e in todo if e not in known]
    for stage, subset in [('priority', known), ('additional', new)]:
        print('Measuring', stage, len(subset), flush=True)
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(diagnostic, subset))
        write(BASE/(stage+'.csv'), records)
        if stage == 'priority':
            review_pending(records, workers, stage)
    write(BASE/'diagnostics.csv', read(BASE/'priority.csv')+read(BASE/'additional.csv'))
    review_pending(read(BASE/'diagnostics.csv'), workers, 'all')


def review_pending(records, workers, stage):
    if stage == 'priority':
        records = read(BASE/'priority.csv')
    with ProcessPoolExecutor(workers) as pool:
        singles = [r for r in records if r['kind']=='single']
        stamps = list(pool.map(pixels, singles))
        write(BASE/(stage+'_images.csv'), [dict(r, **s) for r, s in zip(singles, stamps)])
        print('Stamps', Counter(r['image_status'] for r in stamps), flush=True)
        periodic = [r for r in records if r['kind']=='periodic']
        folds = list(pool.map(review.fold, periodic))
        write(BASE/(stage+'_folds.csv'), [dict(r, **f) for r, f in zip(periodic, folds)])
        print('Folds', len(folds), flush=True)
        if stage == 'all':
            # Preserve survey controls including the broader comparison sets on repeats.
            old = review.frames
            try:
                review.frames = pixels
                review.singles(records, pool)
            finally:
                review.frames = old


PERIODIC = {
    '52869343': ('SLC', 'SLC', 'The narrow peak repeats near foreground conjunction. An independent pixel reduction of the same exposures finds 12 positive windows. A neighbor at 6.34 arcsec remains unresolved.'),
    '63082902': ('SLC', 'SLC', 'All ten local survey fits are positive. A moving source crosses the strongest window in Sector 46. The other nine give 1415 ± 204 ppm. The foreground timing agrees with the Gaia velocities.'),
    '260476144': ('Hold', 'WEAK', 'The 44-sector image review gives 286 ± 139 ppm and 141 ± 116 ppm on quiet backgrounds. The expected white dwarf signal is smaller.'),
    '37745985': ('Variable', 'DIP', 'Two deep eclipse-like minima dominate the folded light curve. One is close to the positive search window.'),
    '123757540': ('Variable', 'DIP', 'Two narrow eclipses of different depths dominate the fold. The positive residual is much weaker.'),
    '312888710': ('Variable', 'MOD', 'A broad asymmetric rise extends well beyond the selected window. A second maximum appears near phase +0.25.'),
    '137483610': ('Variable', 'MOD', 'The strongest rise lies near phase +0.22, between two large troughs away from the selected time.'),
    '184553891': ('Variable', 'MOD', 'Broad maxima and minima span most of the orbit. The individual narrow peak remains ambiguous.'),
    '31916092': ('Variable', 'OSC', 'Oscillations of comparable size recur at many phases. The discovery window samples one of these peaks.'),
    '14195972': ('unresolved', 'OSC', 'Several troughs and a broad rise elsewhere in phase complicate identification of the short peak.'),
    '250094270': ('unresolved', 'PEAK_TROUGH', 'A trough follows the peak. The other cycles give little support after removing the strongest one.'),
    '462726753': ('unresolved', 'WEAK', 'No local fit reaches S/N 3. The folded curve shows several additional peaks and the selected timing worsens the RV fit.'),
}


def single_decision(r, visual):
    from scripts.search.selection4_catalog import classify
    from scripts.search.moving_source_tracks import arc
    key = r['event_id']
    if r['tic_id']=='425703690' and r['sector']=='102':
        test = get(OUT/'followup'/r['source_id']/'single.json')
        assert test['tic_id']==r['tic_id'] and abs(test['discovery_btjd']-float(r['discovery_btjd']))<1.e-6
        scores = test['flare_minus_pulse_white_chi2']
        assert min(scores)<0<max(scores)
        return ('unresolved','OPEN',
                f"The RV-selected foreground branch gives {test['transiting_within_half_day']} of "
                f"{test['transiting']} transiting draws within 0.5 d. The preferred pulse or flare shape "
                "changes with extraction and baseline. The images show no clear moving track.",
                'Gaia velocities, profile comparison and image sequence')
    if visual == 'MOVE':
        with np.load(FRAMES/(key+'.npz')) as z:
            tr = arc(z['frames'].astype(float), z['target'])
        assert tr['n'] >= 6 and tr['span'] >= 4 and tr['rms'] < .7
        text = (f"A compact positive residual crosses the image in {tr['n']} slices. "
                f"The brightest pixel moves from ({tr['x']},{tr['y']}) to ({tr['x2']},{tr['y2']}) "
                f"in frames {tr['i']} to {tr['j']} ({tr['span']:.2f} pixels).")
        return 'FP', 'MOVE', text, 'image sequence and fitted track'
    if r['native_pass']=='True':
        if r['tic_id']=='178968052' and r['sector']=='108':
            return ('likely_FP', 'COMMON', 'All five nearby stars show a simultaneous increase. '
                    'Median subtraction in equal apertures leaves 1047 ppm against 790 ppm scatter. '
                    'The location changes by 1.44 pixels. A smaller intrinsic contribution remains possible.',
                    'dedicated simultaneous cutouts')
        if r['tic_id']=='47400308' and r['sector']=='71':
            return ('unresolved', 'OPEN', 'The aperture peak falls to 2320 ppm. The residual changes '
                    'across the window and the next tested cycle gives S/N 0.72. The source is uncertain.',
                    'image sequence and photometry')
        if r['tic_id']=='1551610817' and r['sector']=='48':
            assert max(float(r[k]) for k in ('aperture_ppm','fixed_sky_ppm')) < .1*float(r['prepared_ppm'])
            return ('FP', 'REDUCTION', 'The 12395 ppm prepared peak falls to 215 and 324 ppm with '
                    'two aperture reductions. A changing bright and dark pair accompanies a large '
                    'background signal (S/N −26.5).', 'image sequence and photometry')
    if visual == 'OPEN':
        return ('unresolved', 'OPEN', 'The residual pattern gives no secure identification. '
                'There is no clear moving track.', 'image sequence')
    return classify(r, None, {'pattern':visual}, {}, {})


def export():
    notes = read(Path(__file__).with_name('selection5_visual.csv'))
    images = {r['event_id']: r for r in read(BASE/'all_images.csv')}
    controls = {r['event_id']: r for r in read(BASE/'controls.csv')}
    assert set(images)==set(controls)=={r['event_id'] for r in notes} and len(images)==len(notes)
    rows = []
    for i, v in enumerate(notes, 1):
        key = v['event_id']
        r = {**images[key], **controls[key]}
        status, pattern, text, origin = single_decision(r, v['visual'])
        r.pop('review_id')
        rows.append(dict(review_id=f'S5-{i:04}', selection=5, disposition=status, pattern=pattern,
                         visual=v['visual'], evidence=text, origin=origin, **r))
    write(CAT/'singles.csv', rows)
    write(CAT/'false_positives.csv', (r for r in rows if r['disposition']=='FP'))
    print('Singles', Counter(r['disposition'] for r in rows),
          Counter(r['pattern'] for r in rows if r['disposition']=='FP'))
    periodic = []
    for r in read(BASE/'all_folds.csv'):
        tic = r['tic_id']
        status, pattern, text = PERIODIC[tic]
        if status=='SLC':
            assert SLC[tic] == r['source_id']
        periodic.append(dict(selection=5, disposition=status, pattern=pattern, evidence=text, **r))
    assert {r['tic_id'] for r in periodic}==set(PERIODIC)
    write(CAT/'periodic.csv', periodic)
    print('Periodic', Counter(r['disposition'] for r in periodic))
    return rows, periodic


def additional_hypotheses():
    """Keep secondary orbits keyed separately. Multiple fits may concern the same exposure."""
    from scripts.search import selection12_single_frames as images
    from scripts.search.moving_source_tracks import arc
    rows = []
    alt = BASE/'alternate'
    alt.mkdir(exist_ok=True)
    items = read(OUT/'alternatives/priority.csv')
    primary = get(OUT/'screen/targets'/(SLC['63082902']+'.json'))
    peak, = [r for r in primary['singles'] if r['sector']==46 and abs(r['center_btjd']-2561.258)<.02]
    checks.pixel_vet.PIX = images.PIX = PIX
    images.FRAMES = FRAMES
    checks.pixel_vet.inspect(peak)
    images.measure(dict(peak, review_id=peak['event_id']))
    with np.load(FRAMES/(peak['event_id']+'.npz')) as z:
        track = arc(z['frames'].astype(float), z['target'])
    assert track['n']==9 and track['span']>5
    save(BASE/'crossing.json', dict(event_id=peak['event_id'], center_btjd=peak['center_btjd'],
                                    width_days=peak['duration_days'], **track))
    checks.pixel_vet.PIX = images.PIX = images.FRAMES = alt
    for row in items:
        sid, tic, key = row['source_id'], row['tic_id'], row['event_id']
        info = {}
        if row['kind']=='single':
            scan = OUT/'alternatives'/row['orbit_key'].split('_')[-1]/'screen/targets'/(sid+'.json')
            event, = [v for v in get(scan)['singles'] if v['event_id']==key]
            checks.pixel_vet.inspect(event)
            im = images.measure(dict(row, review_id='alt-'+key))
            info = {k:im.get(k) for k in ('aperture_ppm','fixed_sky_ppm','offset_pix')}
            if tic=='63082902':
                with np.load(alt/('alt-'+key+'.npz')) as z:
                    tr = arc(z['frames'].astype(float), z['target'])
                assert tr['n']==9 and tr['span']>5 and abs(event['center_btjd']-peak['center_btjd'])<.02
                text = 'Same S46 crossing as the contaminated primary window. Do not count it twice.'
                status = 'MOVE'
            else:
                status, text = {
                    '232500895': ('likely_FP', 'Extended background structure and strong sensitivity to the sky estimate.'),
                    '24320733': ('likely_FP', 'Large background gradient. Aperture extraction reverses the sign of the prepared peak.'),
                    '402719641': ('likely_FP', 'The peak largely disappears in both aperture reductions.'),
                    '446900456': ('unresolved', 'The peak weakens with fixed sky pixels. Nearby residuals complicate localization.')
                }[tic]
        else:
            assert tic=='63082902'
            status, text = 'SLC', 'Alternate fit to the same candidate. The S46 crossing affects this period search too.'
        rows.append(dict(disposition=status, evidence=text, **row, **info))
    assert len(rows)==len({(r['orbit_key'],r['event_id']) for r in rows})
    write(CAT/'alternate_orbits.csv', rows)


def retry_archive():
    """Recheck the six pending targets separately, replacing short sectors with TESScut."""
    from scripts.search.selection5_run import survey
    from scripts.search.selection3_review import process_target
    dest = BASE/'archive_retry'
    assert get(OUT/'progress.json')['stage']=='search_passes_finished'
    survey.OUT, survey.PROCESSED = dest, dest/'processed'
    survey.PROCESSED.mkdir(exist_ok=True, parents=True)
    failed = {r['source_id']:r for r in get(OUT/'unresolved_targets.json')}
    inspect = survey.inspect
    results = []
    for row in read(OUT/'targets.csv'):
        sid = row['source_id']
        if sid not in failed:
            continue
        short = {int(f['sector_number']) for f in failed[sid].get('failures',[])
                 if f['error']=='Fewer than 50 usable photometric samples'}
        assert short or failed[sid].get('error','').startswith('MAST request failed')
        def alternate(star, sample_path):
            match,products = inspect(star,sample_path=sample_path)
            # Preserve the union of the footprint and supplied sector lists.
            return match,[dict(p,aperture_only=int(p['sector']) in short) for p in products]
        def download(product):
            from scripts.search.download_lcs import download as original
            if product['aperture_only']:
                raise ValueError('Use independent TESScut aperture for short product')
            return original(product)
        survey.inspect, survey.download = alternate, download
        sample = ROOT/row['orbit_sample_path']
        assert sha(sample)==row['sample_sha256']
        result = survey.run_target(row)
        info = dict(source_id=sid, tic_id=result.get('match',{}).get('tic_id'),
                    complete=result['complete'],searched=result.get('searched_sectors',0),
                    error=result.get('error'),short=sorted(short),priority=[],supplement=[])
        if info['searched']:
            sectors = [get(p) for p in sorted((dest/'sectors').glob(sid+'_s*.json'))]
            good = [s for s in sectors if s['complete']]
            assert len(good)==info['searched']
            info['replaced']=[s['sector']['sector'] for s in good if s['sector']['sector'] in short
                              and s['sector']['provenance']=='TESScut aperture']
            scan = process_target(dict(row=row,sample_path=sample,result_snapshot=result,
                                  sector_snapshots=good,signature=sha(dest/'targets'/(sid+'.json')),
                                  processed=survey.PROCESSED))
            save(dest/'screen'/(sid+'.json'),scan)
            events = scan['singles']+([scan['periodic']] if scan['periodic'] else [])
            info.update(singles=len(scan['singles']),periodic=int(bool(scan['periodic'])),
                        priority=[e['event_id'] for e in events if e['review_priority']=='high'],
                        supplement=[e['event_id'] for e in events if selected(e)])
        print(info,flush=True)
        results.append(info)
    assert len(results)==len(failed)
    save(dest/'summary.json',results)


def reconciled(status):
    """Substitute one result per pending Gaia ID, preserving old trigger IDs."""
    from scripts.search import selection12_single_frames as images
    dest = BASE/'archive_retry'
    orig = {r['source_id']:r for r in get(OUT/'unresolved_targets.json')}
    retries = get(dest/'summary.json')
    assert len(retries)==len(orig)==status['pending_targets']
    assert set(orig)=={r['source_id'] for r in retries}
    extra = []
    for row in retries:
        sid = row['source_id']
        assert row['complete'] and row['searched'] and not (row['priority'] or row['supplement'])
        assert sorted(row['short'])==sorted(row['replaced'])
        before = OUT/'screen/targets'/(sid+'.json')
        old = get(before)['singles'] if before.exists() else []
        seen = {e['event_id'] for e in old}
        scan = get(dest/'screen'/(sid+'.json'))
        assert not scan['periodic'] and not orig[sid].get('periodic_result')
        assert seen <= {e['event_id'] for e in scan['singles']}
        assert len(seen)==orig[sid].get('positive_single_triggers',0)
        row.update(previous_sectors=orig[sid].get('searched_sectors',0),
                   previous_singles=len(seen),target_sha256=sha(dest/'targets'/(sid+'.json')),
                   screen_sha256=sha(dest/'screen'/(sid+'.json')))
        extra.extend(e for e in scan['singles'] if e['event_id'] not in seen)
    event, = extra
    # The driver's independent late archive query covers the same two targets.
    late = {r['source_id']:r for r in read(OUT/'late/coverage.csv')}
    assert set(late)=={r['source_id'] for r in retries if not r['short']}
    assert {e['event_id'] for e in read(OUT/'late/triggers.csv')}=={event['event_id']}
    for row in retries:
        if row['source_id'] in late:
            other = late[row['source_id']]
            assert all(str(row[k])==other[k] for k in ('tic_id','complete','searched','singles','periodic'))
    assert str(event['tic_id'])=='299154497' and event['sector']==82
    assert event['review_priority']=='standard' and not selected(event)
    images.PIX, images.FRAMES = PIX, FRAMES
    checks.pixel_vet.inspect(event)
    image = images.measure(dict(event,review_id=event['event_id']))
    additional = {k:event[k] for k in ('event_id','center_btjd','duration_days','amplitude_ppm','score',
                                      'compact_contact_fraction','geometry_nearest_offset_days')}
    additional.update(image=image,disposition='likely_FP',pattern='SHIFT',
                      evidence='Simultaneous positive and negative lobes around two stars suggest image motion. '
                               'No sampled compact orbit overlaps this pulse. The first two slices are empty.')
    unique = dict(with_photometry=status['resolved_with_photometry']+len(retries),
                  without_photometry=status['resolved_without_photometry'],
                  sectors=status['searched_target_sectors']+sum(r['searched']-r['previous_sectors'] for r in retries),
                  singles=status['single_triggers']+len(extra),periodic=status['periodic_triggers'])
    assert unique['with_photometry']+unique['without_photometry']==status['targets']
    return dict(totals=unique,retries=retries,additional=additional)


def record():
    rows, periodic = export()
    additional_hypotheses()
    status = get(OUT/'progress.json')
    screen = get(OUT/'screen/summary.json')
    primary = candidates()
    assert {e['event_id'] for e in primary} == {e['event_id'] for e in rows+periodic}
    assert screen['automated_diagnostics_complete'] and not screen['errors']
    assert {r['event_id'] for r in read(OUT/'screen/supplement.csv')} == {
        r['event_id'] for r in primary if r['queue']=='supplement'}
    final = get(OUT/'checks/summary.json')
    assert final['screen_complete'] and not final['errors'] and not final['pixel_errors']
    for name,kind in (('priority_checks','priority'),('supplement','supplement')):
        auto = read(OUT/f'checks/{name}.csv')
        reviewed = {r['event_id']:r for r in rows+periodic if r['queue']==kind}
        assert {r['event_id'] for r in auto}==reviewed.keys()
        for r in auto:
            item=reviewed[r['event_id']]
            assert all(r.get(k,'')==item.get(k,'') for k in
                       ('tic_id','source_id','kind','native_pass','shape_pass','discovery_btjd')), r['event_id']
    from scripts.search.selection5_atlas import atlas
    atlas()
    complete = reconciled(status)
    grid = read(OUT/'checks/period_grid.csv')
    assert len(grid)==status['capped_periodic_grids'] and all(r['priority']=='standard' for r in grid)
    tests = read(OUT/'checks/coherence.csv')
    assert {r['event_id'] for r in tests} <= {e['event_id'] for e in primary}
    write(CAT/'coherence.csv',tests)
    extra = read(OUT/'aperture_review/summary.csv')
    assert {r['source_id'] for r in extra}=={r['source_id'] for r in complete['retries'] if r['short']}
    for r in extra:
        check, = [a for a in complete['retries'] if a['source_id']==r['source_id']]
        assert r['complete']=='True' and int(r['searched'])==check['searched']
        assert not json.loads(r['priority']) and sorted(json.loads(r['replacement_sectors']))==check['replaced']
        other = get(OUT/'aperture_review/screen'/(r['source_id']+'.json'))
        ours = get(BASE/'archive_retry/screen'/(r['source_id']+'.json'))
        assert {i['event_id'] for i in other['singles']}=={i['event_id'] for i in ours['singles']}
        assert not other['periodic']
    survey = get(OUT/'summary.json')
    final_rows = read(OUT/'final_coverage.csv')
    assert len(final_rows)==len({r['source_id'] for r in final_rows})==status['targets']
    assert all(r['complete']=='True' for r in final_rows)
    assert not survey['extra_aperture_priority'] and not survey['late_priority']
    final_counts = survey['coverage']
    for name,ref in [('sectors','searched'),('singles','singles'),('periodic','periodic'),
                     ('with_photometry','with_photometry')]:
        assert complete['totals'][name]==final_counts[ref]
    assert final_counts['no_coverage']+final_counts['no_usable_data']==complete['totals']['without_photometry']
    shutil.copyfile(OUT/'final_coverage.csv',CAT/'coverage.csv')
    decisions = Counter(r['disposition'] for r in rows)
    keys = ['scripts/search/selection5_visual.csv', 'scripts/search/selection5_review.py',
            'scripts/search/selection5_atlas.py','scripts/search/selection4_coherence.py',
            'scripts/search/selection4_catalog.py', 'scripts/search/selection4_review.py',
            'scripts/search/selection12_single_frames.py', 'scripts/search/moving_source_tracks.py']
    files = [ROOT/k for k in keys]+[CAT/k for k in ('singles.csv','periodic.csv','false_positives.csv',
                                                     'alternate_orbits.csv','coherence.csv','coverage.csv','review.pdf')]
    alt = read(OUT/'alternatives/coverage.csv')
    report = dict(selection=5, batch=OUT.name, date='2026-12-20', search=status, screen=screen,
                  reconciliation=complete, primary_checks=final, refined=grid,
                  aperture_review=extra, coverage=final_counts, by_channel=survey['by_primary_channel'],
                  survey_sha256=sha(OUT/'summary.json'),sector_audit=get(OUT/'checks/sector_diagnostic.json'),
                  sector102=get(OUT/'followup/5795606707192913536/single.json'),
                  injections=[get(OUT/f'injection/bin{n}.json') for n in (1,2)],
                  selection_record=get(OUT/'selection.json'), diagnoses=dict(decisions),
                  periodic=dict(Counter(r['disposition'] for r in periodic)),
                  controls=sum(int(r['controls_n']) for r in rows),
                  images=dict(Counter(r['image_status'] for r in rows)),
                  priority=sum(e['queue']=='priority' for e in primary),
                  supplement=sum(e['queue']=='supplement' for e in primary),
                  singles=len(rows), native_pass=sum(r['native_pass']=='True' for r in rows),
                  shape_pass=sum(r['shape_pass']=='True' for r in rows),
                  alternate=dict(hypotheses=len(alt), incomplete=sum(r['complete']!='True' for r in alt),
                                 reviewed=len(read(CAT/'alternate_orbits.csv'))),
                  crossing=get(BASE/'crossing.json'), candidates=SLC,
                  sha256={str(f.relative_to(ROOT)):sha(f) for f in files},
                  scope='Local catalog review of primary high-priority and point-lens supplement events. '
                        'Alternative orbits are separate. Missing data and unreviewed events are not negative detections.',
                  assessment='incomplete', reason='Candidate interpretations and remaining lower-priority triggers are open.',
                  next_review='Reassess the open cases with new sectors and independent photometry. '
                              'Selection efficiency requires separate calibration.')
    save(ROOT/'mceg/evidence/20261220/selection5_review.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['measure', 'retry', 'export'])
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.action == 'measure':
        measure(args.workers)
    elif args.action == 'retry':
        retry_archive()
    else:
        record()
