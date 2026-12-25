"""Cross-check the delivered Selection 6 tables from the individual archived records.

The full run joins all usable and unavailable star-sector pairs, independently
recounts the controls, review queue and injections, and checks figure inputs.
A partial self-test reads a scratch reduction and never writes formal evidence.
"""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
import math
from pathlib import Path

from . import ROOT, CAT, OUT, EVIDENCE, load, dump, sha

REFERENCE = {'272090787': 'stack', '382044802': 'periodic',
             '52869343': 'periodic', '63082902': 'periodic'}
AMPLITUDES = {'periodic': (300, 1000, 3000), 'isolated': (1000, 3000, 5000)}
TYPES = {'periodic': 'positive_bls', 'single': 'positive_single',
         'window': 'positive_window', 'stack': 'positive_stack'}


def rows(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt', newline='', encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            assert None not in row and None not in row.values(), (path, row)
            yield row


def table(path, key='source_id'):
    data = {}
    for row in rows(path):
        label = row[key]
        assert label and label not in data, (path, label)
        data[label] = row
    return data


def yes(v):
    assert v in ('True', 'False'), v
    return v == 'True'


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=2e-9, abs_tol=1e-8), (x, y)


def selection():
    overlap = table(CAT / 'prior_overlap.csv')
    targets = table(CAT / 'targets.csv')
    assert len(overlap) == 40313 and len(targets) == 70219
    assert {k for k, r in overlap.items() if yes(r['in_selection6'])} == overlap.keys() & targets.keys()
    assert len({r['row_index'] for r in targets.values()}) == len(targets)
    restored = Counter()
    for k, r in targets.items():
        assert str(int(k)) == k and 0 < int(k) < 2**63
        assert yes(r['new_source']) == (r['prior'] == '0') == (k not in overlap)
        assert yes(r['prior_photometry']) == (int(r['prior_searched']) > 0)
        if k in overlap:
            for name in ('prior', 'prior_searched', 'prior_tic', 'flag_bits'):
                assert r[name] == overlap[k][name], (k, name)
            close(r['period_days'], overlap[k]['period_days'])
        assert yes(r['no_astro_two_body']) != yes(r['nss_astro'])
        no_astro = not any(yes(r[name]) for name in ('nss_astro', 'nss_acceleration', 'nss_multiple'))
        assert no_astro == yes(r['no_astro_multiple_or_acceleration'])
        absent = (no_astro and not r['nss_two_body'] and r['other_resolved_pair'] == 'False'
                  and not r['other_vim'] and not r['other_spectroscopic_trend'])
        assert absent == yes(r['no_nss_solution']), (k, r['nss_class'])
        if absent:
            assert k not in overlap and r['nss_class'] == 'none'
        quiet = absent and not r['other_multiplicity_pairs'] and not int(r['non_single_star'])
        assert quiet == yes(r['no_nss_solution_or_multiplicity'])
        for flag in ('new_source', 'prior_photometry', 'no_astro_two_body',
                     'no_astro_multiple_or_acceleration', 'no_nss_solution',
                     'no_nss_solution_or_multiplicity', 'bright_edge_no_astro'):
            restored[flag] += yes(r[flag])
        restored['targets'] += 1
        restored['prior'] += k in overlap
    recorded = load(EVIDENCE / 'selection.json')['total']
    assert all(recorded[f] == n for f, n in restored.items())
    return targets, dict(restored)


def sectors(coverage):
    ledger = OUT / 'ledger'
    stats = load(ledger / 'summary.json')
    assert sha(ledger / 'sectors.csv.gz') == stats['sectors_sha256']
    assert sha(ledger / 'sources.csv') == stats['source_sha256']
    known = set()
    count = Counter()
    reasons = Counter()
    last = defaultdict(set)
    positive, negative = Counter(), Counter()
    for r in rows(ledger / 'sectors.csv.gz'):
        sid, s = r['source_id'], r['sector']
        assert r['tic_id'] == coverage[sid]['tic_id'] and (sid, s) not in known
        assert yes(r['in_footprint']) or yes(r['supplied'])
        known.add((sid, s))
        if yes(r['usable']):
            last[sid].add(s)
            positive[sid] += int(r['positive'])
            negative[sid] += int(r['negative'])
            assert int(r['n']) >= 50 and float(r['first_btjd']) < float(r['last_btjd'])
            assert len(r['raw_sha256']) == len(r['series_sha256']) == 64
            count[r['provenance']] += 1
        else:
            assert r['reason'] and not r['series']
            reasons[r['reason']] += 1
    requested = Counter(k for k, s in known)
    sources = table(ledger / 'sources.csv')
    assert coverage.keys() == sources.keys()
    for k, r in coverage.items():
        assert set(r['usable_sectors'].split()) == last[k] and len(last[k]) == int(r['searched'])
        assert requested[k] == int(r['requested'])
        assert (negative[k], positive[k]) == (int(r['negative_single']), int(r['positive_single']))
        data = sources[k]
        for name in ('tic_id', 'requested', 'searched', 'unavailable', 'sample'):
            assert r[name] == data[name], (k, name)
        assert yes(r['bls']) == yes(data['periodic_evaluated'])
        if yes(r['bls']):
            close(r['bls_peak'], data['periodic_snr'])
            close(r['dip_peak'], data['periodic_min_snr'])
    assert dict(count) == stats['products']
    return dict(requested=len(known), used=sum(count.values()), products=count,
                missing=sum(reasons.values()), distinct_gap_reasons=len(reasons))


def triggers(root, targets, partial):
    coverage = table(root / 'coverage.csv')
    stats = load(root / 'summary.json')
    assert bool(stats['preliminary']) == partial
    if not partial:
        assert targets.keys() == coverage.keys()
    listed = table(root / 'review.csv', 'event_id')
    repeats = table(root / 'repeated.csv', 'event_id')
    seen, review, repeat = set(), set(), set()
    kinds, tiers, checks = Counter(), Counter(), Counter()
    by_star = defaultdict(Counter)
    for r in rows(root / 'events.csv.gz'):
        key, sid, code = r['event_id'], r['source_id'], r['kind']
        assert key and key not in seen and code in TYPES
        seen.add(key)
        a = coverage[sid]
        assert r['tic_id'] == a['tic_id'] and int(a['searched']) > 0
        assert float(r['duration_days']) > 0 and float(r['score']) >= 6, (key, r['score'])
        assert r['priority'] in ('reference', 'review', 'caution', 'screen')
        kinds[code] += 1
        tiers[r['priority']] += 1
        by_star[sid][code] += 1
        if code == 'single':
            assert r['sector'] in a['usable_sectors'].split()
            checks[r['image_status']] += 1
        if r['priority'] != 'screen':
            review.add(key)
            assert all(r[k] == v for k, v in listed[key].items()), key
        if code != 'single' and (r['shared'] == 'True' or r['priority'] != 'screen'):
            repeat.add(key)
            assert all(r[k] == v for k, v in repeats[key].items()), key
        if r['priority'] == 'review':
            assert yes(r['same_draw_scale']) and yes(r['photometry_pass'])
            assert not any(yes(r[f]) for f in ('rv_tension', 'negative_flag', 'common_flag'))
            assert r['primary_scale'] == 'FLAME'
    assert repeat == repeats.keys() and review == listed.keys()
    assert tiers == stats['priority'] and kinds == stats['kinds'] and checks == stats['image_status']
    for sid, row in coverage.items():
        star = targets[sid]
        assert all(v == star[k] for k, v in row.items() if k in star), sid
        for kind, field in TYPES.items():
            assert by_star[sid][kind] == int(row[field]), (kind, sid)
        n = int(row['searched'])
        assert n == len(set(row['usable_sectors'].split()))
        assert n + int(row['unavailable']) == int(row['requested'])
        assert yes(row['blind_single']) == (n > 0 and float(row['period_days']) >= 10)
        if yes(row['bls']):
            assert n > 0 and float(row['period_days']) < 50 and int(row['bls_trials']) > 0
            assert int(row['positive_bls']) == (float(row['bls_peak']) >= 6)
            assert int(row['negative_bls']) == (float(row['dip_peak']) >= 6)
        else:
            assert not row['bls_peak'] and not row['dip_peak']
        a, b, c, d, e, f, g = [int(row['window_' + k + 'draws']) for k in
            ('', 'positive_', 'observable_', 'repeat_', 'three_', 'strength6_', 'repeat6_')]
        assert 8192 >= a >= b >= c >= d >= e >= 0 and c >= f >= g >= 0 and g <= d
        assert yes(row['window_pos_pass']) == int(row['positive_window'])
        if not n:
            assert not c and not by_star[sid]
    groups = {}
    for group, cond in [('full', lambda x: True), ('new', lambda x: yes(x['new_source'])),
            ('previous_list', lambda x: not yes(x['new_source'])),
            ('previous_photometry', lambda x: yes(x['prior_photometry'])),
            ('previous_no_photometry', lambda x: not yes(x['prior_photometry']) and not yes(x['new_source'])),
            ('no_astro_two_body', lambda x: yes(x['no_astro_two_body'])),
            ('no_nss_solution', lambda x: yes(x['no_nss_solution'])),
            ('no_nss_solution_or_multiplicity', lambda x: yes(x['no_nss_solution_or_multiplicity']))]:
        selected = [x for x in coverage.values() if cond(x)]
        result = dict(targets=len(selected), searched_sources=sum(int(x['searched']) > 0 for x in selected),
                      triggers=sum(by_star[x['source_id']].total() for x in selected),
                      trigger_sources=sum(bool(by_star[x['source_id']]) for x in selected))
        for name in ('requested', 'searched', 'unavailable', 'positive_single', 'negative_single',
                     'positive_bls', 'negative_bls', 'positive_stack', 'positive_window', 'n_review',
                     'n_caution', 'n_rv_checks', 'n_images'):
            result[name] = sum(int(x[name]) for x in selected)
        for name in ('positive', 'observable', 'repeat', 'strength6'):
            field = 'window_' + name + '_draws'
            result[field + '_sources'] = sum(int(x[field]) > 0 for x in selected)
        assert all(stats['groups'].get(group, {}).get(k, 0) == v for k, v in result.items()), group
        groups[group] = result
    return coverage, listed, repeats, dict(kinds=kinds, priorities=tiers, images=checks, groups=groups)


def injected(path, root, targets, partial):
    cohort = table(path / 'injections.csv')
    selections = table(path / 'cohort.csv')
    assert cohort.keys() == selections.keys()
    if not partial:
        assert len(cohort) == 2435
    for sid, x in cohort.items():
        assert all(x[k] == v for k, v in selections[sid].items())
        t = targets[sid]
        method = 'periodic' if float(t['period_days']) < 50 else 'isolated'
        assert x['method'] == method and not t['control_tic']
        assert int(x['mag']) == sum(float(t['g_mag']) >= a for a in (12., 13.5, 14.))
        sample = 'prior' if t['prior'] != '0' else 'no_nss' if yes(t['no_nss_solution']) else 'remaining_new'
        assert x['subset'] == sample
        if not yes(x['usable']):
            assert x['reason']
            continue
        assert yes(x['preexisting']) == yes(x['match_0'])
        if method == 'periodic':
            assert int(x['cycles']) >= 2
        for level in (0, *AMPLITUDES[method]):
            k = str(level)
            hit = float(x['score_' + k] or 0) >= 6
            if method == 'periodic':
                hit = hit and float(x['alignment_' + k] or 0) >= .8
            assert hit == yes(x['match_' + k])
            if level:
                assert (hit and not yes(x['preexisting'])) == yes(x['recovered_' + k])
    summary = []
    keys = set()
    for row in rows(root / 'recovery.csv'):
        method, sample, mag = row['method'], row['subset'], row['mag']
        key = method, sample, mag
        assert key not in keys
        keys.add(key)
        subset = [x for x in cohort.values() if x['method'] == method and sample in ('all', x['subset'])
                  and mag in ('-1', x['mag'])]
        valid = [x for x in subset if yes(x['usable'])]
        tested = [x for x in valid if not yes(x['preexisting'])]
        result = dict(selected=len(subset), usable=len(valid), preexisting=len(valid)-len(tested),
                      tested=len(tested))
        for level in AMPLITUDES[method]:
            field = 'recovered_' + str(level)
            result[field] = sum(yes(x[field]) for x in tested)
        assert all(int(row[k]) == n for k, n in result.items()), key
        if sample == 'all' and mag == '-1':
            summary.append(dict(method=method, **result))
    assert sum(row['selected'] for row in summary) == len(cohort)
    return summary


def precision_weighted(entries):
    weights = [float(v['error_ppm'])**-2 for v in entries]
    mean = math.fsum(float(v['amplitude_ppm'])*w for v, w in zip(entries, weights)) / math.fsum(weights)
    error = 1 / math.sqrt(math.fsum(weights))
    return dict(ppm=mean, err=error, snr=mean/error)


def opposition(root, repeats, partial):
    controls = table(root / 'controls.csv', 'event_id')
    assert len(controls) == 4 and {v['tic_id']: v['kind'] for v in controls.values()} == REFERENCE
    epochs = defaultdict(list)
    for r in rows(root / 'visits.csv.gz'):
        key, width = r['event_id'], r['width']
        assert r['source_id'] == repeats[key]['source_id'] and r['tic_id'] == repeats[key]['tic_id']
        assert float(r['error_ppm']) > 0
        if yes(r['omitted_asteroid']):
            assert r['tic_id'] == '63082902' and r['sector'] == '46'
        epochs[key, width].append(r)
    unique = set()
    recovered = {}
    for x in rows(root / 'opposition.csv'):
        key, width = x['event_id'], x['width']
        assert (key, width) not in unique and key in repeats
        unique.add((key, width))
        assert yes(x['preferred']) == (repeats[key]['preferred_width'] == width)
        visits = epochs[key, width]
        assert int(x['all_cycles']) == len(visits) == len({r['cycle'] for r in visits})
        retained = [r for r in visits if not yes(r['omitted_asteroid'])]
        assert len(retained) == int(x['cycles']) == len(visits) - int(x['removed'])
        assert sum(float(v['amplitude_ppm']) > 0 for v in retained) == int(x['positive'])
        if retained:
            for name, value in precision_weighted(retained).items():
                close(x[name], value)
        if len(retained) > 1:
            strongest = max(retained, key=lambda r: float(r['amplitude_ppm'])/float(r['error_ppm']))
            close(x['other_snr'], precision_weighted([r for r in retained if r is not strongest])['snr'])
        if key in controls and width == 'detected':
            tic = x['tic_id']
            r = controls[key]
            assert r['source_id'] == x['source_id'] and r['tic_id'] == tic
            assert yes(repeats[key]['shared']) and r['kind'] == x['kind']
            assert float(r['score']) >= 6 and float(r['rv_delta_chi2']) < 1 and int(r['rv_n']) >= 9
            assert int(x['cycles']) >= 3 and float(x['snr']) >= 4 and float(x['other_snr']) >= 3
            assert int(x['removed']) == (tic == '63082902')
            recovered[tic] = dict(kind=x['kind'], event_id=key, score=float(r['score']),
                    retained=len(retained), positive=int(x['positive']), ppm=float(x['ppm']),
                    error_ppm=float(x['err']), after_peak_snr=float(x['other_snr']),
                    rear_dip_draws=int(x.get('rear_dip_supported') or 0))
    assert epochs.keys() == unique and recovered.keys() == REFERENCE.keys()
    if not partial:
        assert unique == {(key, w) for key in repeats for w in ('detected', 'pred')}
    return dict(width_tests=len(unique), visits=sum(len(q) for q in epochs.values()), controls=recovered)


def screening(root, review, repeats):
    dispositions = table(root / 'dispositions.csv', 'event_id')
    notes = table(Path(__file__).with_name('review_notes.csv'), 'event_id')
    individual = {k for k, v in dispositions.items() if v['origin'] == 'individual'}
    assert individual == notes.keys()
    assert {k for k, v in review.items() if v['priority'] == 'review'} <= individual
    assert {k for k, v in review.items() if v['priority'] != 'reference'} | individual == dispositions.keys()
    for key, r in notes.items():
        assert all(dispositions[key][k] == v for k, v in r.items())
    archive = load(root / 'reviews.json')
    assert len(individual) == archive['individual']
    assert archive['table'] == sha(root / 'dispositions.csv')
    atlas = table(root / 'atlas.csv', 'event_id')
    assert {k for k, r in dispositions.items() if r['atlas'] == '1'} == atlas.keys()
    for i, (key, x) in enumerate(atlas.items()):
        assert int(x['page']) == 1 + i//2 and x['position'] == ('top', 'bottom')[i % 2]
        r = dispositions[key]
        assert all(r[f] == x[f] for f in ('source_id', 'tic_id', 'kind', 'priority', 'warnings'))
    pages = load(root / 'atlas_inputs.json')
    assert pages['entries'] == len(atlas) and pages['pages'] == math.ceil(len(atlas)/2)
    expected = {k for k, x in repeats.items() if x['rv_outcome'] == 'measured'}
    curves = set()
    for r in rows(root / 'waveforms.csv'):
        event = r['event_id']
        assert (event, r['clock']) not in curves and r['source_id'] == repeats[event]['source_id']
        curves.add((event, r['clock']))
    assert {k for k, phase in curves} == expected
    fits = load(OUT / 'waveform/summary.json')
    assert fits['events'] == len(expected) and fits['fits'] == len(curves)
    timeline = load(OUT / 'waveform/diagnostics.json')
    for pinned in (pages['inputs'], timeline['inputs']):
        for name, digest in pinned.items():
            assert sha(ROOT / name) == digest, name
    for products in (pages, fits):
        for name, digest in products['outputs'].items():
            assert sha(root / name) == digest, name
    for name in ('waveforms.pdf', 'atlas.pdf'):
        with (root / name).open('rb') as pdf:
            assert pdf.read(5) == b'%PDF-'
            pdf.seek(-64, 2)
            assert pdf.read().strip().endswith(b'%%EOF')
    return dict(events=len(dispositions), individual=len(notes), targets=archive['targets'],
                decisions=Counter(r['decision'] for r in notes.values()),
                atlas_pages=pages['pages'], waveforms=len(curves))


def additional(coverage):
    all_bh = table(CAT / 'bh45.csv')
    outside = {sid: r for sid, r in all_bh.items() if not yes(r['phase_available'])}
    assert len(all_bh) == 45 and len(outside) == 4
    assert set(outside).isdisjoint(coverage)
    assert set(all_bh) - set(outside) == {sid for sid, r in coverage.items() if r['bh_table_name']}
    data = table(CAT / 'bh_outside_events.csv', 'event_id')
    counts = Counter(r['source_id'] for r in data.values())
    assert len(data) == 5 and counts == Counter({k: int(r['positive_single']) for k, r in outside.items()})
    return dict(author_table=len(all_bh), outside_fits=len(outside), outside_events=len(data),
                outside_sectors=sum(int(r['searched']) for r in outside.values()))


def subthreshold(root, targets, partial):
    directory = OUT / ('smoke/weak_singles' if partial else 'weak_singles')
    results = directory if partial else root
    stats = load(directory / 'summary.json')
    pins = load(directory / 'signatures.json')
    assert stats['preliminary'] == partial
    assert stats['signatures_sha256'] == sha(directory / 'signatures.json')
    assert stats['candidates_sha256'] == sha(results / 'weak_singles.csv')
    valid = {k for k, t in targets.items() if not yes(t['nss_astro']) and
             float(t['period_days']) >= 50 and t['primary_scale'] == 'FLAME'}
    assert len(valid) == 25015 and pins.keys() <= valid
    if not partial:
        assert valid == pins.keys()
        for sid, digest in pins.items():
            assert sha(OUT / 'ledger/targets' / (sid + '.json')) == digest
    events = table(results / 'weak_singles.csv', 'event_id')
    expected = {}
    counted = Counter()
    for key, x in events.items():
        assert x['source_id'] in pins
        direction = x['direction']
        sign = {'up': 1, 'down': -1}[direction]
        strength = sign * float(x['score'])
        assert 4 <= strength < 6 and sign * float(x['raw_snr']) >= 4
        assert float(x['shape']) <= 2 and 0 < int(x['core']) <= int(x['total'])
        close(x['fraction'], int(x['core'])/int(x['total']))
        z = min(strength, sign * float(x['raw_snr']))
        close(x['rank'], z*z + 2*math.log(float(x['fraction'])))
        for prefix in ('all', 'no_nss'):
            if prefix == 'no_nss' and not yes(x['no_nss_solution']):
                continue
            category = prefix + '_' + direction
            counted[category] += 1
            previous_rank, previous_tail = expected.get(category, (math.inf, 0))
            score = float(x['rank'])
            tail = float(x['expected_ge_' + prefix])
            assert previous_rank >= score and previous_tail <= tail
            expected[category] = score, tail
    assert counted == Counter({k: v['observed'] for k, v in stats['compared'].items()})
    if not partial:
        follow = table(root / 'weak_checks.csv', 'event_id')
        assert follow.keys() <= events.keys()
        for key, visit in follow.items():
            assert events[key]['direction'] == 'up'
            for name in ('source_id', 'tic_id', 'sector', 'rank'):
                assert visit[name] == events[key][name]
            assert (OUT / 'weak_checks' / key / 'result.json').is_file()
        stats['individual_checks'] = len(follow)
    return stats


def detector_controls(root, weak):
    stats = load(OUT / 'ccd/summary.json')
    assert not stats['preliminary'] and stats['sha256'] == sha(root / 'ccd.csv.gz')
    data = table(root / 'ccd.csv.gz', 'key')
    assert len(data) == stats['epochs'] == stats['legacy'] + stats['weak_up'] + stats['weak_down']
    assert {k for k, v in data.items() if v['kind'].startswith('weak_')} == weak.keys()
    total = Counter()
    positive = Counter()
    for x in data.values():
        assert int(x['product_n']) <= int(x['ccd_n']) <= int(x['selected']) <= 96
        for sign, name, label in ((1, 'bright', 'pos'), (-1, 'dim', 'neg')):
            match = False
            for k in ('ccd_', 'product_'):
                n = int(x[k + 'n'])
                if n >= 12:
                    match |= sign*float(x[k+'median']) >= .65 or int(x[k+label])/n >= .16
            assert yes(x[name]) == match
        if x['kind'].startswith('weak_') or x['kind'] == 'table':
            continue
        total[x['event_id']] += 1
        positive[x['event_id']] += yes(x['bright']) or yes(x['previous'])
    for r in rows(root / 'events.csv.gz'):
        key = r['event_id']
        assert total.pop(key, 0) == int(r['comparison_epochs'])
        assert positive.pop(key, 0) == int(r['common_events'])
    assert not total and not positive
    return stats


def asteroids(root):
    path = OUT / 'motion'
    summary = load(path / 'summary.json')
    assert summary['figures'] == sha(root / 'asteroids.pdf')
    assert summary['results'] == sha(root / 'asteroids.csv')
    selected = table(root / 'asteroids.csv', 'event_id')
    assert {r['number'] for r in selected.values()} == {'1026', '28368', '119558', '71543'}
    reviewed = table(root / 'dispositions.csv', 'event_id')
    for key, r in selected.items():
        assert reviewed[key]['decision'] == 'asteroid' and reviewed[key]['tic_id'] == r['tic_id']
        tag = r['number']
        doc = path / (tag + '.json')
        assert sha(doc) == summary['individual'][tag]
        result = load(doc)
        assert key == result['measurement']['event_id']
        for f, digest in result['inputs'].items():
            assert sha(ROOT / f) == digest
        close(float(r['target_ppm']) - float(r['implied_ppm']), r['corrected_ppm'])
        close(float(r['moving_ppm'])*float(r['response']), r['implied_ppm'])
        assert int(r['controls']) == len(result['offsets']) and int(r['moving_ge']) == 0
        assert float(r['moving_ppm']) > abs(float(r['reversed_ppm']))
        if tag != '71543':
            assert abs(float(r['corrected_ppm'])) < 2*float(r['corrected_error'])
    return summary


def coherent(root, targets, smoke=False):
    """Recount the pre-harmonic repeat sample and rederive selected scores."""
    from bisect import bisect_left
    folder = OUT / ('smoke/coherent_check' if smoke else 'coherent')
    if smoke:
        root = folder
    summary = load(folder / 'summary.json')
    assert summary['preliminary'] == smoke and summary['rotations'] == 127
    assert summary['profile_sha256'] == sha(folder / 'profiles.npz')
    assert summary['table_sha256'] == sha(root / 'coherent.csv')
    assert summary['epoch_sha256'] == sha(root / 'coherent_visits.csv.gz')
    signatures = load(folder / 'signatures.json')
    scope = {sid for sid, r in targets.items() if r['primary_scale'] == 'FLAME'
             and int(r['white_draws']) + int(r['massive_draws']) > 0}
    if not smoke:
        assert set(signatures) == scope
    assert set(signatures) <= scope and summary['tasks'] == len(signatures)
    sources = table(root / 'coherent.csv')
    checks = Counter()
    nulls = {}
    for sid, (ledger, digest) in signatures.items():
        path = folder / 'targets' / (sid + '.json')
        assert sha(path) == digest
        data = load(path)
        assert ledger == data['signature'] == sha(OUT / 'ledger/targets' / path.name)
        a = data['source']
        checks[a['status']] += 1
        assert a['source_id'] == sid
        assert (a['status'] == 'evaluated') == (sid in sources)
        if sid not in sources:
            continue
        assert all(sources[sid][k] == str(v) for k, v in a.items())
        trials = data['scores']
        assert len(trials) == 128 and all(len(v) == 2 for v in trials)
        for j, sign in enumerate(['up', 'down']):
            close(trials[0][j], a[sign + '_score'])
            assert sum(v[j] >= trials[0][j] for v in trials[1:]) == a[sign + '_shift_ge']
        nulls[sid] = trials[1:]
    assert checks == summary['counts'] and checks['evaluated'] == len(sources)
    assert set(REFERENCE) == {r['control_tic'] for r in sources.values() if r['control_tic']}
    by_star = defaultdict(list)
    for v in rows(root / 'coherent_visits.csv.gz'):
        assert v['source_id'] in sources and v['sign'] in ('up', 'down')
        by_star[(v['source_id'], v['sign'])].append(v)
    assert sum(map(len, by_star.values())) == summary['visits']
    for sid, r in sources.items():
        for sign, multiplier in [('up', 1), ('down', -1)]:
            visits = by_star.get((sid, sign), [])
            def value(k):
                return float(r[sign + '_' + k])
            assert bool(visits) == (value('score') > 0)
            if not visits:
                continue
            assert len({v['cycle'] for v in visits}) == len(visits) == value('cycles')
            assert len(visits) >= 3 and sum(yes(v['removed']) for v in visits) == 1
            assert sum(float(v['snr']) * multiplier > 0 for v in visits) == value('agree')
            assert value('agree') >= .6 * len(visits)
            log = []
            for v in visits:
                close((float(v['tc']) - value('center')) / value('period'),
                      int(v['cycle']) - int(visits[0]['cycle']))
                error = float(v['error_ppm'])
                z = float(v['ppm']) / error
                mu = multiplier * value('predicted_ppm') * value('factor') / error
                log.append(2.5 * math.log((4. + z*z) / (4. + (z-mu)**2)))
                close(z, v['snr'])
                close(log[-1], v['contribution'])
            close(sum(log), value('best_full'))
            close(sum(log)-max(log), value('best_trimmed'))
            close(max(log), next(v['contribution'] for v in visits if yes(v['removed'])))
            for prefix, use in [('', visits), ('other_', [v for v in visits if not yes(v['removed'])])]:
                weight = sum(float(v['error_ppm'])**-2 for v in use)
                close(sum(float(v['ppm'])/float(v['error_ppm'])**2 for v in use)/weight, value(prefix+'ppm'))
                close(weight**-.5, value(prefix+'error'))
    for group, report in summary['subsets'].items():
        sample = {sid for sid, r in sources.items() if not r['control_tic'] and
                  (group == 'non_control' or yes(r[group]))}
        assert len(sample) == report['evaluated']
        assert sum(int(sources[sid]['three_visits']) > 0 for sid in sample) == report['observed']
        for j, sign in enumerate(('up', 'down')):
            test = sorted(v[j] for sid in sample for v in nulls[sid])
            def expected(x):
                return (len(test) - bisect_left(test, x)) / 127.
            real = [float(sources[sid][sign+'_score']) for sid in sample]
            for item in report[sign]:
                close(expected(item['threshold']), item['expected'])
                assert sum(x >= item['threshold'] for x in real) == item['sources']
            for r in sources.values():
                if group != 'non_control' and not yes(r[group]):
                    continue
                x = float(r[sign + '_score'])
                if x > 0.:
                    close(expected(x), r[sign + '_' + group + '_ge'])
    if not smoke:
        detail = load(folder / 'review.json')
        assert not detail['preliminary'] and detail['sha256'] == sha(root / 'coherent_review.csv')
        data = table(root / 'coherent_review.csv')
        chosen = {sid for sid, r in sources.items() if float(r['up_score']) > 0.
                  and (float(r['up_score']) >= .01 or float(r['up_best_trimmed']) >= 4.
                       or r['control_tic'])}
        assert chosen == data.keys()
        assert len(data) == detail['counts']['checked']
        status = Counter()
        for sid, r in data.items():
            src = sources[sid]
            assert all(r[k] == src[k] for k in ('tic_id', 'sample', 'up_draw', 'up_center', 'up_period'))
            assert int(r['flanks']) == int(r['side_n'])
            assert yes(r['both_sides']) == (int(r['flanks']) >= 3 and
                      min(float(r['left_ppm']), float(r['right_ppm'])) > 0.)
            other = yes(r['raw_repeat']) and yes(r['short_repeat'])
            assert yes(r['inspect']) == (yes(r['within_scale']) and yes(r['both_sides']) and
                    (yes(r['phase_test']) or other))
            if yes(r['inspect']) or r['control_tic']:
                fit = folder / 'velocity/events' / (sid+'_coherent.json')
                assert r['rv_record_sha256'] == sha(fit) and r['rv_outcome'] == load(fit)['outcome']
                if r['rv_file_sha256']:
                    assert r['rv_file_sha256'] == sha(folder / 'followup' / sid / 'epoch_rv.csv')
            else:
                assert r['rv_outcome'] == 'not_selected'
            status[r['rv_outcome']] += 1
        assert all(detail['counts'][k] == v for k, v in status.items())
        for a in rows(root/'coherent_orbits.csv'):
            sid, key = a['source_id'], a['event_id']
            assert key == sid+'_coherent' and yes(data[sid]['inspect'])
            assert data[sid]['rv_outcome'] == 'measured'
            sub = OUT/'coherent_orbits'/key/'prf'
            for suffix, col in [('', 'prf_sha256'), ('_gaia', 'gaia_prf_sha256')]:
                assert a[col] == sha(sub/(key+suffix)/'result.json')
            close(a['period_days'], data[sid]['up_period'])
            close(a['center_btjd'], data[sid]['up_center'])
        activity = load(OUT/'variability/fits.json')
        tested = set()
        for r in rows(root/'variability.csv'):
            sid = r['source_id']
            assert sid in activity
            if r['product'] != 'primary' or r['phase'] != 'pulse':
                continue
            n = int(r['terms'])
            tested.add((sid,n))
            visits = [v for v in activity[sid]['primary'] if v['epoch']=='pulse' and v['terms']==n]
            use = {}
            for v in visits:
                close(v['original'] - v['model'], v['height'])
                if v['cycle'] not in use or use[v['cycle']]['error'] > v['error']:
                    use[v['cycle']] = v
            assert int(r['n']) == len(use)
            w = sum(v['error']**-2 for v in use.values())
            close(sum(v['height']/v['error']**2 for v in use.values())/w, r['height'])
            close(w**-.5, r['error'])
        assert tested == {(k,n) for k in activity for n in (0,2,4,8)}
        summary['recheck'] = detail
    return summary


def timing_check(root):
    directory=OUT/'season'
    pred=load(directory/'predictions.json')
    assert not pred['preliminary'] and pred['draws']==4000
    assert sha(directory/'rotations.npz')==pred['rotations_sha256']
    train={(r['season'],r['direction']):r for r in pred['fits']}
    assert len(train)==8 and all(z['valid'] for z in train.values())
    seen=set()
    testing=defaultdict(list)
    for r in rows(root/'season_visits.csv'):
        season=int(r['season'])
        k=(r['direction'],r['product'])
        sector=int(r['sector'])
        assert sector in pred['seasons'][season-1]['sectors']
        assert (k,sector) not in seen
        seen.add((k,sector))
        fit=train[season,k[0]]
        c=float(r['center_btjd'])
        close(c,fit['epoch']+round((c-fit['epoch'])/fit['period'])*fit['period'])
        h,y,s=[float(r[x]) for x in ['prediction_ppm','held_ppm','error_ppm']]
        close(h,fit['prediction'])
        close((y*y-(y-h)**2)/s**2,r['improvement'])
        testing[k].append(r)
    checks=list(rows(root/'season_test.csv'))
    assert len(checks)==len(testing)==8
    for r in checks:
        key=(r['direction'],r['product'])
        pts=testing.pop(key)
        heights=[float(x['held_ppm']) for x in pts]
        sign=1 if key[0]=='positive' else -1
        assert sum(v*sign>0 for v in heights)==int(r['signed_visits'])
        assert len(pts)==int(r['visits'])
        w=[float(x['error_ppm'])**-2 for x in pts]
        close(sum(a*b for a,b in zip(heights,w))/sum(w),r['height_ppm'])
        close(sum(w)**-.5,r['height_error'])
        close(sum(float(x['improvement']) for x in pts),r['improvement'])
        assert 0<=int(r['controls_ge'])<=int(r['controls'])<=pred['draws']
    pairs=defaultdict(list)
    for r in rows(root/'paired_visits.csv'):
        assert 4*float(r['max_dt_seconds']) < float(r['cadence_seconds'])
        assert int(r['controls'])>=50 and int(r['core'])>0
        for kind in ('prf','sap'):
            close(float(r['corrected'])-float(r[kind]),r['minus_'+kind])
        pairs[r['clock'],r['comparison']].append(r)
    paired=list(rows(root/'paired.csv'))
    assert len(paired)==len(pairs)==8
    for r in paired:
        pts=pairs.pop((r['clock'],r['comparison']))
        assert len(pts)==len(set(x['sector'] for x in pts))==int(r['visits'])
        w=[float(x['prf_error'])**-2 for x in pts]
        for k in ('prf','plain','aperture','sap','corrected','minus_prf','minus_sap'):
            close(sum(float(x[k])*v for x,v in zip(pts,w))/sum(w),r[k])
            close(math.sqrt(sum((float(x[k+'_error'])*v)**2 for x,v in zip(pts,w)))/sum(w),r[k+'_error'])
    clocks=load(directory/'timing.json')
    assert all(sha(ROOT/k)==v for k,v in clocks['inputs'].items())
    times=list(rows(root/'timing_2027.csv'))
    assert len(times)==9 and clocks['times']==sha(root/'timing_2027.csv')
    assert clocks['figure']==sha(root/'tic274625582.pdf')
    orbit=load(OUT/'gaia_checks'/'1419782601691058304_periodic.json')['valid']['fits']['free']
    cov=orbit['epoch_period_covariance']
    for i,r in enumerate(times):
        n=int(r['cycle'])
        close(r['gaia_btjd'],orbit['t0_btjd']+n*orbit['theta'][0])
        close(float(r['gaia_local_sigma_days'])**2,cov[1][1]+2*n*cov[0][1]+n*n*cov[0][0])
        for label in ('gaia','shared','bls'):
            assert r[label+'_calendar_tdb'].startswith('2027-')
            if i:
                close(float(r[label+'_btjd'])-float(times[i-1][label+'_btjd']),clocks[label+'_period'])
    return dict(held=checks,matched=paired,annual_epochs=len(times))


def sensitivity(root):
    doc = load(OUT/'baseline_checks.json')
    assert doc['pdf'] == sha(root/'additional_checks.pdf')
    assert doc['primary'] == sha(root/'baseline_checks.csv')
    assert doc['moving_table'] == sha(root/'asteroids_additional.csv')
    raw = OUT/'motion/348750.json'
    assert doc['motion'] == sha(raw)
    measurement = load(raw)
    [entry] = list(rows(root/'asteroids_additional.csv'))
    assert entry['number'] == '348750' and entry['tic_id'] == '373134006'
    assert entry['event_id'] == measurement['measurement']['event_id']
    assert int(entry['controls']) == len(measurement['offsets'])
    close(float(entry['target_ppm'])-float(entry['response'])*float(entry['moving_ppm']),entry['corrected_ppm'])
    assert abs(float(entry['corrected_ppm'])) < float(entry['corrected_error'])
    assert float(entry['minimum_pixels']) < .2 and entry['moving_ge'] == '0'
    for f, digest in measurement['inputs'].items():
        assert sha(ROOT/f) == digest
    checks = table(root/'baseline_checks.csv','event_id')
    assert checks.keys() == doc['fits'].keys() and len(checks) == 2
    for k, tests in doc['fits'].items():
        r = checks[k]
        assert tests.keys() == {'initial','masked','line'}
        for fit, series in tests.items():
            assert int(r['n']) == len(series)
            weights = [1 / a['err']**2 for a in series]
            close(sum(a['height']*w for a,w in zip(series,weights))/sum(weights), r[fit+'_ppm'])
            close(sum(weights)**-.5, r[fit+'_error'])
            assert sum(a['height'] > 0 for a in series) == int(r[fit+'_positive'])
    return dict(asteroid=entry, measurements=checks)


def historical(root, coverage, smoke=False):
    groups = load(OUT / 'history/summary.json')
    current = load(root / 'summary.json')['groups']
    history = table(CAT / 'history.csv')
    assert len(history) == 96513
    assert Counter(r['previous_selection'] for r in history.values()) == {
        '1':3829,'2':10718,'3':2122,'4':61079,'5':18765}
    assert {sid for sid,r in history.items() if yes(r['in_openorbit'])} == table(CAT/'prior_overlap.csv').keys()
    for sid, r in coverage.items():
        previous = history.get(sid)
        assert r['previous_selection'] == (previous['previous_selection'] if previous else '0')
        if previous:
            assert yes(previous['in_selection6']) and r['prior'] == previous['prior']
            assert (int(previous['prior_searched']) > 0) == yes(r['prior_photometry'])
    for n in '12345':
        selected = [r for r in coverage.values() if r['previous_selection'] == n]
        total = current['selection_' + n]
        assert total.get('targets', 0) == len(selected)
        if not smoke:
            assert len(selected) == groups[n]['selected']
        assert total.get('searched', 0) == sum(int(r['searched']) for r in selected)
    summary = load((root if smoke else OUT) / 'prior_matches.json')
    assert summary['preliminary'] == smoke
    archive = table(root / 'prior_events.csv.gz', 'old_event_id')
    assert len(archive) == summary['old']
    assert Counter(r['state'] for r in archive.values()) == summary['states']
    assert len(archive) == sum(int(history[k][t]) for k in coverage if k in history
                               for t in ['old_singles','old_periodic'])
    previous = Counter()
    names = set()
    for r in rows(OUT / 'history/triggers.csv.gz'):
        key = r['old_event_id']
        if r['source_id'] in coverage:
            assert key not in names and all(archive[key][k] == v for k,v in r.items())
            names.add(key)
    assert names == archive.keys()
    links = {}
    for link in rows(root / 'prior_links.csv.gz'):
        key, candidate = link['old_event_id'], link['event_id']
        old = archive[key]
        assert old['state'] == 'matched' and yes(link['match'])
        assert (key,candidate) not in links and old['source_id'] == link['source_id']
        assert old['prior_tic'] == link['tic_id'] and old['old_disposition'] == link['old_disposition']
        previous[key] += 1
        links[key,candidate] = link
    assert len(links) == summary['links'] and len(previous) == summary['linked_old']
    controls = set()
    for key, r in archive.items():
        assert previous[key] == int(r['matching_n'])
        assert bool(previous[key]) == (r['state'] == 'matched')
        if previous[key]:
            assert (key,r['event_id']) in links
            if r['old_disposition'] in ('SLB_recovery','SLC','retained'):
                controls.add(r['tic_id'])
    assert controls == REFERENCE.keys()
    # Recreate every allowed link by direct cycle counts at each epoch,
    # including competing templates. A different TIC cannot transfer a label.
    possible = defaultdict(list)
    for key,r in archive.items():
        if r['state'] in ('matched','different','no_trigger'):
            possible[r['source_id'],r['prior_tic'],r['sector']].append(r)
    matched = set()
    for r in rows(root/'events.csv.gz'):
        sid, event = r['source_id'],r['event_id']
        assert r['previous_selection'] == coverage[sid]['previous_selection']
        for past in possible.get((sid,r['tic_id'],r['sector']), ()):
            delta = float(r['center_btjd'])-float(past['old_btjd'])
            early, late = delta, delta
            if past['kind'] == 'periodic':
                assert r['kind'] != 'single'
                p, q = float(past['old_period_days']), float(r['period_days'])
                if abs(p-q) > .01*p:
                    continue
                early -= round(delta/q)*q
                late -= round(delta/p)*p
            threshold = max(float(r['duration_days']),float(past['old_width_days']))/2
            if max(abs(early),abs(late)) > threshold:
                continue
            link = links.pop((past['old_event_id'],event))
            close(early,link['at_old_days'])
            close(late,link['at_new_days'])
            close(threshold,link['tolerance_days'])
            matched.add(event)
    assert not links and len(matched) == summary['linked_new']
    return summary


def flanks(root, repeats):
    extra = table(root/'flanks.csv', 'event_id')
    assert extra.keys() == repeats.keys()
    retained = {}
    for r in rows(root/'visits.csv.gz'):
        key = r['event_id']
        if r['width'] == repeats[key]['preferred_width'] and not yes(r['omitted_asteroid']):
            retained[key, r['cycle']] = r
    visits = defaultdict(list)
    seen = set()
    for r in rows(root/'flank_visits.csv.gz'):
        key = r['event_id']
        k = key, r['cycle']
        assert k not in seen and r['sector'] == retained[k]['sector']
        seen.add(k)
        close(r['btjd'],retained[k]['center_btjd'])
        close(r['after'],float(r['before'])+float(r['coupling'])*float(r['depth']))
        close(r['after_err'],math.hypot(float(r['before_err']),float(r['coupling'])*float(r['depth_err'])))
        visits[key].append(r)
    for key,r in extra.items():
        assert all(r[k] == repeats[key][k] for k in ('source_id','tic_id','priority','preferred_width'))
        matched = visits[key]
        assert len(matched)==int(r['held']) <= int(r['measured']) <= int(r['visits'])
        if not matched:
            assert not (yes(r['near_dip']) or yes(r['sensitive']))
            continue
        for label in ('before','after','depth'):
            v = precision_weighted([dict(amplitude_ppm=x[label],error_ppm=x[label+'_err']) for x in matched])
            close(r[label],v['ppm'])
            close(r[label+'_err'],v['err'])
            close(r[label+'_snr'],v['snr'])
            assert int(r[label+'_positive']) == sum(float(x[label])>0 for x in matched)
        signed = [min(8.,max(-8.,float(x['depth'])/float(x['depth_err']))) for x in matched]
        trimmed = (math.fsum(signed)-max(signed))/math.sqrt(max(1,len(signed)-1))
        close(r['dip_trimmed'],trimmed)
        dip = (len(signed)>=3 and sum(x>0 for x in signed)>=.7*len(signed)
               and float(r['depth_snr'])>=5 and trimmed>=3)
        assert dip == yes(r['near_dip'])
        assert yes(r['sensitive']) == (dip and float(r['before_snr'])>=4 and
                       (float(r['after_snr'])<3 or float(r['after'])<.5*float(r['before'])))
    controls = table(root/'controls.csv','event_id')
    assert all(not yes(extra[k]['sensitive']) and float(extra[k]['after_snr'])>=4 for k in controls)
    special = extra['4648057553837309184_window']
    assert special['depth_positive']==special['held']=='13' and yes(special['sensitive'])
    assert float(special['after_snr']) < 1.
    report = load(OUT/'flanks/summary.json')
    assert not report['preliminary'] and all(sha(root/k)==v for k,v in report['files'].items())
    assert report['inputs']==sha(OUT/'flanks/inputs.json')
    assert report['events']==len(extra) and report['held']==len(seen)
    for name in ('near_dip','sensitive'):
        assert report[name]==sum(yes(r[name]) for r in extra.values())
    return report


def revisited(root):
    doc=load(OUT/'revisited.json')
    assert not doc['preliminary'] and all(sha(root/k)==v for k,v in doc['files'].items())
    assert doc['asteroid']==sha(OUT/'motion/3477.json')
    [r]=list(rows(root/'asteroid_3477.csv'))
    assert r['tic_id']=='242968631' and r['number']=='3477' and float(r['minimum_pixels'])<1.
    close(float(r['target_ppm'])-float(r['response'])*float(r['moving_ppm']),r['corrected_ppm'])
    assert abs(float(r['corrected_ppm']))<float(r['corrected_error'])
    assert doc['stats']['motion_core']==0 and doc['stats']['native_core']==216
    choices={ (x['product'],x['degree'],float(x['half'])):x for x in rows(root/'single_shapes.csv') }
    assert len(choices)==doc['checks']==24
    for x in choices.values():
        close(float(x['flare_loss'])-float(x['pulse_loss']),x['flare_minus_pulse'])
    assert sum(float(x['flare_minus_pulse'])>0 for x in choices.values())==doc['pulse_preferred']==19
    residuals=list(rows(root/'single_residuals.csv'))
    for item in residuals:
        z=float(item['standard'])
        close(float(item['residual'])/float(item['error']),z)
        assert (abs(z)<8.)==yes(item['retained'])
        close(max(abs(z)/3.,1.),item['error_factor'])
    assert len(residuals)==103 and sum(yes(x['retained']) for x in residuals)==101
    orbits={(x['test'],x['fit']):x for x in rows(root/'single_orbits.csv')}
    assert len(orbits)==12
    for (mode,kind),x in orbits.items():
        assert int(x['n_al'])==(101 if mode=='drop_8' else 103) and x['n_rv']=='47'
        close(float(x['tc'])+float(x['period']),x['next_btjd'])
        close(float(x['chi2'])-float(orbits[mode,'free']['chi2']),x['delta'])
        close(float(x['al_chi2'])+float(x['rv_chi2']),x['chi2'])
    close(sum(float(x['standard'])**2 for x in residuals),orbits['all','free']['al_chi2'])
    return dict(shapes=doc['checks'], retained=101, asteroid=r, trials=len(orbits))


def apertures(root):
    """Reconcile single-event image selection with the sector ledger."""
    doc = load(OUT / 'apertures.json')
    assert not doc['preliminary']
    assert all(sha(root / name) == value for name, value in doc['files'].items())
    data = table(root / 'image_apertures.csv.gz', 'event_id')
    assert len(data) == doc['triggers']
    seen = set()
    groups = defaultdict(list)
    warnings = set()
    custom = 0
    for e in rows(root / 'events.csv.gz'):
        if e['kind'] != 'single' or e['image_status'] == 'not_selected':
            continue
        key = e['event_id']
        a = data[key]
        assert key not in seen
        seen.add(key)
        assert all(a[k] == e[k] for k in ('source_id', 'sector', 'tic_id', 'image_status'))
        groups[a['source_id'], a['sector']].append(a)
        if a['product'] == 'TESScut aperture':
            custom += 1
            assert int(a['n_images']) > 0 and 0 <= float(a['fraction_negative']) <= 1
            assert yes(a['nonpositive']) == (float(a['median_net']) <= 0)
            assert yes(a['all_negative']) == (float(a['median_max']) <= 0)
            if yes(a['nonpositive']) or yes(a['all_negative']):
                warnings.add(key)
        else:
            assert not a['n_images'] and not a['median_net']
    assert data.keys() == seen and custom == doc['custom']
    assert len(groups) == doc['observations']
    for r in rows(OUT / 'ledger/sectors.csv.gz'):
        for a in groups.pop((r['source_id'], r['sector']), []):
            assert yes(r['usable']) and a['product'] == r['provenance']
            assert all(a[k] == r[k] for k in ('file', 'raw_sha256', 'sector_sha256', 'tic_id'))
    assert not groups and warnings == set(doc['evidence'])
    assert len(warnings) == doc['flagged'] and doc['sample']['event_id'] in warnings
    assert len({data[k]['source_id'] for k in warnings}) == doc['affected']
    pairs = defaultdict(dict)
    for r in rows(root / 's108_visits.csv'):
        assert r['tic_id'] == '405029985' and r['sector'] == '108'
        assert float(r['score']) > 4.5 and yes(r['threshold']) == (float(r['score']) >= 6)
        assert r['model'] not in pairs[r['btjd']] and float(r['prf_err']) > 0
        pairs[r['btjd']][r['model']] = r
    assert len(pairs) == 5
    offsets = []
    for group in pairs.values():
        assert group.keys() == {'detected', 'gaia_constrained'}
        a, b = group['detected'], group['gaia_constrained']
        assert all(a[k] == b[k] for k in ('source_id', 'offset_days', 'score', 'aperture_ppm'))
        assert float(a['width']) == .2 and .85 < float(b['width']) < .86
        offsets.append(round(float(a['offset_days']) * .3))
        close(offsets[-1] / .3, a['offset_days'])
    assert sorted(offsets) == [-2, 0, 2, 3, 4]
    return {k: doc[k] for k in ('observations', 'triggers', 'custom', 'flagged', 'affected')}


def nss_subset(root, coverage):
    audit = load(OUT / 'nss_subset.json')
    assert not audit['preliminary']
    assert all(sha(root / k) == v for k,v in audit['outputs'].items())
    sample = table(root / 'nss_missing.csv')
    assert len(sample) == audit['stars'] == 6644
    assert sample.keys() == {sid for sid,r in coverage.items() if yes(r['no_nss_solution'])}
    notes = table(root / 'dispositions.csv','event_id')
    atlas = table(root / 'atlas.csv','event_id')
    weak = table(root / 'weak_singles.csv','event_id')
    checked = table(root / 'coherent_review.csv')
    reported, terms, groups = set(), set(), Counter()
    for sid,a in sample.items():
        b = coverage[sid]
        assert yes(b['new_source']) and all(a[k] == b[k] for k in a.keys() & b.keys())
        keys = ('review_event_id','review_decision','review_origin','atlas_page')
        for key, decision, origin, page in zip(*(a[k].split() for k in keys), strict=True):
            r = notes[key]
            assert (sid,decision,origin) == (r['source_id'],r['decision'],r['origin'])
            assert page == atlas[key]['page'] and key not in reported
            reported.add(key)
        for signal in ('up','down'):
            for key in a['weak_'+signal].split():
                assert weak[key]['source_id'] == sid and weak[key]['direction'] == signal
                assert key not in terms
                terms.add(key)
        assert a['coherent_inspect'] == checked.get(sid,{}).get('inspect','')
        if not int(b['searched']):
            label = 'no_data'
        elif b['primary_scale'] != 'FLAME':
            label = 'proxy'
        elif int(b['window_repeat_draws']):
            label = 'multiple_cycles'
        elif int(b['window_observable_draws']):
            label = 'one_cycle'
        elif int(b['window_positive_draws']):
            label = 'missed'
        else:
            label = 'no_positive_draw'
        assert a['opportunity'] == label
        groups[label] += 1
    assert dict(groups) == audit['opportunity']
    assert reported == {k for k,r in notes.items() if r['source_id'] in sample}
    assert terms == {k for k,r in weak.items() if r['source_id'] in sample}
    bins = list(rows(root / 'nss_breakdown.csv'))
    assert len({(r['nss'],r['history']) for r in bins}) == len(bins) == 16
    def nss(x):
        if yes(x['no_nss_solution']):
            return 'absent'
        return 'other' if yes(x['no_astro_two_body']) else 'astrometric'
    def history(x):
        if yes(x['prior_photometry']):
            return 'previous_used'
        return 'new' if yes(x['new_source']) else 'previous_empty'
    for item in bins:
        cohort = [x for x in coverage.values() if item['nss'] in ('all',nss(x))
                  and item['history'] in ('all',history(x))]
        assert len(cohort) == int(item['targets'])
        assert sum(int(x['searched']) for x in cohort) == int(item['pairs'])
        assert sum(bool(int(x['searched'])) for x in cohort) == int(item['searched'])
        for k,v in [('priority','n_review'),('caution','n_caution'),('single','positive_single')]:
            assert sum(int(x[v]) > 0 for x in cohort) == int(item[k])
        for k,c in [('positive_model','positive'),('covered','observable'),('repeated','repeat')]:
            n = sum(int(x['searched']) > 0 and x['primary_scale']=='FLAME'
                    and int(x['window_'+c+'_draws']) > 0 for x in cohort)
            assert int(item[k]) == n
        fields = ['positive_stack','positive_bls','positive_window']
        for name in ('periodic','either'):
            assert sum(any(int(x[k]) for k in fields) for x in cohort) == int(item[name])
            fields.append('positive_single')
    return dict(opportunity=groups, reviews=len(reported), weak=len(terms), stars=len(sample))


def season_recovery(root):
    spec = load(OUT / 'season_recovery/summary.json')
    assert not spec['preliminary'] and spec['null_verified']
    assert spec['draws'] == 4000 and spec['grid'] == 2453 and spec['peak_ppm'] == [0,180,260]
    assert sha(OUT / 'season/rotations.npz') == spec['rotations']
    assert sha(OUT / 'season_recovery/simulations.npz') == spec['simulations']
    assert all(sha(root/k)==v for k,v in spec['files'].items())
    original = {x['product']:x for x in rows(root/'season_test.csv') if x['direction']=='positive'}
    series = {}
    for x in rows(root/'season_recovery.csv'):
        a, name = int(x['peak_ppm']), x['product']
        assert (a,name) not in series
        series[a,name] = x
        close(x['observed'], original[name]['improvement'])
        assert int(x['trials']) == spec['injected']
        n = int(x['eligible'])
        assert 0 <= int(x['above_p99']) <= int(x['above_p95']) <= n <= int(x['trials'])
        assert 0 <= int(x['le_observed']) <= n
        if a:
            assert 0 <= int(x['at_least_half_matched']) <= n
        else:
            assert int(x['control_n'])==n and not x['at_least_half_matched']
    assert series.keys() == {(a,name) for a in spec['peak_ppm'] for name in original}
    combined = table(root / 'season_comparison.csv', 'peak_ppm')
    assert set(map(int,combined)) == set(spec['peak_ppm'])
    for a,row in combined.items():
        n,ge,le,both = [int(row[k]) for k in ('eligible','both_ge','prf_le','joint')]
        assert max(0,ge+le-n) <= both <= min(ge,le) <= max(ge,le) <= n
        assert le <= int(series[int(a),'PRF_mask']['le_observed'])
        assert n <= min(int(series[int(a),k]['eligible']) for k in ('PRF_mask','TESS-SPOC_PDC','QLP_corrected'))
    return dict(trials=spec['injected'], heights=combined)


def crossings(root):
    area = OUT / 'crossings'
    report = load(area / 'summary.json')
    inputs = load(area / 'queue_inputs.json')
    assert sha(area/'queue_inputs.json') == report['index_sha256'] and len(inputs) == report['inputs']
    assert sha(area/'queue.csv') == report['queue_sha256']
    assert all(sha(ROOT/k) == h for k,h in inputs.items())
    scans = table(root/'minor_planets.csv', 'event_id')
    assert sha(root/'minor_planets.csv') == report['survey_sha256']
    assert sha(root/'minor_planet_matches.csv') == report['matches_sha256']
    queue = table(area/'queue.csv', 'event_id')
    assert scans.keys() == queue.keys() and len(scans) == report['events']
    assert report['radius_arcsec'] == 42 and len({q['source_id'] for q in scans.values()}) == report['targets']
    final = {r['event_id'] for r in rows(root/'review.csv')
             if r['kind']=='single' and r['priority'] in ('review','caution')}
    assert final <= scans.keys()
    found = {}
    counts = Counter()
    for r in rows(root/'minor_planet_matches.csv'):
        k = r['event_id']
        for col,v in queue[k].items():
            assert r[col] == v
        assert 0 <= float(r['arcsec']) <= 42
        key = (k,r['object'])
        assert key not in found
        found[key] = r
        counts[k] += 1
    refs = {h:ROOT/k for k,h in inputs.items() if k.endswith('/jpl_id.json')}
    for k,r in scans.items():
        assert all(r[col] == v for col,v in queue[k].items())
        assert abs(float(r['rounding_seconds'])) < .05
        doc = load(refs[r['query_sha256']])
        pars = doc.get('params') or doc['parameters']
        close(pars['obs-time'], r['observer_jd_utc'])
        assert abs(float(pars['obs-time']) - float(r['observer_jd_utc'])) < 1.e-8
        data = doc['reply'].get('data_second_pass', [])
        assert len(data) == int(r['objects_in_field'])
        expected = {x[0] for x in data if float(x[5]) <= 42}
        assert len(expected) == counts[k] == int(r['within_radius'])
        assert expected == {obj for event,obj in found if event == k}
        if data:
            closest = min(data,key=lambda z:float(z[5]))
            assert closest[0] == r['nearest']
            close(closest[5],r['nearest_arcsec'])
        else:
            assert not r['nearest']
    assert len(found) == report['matches'] and len(counts) == report['near_events']
    fits = load(area/'measurements.json')
    assert fits['csv'] == sha(root/'crossings.csv') and fits['pdf'] == sha(root/'crossings.pdf')
    assert fits['events'] == len(counts) and fits['fits'] == len(found) == len(fits['individual'])
    assert all(sha(ROOT/k) == h for k,h in fits['inputs'].items())
    data = {}
    for name,digest in fits['individual'].items():
        file = area/'fits'/name
        assert sha(file) == digest
        obj = load(file)
        r = obj['measurement']
        assert all(fits['inputs'][k] == h for k,h in obj['inputs'].items())
        assert len(obj['offsets']) == r['controls'] >= 15
        diff = r['moving_ppm'] - r['reversed_ppm']
        close(diff,r['forward_minus_reverse'])
        assert r['direction_ge'] == sum(q[0]-q[1]>=diff for q in obj['offsets'])
        assert r['moving_ge'] == sum(q[0]>=r['moving_ppm'] for q in obj['offsets'])
        close(r['target_ppm']-r['implied_ppm'], r['corrected_ppm'])
        close(r['moving_ppm']*r['response'], r['implied_ppm'])
        for a,b,c in zip(obj['target_ppm'],obj['modeled_ppm'],obj['corrected_ppm'],strict=True):
            close(a-b,c)
        data[r['event_id'],r['object']] = r
    assert data.keys() == found.keys()
    for row in rows(root/'crossings.csv'):
        key = (row['event_id'],row['object'])
        result = data.pop(key)
        assert row.keys() == result.keys()
        for k,v in result.items():
            assert row[k] == str(v)
        for k,v in found[key].items():
            assert v == row[k]
    assert not data
    return dict(**report,final_queue=len(final),fits=fits['fits'],figure=fits['pdf'])


def edges(root):
    manifest = load(OUT/'image_retry/edges.json')
    for k,h in manifest['inputs'].items():
        assert sha(ROOT/k)==h
    file = root/'edge_apertures.csv'
    assert sha(file)==manifest['table']
    measured = table(file, 'event_id')
    expected = {r['event_id']:r for r in rows(OUT/'image_checks/measurements.csv') if r['image_status']=='error'}
    assert expected.keys()==measured.keys() and len(measured)==manifest['events']
    assert len({r['field_sha256'] for r in measured.values()})==manifest['fields']
    for k,r in measured.items():
        old = expected[k]
        for j in ('source_id','tic_id','sector'):
            assert r[j]==old[j]
        for j in ('center_btjd','duration_days','raw_ppm'):
            close(r[j],old[j])
        assert 0 < float(r['detector_row']) < 2 and int(r['clipped'])>0
        assert int(r['inside'])>=3 and int(r['outer'])>=6 and int(r['in_pulse'])>=2
        for j in ('aperture_ppm','fixed_sky_ppm','peak_pixels'):
            assert math.isfinite(float(r[j]))
    return dict(events=len(measured),fields=manifest['fields'],clipped=len(expected))


def moving_flux(root):
    from statistics import median
    data = load(OUT/'moving_flux/checks.json')
    assert all(sha(ROOT/k)==h for k,h in data['inputs'].items())
    assert data['table']==sha(root/'moving_flux.csv')
    refs = table(root/'crossings.csv','event_id')
    old = table(root/'asteroids.csv','event_id')
    assert old.keys().isdisjoint(refs)
    refs.update(old)
    compare = table(root/'moving_flux.csv','event_id')
    assert compare.keys()==refs.keys()==data['checks'].keys()
    tested = 0
    for key,r in compare.items():
        a = refs[key]
        assert all(a[k]==r[k] for k in ['source_id','tic_id','number','sector'])
        assert r['quality_bits']==a.get('quality_bits','0')
        if 'strict_core' in a:
            if a['quality_bits']=='2048':
                assert int(a['flagged_core'])>0 and int(a['strict_core'])==0
            else:
                assert a['quality_bits']=='0' and int(a['flagged_core'])==0 and int(a['strict_core'])>0
        for col in ['ppm','error']:
            close(r['target_'+col],a['target_'+col])
            close(r['constant_'+col],a['corrected_'+col])
        check = data['checks'][key]
        t = check['time']
        samples = check['shifts_ppm']
        assert len(samples)==len(t)==len(set(t))==int(r['controls'])==int(a['controls'])
        for i,k in enumerate(['variable_','derivatives_'],1):
            ys = [x[i] for x in samples]
            base = median(ys)
            error = 1.4826*median(abs(x-base) for x in ys)
            close(r[k+'error'],error)
            close(r[k+'baseline'],base)
            close(r[k+'snr'],(float(r[k+'ppm'])-base)/error)
            assert int(r[k+'ge'])==sum(x>=float(r[k+'ppm']) for x in ys)
            assert abs(float(r[k+'injected'])-500.)<1.e-5
            tested += 1
        assert 0<float(r['derivatives_information'])<=float(r['variable_information'])+1.e-9<=1.000001
    return dict(events=len(refs),injections=tested,flagged=sum(r['quality_bits']=='2048' for r in compare.values()))


def epoch_checks(root):
    report = load(OUT/'epoch_checks.json')
    assert all(sha(ROOT/p)==h for p,h in report['inputs'].items())
    assert sha(root/'epoch_checks.csv')==report['table'] and sha(root/'epoch_visits.csv')==report['visit_table']
    records = table(root/'epoch_checks.csv','event_id')
    choices = {v['event_id']:v for v in rows(root/'events.csv.gz') if v['event_id'] in records}
    assert choices.keys()==records.keys()
    assert report['events']==len(records) and report['targets']==len({r['source_id'] for r in records.values()})
    controls = table(root/'controls.csv','event_id')
    assert {k for k,r in records.items() if yes(r['reference'])}==controls.keys()
    assert len(controls)==report['controls']==4
    assert report['singles']==sum(yes(r['single']) for r in records.values())
    assert set(report['nonconverged'])=={k for k,r in records.items() if not yes(r['free_converged'])}
    assert Counter(r['mass_scale'] for r in records.values())==report['mass_estimates']
    assert Counter(r['prf_reduction'] for r in records.values())==report['reductions']
    visits = defaultdict(list)
    mask_epoch = load(ROOT/'mceg/evidence/20261220/tic63082902/pixels/asteroid.json')['center_btjd']
    masked = 0
    counts = Counter()
    for v in rows(root/'epoch_visits.csv'):
        k = v['event_id']
        z = v['measurement']
        counts[z] += 1
        r = records[k]
        assert r['source_id']==v['source_id'] and r['tic_id']==v['tic_id']
        assert z in ('gaia','other_node','chord','prf') and float(v['error_ppm'])>0
        center,p,w = dict(gaia=('free_tc','free_period','free_width'),other_node=('other_tc','free_period','other_width'),
                          chord=('free_tc','free_period','free_duration'),prf=('prf_center','prf_period','prf_width'))[z]
        tc = float(r[center])+int(v['cycle'])*float(r[p] or 0)
        close(v['center_btjd'],tc)
        close(v['duration_days'],r[w])
        excluded = r['tic_id']=='63082902' and int(v['sector'])==46 and abs(tc-mask_epoch)<float(r[w])/2
        assert excluded != yes(v['retained'])
        masked += excluded
        visits[k,z].append(v)
    assert report['masked']==masked and counts==report['visits']
    for k,r in records.items():
        e = choices[k]
        assert r['source_id']==e['source_id'] and r['tic_id']==e['tic_id']
        assert e['new_source']==r['new_source'] and e['no_nss_solution']==r['no_nss_solution']
        assert report['inputs'][r['fit_path']]==sha(ROOT/r['fit_path'])
        fit = load(ROOT/r['fit_path'])
        assert fit['event_id']==k
        if 'valid' in fit or 'joint' in fit:
            models = fit.get('joint',fit)['valid']['fits']
            free, exact, edge = [models[q] for q in ('free','exact','edge_on')]
        else:
            g = fit.get('gaia',{}).get('fits',{})
            free = fit['free'] if 'free' in fit else g['free']
            models = fit.get('fixed_clock',g)
            exact, edge = models['exact'],models['central']
        close(r['free_chi2'],free['chi2'])
        close(r['central_delta'],edge['chi2']-free['chi2'])
        close(r['fixed_delta'],exact['chi2']-free['chi2'])
        for tag in ['gaia','other_node','chord','prf']:
            all_rows = visits[k,tag]
            good = [v for v in all_rows if yes(v['retained'])]
            f = tag+'_'
            assert len({v['cycle'] for v in all_rows})==len(all_rows)==int(r[f+'all_cycles'])
            assert len(good)==int(r[f+'cycles']) and len(all_rows)-len(good)==int(r[f+'removed'])
            assert int(r[f+'positive'])==sum(float(v['amplitude_ppm'])>0 for v in good)
            if all_rows:
                close(precision_weighted(all_rows)['snr'],r[f+'all_snr'])
            if good:
                for col,b in precision_weighted(good).items():
                    close(r[f+col],b)
            else:
                assert not any(r[f+k] for k in ['ppm','err','snr'])
    return {k:v for k,v in report.items() if k!='inputs'}


def project_reads():
    """Enumerate data files opened during the single-process numerical audit.

    Only project data and code are included. Package dependencies are
    recorded separately. Use this in the isolated validation CLI so that
    imports from unrelated processes never become study inputs.
    """
    import os
    import sys
    paths=set()
    def notice(event,args):
        if event!='open' or len(args)!=3:
            return
        name,mode,flags=args
        if not isinstance(name,str) or (flags & os.O_ACCMODE)!=os.O_RDONLY:
            return
        item=Path(name)
        if item.is_absolute():
            if not item.is_relative_to(ROOT):
                return
            item=item.relative_to(ROOT)
        if (not item.parts or item.parts[0] not in {'scripts','catalogs','data','mceg','results'}
                or '__pycache__' in item.parts):
            return
        assert '..' not in item.parts and item.suffix not in {'.ticket','.pyc'}
        paths.add(item.as_posix())
    sys.addaudithook(notice)
    return paths


def inventory(paths):
    files=[]
    size=0
    for name in sorted(paths):
        path=ROOT/name
        assert path.is_file() and path.resolve().is_relative_to(ROOT),name
        assert not path.is_relative_to(OUT/'smoke'),name
        files.append(name)
        size+=path.stat().st_size
    assert files
    print('Validation accessed',len(files),'project files,',size,'bytes.',flush=True)
    return dict(paths=files,count=len(files),bytes=size)


def run(smoke=False, check_only=False, record_paths=False):
    if record_paths and (smoke or not check_only):
        raise ValueError('Use --record-paths only with --check-only on the completed tables.')
    paths=None if smoke else project_reads()
    if not __debug__:
        raise RuntimeError('This independent audit requires Python assertions.')
    root = OUT / 'smoke/catalog' if smoke else CAT
    targets, sample = selection()
    coverage, review, repeats, trigger = triggers(root, targets, smoke)
    print('Joined', len(coverage), 'sources and', sum(trigger['kinds'].values()), 'events.', flush=True)
    report = dict(selection=sample, triggers=trigger, preliminary=smoke)
    path = OUT / 'smoke/injections' if smoke else OUT / 'injections'
    report['recovery'] = injected(path, path if smoke else root, targets, smoke)
    report['opposition'] = opposition(root, repeats, smoke)
    report['weak_singles'] = subthreshold(root, targets, smoke)
    if not smoke:
        report['history'] = historical(root, coverage)
        report['flanks'] = flanks(root, repeats)
        report['revisited'] = revisited(root)
        report['apertures'] = apertures(root)
        report['nss_subset'] = nss_subset(root, coverage)
        report['season_recovery'] = season_recovery(root)
        report['ledger'] = sectors(coverage)
        report['ccd'] = detector_controls(root, table(root / 'weak_singles.csv', 'event_id'))
        report['reviews'] = screening(root, review, repeats)
        report['bh_table'] = additional(coverage)
        report['asteroids'] = asteroids(root)
        report['crossings'] = crossings(root)
        report['moving_flux'] = moving_flux(root)
        report['edges'] = edges(root)
        report['epoch_checks'] = epoch_checks(root)
        report['sensitivity'] = sensitivity(root)
        report['timing'] = timing_check(root)
        report['coherent'] = coherent(root, targets)
        report['overview'] = load(OUT / 'overview.json')
        oe = report['overview']
        assert not oe['preliminary'] and oe['pdf'] == sha(root / 'overview.pdf')
        assert oe['pages'] == 2 and sum(map(sum, oe['population']['bins'])) == len(coverage)
        assert len(oe['visits']) == 5
        assert all(sha(root / k) == v for k, v in oe['inputs'].items())
        names = ['targets.csv', 'nss_breakdown.csv','nss_missing.csv','nss_missing.pdf','overview.pdf', 'prior_overlap.csv', 'history.csv', 'prior_events.csv.gz', 'prior_links.csv.gz', 'coverage.csv', 'events.csv.gz', 'controls.csv',
                 'repeated.csv', 'review.csv', 'summary.json', 'bh45.csv', 'bh_outside_events.csv',
                 'recovery.csv', 'opposition.csv', 'visits.csv.gz', 'dispositions.csv', 'reviews.json',
                 'weak_singles.csv', 'weak_checks.csv', 'ccd.csv.gz', 'coherent.csv', 'coherent_visits.csv.gz', 'coherent_review.csv', 'coherent_orbits.csv', 'variability.csv', 'atlas.csv', 'atlas_inputs.json', 'atlas.pdf', 'asteroids.csv', 'asteroids.pdf', 'additional_checks.pdf', 'asteroids_additional.csv', 'baseline_checks.csv',
                 'image_apertures.csv.gz','s108_visits.csv','flanks.csv','flank_visits.csv.gz','flanks.pdf','single_shapes.csv','single_orbits.csv','single_residuals.csv','revisited.pdf','asteroid_3477.csv',
                 'minor_planets.csv','minor_planet_matches.csv','crossings.csv','crossings.pdf',
                 'moving_flux.csv','epoch_checks.csv','epoch_visits.csv','edge_apertures.csv',
                 'season_test.csv','season_visits.csv','season_recovery.csv','season_comparison.csv','paired.csv','paired_visits.csv','tic274625582.pdf','timing_2027.csv','waveforms.csv', 'waveforms.pdf']
        from .crosscheck import complete
        report['combined'] = complete()
        required = {*names,'selection6.pdf','asteroid_15283.pdf','census.csv.gz','census.json',
                    'without_nss.csv','recovery_combined.csv','repeat_support.csv','repeat_sensitivity.csv',
                    'followup_274625582.pdf','gaia_spectra.pdf','tic382302753.pdf',
                    'inspection.csv','inspect.html','index.html','highlights.csv',
                    'lens_review.csv.gz','arc_review.csv','lead_windows.csv',
                    'faint/atlas.pdf','edge/atlas.pdf','faint/dispositions.csv','edge/dispositions.csv'}
        products = {str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*'))
                    if p.is_file() and p.name!='README.md' and not p.name.startswith('.')}
        assert not required-products.keys(),sorted(required-products.keys())
        report['catalog_sha256'] = products
        print('Reconciled',len(products),'products.',report['combined']['census'],flush=True)
        manifest=inventory(paths)
        if record_paths:
            dump(OUT/'smoke/validation/reads.json',manifest)
        if not check_only:
            plan=load(OUT/'records/validation.plan.json')
            extra=set(manifest['paths'])-set(plan['inputs'])
            if extra:
                raise ValueError(('validation trial lacks inputs',sorted(extra)[:12]))
        report['project_inputs']=dict(count=manifest['count'],bytes=manifest['bytes'])
    report['passed'] = True
    if not check_only:
        dump((OUT / 'smoke' if smoke else EVIDENCE) / 'validation.json', report)
    print('Cross-checks passed.', report.get('reviews', {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--check-only',action='store_true',help='Verify without writing an evidence file.')
    parser.add_argument('--record-paths',action='store_true',
                        help='List project files opened by a full dry run to prepare the trial plan.')
    run(**vars(parser.parse_args()))
