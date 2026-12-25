"""Assemble the offline Selection 6 page from the frozen v1.1.0 tables."""
import csv
import gzip
import json

from snapshot import SIX, digest


# The downloads retain the original labels. The browser also shows the assessment text.
LABELS = {
    '追観測を優先': 'SLC', '軌道警告・保留': 'Hold · orbit warning',
    '少数回・保留': 'Hold · few events', '測光依存・保留': 'Hold · extraction sensitive',
    '長周期・保留': 'Hold · long period', '近傍星に注意': 'Possible blend',
    '補助判定のみ': 'Secondary check only', '速度不一致': 'Velocity mismatch',
    '基準光度の影響': 'Baseline sensitive', '既出・追認保留': 'Earlier signal · unconfirmed',
    '既知の変光': 'Known variable', '増光の再検査': 'Brightening rechecked',
    '要注意': 'Caution', '2 回・保留': 'Hold · two events',
    '向きが逆': 'Opposite direction', '単発・既出': 'Earlier single event',
    'SLB5': 'SLB5', 'SLB6': 'SLB6', '暫定対照': 'SLC reference',
    '食の影響': 'Eclipse related', '小惑星': 'Asteroid', '潮汐変光': 'Tidal variability',
    '少数回に依存': 'Depends on few events', '変光あり': 'Variable',
    '単発・要注意': 'Caution · single event', '判断に注意': 'Caution',
    '条件付き': 'Conditional', '広域検査未完了': 'Follow-up incomplete',
    '観測期別の根拠不足': 'Weak across seasons', '初回判定を維持': 'Initial review stands',
    '時刻・形状の根拠不足': 'Weak timing or shape', '増光の根拠不足': 'Weak brightening',
    '反復の根拠不足': 'Weak recurrence', '分離後の根拠不足': 'Weak after deblending',
    '過去の測光で検査': 'Earlier photometry checked',
}


def rows(name):
    path = SIX / name
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', newline='', encoding='utf-8') as stream:
        yield from csv.DictReader(stream)


def keyed(name):
    result = {}
    for row in rows(name):
        sid = row['source_id']
        assert sid.isdecimal() and sid not in result, (name, sid)
        result[sid] = row
    return result


def lead_panel():
    # The two ephemerides can give different windows even in the same sector.
    models = {'valid.dense.chord': 'TESS-selected', 'valid.free.free_i': 'Gaia-only'}
    fits = {r['model_id']: r for r in rows('lead_orbits.csv') if r['model_id'] in models}
    held, = [r for r in rows('lead_orbit_held.csv')
             if r['velocity'] == 'valid' and r['prescription'] == 'chord']
    by_sector = {}
    for r in rows('lead_orbit_visits.csv'):
        key = r['model_id']
        if key not in models:
            continue
        sector = by_sector.setdefault(int(r['sector']), {})
        assert key not in sector
        sector[key] = ((float(r['ppm']), float(r['error']))
                       if r['status'] == 'measured' else None)
    assert len(by_sector) == 12
    assert fits.keys() == models.keys()
    for key, fit in fits.items():
        visits = [group[key] for group in by_sector.values() if group[key]]
        assert len(visits) == int(fit['measured'])
        assert all(-600 <= ppm - err < ppm + err <= 1200 for ppm, err in visits)
        assert sum(ppm > 0 for ppm, _ in visits) == int(fit['positive'])
    def summary(label, fit):
        return dict(label=label, positive=fit['positive'], count=fit['measured'],
                    ppm=f"{float(fit['ppm']):+.0f}".replace('-', '−'),
                    error=round(float(fit['error'])))
    stats = [summary(label, fits[key]) for key, label in models.items()]
    stats.append(summary('Season held out', held))
    values = [[sector, *[visits[k] for k in models]] for sector, visits in sorted(by_sector.items())]
    return dict(stats=stats, values=values, period=f"{float(fits['valid.dense.chord']['period_days']):.6f}")


def wide_summary(reviewed):
    """Display the published sequential counts for the 19 no-NSS triggers."""
    stages = [
        ('Wide search', ()),
        ('Repeated in the images', ('image',)),
        ('After correlated noise checks', ('image', 'red')),
        ('After local baseline checks', ('image', 'red', 'flanks')),
        ('After all remaining signal checks', ('quiet_scale',)),
        ('With no OpenOrbit warnings', ('quiet_clean',)),
    ]
    retained = set(reviewed)
    result = []
    for label, columns in stages:
        passed = {sid for sid, r in reviewed.items() if all(r[k] == 'True' for k in columns)}
        assert passed <= retained
        result.append(dict(label=label, count=len(passed)))
        retained = passed
    assert [r['count'] for r in result] == [19, 11, 5, 4, 1, 0]
    assert [r['tic_id'] for r in reviewed.values() if r['quiet_scale'] == 'True'] == ['56033923']
    return result


def figure_label(ref):
    file, _, page = ref.partition('#page=')
    captions = {'selection6.pdf': 'Summary', 'gaia_spectra.pdf': 'Gaia spectra',
                'followup_274625582.pdf': 'Follow-up', 'dip_masks.pdf': 'Dimming tests',
                'nss_repeats.pdf': 'After eclipses', 'revisited.pdf': 'Earlier signals'}
    title = captions.get(file, 'Target plots')
    return f'{title} p. {page}' if page else title


def translate_downloads(destination, record):
    """Keep raw evidence immutable. Localize site copies using the released English captions."""
    from hashlib import sha256
    from pathlib import Path
    import io
    from english_reports import translate_report, CJK

    notes = json.loads(Path(__file__).with_name('english_notes.json').read_text())
    captions = {r['rationale_ja']: r['caption'] for name in record['catalog_sha256']
                if name.endswith('dispositions.csv') for r in rows(name)}

    def english(text):
        if not text or not CJK.search(text):
            return text
        if text in LABELS:
            return LABELS[text]
        if text in captions:
            return captions[text]
        if ' ／ ' in text:
            return ' '.join(english(part) for part in text.split(' ／ '))
        return notes[sha256(text.encode()).hexdigest()[:16]]

    for name, sha in record['catalog_sha256'].items():
        assert digest(SIX / name) == sha, name
        output = destination / name
        output.parent.mkdir(parents=True, exist_ok=True)
        if name.endswith('.pdf'):
            translate_report(SIX / name, output, record['pdf_pages'][name])
        elif name.endswith(('dispositions.csv', 'highlights.csv', 'final_candidates.csv', 'nss_status.csv.gz')):
            buffer = io.StringIO(newline='')
            writer = csv.writer(buffer)
            for i, row in enumerate(rows(name)):
                if not i:
                    writer.writerow(k.replace('_ja', '_en') for k in row)
                if row.get('tic_id') == '274625582' and row.get('assessment') == 'priority':
                    row['assessment'] = 'SLC'
                writer.writerow(english(v) for v in row.values())
            assert not CJK.search(buffer.getvalue())
            blob = buffer.getvalue().encode()
            output.write_bytes(gzip.compress(blob, mtime=0) if name.endswith('.gz') else blob)
        else:
            output.write_bytes((SIX / name).read_bytes())


def prepare(record, objects, static):
    """Freeze local downloads and a small search index, keeping Gaia IDs as text."""
    destination = static / 'selection6'
    counts = record['counts']
    translate_downloads(destination, record)

    membership = keyed('membership.csv.gz')
    with (destination / 'final_candidates.csv').open(encoding='utf-8', newline='') as stream:
        decisions = {r['source_id']: r for r in csv.DictReader(stream)}
    examples = keyed('highlights.csv')
    controls = keyed('controls.csv')
    missing = keyed('nss_status.csv.gz')
    reviewed = keyed('rise_sources.csv')
    catalog = {row['gaia_dr4_source_id']: row['tic_id'] for row in objects}
    overlap = {sid: catalog[sid] for sid in membership.keys() & catalog.keys()}
    assert len(membership) == counts['targets']
    assert len(overlap) == counts['illustrated_overlap']
    assert len(decisions) == counts['assessments']
    assert len(examples) == counts['highlights']
    assert len(controls) == counts['controls']
    assert len(missing) == counts['no_nss']
    assert missing.keys() == {sid for sid, row in membership.items() if row['no_nss_solution'] == 'True'}
    assert reviewed.keys() == {sid for sid, r in decisions.items() if r['wide_status'] == 'reviewed'}
    assert len(reviewed) == counts['wide_no_nss'] and reviewed.keys() <= missing.keys()
    assert sum(r['wide_status'] == 'follow_up_incomplete' for r in decisions.values()) == counts['incomplete']
    assert examples.keys() <= decisions.keys() <= membership.keys()
    assert controls.keys() <= examples.keys() and controls.keys() <= overlap.keys()
    assert all(membership[sid]['tic_id'] == tic for sid, tic in overlap.items())
    assert all(int(membership[r['gaia_dr4_source_id']]['catalog_selection']) == r['selection']
               for r in objects if r['gaia_dr4_source_id'] in overlap)
    assert all(membership[sid]['tic_id'] == r['tic_id'] for sid, r in decisions.items())
    assert sum(r['new_source'] == 'True' for r in membership.values()) == counts['new']
    assert counts['targets'] - counts['new'] == counts['overlap']
    sectors = [int(r['total_sectors']) for r in membership.values()]
    assert sum(sectors) == counts['sectors'] and sum(n > 0 for n in sectors) == counts['usable']
    assert sum(int(row['total_sectors']) > 0 for row in missing.values()) == counts['no_nss_usable']

    # The search page works from file://. Load this script only on that page.
    # Priority examples come first. No concatenation of disjoint catalog counts.
    ordered = dict.fromkeys([*examples, *decisions, *membership])
    members = []
    for sid in ordered:
        r = membership[sid]
        members.append([sid, r['tic_id'], r['sample'], int(r['previous_selection']),
                        int(r['catalog_selection']), int(r['total_sectors']),
                        int(sid in missing), int(sid in overlap)])
    review = {}
    for sid, r in decisions.items():
        review[sid] = dict(label=r['label_en'], code=r['assessment'],
                           reason=r['reason_en'], period=r['period_days'], flags=r['flag_bits'],
                           wide=r['wide_status'])
    for sid, row in examples.items():
        refs = row['files'].split()
        assert all(ref.partition('#')[0] in record['catalog_sha256'] for ref in refs)
        review[sid]['figures'] = refs
    labels = {ref: figure_label(ref) for d in review.values() for ref in d.get('figures', [])}
    payload = dict(members=members, reviews=review, figureLabels=labels)
    index = destination / 'sources.js'
    index.write_text('window.openOrbitCatalog=' +
                     json.dumps(payload, ensure_ascii=False, separators=(',', ':')) + ';\n',
                     encoding='utf-8')
    groups = json.loads((SIX / 'census.json').read_bytes())['groups']
    assert groups['no_nss_solution']['new_source'] == counts['no_nss']
    return dict(counts=counts, groups=groups, lead=lead_panel(), overlap=overlap,
                stages=wide_summary(reviewed), figure_labels=labels,
                downloads=sorted(record['catalog_sha256']), index_hash=digest(index)[:12],
                examples=[dict(tic=r['tic_id'], sid=sid, label=review[sid]['label'],
                               figures=review[sid]['figures']) for sid, r in examples.items()])
