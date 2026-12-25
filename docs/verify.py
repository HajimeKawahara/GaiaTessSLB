"""Check the offline catalog against the frozen MCEG records."""
import csv
import gzip
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pymupdf as pdf

from english_reports import CJK
from english_viewers import english_viewer

from snapshot import EVIDENCE, FIVE, FP_REVIEW, MOTION, PRIOR_FP, RECORD, REVIEW, SIX, display_file, load_catalog

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
HTML = DOC/'_build/html'
STATIC = HTML/'_static'


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.links, self.images = set(), [], []
        self.feed(path.read_text())
        self.close()

    def handle_starttag(self,tag,attrs):
        values=dict(attrs)
        if 'id' in values:
            assert values['id'] not in self.ids, values['id']
            self.ids.add(values['id'])
        if tag=='img':
            assert values['alt']
            self.images.append(values['src'])
        if tag=='source' and 'srcset' in values:
            for candidate in values['srcset'].split(','):
                src=candidate.split()[0]
                self.images.append(src)
                self.links.append(urlsplit(src))
        for key in ('href','src'):
            if key in values:
                self.links.append(urlsplit(values[key]))


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def table(file):
    with (STATIC/file).open() as f:
        return list(csv.DictReader(f))


def check_five(rec,objects,events,pages):
    review=rec['five']
    summary=HTML/'selection5.html'
    credit=rec['slc_notes']['first_identification']
    assert urlsplit(credit['post']) in pages[summary].links
    assert urlsplit('https://doi.org/'+credit['doi']) in pages[summary].links
    assert 'first identified both systems as self-lensing candidates' in summary.read_text()
    for name,h in rec['ledgers'].items():
        assert sha(STATIC/('selection5-'+name))==h==sha(FIVE/name)
        assert urlsplit('_static/selection5-'+name) in pages[summary].links
    assert sha(STATIC/'selection5-review.pdf')==sha(FIVE/'review.pdf')
    singles=table('selection5-singles.csv')
    repeats=table('selection5-periodic.csv')
    assert len(singles)==review['singles']==220 and len(repeats)==12
    assert len({r['event_id'] for r in singles+repeats})==review['priority']+review['supplement']==232
    assert Counter(r['disposition'] for r in singles)==review['diagnoses']
    assert Counter(r['disposition'] for r in repeats)==review['periodic']
    fp=table('selection5-false_positives.csv')
    assert [r for r in singles if r['disposition']=='FP']==fp
    keep={r['event_id']:r for r in fp if r['native_pass']=='True' or r['pattern']=='MOVE'}
    selected=[e for e in events if e['selection']=='5']
    assert len(selected)==len(keep)==5
    for e in selected:
        src=keep[e['event_id']]
        assert all(e[k]==src[k] for k in ('review_id','tic_id','sector','evidence','pattern'))
    assert {r['tic_id'] for r in repeats if r['disposition']!='unresolved'}=={
        r['tic_id'] for r in objects if r['selection']=='5' and r['category']!='FP'}
    assert {r['tic_id'] for r in objects if r['category']=='SLC'}=={'52869343','63082902'}
    assert review['reconciliation']['totals']['with_photometry']==18464
    coverage=table('selection5-coverage.csv')
    stat=review['coverage']
    assert len(coverage)==len({r['source_id'] for r in coverage})==stat['sources']==18765
    assert all(r['complete']=='True' and int(r['searched'])+int(r['unavailable'])==int(r['requested'])
               for r in coverage)
    assert sum(int(r['searched'])>0 for r in coverage)==stat['with_photometry']==18464
    for name in ('searched','requested','unavailable','singles','periodic'):
        assert sum(int(r[name]) for r in coverage)==stat[name]
    assert len(table('selection5-alternate_orbits.csv'))==review['alternate']['reviewed']
    assert all(r['event_id'] in {e['event_id'] for e in singles+repeats}
               for r in table('selection5-coherence.csv'))
    extra=rec['periodic_review']
    for name,h in extra['outputs'].items():
        path='selection5-periodic-'+name
        assert sha(STATIC/path)==h==sha(FIVE/'periodic_review'/name)
        assert urlsplit('_static/'+path) in pages[summary].links
    primary=table('selection5-periodic-all.csv')
    alt=table('selection5-periodic-alternatives.csv')
    assert len(primary)==len({r['source_id'] for r in primary})==extra['primary']==684
    assert {r['source_id'] for r in primary}=={r['source_id'] for r in coverage if int(r['periodic'])}
    assert {r['event_id']:r['disposition'] for r in repeats}=={
        r['event_id']:r['disposition'] for r in primary if r['previous']}
    assert len(alt)==extra['alternatives']==5 and sum(not r['previous'] for r in alt)==3
    assert {r['source_id'] for r in alt}<={r['source_id'] for r in primary}
    assert len({r['orbit_key'] for r in primary+alt})==len({r['review_id'] for r in primary+alt})==689
    new=[r for r in primary if not r['previous']]
    assert len(new)==extra['additional']==672 and all(r['disposition']=='no_promotion' for r in new)
    assert Counter(r['screen'] for r in new)==extra['primary_screen']
    assert Counter(r['predicted_screen'] for r in new)==extra['predicted_screen']
    assert len(table('selection5-periodic-cycles.csv'))==extra['cycle_rows']
    print(f"Verified Selection 5, {len(singles)} selected singles, {len(primary)} periodic signals, "
          f"{len(alt)} alternate orbits and two SLC reports.")


def check_candidate(obj,d,page,rec):
    t=obj['tic_id']
    note=rec['slc_notes']['systems'][t]
    parents=rec['parents']
    report=obj['report']
    assert urlsplit('../_static/'+report) in page.links
    assert f'../_static/plots/{t}-windows.png' in page.images
    folder='20261220/tic'+t+'/'
    src=folder+'tic'+t+'_en.pdf'
    assert src==note['note'] and sha(STATIC/report)==parents[src]==sha(EVIDENCE/src)
    letter,nplots,nparams=('B',4,35) if t=='52869343' else ('A',6,39)
    assert obj['skydex_candidate']==note['candidate']==letter
    assert obj['identification_doi']=='10.5281/zenodo.25403884'
    assert obj['skydex_post']=='https://skydex.org/tess-gaia-dr4-double-self-lensing-candidates'
    assert urlsplit(obj['skydex_post']) in page.links
    assert urlsplit('https://doi.org/'+obj['identification_doi']) in page.links
    body=(HTML/'objects'/(t+'.html')).read_text()
    assert f'first identified TIC {t} as a self-lensing candidate' in body
    assert f'Candidate {letter}' in body and 'Jiménez Alba (2026), Zenodo,' in body
    assert {'joint-fit','companion','positions','phase','parameters','survey'} <= page.ids
    assert len(note['figures'])==nplots
    for f in note['figures'].values():
        assert '../_static/slc/'+f['file'] in page.images
        assert sha(STATIC/'slc'/f['file'])==f['sha256']
    params=f'selection5-{t}-parameters.csv'
    assert urlsplit('../_static/'+params) in page.links
    assert len(note['parameters'])==nparams and table(params)==note['parameters']
    for q in note['parameters']:
        values=[q[k].replace('-','−') for k in ('p16','median','p84')]
        assert f"<td>{values[0]}</td><td><strong>{values[1]}</strong></td><td>{values[2]}</td>" in body
    posterior,=[p for p in parents if p.startswith(folder) and p.endswith('.csv')]
    with (EVIDENCE/posterior).open() as f:
        estimates={r.get('parameter',r.get('name')):float(r['median']) for r in csv.DictReader(f)}
    first=t=='52869343'
    assert obj['period_days']==estimates['period'] and obj['wd_mass_msun']==estimates['m2']
    assert obj['epoch_btjd']==estimates['epoch_btjd' if first else 't_front']
    assert obj['height_ppm']==estimates['peak_ppm' if first else 'peak']
    assert obj['count']==(11 if first else 8)
    v=d['windows']
    use=v[:,5]==0
    assert use.sum()==obj['search_windows'] and (~use).sum()==obj['omitted_windows']==int(not first)
    assert (v[use,3]>0).sum()==obj['positive_fits']
    w=v[use,4]**-2
    assert np.isclose(np.average(v[use,3],weights=w),obj['search_mean_ppm'])
    assert np.isclose(w.sum()**-.5,obj['search_error_ppm'])
    assert len(d['orbital_points'])==obj['phase_samples']
    if not first:
        assert v[~use,0].item()==46 and abs(v[~use,2].item()-obj['crossing_btjd'])<.02
        assert d['crossing'].shape==(9,9,9) and '(71543)' in obj['asteroid']
        assert f'../_static/plots/{t}-track.png' in page.images


def check_six(rec, objects, pages, prov):
    """Read the built search index and check every row against its public inputs."""
    record = rec['six']
    counts = record['counts']
    folder = STATIC / 'selection6'
    home = HTML / 'selection6.html'
    links = pages[home].links
    assert {'sources', 'downloads', 'timing', 'six-browser'} <= pages[home].ids
    assert urlsplit('https://doi.org/' + record['software_doi']) in links
    for name, digest in record['catalog_sha256'].items():
        assert digest == sha(SIX / name), name
        assert prov['outputs']['selection6/' + name] == sha(folder / name)
        if name.endswith('.pdf'):
            with pdf.open(folder / name) as report:
                assert len(report) == record['pdf_pages'][name]
                assert not any(CJK.search(p.get_text()) for p in report), name
        elif name.endswith(('.csv','.gz')):
            opener = gzip.open if name.endswith('.gz') else open
            with opener(folder / name, 'rt', encoding='utf-8') as f:
                assert not CJK.search(f.read()), name
            translated = name.endswith(('dispositions.csv', 'highlights.csv', 'final_candidates.csv', 'nss_status.csv.gz'))
            if translated:
                with opener(SIX/name, 'rt', encoding='utf-8') as source, opener(folder/name, 'rt', encoding='utf-8') as out:
                    for before, after in zip(csv.DictReader(source), csv.DictReader(out), strict=True):
                        for k, v in before.items():
                            if k.endswith('_ja') or k in ('wide_reasons', 'label'):
                                continue
                            if k == 'assessment' and before['tic_id'] == '274625582':
                                assert after[k] == 'SLC'
                            else:
                                assert v == after[k], (name,k)
            else:
                assert sha(folder/name) == digest
        else:
            assert sha(folder/name) == digest
        assert any(link.path == '_static/selection6/' + name for link in links), name
    for file in ['selection6.css', 'selection6.js', 'filter.js']:
        assert sha(STATIC / file) == sha(DOC / '_static' / file)
    index = folder / 'sources.js'
    script = '_static/selection6/sources.js'
    assert {p for p, page in pages.items() if any(k.path == script for k in page.links)} == {home}
    assert urlsplit(script + '?v=' + sha(index)[:12]) in links
    assert prov['outputs']['selection6/sources.js'] == sha(index)
    content = index.read_text(encoding='utf-8')
    prefix = 'window.openOrbitCatalog='
    assert content.startswith(prefix) and content.endswith(';\n')
    payload = json.loads(content[len(prefix):-2])
    members = {row[0]: row for row in payload['members']}
    reviews = payload['reviews']
    assert len(members) == len(payload['members']) == 98
    assert members.keys() == reviews.keys()
    assert Counter(d['code'] for d in reviews.values()) == {'FP':95, 'SLC':3}
    illustrated = {r['gaia_dr4_source_id']: r for r in objects}
    seen = set()
    without_tic = 0
    with gzip.open(folder / 'membership.csv.gz', 'rt', encoding='utf-8', newline='') as stream:
        for r in csv.DictReader(stream):
            sid = r['source_id']
            assert sid not in seen
            seen.add(sid)
            without_tic += not r['tic_id']
            if sid in members:
                assert members[sid] == [
                    sid, r['tic_id'], r['sample'], int(r['previous_selection']), int(r['catalog_selection']),
                    int(r['total_sectors']), int(r['no_nss_solution']=='True'), int(sid in illustrated)
                ], sid
    assert members.keys() <= seen and len(seen) == counts['targets'] and without_tic == 18
    assert len(seen & illustrated.keys()) == counts['illustrated_overlap']
    overlap = members.keys() & illustrated.keys()
    assert len(overlap) == 5
    for sid, row in illustrated.items():
        url = urlsplit('../selection6.html?gaia=' + sid + '#sources')
        assert (url in pages[HTML / row['page']].links) == (sid in overlap), sid
    decisions = {r['source_id']:r for r in table('selection6/final_candidates.csv')}
    assert len(decisions) == counts['assessments']
    assert {sid for sid,d in decisions.items() if d['assessment']=='reference'} == {
        sid for sid, r in illustrated.items() if r['category'] in {'SLB','SLC'}}
    fp = table('selection6/fp.csv')
    expected = {r['event_id']:r for branch in ('', 'edge/', 'faint/')
                for r in table('selection6/'+branch+'dispositions.csv')
                if r['decision'] in {'asteroid','common_event','blend','displaced','extraction'}
                and decisions[r['source_id']]['assessment']=='initial'}
    assert len(fp) == len(expected) == 114 and {r['event_id'] for r in fp} == expected.keys()
    for r in fp:
        assert expected[r['event_id']].items() <= r.items()
    assert {r['source_id'] for r in fp} == {k for k,v in reviews.items() if v['code']=='FP'}
    listed = {r['gaia_dr4_source_id']:r for r in table('selection6/listed.csv')}
    assert listed.keys() == members.keys()
    assert {r['tic_id'] for r in listed.values() if r['category']=='SLC'} == {
        '52869343','63082902','274625582'}
    for sid, d in reviews.items():
        r = decisions[sid]
        assert (d['assessment'], d['wide'], d['period'], d['flags']) == (
            r['assessment'], r['wide_status'], r['period_days'], r['flag_bits'])
        assert listed[sid]['category'] == d['code'] and listed[sid]['tic_id'] == members[sid][1]
        if d['code']=='SLC':
            assert not d['events'] and d['reason']==r['reason_en']
        else:
            hits = [v for v in fp if v['source_id']==sid]
            assert {e['key']:e['caption'] for e in d['events']} == {v['event_id']:v['caption'] for v in hits}
            assert {v['pattern'] for v in hits} == set(d['patterns'])
            assert max(float(v['fit_ppm']) for v in hits) == float(listed[sid]['height_ppm'])
            assert len(hits) == int(listed[sid]['count'])
    highlights = table('selection6/highlights.csv')
    assert len(highlights) == counts['highlights']
    for r in highlights:
        refs = r['files'].split()
        assert all(ref.partition('#')[0] in record['catalog_sha256'] for ref in refs)
        if r['source_id'] in reviews:
            assert refs == reviews[r['source_id']]['figures']
            assert all(payload['figureLabels'][ref] for ref in refs)
    print(f"Verified {len(members)} Selection 6 entries, {len(fp)} FP triggers, "
          f"{len(seen)} archived sources and {len(decisions)} original assessments.")


def joint_checks(candidate, prov):
    name = 'mceg/evidence/20261226/tic274625582/site.json'
    assert prov['followup'][name] == sha(ROOT/name)
    note = json.loads((ROOT/name).read_text())
    assert note['classification']=='SLC' and note['physical_identification']=='incomplete'
    for path, digest in note['files'].items():
        assert sha(ROOT/path)==digest, path
    for file in note['web_files']:
        asset = 'tic274625582/'+file
        assert prov['outputs'][asset]==note['files']['catalogs/'+asset]
        assert urlsplit('../_static/'+asset) in candidate.links
    folder = STATIC/'tic274625582/joint'
    with pdf.open(folder/'tic274625582_joint.pdf') as report:
        assert len(report)==2 and all(not CJK.search(p.get_text()) for p in report)
        pdf_table = report[1].get_text()
    d = json.loads((folder/'diagnostics.json').read_text())
    assert d['max_rhat'] < 1.01 and d['min_ess'] > 400
    assert d['independent_check']['draws']==d['chains']==24
    assert d['primary_windows']==11 and d['secondary_windows']==6
    counts = table('tic274625582/joint/timing.csv')
    assert sum(int(v['draws']) for v in counts) == d['chains']*d['retained']
    rows = table('tic274625582/joint/parameters.csv')
    assert len(rows)==34 and all(float(r['p16'])<=float(r['median'])<=float(r['p84']) for r in rows)
    tic = note['tic_id']
    assert {'parameters','joint-fit','pulse-time'} <= candidate.ids
    for name in ('catalog-all.csv','selection6/listed.csv'):
        row, = [r for r in table(name) if r['tic_id']==tic]
        assert row['category']=='SLC' and int(row['count'])==d['primary_windows']
        assert row['star_type']==note['star_type'] and row['gaia_dr4_source_id']==note['source_id']
        assert all(float(row[k])==v for k,v in d['catalog'].items())
    for i, (key, places) in {0:('period_days',5), 14:('wd_mass_msun',3), 23:('height_ppm',0)}.items():
        value = format(d['catalog'][key],f'.{places}f')
        assert value == rows[i]['median'] and value in pdf_table
        for page in ('index.html','selection6.html','objects/274625582.html'):
            assert value in (HTML/page).read_text(),(page,value)


def pulse_checks(candidate, prov):
    base = ROOT/'catalogs/tic274625582/pulse'
    for kind in ['eclipses','pulse']:
        name = f'mceg/evidence/20261225/tic274625582_{kind}.json'
        assert prov['followup'][name] == sha(ROOT/name)
        note = json.loads((ROOT/name).read_text())
        for path,digest in note['files'].items():
            assert sha(ROOT/path) == digest, path
        for file in note['web_files']:
            asset = 'tic274625582/'+file
            assert prov['outputs'][asset]==note['files']['catalogs/'+asset]
            assert (urlsplit('../_static/'+asset) in candidate.links) == (kind=='pulse')
    with pdf.open(STATIC/'tic274625582/tic274625582_eclipses.pdf') as report:
        assert len(report)==6
    with pdf.open(base/'tic274625582_en.pdf') as report:
        assert len(report)==3 and all(not CJK.search(p.get_text()) for p in report)
    rows = table('tic274625582/pulse/positions.csv')
    visits = [r for r in table('selection6/lead_orbit_visits.csv') if r['model_id']==note['model_id']]
    assert len(rows)==12
    with np.load(base/'positions.npz', allow_pickle=False) as z:
        assert z['field'].shape==(320,320)
        for i,(r,v) in enumerate(zip(rows, visits, strict=True)):
            assert (r['sector'], r['center_btjd']) == (v['sector'], v['btjd'])
            mock = z['mock'+str(i)]
            assert mock.shape == (67,2) and z['difference'+str(i)].shape == (9,9)
            assert len(set(z['epochs'+str(i)]))==67
            q = np.quantile(np.linalg.norm(mock, axis=1), .95)
            assert np.isclose(q,float(r['injection_p95_arcsec']))
            radius = np.hypot(float(r['east_arcsec']),float(r['north_arcsec']))
            assert np.isclose(radius,float(r['radius_arcsec']))
            assert int(radius<=q)==int(r['inside_p95'])
            assert np.hypot(float(r['reference_east_arcsec']),float(r['reference_north_arcsec']))<4
    for field,key,value in [('boundary','boundary','1'),('supplemental','supplementary','1'),
                            ('inside_p95','beyond_injection_p95','0')]:
        assert [int(r['sector']) for r in rows if r[field]==value]==note[key]
    omit = note['sensitivity']
    v = [r for r in visits if int(r['sector']) not in omit['omitted']]
    w = [float(r['error'])**-2 for r in v]
    assert np.isclose(np.average([float(r['ppm']) for r in v], weights=w),omit['ppm'])
    assert np.isclose(sum(w)**-.5,omit['error'])
    curves = table('tic274625582/pulse/profiles.csv')
    for product, counts in note['profiles'].items():
        assert [len({r['sector'] for r in curves if r['product']==product and r['center']==event})
                for event in ('pulse','rear')]==counts
    def profile_key(r):
        return r['center'],r['sector'],r['hours'],r['n'],r['ppm']
    assert {profile_key(r) for r in curves if r['product']=='PRF4'} == {
        profile_key(r) for r in csv.DictReader((base.parent/'hourly.csv').read_text().splitlines())
        if abs(float(r['hours']))<12}
    for key, n in [('QLP_SAP',17101), ('TESS-SPOC_SAP',16327)]:
        fold=[r for r in table('tic274625582/pulse/sap_phase.csv') if r['product']==key]
        assert {int(r['bin']) for r in fold} == set(range(220)) and sum(int(r['n']) for r in fold)==n
    print('Verified 12 pulse positions, 804 injections, conjunction profiles and two SAP folds.')


def check():
    rec=load_catalog()
    raw=ROOT/rec['display_directory']
    prov=json.loads((STATIC/'provenance.json').read_text())
    assert prov['record_sha256']==sha(RECORD)
    assert all(sha(STATIC/name)==h for name,h in prov['outputs'].items())
    assert prov['record']==RECORD.relative_to(ROOT).as_posix()
    for file,h in rec['sector105_arrays'].items():
        assert sha(raw/file)==h
    assert sha(STATIC/'selection4-fp.csv')==sha(FP_REVIEW)
    assert sha(STATIC/'moving-sources.csv')==sha(MOTION)
    pages={f:Page(f) for f in HTML.rglob('*.html') if '_static' not in f.parts}
    home=HTML/'index.html'
    binaries=HTML/'slb56.html'
    kepler=HTML/'kepler.html'
    for topic in ('slb56.html', 'motion.html', 'kepler.html', 'selection.html', 'sector105.html'):
        assert urlsplit(topic) in pages[home].links, topic
    highlights=[link.path for link in pages[home].links]
    start=highlights.index('slb56.html')
    assert highlights[start:start+6]==['slb56.html','kepler.html','objects/52869343.html',
                                       'objects/63082902.html','objects/274625582.html','selection.html']
    guide = pages[HTML/'selection.html']
    for i in range(1,7):
        assert urlsplit(f'index.html?selection={i}') in guide.links
        assert urlsplit(f'#selection-{i}') in guide.links
        if i>=4:
            assert urlsplit(f'selection{i}.html') in guide.links
    candidate = pages[HTML/'objects/274625582.html']
    assert {'positions','pixels','eclipse','phase','timing','survey'} <= candidate.ids
    for section in (guide,pages[HTML/'selection6.html']):
        assert urlsplit('objects/274625582.html#positions') in section.links
    pulse_checks(candidate,prov)
    joint_checks(candidate,prov)
    assert urlsplit(rec['paper']) in pages[binaries].links
    assert urlsplit(rec['paper']) not in pages[home].links
    assert urlsplit('https://github.com/HajimeKawahara/mceg') in pages[binaries].links
    assert '_images/period-mass.png' in pages[kepler].images
    assert urlsplit('selection.html') in pages[home].links
    for lang in ('en',):
        for name in ('nuts-model-tree.pdf', 'slb5-model-tree.html', 'slb6-model-tree.html'):
            asset=Path('_static/model-trees')/lang/name
            assert urlsplit(asset.as_posix()) in pages[binaries].links, asset
            assert urlsplit(asset.as_posix()) not in pages[home].links, asset
            data = (DOC/asset).read_bytes()
            if asset.suffix == '.html':
                data = english_viewer(data.decode()).encode()
            assert (HTML/asset).read_bytes() == data
            assert (STATIC/'model-trees/ja'/name).read_bytes() == data
            if asset.suffix=='.html':
                assert f'<html lang="{lang}">' in (HTML/asset).read_text(), asset
    assert prov['date']==rec['date'] and 'v'+prov['release'] in home.read_text()
    assert f'datetime="{rec["date"]}"' in home.read_text()
    css=sha(DOC/'_static/pulse.css')
    assert sha(STATIC/'pulse.css')==css
    for path,page in pages.items():
        assert any(link.path.endswith('_static/pulse.css') and link.query=='v='+css[:12]
                   for link in page.links),path
        assert any((path.parent/src).resolve()==STATIC/'gaia-tess.webp' for src in page.images),path
        for link in page.links:
            if link.scheme or link.netloc:
                assert link.scheme=='https'
                continue
            dest=(path.parent/link.path).resolve() if link.path else path
            assert dest.is_relative_to(HTML) and dest.is_file(),(path,link)
            if link.fragment and dest.suffix == '.pdf':
                # The PDF digests and page counts are pinned in the snapshot.
                key, sep, number = link.fragment.partition('=')
                name = dest.relative_to(STATIC / 'selection6').as_posix()
                assert key == 'page' and sep and number.isdecimal()
                assert 1 <= int(number) <= rec['six']['pdf_pages'][name], (path, link)
            elif link.fragment:
                assert link.fragment in pages[dest].ids,(path,link)
    objects=table('catalog.csv')
    assert len(objects)==len({r['tic_id'] for r in objects})==len(rec["objects"])
    assert len({r['gaia_dr4_source_id'] for r in objects})==len(rec["objects"])
    assert len(list((HTML/'objects').glob('*.html')))==len(rec["objects"])+1
    combined = table('catalog-all.csv')
    assert len(combined) == len({r['gaia_dr4_source_id'] for r in combined}) == 1994
    assert all(r['tic_id'] for r in combined)
    current = {r['gaia_dr4_source_id']:r for r in combined if '6' in r['selection'].split(',')}
    assert set(current)=={r['gaia_dr4_source_id'] for r in table('selection6/listed.csv')}
    assert Counter(r['category'] for r in current.values())=={'FP':95,'SLC':3}
    assert {r['gaia_dr4_source_id'] for r in combined if r['selection']!='6'}=={
        r['gaia_dr4_source_id'] for r in objects}
    assert {r['tic_id'] for r in combined if r['category']=='SLC'}=={'52869343','63082902','274625582'}
    assert {HTML/urlsplit(r['page']).path for r in combined} <= pages.keys()
    print('Verified 1,994 distinct catalog rows and three SLCs.')
    assert [r['category'] for r in objects]==['SLB']*2+['SLC']*2+['Hold']*2+['Variable']*20+['FP']*(len(objects)-26)
    assert 'value="SLC"' in home.read_text()
    index={r['tic_id']:r for r in rec['objects']}
    events=[]
    expected={'WD':1,'WD hypothesis':1,'NS-mass hypothesis':2,'BH-mass hypothesis':2,'Matched SB1 and astrometry':3,'SB1 without an astrometric orbit':4}
    expected.update({'Faint extension / '+s:5 for s in ('WD','Massive companion','Matched SB1 and astrometry')})
    for row in objects:
        t=row['tic_id']
        obj=index[t]
        path=HTML/row['page']
        assert path in pages and row['gaia_dr4_source_id'] in path.read_text()
        assert obj['selection']==expected[obj['search_hypothesis']]
        for key,v in obj.items():
            if key in ('centroids','events','display_sha256','display_file'):
                continue
            assert row[key]==('' if v is None else str(v)),(key,v)
        assert sha(display_file(raw,obj))==obj['display_sha256']
        with np.load(display_file(raw,obj),allow_pickle=False) as d:
            assert d['field'].shape==(320,320)
            assert d['fold'][:,2].sum()==obj['phase_samples']
            assert len(d['fold'])<=220
            for n,loc in enumerate(obj['centroids']):
                if 'excluded' in loc:continue
                assert d[f'mock{n}'].shape==(loc['mocks'],2)
            if obj['category']=='SLB':
                assert urlsplit(row['page']) in pages[binaries].links
                for suffix in ('points', 'points-compact'):
                    assert f"_static/plots/{row['tic_id']}-{suffix}.png" in pages[binaries].images
                assert urlsplit('../slb56.html') in pages[path].links
                assert len(d['al'])==obj['al_n'] and len(d['rv'])==obj['rv_n']
            if obj['category']=='FP':
                assert len(obj['events'])==obj['count']
            if obj['selection']==5:
                assert urlsplit('../selection5.html') in pages[path].links
                if obj['category']=='SLC':
                    check_candidate(obj,d,pages[path],rec)
                if 'rv_n' in obj:
                    assert len(d['rv'])==obj['rv_n'] and (d['rv'][:,2]>0).all() and np.isfinite(d['rv']).all()
                    assert f"../_static/plots/{t}-rv.png" in pages[path].images
            if obj['selection']==4 and obj['category'] in ('Hold','Variable'):
                assert len(d['rv'])==int(row['rv_n']) and np.isfinite(d['rv']).all()
                assert (d['rv'][:,2]>0).all()
                assert f"../_static/plots/{t}-rv.png" in pages[path].images
                if obj['category']=='Hold':
                    assert t=='165313195' and not obj['events'] and len(d['rv'])==55
                    assert d['aperture_test'].shape==(3,4,4)
                    assert f"../_static/plots/{t}-apertures.png" in pages[path].images
            for n,e in enumerate(obj['events']):
                assert e['selection']==row['selection']
                events.append(e)
                assert e['review_id'] in pages[path].ids
                if e['pattern']=='MOVE':
                    assert d['frames'+str(n)].shape==((19 if e['review_id']=='S4-0978' else 9),9,9)
                    assert any(x.endswith(e['review_id']+'-track.png') for x in pages[path].images)
                    if e.get('motion_id') or obj['selection']==5:
                        frames=d['frames'+str(n)]
                        endpoints=[]
                        for label in ('first','last'):
                            j=int(e['track_'+label+'_frame'])-1
                            y,x=np.unravel_index(np.nanargmax(frames[j]),(9,9))
                            assert x==int(e['track_'+label+'_x']) and y==int(e['track_'+label+'_y'])
                            endpoints.append([x,y])
                        length=np.linalg.norm(np.subtract(*endpoints))
                        assert abs(length-float(e['track_span_pix']))<.0051 and length>=3.5
    moves=table('moving-sources.csv')
    counts=rec['motion_counts']
    check_five(rec,objects,events,pages)
    check_six(rec, objects, pages, prov)
    previous=[e for e in events if e['selection']!='5']
    assert len(previous)==219+len(moves) and len(moves)==sum(counts['added'])
    review={r['event_id']:r for r in csv.DictReader(REVIEW.open())}
    assert set(r['event_id'] for r in moves)=={k for k,v in review.items() if v['decision']=='MOVE'}
    assert len(review)==sum(counts['nominated'])
    assert all(r['motion_origin'] in ('new classification','prior MOVE') and r['pattern']=='MOVE' for r in moves)
    assert Counter(r['selection'] for r in moves)==Counter(dict(zip('1234',counts['added'])))
    assert Counter(r['selection'] for r in moves if r['motion_origin']=='new classification')==Counter(dict(zip('1234',counts['new_move'])))
    assert all(r['motion_id']==review[r['event_id']]['motion_id'] and r['evidence'] for r in moves)
    assert len({r['motion_id'] for r in moves})==len(moves)
    assert len({r['event_id'] for r in events})==len(events)
    flat=table('events.csv')
    assert len(flat)==len(events)
    for item,out in zip(events,flat,strict=True):
        assert all(item.get(k,'')==v for k,v in out.items()),item['event_id']
    assert Counter(x['selection'] for x in events)==dict(zip('12345',rec['selection_counts']['fp_events_listed']))
    assert Counter(x['pattern'] for x in previous)['MOVE']==119+len(moves)
    assert sum(counts['triggers'])==41720 and sum(counts['shape'])==10934
    assert all(a+b==n for a,b,n in zip(counts['old_move'],counts['new_move'],counts['added']))
    example=index['17592832']
    assert example['gaia_dr4_source_id']=='667904492982561792'
    assert {e['sector']:e['track_span_pix'] for e in example['events']}=={'44':'8.0','72':'8.25'}
    assert len(table('centroids.csv'))==sum(len(r['centroids']) for r in index.values())
    members=table('sector105.csv')
    assert Counter(x['camera'] for x in members)=={'1':24,'2':8,'3':4,'4':5}
    assert {r['tic_id'] for r in members}=={r['tic_id'] for r in rec['shared_events']}
    assert '220019008' not in {r['tic_id'] for r in members}
    assert sum(r['selection']=='4' for r in members)==10
    broader=table('selection4-fp.csv')
    by_key={r['event_id']:r for r in broader}
    assert len(broader)==len(by_key)
    original={r['event_id']:r for r in csv.DictReader(PRIOR_FP.open())}
    assert len(original)==289 and len({r['tic_id'] for r in original.values()})==261
    assert all(by_key[k]==r for k,r in original.items())
    assert all(r['pattern'] and r['evidence'].strip() for r in broader)
    illustrated={r['event_id']:r for r in events if r['selection']=='4'}
    old={k:r for k,r in illustrated.items() if not r.get('motion_id')}
    assert len(old)==96 and len({r['tic_id'] for r in old.values()})==94
    assert old.keys()=={k for k,r in original.items() if r['native_pass']=='True'}
    assert Counter(r['pattern'] for r in old.values())==dict(MOVE=41,COMMON=12,SKY=16,REDUCTION=3,OFF=11,SHIFT=13)
    assert by_key.keys()==original.keys() | illustrated.keys()
    for k,e in illustrated.items():
        r=by_key[k]
        assert all(e[v]==r[v] for v in ('tic_id','sector','review_id','pattern'))
        assert abs(float(e['center_btjd'])-float(r['center_btjd']))<1.e-6
        assert e['gaia_dr4_source_id']==r['source_id']
        if k not in original or k in old:
            assert r['evidence']==e['evidence']
    print(f'Verified {len(objects)} targets, {len(events)} FP events, {len(moves)} additional tracks and 41 Sector 105 targets.')
    print(f'Verified {len(broader)} Selection 4 FP explanations, 10 heartbeat candidates and one hold.')
    print('Verified the SLB5 and SLB6 page, paper link, MCEG link and three English model resources.')
    print('Internal references checked',sum(len(p.links) for p in pages.values()))


if __name__=='__main__':
    check()
