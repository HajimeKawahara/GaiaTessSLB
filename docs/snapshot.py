"""Read the dated site snapshots. All plots and pages build from these local inputs."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT/'mceg/evidence'
BASE = EVIDENCE/'20261213/pulse_catalog.json'
FOUR = EVIDENCE/'20261215/pulse_catalog.json'
MOTION_RECORD = EVIDENCE/'20261215/moving_sources.json'
FIVE_RECORD = EVIDENCE/'20261220/pulse_catalog.json'
PERIODIC = EVIDENCE/'20261220/selection5_periodic_review.json'
NOTES = EVIDENCE/'20261220/selection5_slc_notes.json'
RECORD = EVIDENCE/'20261225/pulse_catalog.json'
SIX = ROOT/'catalogs/selection6'
FIVE = ROOT/'catalogs/selection5'
FP_REVIEW = ROOT/'catalogs/selection4/false_positives.csv'
PRIOR_FP = FP_REVIEW.with_name('false_positives_v0.2.0.csv')
MOTION = ROOT/'catalogs/moving_sources/false_positives.csv'
REVIEW = MOTION.with_name('review.csv')
RELEASE = '0.5.0'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def display_file(base,obj):
    return base/obj.get('display_file',obj['tic_id']+'.npz')


def load_catalog():
    base = json.loads(BASE.read_text())
    new = json.loads(FOUR.read_text())
    extra = json.loads(MOTION_RECORD.read_text())
    five = json.loads(FIVE_RECORD.read_text())
    periodic = json.loads(PERIODIC.read_text())
    notes = json.loads(NOTES.read_text())
    six = json.loads(RECORD.read_text())
    assert new['selection']==4 and new['status']=='Catalog v0.2.0'
    assert extra['status']=='Catalog v0.3.0'
    assert five['selection']==5 and five['status']=='Catalog v0.4.0'
    assert periodic['selection']==5 and periodic['status']=='Catalog v0.4.1'
    assert notes['selection']==5 and notes['status']=='Catalog v0.4.2'
    assert six['selection']==6 and six['status']=='Catalog v'+RELEASE
    assert six['parents'][NOTES.relative_to(EVIDENCE).as_posix()]==digest(NOTES)
    assert notes['parents'][PERIODIC.relative_to(EVIDENCE).as_posix()]==digest(PERIODIC)
    assert periodic['parents'][FIVE_RECORD.relative_to(EVIDENCE).as_posix()]==digest(FIVE_RECORD)
    # The English notes update the citations in three files pinned by v0.4.0.
    # Verify the exact earlier digests before substituting the new versions.
    replaced=notes['replaced_parent_sha256']
    assert replaced.keys()==five['parents'].keys() & notes['parents'].keys()
    for path,old in replaced.items():
        assert five['parents'][path]==old and notes['parents'][path]!=old
        five['parents'][path]=notes['parents'][path]
    for record in (new,extra,five,periodic,notes,six):
        for path,h in record['parents'].items():
            assert digest(EVIDENCE/path)==h, path
        base['parents'].update(record['parents'])
    assert new['fp_review_sha256']==digest(PRIOR_FP)
    assert extra['fp_review_sha256']==digest(FP_REVIEW)
    assert extra['motion_sha256']==digest(MOTION) and extra['decisions_sha256']==digest(REVIEW)
    base.update(date=extra['date'],status=extra['status'],scope=extra['scope'],motion_counts=extra['counts'])
    base['objects'].extend(new['objects'])
    catalog={o['tic_id']:o for o in base['objects']}
    assert len(catalog)==len(base['objects'])==229
    for o in extra['objects']:
        tic=o['tic_id']
        assert o['category']=='FP'
        if tic in catalog:
            old=catalog[tic]
            assert old['category']=='FP' and old['gaia_dr4_source_id']==o['gaia_dr4_source_id']
            assert old['events']==o['events'][:len(old['events'])]
        catalog[tic]=o
    base['objects']=list(catalog.values())
    events=[e for o in catalog.values() for e in o['events']]
    assert len(events)==len({e['event_id'] for e in events})==len({e['review_id'] for e in events})
    with MOTION.open() as f:
        moves=list(csv.DictReader(f))
    assert len(events)==219+len(moves)
    assert sorted(moves,key=lambda e:e['event_id'])==sorted(
        (e for e in events if e.get('motion_id')),key=lambda e:e['event_id'])
    for key,n in new['selection_counts'].items():
        base['selection_counts'][key].append(n)
    counts=Counter(int(e['selection']) for e in events)
    base['selection_counts']['fp_events_listed']=[counts[j] for j in range(1,5)]
    base['sector105'].extend(new['sector105'])
    base['sector105_arrays'] = {'sector105.npz':base['sector105_sha256'],
                                'sector105-s4.npz':new['sector105_sha256']}
    members = {r['tic_id'] for r in base['sector105'] if r['member']}
    selected = [e for e in events if e['sector']=='105' and e['pattern']=='COMMON'
                and abs(float(e['center_btjd'])-4231.42)<.1]
    assert len(members)==len(selected) and members=={e['tic_id'] for e in selected}
    base['shared_events'] = sorted(selected,key=lambda r:(r['camera'],r['ccd'],int(r['tic_id'])))
    review=json.loads(NOTES.with_name('selection5_review.json').read_text())
    for name,h in five['ledgers'].items():
        assert digest(FIVE/name)==h==review['sha256']['catalogs/selection5/'+name], name
    assert digest(FIVE/'review.pdf')==five['atlas_sha256']==review['sha256']['catalogs/selection5/review.pdf']
    additions=five['objects']
    assert all(o['selection']==5 and o['tic_id'] not in catalog for o in additions)
    assert {o['tic_id']:o['gaia_dr4_source_id'] for o in additions if o['category']=='SLC'}==review['candidates']
    assert {t:s['source_id'] for t,s in notes['systems'].items()}==review['candidates']
    credit=notes['first_identification']
    for obj in additions:
        if obj['category']!='SLC':
            continue
        tic=obj['tic_id']
        system=notes['systems'][tic]
        assert system['note']==f'20261220/tic{tic}/tic{tic}_en.pdf' and system['note'] in notes['parents']
        for figure in system['figures'].values():
            assert figure['source'] in notes['parents']
            assert digest(ROOT/'docs/_static/slc'/figure['file'])==figure['sha256']
        obj.update(skydex_candidate=system['candidate'],skydex_post=credit['post'],
                   identification_doi=credit['doi'],evidence=system['summary'])
    base['objects'].extend(additions)
    for k in ('tic_id','gaia_dr4_source_id'):
        assert len({o[k] for o in base['objects']})==len(base['objects'])
    counts=base['selection_counts']
    counts['sources'].append(review['search']['targets'])
    counts['usable'].append(review['reconciliation']['totals']['with_photometry'])
    counts['single_triggers_reviewed'].append(review['singles'])
    counts['fp_events_listed'].append(sum(len(o['events']) for o in additions))
    assert periodic['previous']==review['periodic'] and periodic['candidates']==review['candidates']
    assert periodic['primary']==review['coverage']['periodic']==684
    assert periodic['additional']+sum(periodic['previous'].values())==periodic['primary']
    assert periodic['review_complete'] and not periodic['new_candidates'] and periodic['singles_added']==0
    for name,h in periodic['outputs'].items():
        assert digest(FIVE/'periodic_review'/name)==h, name
    base.update(date=six['date'],status=six['status'],scope=six['scope'],five=review,six=six,
                ledgers=five['ledgers'],periodic_review=periodic,slc_notes=notes)
    return base
