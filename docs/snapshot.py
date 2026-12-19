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
RECORD = EVIDENCE/'20261215/moving_sources.json'
FP_REVIEW = ROOT/'catalogs/selection4/false_positives.csv'
PRIOR_FP = FP_REVIEW.with_name('false_positives_v0.2.0.csv')
MOTION = ROOT/'catalogs/moving_sources/false_positives.csv'
REVIEW = MOTION.with_name('review.csv')
RELEASE = '0.3.0'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def display_file(base,obj):
    return base/obj.get('display_file',obj['tic_id']+'.npz')


def load_catalog():
    base = json.loads(BASE.read_text())
    new = json.loads(FOUR.read_text())
    extra = json.loads(RECORD.read_text())
    assert new['selection']==4 and new['status']=='Catalog v0.2.0'
    assert extra['status']=='Catalog v'+RELEASE
    for record in (new,extra):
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
    return base
