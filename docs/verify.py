"""Check the offline catalog against the frozen MCEG records."""
import csv
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

DOC = Path(__file__).resolve().parent
ROOT = DOC.parent
HTML = DOC/'_build/html'
STATIC = HTML/'_static'
RECORD = ROOT/'mceg/evidence/20261213/pulse_catalog.json'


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


def check():
    rec=json.loads(RECORD.read_text())
    raw=ROOT/rec['display_directory']
    prov=json.loads((STATIC/'provenance.json').read_text())
    assert prov['record_sha256']==sha(RECORD)
    assert all(sha(STATIC/name)==h for name,h in prov['outputs'].items())
    assert sha(raw/'sector105.npz')==rec['sector105_sha256']
    pages={f:Page(f) for f in HTML.rglob('*.html') if '_static' not in f.parts}
    home=HTML/'index.html'
    binaries=HTML/'slb56.html'
    kepler=HTML/'kepler.html'
    for topic in ('slb56.html', 'kepler.html', 'sector105.html'):
        assert urlsplit(topic) in pages[home].links, topic
    assert urlsplit(rec['paper']) in pages[binaries].links
    assert urlsplit(rec['paper']) not in pages[home].links
    assert urlsplit('https://github.com/HajimeKawahara/mceg') in pages[binaries].links
    assert '_images/period-mass.png' in pages[kepler].images
    assert urlsplit('selection.html') in pages[home].links
    for lang in ('en', 'ja'):
        for name in ('nuts-model-tree.pdf', 'slb5-model-tree.html', 'slb6-model-tree.html'):
            asset=Path('_static/model-trees')/lang/name
            assert urlsplit(asset.as_posix()) in pages[binaries].links, asset
            assert urlsplit(asset.as_posix()) not in pages[home].links, asset
            assert sha(HTML/asset)==sha(DOC/asset), asset
            if asset.suffix=='.html':
                assert f'<html lang="{lang}">' in (HTML/asset).read_text(), asset
    assert prov['date']==rec['date'] and 'v'+prov['release'] in home.read_text()
    assert f'datetime="{rec["date"]}"' in home.read_text()
    for path,page in pages.items():
        assert any((path.parent/src).resolve()==STATIC/'gaia-tess.webp' for src in page.images),path
        for link in page.links:
            if link.scheme or link.netloc:
                assert link.scheme=='https'
                continue
            dest=(path.parent/link.path).resolve() if link.path else path
            assert dest.is_relative_to(HTML) and dest.is_file(),(path,link)
            if link.fragment:
                assert link.fragment in pages[dest].ids,(path,link)
    objects=table('catalog.csv')
    assert len(objects)==len({r['tic_id'] for r in objects})==124
    assert len({r['gaia_dr4_source_id'] for r in objects})==124
    assert len(list((HTML/'objects').glob('*.html')))==124
    assert [r['category'] for r in objects]==['SLB']*2+['Variable']*4+['FP']*118
    index={r['tic_id']:r for r in rec['objects']}
    events=[]
    expected={'WD':1,'WD hypothesis':1,'NS-mass hypothesis':2,'BH-mass hypothesis':2,'Matched SB1 and astrometry':3}
    for row in objects:
        t=row['tic_id']
        obj=index[t]
        path=HTML/row['page']
        assert path in pages and row['gaia_dr4_source_id'] in path.read_text()
        assert obj['selection']==expected[obj['search_hypothesis']]
        for key,v in obj.items():
            if key in ('centroids','events','display_sha256'):
                continue
            assert row[key]==('' if v is None else str(v)),(key,v)
        assert sha(raw/(t+'.npz'))==obj['display_sha256']
        with np.load(raw/(t+'.npz'),allow_pickle=False) as d:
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
            for n,e in enumerate(obj['events']):
                assert e['selection']==row['selection']
                events.append(e)
                assert e['review_id'] in pages[path].ids
                if e['pattern']=='MOVE':
                    assert d['frames'+str(n)].shape==(9,9,9)
                    assert any(x.endswith(e['review_id']+'-track.png') for x in pages[path].images)
    assert events==table('events.csv') and len(events)==123
    assert Counter(x['selection'] for x in objects)=={'1':115,'2':6,'3':3}
    assert Counter(x['selection'] for x in events)==dict(zip('123',rec['selection_counts']['fp_events_listed']))
    assert Counter(x['pattern'] for x in events)['MOVE']==78
    assert len(table('centroids.csv'))==sum(len(r['centroids']) for r in index.values())
    assert Counter(x['camera'] for x in table('sector105.csv'))=={'1':19,'2':3,'3':4,'4':5}
    print('Verified 124 targets, 123 FP events, 78 image sequences and 31 Sector 105 targets.')
    print('Verified the SLB5 and SLB6 page, paper link, MCEG link and six bilingual model resources.')
    print('Internal references checked',sum(len(p.links) for p in pages.values()))


if __name__=='__main__':
    check()
