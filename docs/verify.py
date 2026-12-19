"""Check the offline catalog against the frozen MCEG records."""
import csv
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from snapshot import FP_REVIEW, MOTION, PRIOR_FP, RECORD, REVIEW, display_file, load_catalog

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
    for topic in ('slb56.html', 'motion.html', 'kepler.html', 'selection4.html', 'sector105.html'):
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
    assert len(objects)==len({r['tic_id'] for r in objects})==len(rec["objects"])
    assert len({r['gaia_dr4_source_id'] for r in objects})==len(rec["objects"])
    assert len(list((HTML/'objects').glob('*.html')))==len(rec["objects"])
    assert [r['category'] for r in objects]==['SLB']*2+['Hold']+['Variable']*14+['FP']*(len(objects)-17)
    index={r['tic_id']:r for r in rec['objects']}
    events=[]
    expected={'WD':1,'WD hypothesis':1,'NS-mass hypothesis':2,'BH-mass hypothesis':2,'Matched SB1 and astrometry':3,'SB1 without an astrometric orbit':4}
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
                    if e.get('motion_id'):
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
    assert len(events)==219+len(moves) and len(moves)==sum(counts['added'])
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
    assert Counter(x['selection'] for x in events)==dict(zip('1234',rec['selection_counts']['fp_events_listed']))
    assert Counter(x['pattern'] for x in events)['MOVE']==119+len(moves)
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
    print('Verified the SLB5 and SLB6 page, paper link, MCEG link and six bilingual model resources.')
    print('Internal references checked',sum(len(p.links) for p in pages.values()))


if __name__=='__main__':
    check()
