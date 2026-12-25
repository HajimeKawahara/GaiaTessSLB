"""Check Gaia photometry at clocks tested after the initial search.

Use both signs, without changing the physical flux of any measurement.
Keep identical periods, epochs and widths as a single test and point all
relevant selections to that clock. The transit samples are shared between
tests, potentially even at different clocks. A non-detection in a single
Gaia transit does not establish the absence of a photometric pulse.
"""
import argparse
from collections import Counter,defaultdict

from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from .catalog import write
from .census import source
from .gaia_light import BANDS,measure


def clocks(preview,pins,pulse=False):
    steps=(('arc_scan','arc_clocks.csv'),('rank_frames','rank_clocks.csv'),
           ('predict_epochs','gaia_predictions.csv.gz'),('anchor_clocks','anchor_clocks.csv'),
           ('stack_red','stack_red_summary.csv.gz'),('lens_search','lens_fits.csv.gz'),
           ('lead_dynamics','lead_orbits.csv'))
    if pulse:
        steps=(('pulse_panel','pulse_panel.csv'),('wd_scan','wd_scan_winners.csv.gz'),
               ('wd_epochs','wd_predictions.csv.gz'),('wd_native','wd_native_fits.csv.gz'))
    for name,filename in steps:
        path=(OUT/'smoke'/name if preview and name!='stack_red' else CAT)/filename
        for q in source(path,pins):
            sid=q['source_id']
            if name in ('predict_epochs','wd_epochs'):
                if q['velocity_mask']!='valid' or q['geometry']!='central' or q['eligible']!='True':
                    continue
                key=q['prediction']
                label=q['node']
                width=q['central_width_days']
                sign=''
            elif name=='lead_dynamics':
                key=q['model_id']
                label=q['clock']
                width=q['width']
                sign=-1 if label=='dense_dip' else 1
            else:
                key=q['test_id']
                label=q.get('label') or q.get('rule') or q.get('node') or ''
                width=q['duration_days']
                sign=int(q['sign'])
            p,t,w=map(float,(q['period_days'],q['center_btjd'],width))
            assert 0.<w<p
            yield dict(source_id=sid,tic_id=q['tic_id'],origin=name,key=key,sign=sign,label=label,
                       period_days=p,center_btjd=t,width_days=w)


def run(preview,smoke,pulse=False):
    archive='extra_light' if pulse else 'gaia_light'
    stage='pulse_light' if pulse else 'gaia_windows'
    prefix='pulse_light_' if pulse else 'gaia_extra_'
    assert smoke or not preview
    pins={}
    src=OUT/'smoke'/archive if preview else CAT
    targets={q['source_id']:q for q in source(src/(archive+'_targets.csv.gz'),pins)}
    events={}
    links=[]
    for row in clocks(preview,pins,pulse):
        sid=row['source_id']
        if preview and sid not in targets:
            continue
        assert row['tic_id']==targets[sid]['tic_id']
        index=(sid,row['period_days'],row['center_btjd'],row['width_days'])
        if index not in events:
            value={k:row[k] for k in ('source_id','tic_id','period_days','center_btjd','width_days')}
            value.update(clock=('pulse.' if pulse else 'extra.')+str(len(events)),new_source=targets[sid]['new_source'],
                         no_nss_solution=targets[sid]['no_nss_solution'])
            events[index]=value
        links.append(dict(row,clock=events[index]['clock']))
    assert len(links)==len({(r['origin'],r['source_id'],r['key']) for r in links})
    stars={s for s,p,t,w in events}
    samples=defaultdict(list)
    for r in source(src/(archive+'_samples.csv.gz'),pins):
        if r['source_id'] in stars:
            for f in ('use','strict'):
                assert r[f] in ('True','False')
                r[f]=r[f]=='True'
            samples[r['source_id']].append(r)
    tests=[]
    windows=[]
    for event in events.values():
        for b in BANDS:
            for mask in ('use','strict'):
                result,win=measure(event,b,samples[event['source_id']],mask)
                tests.append(result)
                windows+=win
    root=(OUT/'smoke' if smoke else OUT)/stage
    root.mkdir(exist_ok=True,parents=True)
    stats=dict(stars=len(stars),clocks=len(events),origins=Counter(r['origin'] for r in links),
               links=len(links),tests=len(tests),windows=len(windows),samples=sum(map(len,samples.values())),
               seen=Counter(r['band'] for r in tests if r['mask']=='use' and r['inside']),
               repeated=Counter(r['band'] for r in tests if r['mask']=='use' and r['visits']>=2))
    files={}
    for tag,records in [('links',links),('tests',tests),('windows',windows)]:
        path=(root if smoke else CAT)/(prefix+tag+'.csv.gz')
        write(path,clean(records))
        files[path.name]=sha(path)
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--pulse',action='store_true')
    run(**vars(cli.parse_args()))
