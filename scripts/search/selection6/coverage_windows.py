"""Check the Gaia-only, image-selected and gravity trial times in Gaia DR4 photometry.

Keep the selection of a brightening or a dimming and its provenance.
Count each identical period, center and width once per Gaia source.
"""
import argparse
from collections import Counter,defaultdict
from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from .catalog import write
from .census import source
from .gaia_light import BANDS,measure
from .coverage_light import PREFIXES

STEPS={'opportunity_epochs':'opportunity_predictions',
       'opportunity_ranks':'opportunity_rank_peaks',
       'opportunity_lens':'opportunity_lens_fits',
       'opportunity_native':'opportunity_native_fits',
       'gravity_grid':'gravity_winners'}


def read_at(stage,preview):
    return OUT/'smoke'/stage if preview and stage!='gaia_light' else CAT


def samples(preview,pins):
    route={r['source_id']:r for r in source(read_at(PREFIXES[-1],preview)/'coverage_routes.csv.gz',pins)}
    assert len(route)==659
    loaded={}
    data=defaultdict(list)
    for group in PREFIXES:
        keep={s for s,q in route.items() if q['route']==group}
        assert keep and not keep&loaded.keys()
        folder=read_at(group,preview)
        for v in source(folder/(group+'_targets.csv.gz'),pins):
            sid=v['source_id']
            if sid in keep:
                q=route[sid]
                for k in ('tic_id','new_source','no_nss_solution','has_epoch_photometry'):
                    assert v[k]==q[k]
                loaded[sid]=q
        for r in source(folder/(group+'_samples.csv.gz'),pins):
            sid=r['source_id']
            if sid not in keep:
                continue
            assert sid in loaded and r['tic_id']==loaded[sid]['tic_id']
            for k in ('strict','use'):
                assert r[k] in ('True','False')
                r[k]=r[k]=='True'
            data[sid].append(r)
    assert loaded.keys()==route.keys() or preview
    assert all(bool(data[s])==(r['has_epoch_photometry'].lower()=='true') for s,r in loaded.items())
    return loaded,data


def proposals(preview,pins):
    for stage,stem in STEPS.items():
        path=read_at(stage,preview)/(stem+'.csv.gz')
        for r in source(path,pins):
            if stage=='opportunity_epochs':
                if r['velocity_mask']!='valid' or r['geometry']!='central' or r['eligible']!='True':
                    continue
                key,label,sign,width=r['prediction'],r['node'],'',r['central_width_days']
            else:
                key,label,sign,width=r['test_id'],r.get('rule') or r.get('node') or '',r['sign'],r['duration_days']
            p,t,w=map(float,(r['period_days'],r['center_btjd'],width))
            assert 0.<w<p
            yield dict(source_id=r['source_id'],tic_id=r['tic_id'],origin=stage,key=key,label=label,
                       sign=sign,period_days=p,center_btjd=t,width_days=w)


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    stars,phot=samples(preview,pins)
    clocks={}
    links=[]
    for row in proposals(preview,pins):
        sid=row['source_id']
        if preview and sid not in stars:
            continue
        s=stars[sid]
        assert row['tic_id']==s['tic_id']
        key=(sid,row['period_days'],row['center_btjd'],row['width_days'])
        if key not in clocks:
            meta={k:row[k] for k in ('source_id','tic_id','period_days','center_btjd','width_days')}
            meta.update(clock='coverage.'+str(len(clocks)),new_source=s['new_source'],
                        no_nss_solution=s['no_nss_solution'],cohort=s['cohort'],route=s['route'])
            clocks[key]=meta
        links.append(dict(row,clock=clocks[key]['clock']))
    assert len(links)==len({(r['origin'],r['source_id'],r['key']) for r in links})
    tests=[]
    windows=[]
    for event in clocks.values():
        for b in BANDS:
            for mask in ('use','strict'):
                r,win=measure(event,b,phot[event['source_id']],mask)
                tests.append(r)
                windows+=win
    root=(OUT/'smoke' if smoke else OUT)/'coverage_windows'
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,items in [('tests',tests),('links',links),('windows',windows)]:
        path=(root if smoke else CAT)/('coverage_'+name+'.csv.gz')
        write(path,clean(items))
        files[path.name]=sha(path)
    stats=dict(observed=len(stars),stars=len({v['source_id'] for v in tests}),
               clocks=len(clocks),links=len(links),origins=Counter(r['origin'] for r in links),
               tests=len(tests),windows=len(windows),seen=Counter(v['band'] for v in tests
               if v['mask']=='use' and v['inside']),repeated=Counter(v['band'] for v in tests
               if v['mask']=='use' and v['visits']>=2))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
