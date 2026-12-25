"""Supply missing Gaia DR4 FoV photometry on the two coverage-selected panels.

Reuse the initial and additional archives first. Retrieve only sources
belonging to neither, including the gravity-only tests lacking FLAME.
Write new observations once. Keep a separate manifest for all source
joins to each precursor. Flag availability precedes any timing test.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import flags,gaia_light as light,extra_light,opportunity_input,gravity_grid
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'coverage_light'
AREA=STORE/'bundles'
PREFIXES=('gaia_light','extra_light','coverage_light')


def requested(pins,fetch=False):
    primary={r['source_id']:r for r in source(CAT/'gaia_light_targets.csv.gz',pins)}
    secondary=extra_light.requested(pins)
    stars={}
    for label,group in [('opportunity',opportunity_input.subset(pins)),('gravity',gravity_grid.sample(pins))]:
        for q in group:
            sid=q['source_id']
            if sid in stars:
                assert q['control_tic'] and stars[sid]['control_tic']==q['control_tic']
                stars[sid]['cohort']='control'
                continue
            fields=('source_id','tic_id','control_tic','new_source','no_nss_solution','epoch_rv_flag','non_single_star')
            route=PREFIXES[0] if sid in primary else PREFIXES[1] if sid in secondary else PREFIXES[2]
            stars[sid]=dict({k:q[k] for k in fields},route=route,cohort=label)
    assert len(stars)==659 and sum(bool(r['control_tic']) for r in stars.values())==4
    ids=[sid for sid,r in stars.items() if r['route']==PREFIXES[2]]
    assert len(ids)==392
    f=STORE/'flags.csv'
    if fetch:
        AREA.mkdir(exist_ok=True,parents=True)
    else:
        assert f.is_file() and f.with_suffix('.json').is_file()
    with patch.multiple(flags,QUERY=light.QUERY,FOLDER=STORE):
        additional={v['source_id']:v for v in flags.collect(('flags',ids))}
    pin(pins,f)
    pin(pins,f.with_suffix('.json'))
    assert additional.keys()==set(ids)
    for sid,q in stars.items():
        if sid in additional:
            v=additional[sid]
            assert v['non_single_star']==q['non_single_star']
            assert v['has_epoch_rv'].lower()==q['epoch_rv_flag'].lower()
        else:
            v=primary[sid] if sid in primary else secondary[sid]
            assert q['tic_id']==v['tic_id']
        for key in ('has_epoch_photometry','has_epoch_rvs','has_rvs'):
            q[key]=v[key]
        assert q['has_epoch_photometry'].lower() in ('false','true')
    return stars


def retrieve(fetch,limit):
    all_stars=requested({},True)
    new=[v for v in all_stars.values() if v['route']==PREFIXES[2]]
    print('Coverage',len(all_stars),'new',len(new),'flags',
          Counter((r['has_epoch_photometry'],r['has_epoch_rvs']) for r in new),flush=True)
    if fetch:
        with patch.multiple(light,STORE=STORE,AREA=AREA,requested=lambda *_:new):
            light.acquire(True,limit,12,4)


def run(smoke,preview):
    assert smoke or not preview
    pins={}
    stars=requested(pins)
    new={s:r for s,r in stars.items() if r['route']==PREFIXES[2]}
    want={s for s,r in new.items() if r['has_epoch_photometry'].lower()=='true'}
    with patch.multiple(light,STORE=STORE,AREA=AREA):
        raw={s:(data,bundle) for s,data,bundle in light.bundles(pins)}
    assert raw.keys()<=want and (preview or raw.keys()==want)
    targets=[]
    samples=[]
    for s,r in new.items():
        if s in want and s not in raw:
            continue
        data,bundle=raw.get(s,([],''))
        assert bool(data)==(s in want)
        group=light.samples(s,r['tic_id'],data)
        q=dict(r,bundle=bundle,transits=len(data),samples=len(group))
        for b in light.BANDS:
            for mask in ('use','strict'):
                q[b+'_'+mask]=sum(v['band']==b and v[mask] for v in group)
        targets.append(q)
        samples+=group
    root=(OUT/'smoke' if smoke else OUT)/PREFIXES[2]
    root.mkdir(exist_ok=True,parents=True)
    files={}
    for name,rows in [('coverage_routes',list(stars.values())),('coverage_light_targets',targets),
                      ('coverage_light_samples',samples)]:
        path=(root if smoke else CAT)/(name+'.csv.gz')
        write(path,clean(rows))
        files[path.name]=sha(path)
    stats=dict(stars=len(stars),routes=Counter(v['route'] for v in stars.values()),
               acquired=len(raw),new=len(targets),samples=len(samples),
               transits=sum(r['transits'] for r in targets),missing=len(want)-len(raw))
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    mode=cli.add_mutually_exclusive_group()
    mode.add_argument('--flags-only',action='store_true')
    mode.add_argument('--fetch',action='store_true')
    mode.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    arg=cli.parse_args()
    if arg.fetch or arg.flags_only:
        retrieve(arg.fetch,arg.limit)
    else:
        run(arg.smoke,arg.preview)
