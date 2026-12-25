"""Collect Gaia DR4 epoch photometry for the 125 unobserved no-NSS stars.

The input list uses lack of TESS coverage only. Recheck flags before
querying DataLink. No light curve from TESS enters these measurements.
Flagged Gaia observations stay in the archive table.
"""
import argparse
from collections import Counter
from unittest.mock import patch

from scripts.search.selection3_review import clean
from . import CAT,OUT,dump,sha
from . import flags,gaia_light as light
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'gap_light'
AREA=STORE/'bundles'


def panel(pins,fetch):
    rows=[r for r in source(CAT/'without_nss.csv',pins) if not int(r['total_sectors'])]
    assert Counter(r['no_data'] for r in rows)==dict(no_sector=72,no_usable_photometry=53)
    ids=[r['source_id'] for r in rows]
    assert len(set(ids))==125
    for group in ['gaia_light','extra_light','coverage_light']:
        assert set(ids).isdisjoint(v['source_id'] for v in source(CAT/(group+'_targets.csv.gz'),pins))
    file=STORE/'flags.csv'
    if fetch:
        AREA.mkdir(exist_ok=True,parents=True)
    else:
        assert file.is_file() and file.with_suffix('.json').is_file()
    with patch.multiple(flags,QUERY=light.QUERY,FOLDER=STORE):
        lookup={q['source_id']:q for q in flags.collect(('flags',ids))}
    pin(pins,file)
    pin(pins,file.with_suffix('.json'))
    keys='source_id tic_id sample g_mag no_nss_solution flag_bits no_data period_days duration_days'.split()
    data=[]
    for r in rows:
        v=lookup[r['source_id']]
        assert r['new_source']==r['no_nss_solution']=='True'
        assert r['primary_scale']=='FLAME'
        assert r['non_single_star']==v['non_single_star']
        assert r['epoch_rv_flag'].lower()==v['has_epoch_rv'].lower()
        assert v['has_epoch_photometry'].lower() in ('true','false')
        data.append(dict({k:r[k] for k in keys},**{k:v[k] for k in ['has_epoch_photometry','has_epoch_rv']}))
    return data


def run(fetch,check,smoke):
    pins={}
    stars=panel(pins,fetch or check)
    with patch.multiple(light,STORE=STORE,AREA=AREA,requested=lambda *_:stars):
        if fetch or check:
            return light.acquire(fetch,None,12,4)
        raw={s:(data,bundle) for s,data,bundle in light.bundles(pins)}
    assert set(raw)=={v['source_id'] for v in stars if v['has_epoch_photometry'].lower()=='true'}
    results=[]
    samples=[]
    for r in stars:
        sid=r['source_id']
        data,bundle=raw.get(sid,([],''))
        assert bool(data)==(sid in raw)
        group=light.samples(sid,r['tic_id'],data)
        q=dict(r,bundle=bundle,transits=len(data),samples=len(group))
        for band in light.BANDS:
            for mask in ['use','strict']:
                q[band+'_'+mask]=sum(v['band']==band and v[mask] for v in group)
        results.append(q)
        samples.extend(group)
    dest=(OUT/'smoke' if smoke else OUT)/'gap_light'
    dest.mkdir(exist_ok=True,parents=True)
    files={}
    for key,values in [('targets',results),('samples',samples)]:
        name='gap_light_'+key+'.csv.gz'
        path=(dest if smoke else CAT)/name
        write(path,clean(values))
        files[name]=sha(path)
    summary=dict(stars=len(stars),acquired=len(raw),transits=sum(r['transits'] for r in results),
                 samples=len(samples),strict=sum(r['g_strict']>0 for r in results))
    dump(dest/'checks.json',dict(summary=summary,inputs=pins,files=files))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    for name in ['check','fetch','smoke']:
        group.add_argument('--'+name,action='store_true')
    run(**vars(cli.parse_args()))
