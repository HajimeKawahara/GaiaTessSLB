"""Test nearby catalog periods in the 1080 fields with Gaia epoch predictions.

Query DR4 by exact id. Reuse the complete saved left joins for the main
survey and original signed-image fields. The 90 arcsec radius includes
sources several TESS pixels from the target. A period agreement alone
does not say which source varied.
"""
import argparse
import csv
from collections import Counter,defaultdict
from unittest.mock import patch

from . import CAT,OUT,sha,dump,direct_fields,period_tables as pt,archive_periods as service
from .catalog import write
from .census import source

AREA=OUT/'wider_periods'
RADII=(42.,70.,90.)


def targets(pins):
    candidates={r['source_id'] for r in source(CAT/'gaia_predictions.csv.gz',pins)}
    stars={v['source_id']:v for v in source(CAT/'census.csv.gz',pins)}
    assert len(candidates)==1080
    first=sorted(stars,key=int)
    extra=sorted({q['member'] for q in pt.neighbors(pins)}-stars.keys(),key=int)
    assert len(first)==74620 and len(extra)==68503
    fixed=set(first)|set(extra)
    added={}
    rows=[]
    for sid in sorted(candidates,key=int):
        star=stars[sid]
        field=direct_fields.read(star,pins)
        for item in field:
            oid=item['source_id']
            sep=float(item['separation_deg'])*3600.
            if sep>RADII[-1]:
                continue
            rows.append(dict(source_id=sid,tic_id=star['tic_id'],sample=star['sample'],
                         no_nss_solution=star['no_nss_solution'],new_source=star['new_source'],
                         member=oid,g=item['phot_g_mean_mag'],rp=item['phot_rp_mean_mag'],
                         separation_arcsec=sep,field_radius=RADII[-1],previous_query=oid in fixed))
            if oid not in fixed:
                added[oid]=min(sep,added.get(oid,sep))
    batches={}
    for r in RADII:
        ids=sorted([k for k,d in added.items() if d<=r],key=int)
        for k in ids:
            del added[k]
        batches[int(r)]=ids
    assert not added
    print('Regions',len(candidates),'rows',len(rows),'extra',{k:len(v) for k,v in batches.items()},flush=True)
    return {s:stars[s] for s in candidates},rows,first,extra,batches


def get_more(batches,fetch,pins):
    with patch.object(service,'STORE',AREA/'queries'):
        data={}
        for limit,ids in batches.items():
            data.update(service.collect(ids,'annulus_'+str(limit),pins,fetch))
        return data


def run(fetch,check,smoke):
    pins={}
    stars,nearby,base,fields,batches=targets(pins)
    if check:
        return
    extra=get_more(batches,fetch,pins)
    if fetch:
        print('New members',len(extra),'with period',sum(bool(pt.ephemerides(v)) for v in extra.values()))
        return
    data=dict(extra)
    for ids,key in [(base,'primary'),(fields,'original')]:
        data.update(service.collect(ids,key,pins))
    assert len(data)==len(base)+len(fields)+len(extra)
    dest=(OUT/'smoke' if smoke else OUT)/'wider_periods'
    dest.mkdir(parents=True,exist_ok=True)
    counts={}
    periods=[]
    near=[]
    for r in nearby:
        sid,oid=r['source_id'],r['member']
        if sid not in counts:
            counts[sid]=dict(source_id=sid,tic_id=r['tic_id'],no_nss_solution=r['no_nss_solution'],
                  new_source=r['new_source'],members=0,extra=0,with_period=0,coincidences=0,
                  near42=0,inner_matches=0,periods=0)
        stat=counts[sid]
        stat['members']+=1
        stat['extra']+=int(not r['previous_query'])
        items=list(pt.possible(stars[sid],r,data[oid]))
        periods+=items
        stat['periods']+=len(items)
        if sid==oid:
            continue
        inside=r['separation_arcsec']<=RADII[0]
        stat['near42']+=inside
        stat['with_period']+=bool(items)
        hit=any(q['near'] for q in items)
        if hit:
            stat['coincidences']+=1
            stat['inner_matches']+=inside
            near.extend(q for q in items if q['near'])
    assert counts.keys()==stars.keys()
    files={}
    for key,items in [('summary.csv',list(counts.values())),('members.csv.gz',periods),('matches.csv',near)]:
        file=(dest if smoke else CAT)/('wider_'+key)
        if items:
            write(file,items)
        else:
            assert key=='matches.csv' and periods
            with file.open('w',newline='') as stream:
                csv.DictWriter(stream,fieldnames=periods[0].keys()).writeheader()
        files[file.name]=sha(file)
    stats=dict(fields=len(counts),members=len(nearby),requested=len(data),extra=len(extra),periods=len(periods),
               tables=Counter(item['catalog'] for item in periods),matches=len(near),
               affected=sum(x['coincidences']>0 for x in counts.values()),
               inner=sum(x['inner_matches']>0 for x in counts.values()),
               missing_nss=sum(x['coincidences']>0 and x['no_nss_solution']=='True' for x in counts.values()))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    for opt in ['fetch','check','smoke']:
        group.add_argument('--'+opt,action='store_true')
    run(**vars(parser.parse_args()))
