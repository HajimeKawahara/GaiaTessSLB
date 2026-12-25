"""Audit the Gaia periods of targets and stars in the follow-up cutouts.

Retain every service row. A nearby period, including an alias, is a
diagnostic rather than an attribution. Multiplicity in the RVS and
variability catalogs does not change the definition of an NSS solution.
"""
import argparse
from collections import Counter, defaultdict

from scripts.search.selection3_orbits import TCB_RATE
from . import ROOT, OUT, CAT, dump, load, sha
from .archive_periods import collect
from .catalog import write
from .census import BATCH, source
from .epoch_checks import pin
from .roster import BATCHES

ROLES=('nss','supp','rvs','bh','eb')
RADIUS=70.
SIGNED_RADIUS=90.
TOL=.01


def locate(ledger,sample,sid):
    candidates=[BATCHES.get(sample,ledger)/'imaging',ledger/'imaging',
                ledger/'repeat_images/imaging',ledger/'single_images/imaging',
                ledger/'crossings/imaging',ledger/'alternative/imaging',
                OUT/'signed_positions/imaging']
    for place in candidates:
        file=place/sid/'field.csv'
        if file.is_file() and file.with_suffix('.json').is_file():
            return file
    raise FileNotFoundError(sid)


def neighbors(pins,partial=False):
    """Distinct primary, single, alternate and signed-image fields."""
    signed=list(source(CAT/'signed_positions.csv',pins))
    by_sid={q['source_id']:q['sample'] for q in source(CAT/'polarity_images.csv',pins)}
    for group,(cat,ledger,_) in BATCH.items():
        roles=defaultdict(set)
        fields={}
        for name in ('repeated','single_images','alternative_images'):
            path=cat/(name+'.csv')
            chart=name
            if partial and name=='alternative_images' and not path.is_file():
                path=cat/'coherent_review.csv'
                chart='coherent_review'
            for e in source(path,pins):
                if chart=='coherent_review' and not (e['inspect']=='True' or
                        e['control_tic'] or e['no_astro_two_body']=='True'):
                    continue
                sid=e['source_id']
                pair=e['sample'],e['tic_id']
                assert fields.setdefault(sid,pair)==pair
                roles[sid].add(name)
        for r in signed:
            sid=r['source_id']
            sample=by_sid[sid]
            if (sample if sample in BATCH else 'main')==group:
                pair=sample,r['tic_id']
                assert fields.setdefault(sid,pair)==pair
                roles[sid].add('signed_positions')
        for sid,(sample,tic) in fields.items():
            try:
                field=locate(ledger,sample,sid)
            except FileNotFoundError:
                if partial:
                    continue
                raise
            receipt=field.with_suffix('.json')
            pin(pins,receipt)
            pin(pins,field,load(receipt)['sha256'])
            seen=set()
            radius=SIGNED_RADIUS if 'signed_positions' in roles[sid] else RADIUS
            for r in source(field,pins):
                sep=3600*float(r['separation_deg'])
                if sep>radius:
                    continue
                other=r['source_id']
                assert other not in seen
                seen.add(other)
                yield dict(source_id=sid,tic_id=tic,sample=sample,groups=' '.join(sorted(roles[sid])),
                           member=other,separation_arcsec=sep,field_radius=radius,g=r['phot_g_mean_mag'],rp=r['phot_rp_mean_mag'])
            assert sid in seen


def ephemerides(records):
    periods=defaultdict(set)
    for r in records:
        for name in ROLES:
            if name=='eb':
                if r['frequency']:
                    f=float(r['frequency'])
                    assert f>0
                    periods[name].add(TCB_RATE/f)
            elif r[name+'_period']:
                p=float(r[name+'_period'])*TCB_RATE
                assert p>0
                periods[name].add(p)
    return {name:sorted(q) for name,q in periods.items()}


def compare(table,star):
    sid=star['source_id']
    rows=table[sid]
    p=float(star['period_days'])
    types={r[k] for r in rows for k in ('nss_solution','supp_solution') if r[k]}
    assert '|'.join(sorted(types))==star['nss_two_body'],(sid,types,star['nss_two_body'])
    common={k:star[k] for k in ['source_id','tic_id','sample','new_source','no_astro_two_body',
                                'no_nss_solution','period_days','nss_two_body','n_review','n_caution']}
    info=ephemerides(rows)
    result=dict(common,rows=len(rows))
    for name in ROLES:
        values=info.get(name,[])
        best=min(values,key=lambda v:abs(v/p-1)) if values else None
        result[name+'_count']=len(values)
        result[name+'_period_days']=best
        result[name+'_relative']=None if best is None else best/p-1
    return result


def possible(star,entry,records):
    """A period can be an exact match or near half/double the target period."""
    p=float(star['period_days'])
    other=entry['member']
    for name,values in ephemerides(records).items():
        for value in values:
            k=min((.5,1.,2.),key=lambda m:abs(value/(m*p)-1))
            relative=value/(k*p)-1
            yield dict(entry,catalog=name,field_period_days=value,period_days=p,
                       multiple=k,relative=relative,near=abs(relative)<=TOL,
                       self=other==star['source_id'])


def run(smoke,targets_only):
    assert smoke or not targets_only
    dest=OUT/('smoke/period_tables' if smoke else 'period_tables')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins)}
    assert len(stars)==74620
    table=collect(sorted(stars,key=int),'targets',pins)
    rows=[compare(table,star) for star in stars.values()]
    checks={}
    for label,items in [('all',rows),('no_nss',[r for r in rows if r['no_nss_solution']=='True']),
                        ('no_astro',[r for r in rows if r['no_astro_two_body']=='True'])]:
        checks[label]=dict(stars=len(items),**{
            key+suffix:sum(bool(r[key+'_count']) and (not suffix or abs(r[key+'_relative'])<=TOL)
                           for r in items) for key in ROLES for suffix in ('','_near')})
    print(checks,flush=True)
    files={}
    def emit(name,values):
        path=(dest if smoke else CAT)/name
        write(path,values)
        files[name]=sha(path)
    emit('other_periods.csv.gz',rows)
    count=len(table)
    if not targets_only:
        nearby=list(neighbors(pins))
        extra=sorted({v['member'] for v in nearby}-set(table),key=int)
        table.update(collect(extra,'neighbors',pins))
        detail=[]
        fields={}
        for r in nearby:
            sid=r['source_id']
            if sid not in fields:
                fields[sid]={k:r[k] for k in ('sample','source_id','tic_id','groups')}
                fields[sid].update(field_radius=r['field_radius'],members=0,neighbors_with_period=0,coincidences=0)
            found=list(possible(stars[sid],r,table[r['member']]))
            detail.extend(found)
            fields[sid]['members']+=1
            if sid!=r['member'] and found:
                fields[sid]['neighbors_with_period']+=1
                fields[sid]['coincidences']+=int(any(v['near'] for v in found))
        matches=[v for v in detail if not v['self'] and v['near']]
        assert any(v['source_id']=='5853242149032200704' and v['member']=='5853242149032192896'
                   and v['catalog']=='eb' for v in detail)
        emit('period_fields.csv',list(fields.values()))
        emit('field_periods.csv.gz',detail)
        emit('period_coincidences.csv',matches)
        checks['fields']=dict(fields=len(fields),extra_sources=len(extra),pairs=len(nearby),
              neighbor_periods=sum(not v['self'] for v in detail),matches=len(matches),
              affected=sum(bool(r['coincidences']) for r in fields.values()))
        print(checks['fields'],flush=True)
    checks['service']=dict(targets=count,sources=len(table),records=sum(map(len,table.values())))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=checks))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--targets-only',action='store_true')
    run(**vars(cli.parse_args()))
