"""Select TESS image checks in the high-resolution extension.

The no-NSS sample has dedicated image and orbit checks. In the disjoint
complement request every positive strict pair and every positive passing
physical clock, and strong highly ranked shape-only signals. Include
matching negative selections on those stars as descriptive comparisons.
Coalesce exact copies of a tested clock before any additional fitting.
"""
import argparse
from collections import Counter,defaultdict
import gzip
import json

from . import CAT,OUT,sha,dump
from . import wide_review as wr,wide_scan as ws,kepler_light as kl
from .census import source
from .catalog import write


def labels(q):
    picks=[]
    if q['pass_cuts']=='True':
        picks.append('pass')
    if q['ranked']=='True' and float(q['tail'])<=.005 and float(q['z'])>=6.:
        picks.append('strong')
    if q['statistic']=='pair' and q.get('matched')=='True' and q.get('shape')=='True':
        if float(q['z'])>=5. and float(q.get('away') or '-inf')>=3.:
            picks.append('draw')
    return picks


def roster(pins,wanted):
    # Previous image and epoch inputs take priority. Kepler-only
    # follow-up supplies astrometry and RVs but no TESS sectors.
    stars={r['source_id']:r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in wanted}
    assert stars.keys()==wanted
    route={q['source_id']:q['route'] for q in source(CAT/'pair_panel.csv',pins)}
    for r in source(CAT/'pulse_panel.csv',pins):
        key='opportunity' if r['opportunity']=='True' else 'pulse'
        assert route.setdefault(r['source_id'],key)==key
    for q in source(CAT/'wd_panel.csv.gz',pins):
        if q['selected']!='True':
            continue
        key='opportunity' if q['opportunity']=='True' else 'wd' if q['extra']=='True' else 'pulse'
        assert route.setdefault(q['source_id'],key)==key
    early={q['source_id'] for q in source(CAT/'earlier_panel.csv',pins) if q['route']=='earlier'}
    for sid,r in stars.items():
        assert int(r['total_sectors'])>0 and r['no_nss_solution']=='False'
        origin='opportunity' if r['control_tic'] else route.get(sid,'wide')
        epoch='earlier' if origin=='wide' and sid in early else origin
        r.update(route=origin,epoch_route=epoch)
    return stars


def prefetch(numbers):
    """Request public files early using complete partitions only."""
    wanted=set()
    for number in numbers:
        root=OUT/ws.label(number)
        assert (root/'checks.json').is_file()
        with gzip.open(root/'measurements.jsonl.gz','rt') as stream:
            for line in stream:
                entry=json.loads(line)
                for v in entry.get('tests',[])+entry.get('pair',{}).get('review',[]):
                    q=ws.string(v)
                    if q['sign']!='1':
                        continue
                    rule=q.get('rule','pair')
                    q.update(ws.string(wr.flags(q,rule)),statistic=rule)
                    if labels(q):
                        wanted.add(entry['source_id'])
    return list(roster({},wanted).values())


def select(pins,preview):
    base=kl.table('wide_review',preview)
    records=[]
    for r in source(base/'wide_clocks.csv.gz',pins):
        if r['no_nss_solution']=='True':
            continue
        reasons=labels(r)
        if reasons:
            records.append((r,reasons))
    wanted={r['source_id'] for r,_ in records if r['sign']=='1'}
    stars=roster(pins,wanted)
    visits=defaultdict(list)
    for r in source(base/'wide_visits.csv.gz',pins):
        if r['source_id'] in wanted:
            visits[r['test_id']].append(int(r['cycle']))
    groups=defaultdict(list)
    for r,reasons in records:
        sid=r['source_id']
        if sid not in wanted:
            continue
        key=r['test_id']
        cycles=sorted(visits[key])
        assert len(cycles)==len(set(cycles))==int(r['selected'])
        impact=r.get('impact') or '.5'
        identity=(sid,r['sign'],r['period_days'],r['center_btjd'],r['duration_days'],impact,tuple(cycles))
        groups[identity].append((r,reasons))
    for (sid,sign,p,t,w,b,cycles),entries in groups.items():
        star=stars[sid]
        chosen,_=min(entries,key=lambda item:(item[0]['pass_cuts']!='True',float(item[0]['tail']),item[0]['test_id']))
        selection=sorted({a for q,reason in entries for a in reason})
        fields=('source_id tic_id new_source no_nss_solution no_astro_two_body sample flag_bits '
                'control_tic g_mag total_sectors test_id measured positive z ppm error score tail '
                'drop1 away expected model m2 statistic matched moment n_review n_caution').split()
        common={k:chosen.get(k,'') for k in fields}
        assert all(float(q['ppm'])==float(chosen['ppm']) for q,reason in entries)
        yield dict(common,sign=sign,period_days=p,center_btjd=t,duration_days=w,impact=b,
                   primary=True,selection=' '.join(selection),kind='repeat' if len(cycles)>=2 else 'single',
                   grid='wide',reference=bool(star['control_tic']),methods=' '.join(sorted(q['statistic'] for q,_ in entries)),
                   clocks=' '.join(sorted(q['test_id'] for q,_ in entries)),cycles=' '.join(map(str,cycles)),
                   n_epochs=len(cycles),route=star['route'],epoch_route=star['epoch_route'])


def inputs(pins,preview=False):
    grouped=defaultdict(list)
    for r in source(kl.table('wide_panel',preview)/'wide_panel.csv',pins):
        grouped[r['source_id']].append(r)
    stars=roster(pins,set(grouped))
    for sid,data in grouped.items():
        assert any(q['sign']=='1' for q in data)
        assert all(all(q[k]==stars[sid][k] for k in ('route','epoch_route','tic_id')) for q in data)
    return list(stars.values()),grouped


def run(smoke,preview):
    assert smoke or not preview
    root=kl.archive('wide_panel',smoke)
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    data=list(select(pins,preview))
    stars={r['source_id']:r for r in data}
    assert sum(bool(v['control_tic']) for v in stars.values())==4
    assert len({q['test_id'] for q in data})==len(data)
    file=(root if smoke else CAT)/'wide_panel.csv'
    write(file,data)
    stats=dict(stars=len(stars),tests=len(data),original=sum(len(q['clocks'].split()) for q in data),
               sectors=sum(int(r['total_sectors']) for r in stars.values()),
               routes=Counter(q['route'] for q in stars.values()),epochs=Counter(q['epoch_route'] for q in stars.values()),
               positive=sum(q['sign']=='1' for q in data),repeats=sum(q['kind']=='repeat' for q in data),
               outside=sum(q['new_source']=='True' for q in stars.values()),
               missing_astrometric_orbit=sum(q['no_astro_two_body']=='True' for q in stars.values()))
    dump(root/'checks.json',dict(summary=stats,inputs=pins,files={file.name:sha(file)}))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
