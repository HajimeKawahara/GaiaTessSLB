"""Count actual TESS opportunities for each selected direct-image test.

An event found with a mixture of native stamps and supplied photometry
can have no usable stamp at its assigned epoch. Restore the time spans
of the supplied sectors for follow-up. Do not invent a visit for a gap
between different sectors. Keep intra-sector gaps for image validation.
"""
import argparse
from collections import Counter,defaultdict
import math
from . import CAT, OUT, dump, sha
from .census import BATCH, source
from .catalog import write


def sectors(ids,pins):
    ledger=defaultdict(dict)
    for cat,base,_ in BATCH.values():
        for name,added in [(base/'ledger/sectors.csv.gz',False),(cat/'field_recovery.csv',True)]:
            for r in source(name,pins):
                sid=r['source_id']
                if sid not in ids:
                    continue
                usable=(r['status']=='measured') if added else (r['usable']=='True')
                if usable:
                    s=int(r['sector'])
                    assert s not in ledger[sid]
                    ledger[sid][s]=r
    for r in source(CAT/'detector_sectors.csv.gz',pins):
        sid,s=r['source_id'],int(r['sector'])
        if sid in ids:
            assert r['status']=='measured' and s in ledger[sid]
            ledger[sid][s].update(direct=r['origin'])
    for q in source(CAT/'detector_search.csv.gz',pins):
        sid=q['source_id']
        if sid not in ids:
            continue
        signed=ledger[sid]
        assert len(signed)==int(q['all_sectors'])
        assert {s for s,r in signed.items() if r.get('direct')}==set(map(int,q['tested'].split()))
    assert ledger.keys()==ids
    return ledger


def timed(rows,pins):
    selected={r['test_id']:r for r in rows}
    result=defaultdict(dict)
    for name,file in [('direct','direct_image_visits.csv.gz'),('signed','polarity_visits.csv.gz')]:
        for v in source(CAT/file,pins):
            key=name+'_'+v['event_id']
            if key not in selected:
                continue
            n,s=int(v['cycle']),int(v['sector'])
            assert (n,s) not in result[key]
            result[key][n,s]=v
    return result


def calculate(pins):
    stars=list(source(CAT/'direct_targets.csv',pins))
    by_sector=sectors({r['source_id'] for r in stars},pins)
    stamps=timed(stars,pins)
    for q in stars:
        sid,key=q['source_id'],q['test_id']
        first=stamps[key]
        assert len(first)==int(q['visits'])
        current=sorted({n for n,s in first})
        assert current==list(map(int,q['cycles'].split()))
        p,c,w=map(float,[q[x] for x in ['period_days','center_btjd','duration_days']])
        info={k:q[k] for k in 'source_id tic_id kind branch test_id sample priority no_nss_solution'.split()}
        def entry(n,s,origin,prev=''):
            return dict(info,cycle=n,sector=s,center_btjd=c+n*p,duration_days=w,period_days=p,
                        origin=origin,prior_status=prev)
        visits=[]
        for (n,s),v in first.items():
            assert abs(c+n*p-float(v['center_btjd']))<1.e-7
            assert v['source_id']==sid and v['tic_id']==q['tic_id']
            assert s in by_sector[sid]
            visits.append(entry(n,s,'initial',v['status']))
        if q['kind'] in ('single','weak'):
            assert len(visits)==1 and int(q['single_sector'])==visits[0]['sector']
        else:
            for s,r in by_sector[sid].items():
                a=float(r['first_btjd'])
                b=float(r['last_btjd'])
                assert a<=b
                for n in range(math.ceil((a-c)/p),math.floor((b-c)/p)+1):
                    if (n,s) not in first:
                        visits.append(entry(n,s,'further stamp' if r.get('direct') else 'supplied'))
        assert len(visits)==len({(v['cycle'],v['sector']) for v in visits})
        cycles=sorted({r['cycle'] for r in visits})
        record=dict(q,initial_cycles=q['cycles'],initial_n_epochs=q['n_epochs'],initial_visits=q['visits'],
                    initial_measured=q['measured'],cycles=' '.join(map(str,cycles)),n_epochs=len(cycles),
                    visits=len(visits),more_epochs=len(cycles)-len(current),more_visits=len(visits)-len(first))
        del record['measured']
        yield record,sorted(visits,key=lambda r:(r['sector'],r['cycle']))


def run(smoke):
    dest=OUT/('smoke/direct_coverage' if smoke else 'direct_coverage')
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    events,observations=[],[]
    for r,v in calculate(pins):
        events.append(r)
        observations+=v
    assert len(events)==len({q['test_id'] for q in events})
    assert sum(q['visits'] for q in events)==len(observations)
    files={}
    for name,data in [('direct_clocks.csv',events),('direct_opportunities.csv.gz',observations)]:
        out=(dest if smoke else CAT)/name
        write(out,data)
        files[name]=sha(out)
    stats=dict(stars=len({r['source_id'] for r in events}),tests=len(events),visits=len(observations),
               origin=Counter(r['origin'] for r in observations),added=sum(r['more_epochs']>0 for r in events),
               first_multiple=sum(int(r['initial_n_epochs'])<2<=r['n_epochs'] for r in events),
               empty=sum(r['n_epochs']==0 for r in events),
               supplied=len({(v['source_id'],v['sector']) for v in observations if v['origin']=='supplied'}))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
