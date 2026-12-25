"""Match original detector data to the best signed Gaia timing tests.

Reserve the exact product previously measured for each sector. For the
same stars, keep the selected dimming as an explicit comparison.
The exploratory shortlist is labelled for comparison. All stars with
a measured pair enter the image follow-up, regardless of peak score. Include
all sectors predicted to have a visit, even if the ranking windows did
not cover that time. Keep a log of absent center points and telescope gaps.
"""
import argparse
from collections import Counter,defaultdict
import math
from unittest.mock import patch

from . import CAT,OUT,ROOT,load,dump,sha
from . import anchor_frames,stack_frames,direct_fields,direct_coverage,lia_images
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'rank_archive/imaging'
REFERENCES=('382302753','274625582','232617745','193869596','408388950','440909981',
            '154370509','288430645','142269053','425703690','7415956')


def selection(r,transfer):
    reasons=[]
    if r['control_tic']:
        reasons.append('control')
    if r['tic_id'] in REFERENCES:
        reasons.append('diagnostic')
    if float(r['family_tail'])<=.01:
        reasons.append('rotations')
    if r['no_nss_solution']=='True':
        if float(r['family_tail'])<=.05:
            reasons.append('no NSS rotations')
        if float(r['score'])>=4.:
            reasons.append('no NSS score')
    held=transfer[r['test_id']]['score_tail']
    if held and float(held)<=(.05 if r['no_nss_solution']=='True' else .01):
        reasons.append('withheld seasons')
    return '|'.join(reasons) or 'coverage'


def sample(preview,pins):
    folder=OUT/'smoke/clock_ranks' if preview else CAT
    peaks=[v for v in source(folder/'rank_peaks.csv.gz',pins) if v['chosen']=='True']
    hold=OUT/'smoke/transfer_seasons' if preview else CAT
    transfer={v['original']:v for v in source(hold/'transfer_tests.csv.gz',pins)}
    assert {v['test_id'] for v in peaks}==transfer.keys()
    wanted={r['source_id']:reason for r in peaks if r['sign']=='1' and (reason:=selection(r,transfer))}
    tests={q['test_id']:dict(q,reason=wanted[q['source_id']]) for q in peaks if q['source_id'] in wanted}
    assert len(tests)==2*len(wanted)
    triggers=defaultdict(dict)
    for r in source(folder/'rank_visits.csv.gz',pins):
        k=r['test_id']
        if k not in tests:
            continue
        s,n=int(r['sector']),int(r['cycle'])
        assert n not in triggers[k]
        triggers[k][n]=s
    release={q['source_id']:q for q in source(CAT/'census.csv.gz',pins) if q['source_id'] in wanted}
    spans=direct_coverage.sectors(set(wanted),pins)
    keyed=defaultdict(list)
    for k,q in tests.items():
        seen=triggers[k]
        assert len(seen)==int(q['cycles'])>=2
        keep='source_id tic_id sample control_tic new_source no_nss_solution prediction node series width_scale'
        info={name:q[name] for name in keep.split()}
        for name in ('sign','cycles','grids','trials'):
            info['rank_'+name]=int(q[name])
        for name in ('score','family_tail','mahalanobis2','fit_amplitude','fit_snr','delta'):
            info['rank_'+name]=q[name]
        info.update(sign=int(q['sign']),test_id=k,kind='rank',reason=q['reason'],
                    cycles=' '.join(map(str,sorted(seen))),n_epochs=len(seen))
        for name in ['period_days','duration_days','center_btjd']:
            info[name]=float(q[name])
        keyed[q['source_id']].append(info)
    for sid,events in keyed.items():
        star=release[sid]
        assert len(spans[sid])==int(star['total_sectors'])
        assert {r['sign'] for r in events}=={-1,1}
        needed=defaultdict(list)
        for e in events:
            k=e['test_id']
            c,p=e['center_btjd'],e['period_days']
            for s,r in spans[sid].items():
                start,stop=[float(r[f]) for f in ('first_btjd','last_btjd')]
                for n in range(math.ceil((start-c)/p),math.floor((stop-c)/p)+1):
                    needed[s].append((k,n,c+n*p,triggers[k].get(n)==s))
            expected={(s,n) for n,s in triggers[k].items()}
            # The detector bins may slightly extend past the first or last
            # pipeline timestamp. Keep even these selected observations.
            missing=expected-{(s,n) for s,v in needed.items() for key,n,t,a in v if key==k}
            for s,n in sorted(missing):
                assert s in spans[sid]
                needed[s].append((k,n,c+n*p,True))
        yield star,events,dict(needed)


def lookup(star,s):
    path=stack_frames.locate(star,s)
    if path:
        return path
    for place in (anchor_frames.PLACE,STORE,OUT/'arc_archive/imaging'):
        f=place/star['source_id']/f's{s:04d}.json'
        if f.is_file():
            return f
    return None


def data(preview,pins):
    stamps={(r['source_id'],int(r['sector'])):r for r in source(CAT/'detector_sectors.csv.gz',pins)
            if r['status']=='measured'}
    for star,events,needed in sample(preview,pins):
        sid=star['source_id']
        hits={}
        for s in needed:
            if (sid,s) in stamps:
                r=stamps[sid,s]
                hits[s]=dict(source_id=sid,sector=s,origin=r['origin'],file=r['file'],
                             raw_sha256=r['raw_sha256'])
                continue
            meta=lookup(star,s)
            if meta is None:
                continue
            pin(pins,meta)
            x=load(meta)
            assert x['source_id']==sid and int(x['sector'])==s
            hits[s]=dict(source_id=sid,sector=s,origin='stamp',file=x['path'],raw_sha256=x['sha256'],
                         metadata=str(meta.relative_to(ROOT)))
        yield star,events,needed,hits


def run(smoke,preview,check,fetch,passes):
    assert not preview or smoke or check or fetch
    pins={}
    tasks=list(data(preview,pins))
    missing=[]
    catalogs=[]
    for star,events,needed,hits in tasks:
        missing.extend((star,s) for s in needed if s not in hits)
        try:
            direct_fields.read(star,pins)
        except FileNotFoundError:
            catalogs.append(star['source_id'])
    print('Stars',len(tasks),'sectors',sum(len(q[2]) for q in tasks),'missing',len(missing),
          'fields',catalogs,flush=True)
    if check:
        return
    assert not catalogs,catalogs
    if fetch:
        with patch.object(anchor_frames,'PLACE',STORE):
            anchor_frames.fetch(sorted(missing,key=lambda job:job[0]['no_nss_solution']!='True'),passes)
        return
    assert not missing or preview
    dest=(OUT/'smoke' if smoke else OUT)/'rank_frames'
    dest.mkdir(exist_ok=True,parents=True)
    clocks=[]
    assets=[]
    epochs=[]
    skipped=0
    for star,events,needed,hits in tasks:
        if needed.keys()!=hits.keys():
            skipped+=1
            continue
        match=lia_images.match(star,pins)
        scale='T' if match.get('tmag') not in (None,'') else 'G'
        mag=float(match['tmag'] if scale=='T' else star['g_mag'])
        for e in events:
            e.update(nominal_eps=10.**(.4*(20.44-mag)),magnitude=mag,photometric_scale=scale)
            clocks.append(e)
        for s,records in needed.items():
            f=hits[s]
            pin(pins,ROOT/f['file'],f['raw_sha256'])
            assets.append(f)
            for k,n,t,ranked in records:
                epochs.append(dict(test_id=k,source_id=star['source_id'],sector=s,cycle=n,
                                   center_btjd=t,ranked=ranked))
    assert len(clocks) and sum(e['n_epochs'] for e in clocks)==sum(e['ranked'] for e in epochs)
    assert len(clocks)==2*(len(tasks)-skipped)
    files={}
    for name,table in [('rank_clocks.csv',clocks),('rank_assets.csv.gz',assets),
                       ('rank_coverage.csv.gz',epochs)]:
        p=(dest if smoke else CAT)/name
        write(p,table)
        files[p.name]=sha(p)
    stats=dict(stars=len(clocks)//2,skipped=skipped,tests=len(clocks),sectors=len(assets),epochs=len(epochs),
               ranked=sum(e['ranked'] for e in epochs),origins=Counter(f['origin'] for f in assets))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ['smoke','check','fetch','preview']:
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--passes',type=int,default=6)
    run(**vars(cli.parse_args()))
