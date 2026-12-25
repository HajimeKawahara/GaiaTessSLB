"""Search all directly remeasured light curves at the OpenOrbit periods.

Use the same blind profiles, BLS grid, posterior-draw stacks, time windows
and low-score checks. For joint searches, retain the original usable
pipeline series in other sectors, including finite-aperture recoveries.
Only remeasured sectors can supply additional single events. The SAP
slot in each replacement holds the direct series without PC components.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.common.pulse_search import BIN, DURATIONS, bin_series, fit_pulse, robust_sigma
from scripts.search.selection3_review import clean
from . import CAT, ROOT, OUT, dump, load, sha
from .catalog import write
from .census import BATCH,source
from .epoch_checks import pin
from .roster import BATCHES
from . import fast, survey

STORE=OUT/'detector_search'
ASTEROID=ROOT/'mceg/evidence/20261220/tic63082902/pixels/asteroid.json'


def tasks(pins,preview):
    folder=OUT/'smoke/detector_series' if preview else CAT
    sources={r['source_id']:r for r in source(folder/'detector_series.csv.gz',pins)}
    sectors=defaultdict(dict)
    for r in source(folder/'detector_sectors.csv.gz',pins):
        sid=r['source_id']
        s=int(r['sector'])
        assert s not in sectors[sid] and sources[sid]['tic_id']==r['tic_id']
        sectors[sid][s]=r
    assert sources.keys()==sectors.keys()
    groups=defaultdict(list)
    stars={}
    coverage={}
    for cat,base,_ in BATCH.values():
        for r in source(cat/'targets.csv',pins):
            sid=r['source_id']
            if sid in sources:
                assert sid not in stars and sources[sid]['sample']==r['sample']
                stars[sid]=r
        for r in source(base/'ledger/sources.csv',pins):
            sid=r['source_id']
            if sid in sources:
                assert sid not in coverage and sources[sid]['source_sha256']==r['source_sha256']
                coverage[sid]=r
        for r in source(cat/'field_recovery.csv',pins):
            sid=r['source_id']
            if r['status']=='measured' and sid in sources:
                groups[sid].append(r)
    assert coverage.keys()==stars.keys()==sources.keys()
    for sid,a in sources.items():
        assert int(a['attempted'])==len(sectors[sid])
        assert int(a['measured'])==sum(v['status']=='measured' for v in sectors[sid].values())
        yield a,sectors[sid],stars[sid],coverage[sid],groups[sid]


def rate_to_flux(a,rate):
    t,f,n,bg=a
    return dict(time=t,flux=f/rate,sap=n/rate,background=bg/rate)


def direct(star,stamp,native):
    sector=int(stamp['sector'])
    p,w=float(star['period_days']),float(star['duration_days'])
    sid,tic=star['source_id'],star['tic_id']
    step=max(1/720,min(BIN,w/6)) if p<50. else (1/144 if w<.12 else BIN)
    tm,data=bin_series(native['time'],{k:v for k,v in native.items() if k!='time'},step)
    if (len(tm)<50 or not np.isfinite(tm+data['flux']).all()
            or not robust_sigma(np.diff(data['flux']))>0):
        return None
    cad=max(step,round(float(np.median(np.diff(tm)))*86400)/86400)
    data['time']=tm
    data['search_flux']=data['flux'].copy()
    coeff=None
    if p<50.:
        data['search_flux'],coeff=survey.sc.harmonic_residual(tm,data['flux'],p)
    assert np.isfinite(data['search_flux']).all()
    events,scales=[],[]
    label=f'tic{tic}_s{sector:04d}_gaia{sid}_compact'
    if p>=10.:
        widths=sorted({*DURATIONS,max(4*cad,min(.2*p,w))})
        events,scales=fast.search(tm,data['search_flux'],durations=widths,bin_days=cad)
        for e in events:
            e.update(source_id=sid,tic_id=tic,sector=sector,label=label)
            sap=fit_pulse(tm,data['sap'],e['center_btjd'],e['duration_days'],bin_days=cad)
            for k in ('amplitude_ppm','local_snr'):
                e['sap_'+k]=sap[k] if sap else None
    noise=robust_sigma(np.diff(data['flux']))/np.sqrt(2)*1.e6
    meta=dict(source_id=sid,tic_id=tic,sector=sector,provenance='difference PRF',
              path=stamp['file'],sha256=stamp['raw_sha256'],label=label,search_bin_days=cad,
              usable_30min_bins=len(tm),expected_duration_resolved=w>=4*cad,start_btjd=tm[0],
              stop_btjd=tm[-1],point_to_point_ppm=noise,single_event_search_performed=p>=10,
              orbital_harmonic_coefficients=coeff.tolist() if coeff is not None else None,
              duration_scales=scales,flux_column='PRF_PC4')
    return dict(complete=True,sector=meta,events=events),data


def compose(job,view):
    from .field_search import period
    a,stamps,t,coverage,extras=job
    sid=a['source_id']
    sample=a['sample']
    _,ledger,_=BATCH[sample if sample in BATCH else 'main']
    root=BATCHES.get(sample,ledger)
    path=ledger/'ledger/targets'/(sid+'.json')
    assert sha(path)==coverage['ledger_sha256']
    manifest=load(path)
    target=root/'targets'/path.name
    assert sha(target)==manifest['source_sha256']==a['source_sha256']
    star=dict(load(target)['match'],supplied_sector_numbers='')
    assert star['source_id']==sid and star['tic_id']==a['tic_id']
    assert sha(ROOT/star['orbit_sample_path'])==star['sample_sha256']==coverage['sample_sha256']
    old={r['sector']:r for r in manifest['sectors'] if r['usable']}
    extra={int(r['sector']):r for r in extras}
    assert old.keys().isdisjoint(extra) and len(old)==int(coverage['searched'])
    for sub in ('sectors','processed','targets','ledger/targets'):
        (view/sub).mkdir(exist_ok=True,parents=True)
    all_sectors={**old,**extra}
    assert stamps.keys()<=all_sectors.keys()
    file=ROOT/a['file']
    assert sha(file)==a['sha256']
    with np.load(file) as array:
        assert set(array.files)=={'s'+str(s) for s,v in stamps.items() if v['status']=='measured'}
        images={s:rate_to_flux(array['s'+str(s)],float(a['nominal_eps']))
                for s,v in stamps.items() if v['status']=='measured'}
    direct_by_file={}
    records,series,prepared,peaks=[],[],[],[]
    for s,r in sorted(all_sectors.items()):
        if s in stamps:
            if s not in images:
                continue
            if stamps[s]['origin']!='control':
                assert stamps[s]['raw_sha256']==r['raw_sha256']
            result=direct(star,stamps[s],images[s])
            if result is None:
                continue
            obj,z=result
            m=obj['sector']
            copy=view/'processed'/(m['label']+'.npz')
            np.savez(copy,**z)
            direct_by_file[ROOT/m['path']]=images[s]
            prepared.append(s)
            peaks.extend(obj['events'])
        else:
            base=ledger/'field_search' if s in extra else root
            meta=base/'sectors'/f'{sid}_s{s:04d}.json'
            assert sha(meta)==r['sector_sha256']
            obj=dict(load(meta),events=[])
            m=obj['sector']
            assert m['provenance']!='TESScut aperture' or r.get('method')=='finite'
            source_file=base/'processed'/(m['label']+'.npz')
            assert sha(source_file)==r['series_sha256']
            with np.load(source_file) as vals:
                z=dict(vals)
            copy=view/'processed'/source_file.name
            copy.symlink_to(source_file)
        assert obj['complete'] and m['source_id']==sid and m['sector']==s
        assert m['usable_30min_bins']==len(z['time'])
        sector_file=view/'sectors'/f'{sid}_s{s:04d}.json'
        dump(sector_file,clean(obj))
        values=[e['score'] for e in obj['events']]
        records.append(dict(usable=True,sector=s,series=m['label'],series_sha256=sha(copy),
             sector_sha256=sha(sector_file),first_btjd=m['start_btjd'],last_btjd=m['stop_btjd'],
             search_bin_days=m['search_bin_days'],max_positive=max([0.]+values),max_negative=-min([0.]+values)))
        series.append((m,z))
    if not prepared:
        return None
    pos,neg=period(star,series)
    union=dict(source_id=sid,match=star,coverage=dict(footprint_sectors=[r['sector'] for r in records]),
          requested_sectors=len(records),searched_sectors=len(records),
          positive_single_triggers=sum(e['score']>=6. for e in peaks),
          unusable_sectors=[],complete=True,periodic_result=pos)
    current=view/'targets'/path.name
    dump(current,clean(union))
    dump(view/'ledger/targets'/path.name,
         dict(source_sha256=sha(current),sample_sha256=star['sample_sha256'],sectors=records,
              coverage=dict(source_id=sid,searched=len(records))))
    return union,neg,prepared,direct_by_file,peaks


def solve(job,dest):
    from .field_search import screen, lower, review
    a,stamps,t,_,_=job
    sid=a['source_id']
    summary={k:a[k] for k in ('source_id','tic_id','sample','no_astro_two_body','no_nss_solution',
                              'new_source','control_tic','photometric_scale','nominal_eps','attempted','measured')}
    summary.update(direct=0,all_sectors=0,positive=0,negative=0)
    with TemporaryDirectory(dir=dest) as directory:
        view=Path(directory)
        q=compose(job,view)
        if q is None:
            return dict(coverage=summary,events=[],weak=[],lower=None)
        union,neg,used,by_file,peaks=q
        with patch.object(review.profiles,'native',lambda r,path:by_file[path]):
            events,detail=screen(view,t)
        weak,check,profile=lower(view,t)
    n=union['positive_single_triggers']
    assert n==sum(e['kind']=='single' for e in events)
    assert all(int(e['sector']) in used for e in events+weak if e.get('kind','single')=='single')
    counts=detail['windows']['counts']
    pos=union['periodic_result']
    summary.update(direct=len(used),tested=' '.join(map(str,used)),all_sectors=union['searched_sectors'],
                   positive=n,negative=sum(e['score']<=-6. for e in peaks),
                   bls=pos['formal_depth_snr'] if pos else None,dip_bls=neg['score'] if neg else None,
                   window_positive=counts['pos_pass'],window_negative=counts['neg_pass'],
                   stack_positive=sum(e['kind']=='stack' for e in events),
                   weak_up=sum(r['direction']=='up' for r in weak),weak_down=sum(r['direction']=='down' for r in weak),
                   coherent_score=profile['source'].get('up_score') if profile else None,
                   coherent_inspect=check['inspect'] if check else None)
    return clean(dict(coverage=summary,events=events,weak=weak,lower=check,coherent=profile,
                      detail=detail,epochs=union['coverage'],positive_bls=pos,negative_bls=neg,
                      peaks=[q for q in peaks if abs(q['score'])>=4.]))


def measure(task):
    job,dest,signature=task
    a=job[0]
    path=dest/'fits'/(a['source_id']+'.json.gz')
    if path.is_file():
        with gzip.open(path,'rt') as f:
            report=json.load(f)
        if report.get('signature')!=signature:
            report=None
    else:
        report=None
    if report is None:
        report=solve(job,dest)
        report['signature']=signature
        tmp=path.with_suffix('.tmp')
        with gzip.GzipFile(filename=tmp,mode='wb',mtime=0) as out:
            out.write(json.dumps(report,allow_nan=False,separators=(',',':')).encode())
        tmp.replace(path)
    assert report['coverage']['source_id']==a['source_id']
    report['coverage'].update(fit=str(path.relative_to(ROOT)),fit_sha256=sha(path))
    return {k:report[k] for k in ['coverage','events','weak','lower']}


def run(smoke,preview,workers,limit):
    from . import field_search, diagnose, review, recurrence, windows, weak_singles, coherent, coherent_review
    assert smoke or not (preview or limit)
    dest=OUT/('smoke/detector_search' if smoke else 'detector_search')
    (dest/'fits').mkdir(parents=True,exist_ok=True)
    output=dest if smoke else CAT
    pins={}
    jobs=list(tasks(pins,preview))
    for path in [Path(q.__file__) for q in (field_search,fast,survey,diagnose,review,recurrence,
                windows,weak_singles,coherent,coherent_review)]+[Path(__file__),OUT/'local_snr.so',
                OUT/'coherent.so',ASTEROID,OUT/'pointing/reader/tess_stars2px.py']:
        pin(pins,path)
    signature=hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest()
    print('Selected',len(jobs),flush=True)
    if limit:
        jobs=jobs[:limit]
    summaries,events,weak,checked=[],[],[],[]
    with ProcessPoolExecutor(workers) as pool:
        for i,r in enumerate(pool.map(measure,[(q,dest,signature) for q in jobs],chunksize=2),1):
            summaries.append(r['coverage'])
            events.extend(r['events'])
            weak.extend(r['weak'])
            if r['lower']:
                checked.append(r['lower'])
            if i==4 or i%250==0:
                print('Tested',i,len(events),len(weak),len(checked),flush=True)
    assert len(summaries)==len({r['source_id'] for r in summaries})
    assert len(events)==len({r['event_id'] for r in events})
    assert len(weak)==len({r['event_id'] for r in weak})
    stats=dict(stars=len(summaries),with_data=sum(r['direct']>0 for r in summaries),
               direct=sum(r['direct'] for r in summaries),all_sectors=sum(r['all_sectors'] for r in summaries),
               negative=sum(r['negative'] for r in summaries),
               events=Counter(e['kind'] for e in events),priorities=Counter(e['priority'] for e in events),
               weak=Counter(q['direction'] for q in weak),coherent=len(checked),
               inspect=sum(q['inspect'] for q in checked),bls=sum(q.get('bls') is not None for q in summaries))
    files={}
    for name,rows in [('detector_search',summaries),('detector_events',events),('detector_weak',weak),
                      ('detector_coherent',checked)]:
        path=output/(name+'.csv.gz')
        write(path,rows)
        files[path.name]=sha(path)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats,signature=signature))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=5)
    run(**vars(cli.parse_args()))
