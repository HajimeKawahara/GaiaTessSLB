"""Repeat the signed survey where a TESScut reference was negative.

A sky-subtracted net flux can have a negative DC level in a crowded
field. Restore the sign of the differential measurement, without treating
the absolute level as the flux of the star. This is a sensitivity test.
The original survey and photometric scale remain available separately.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT, ROOT, OUT, dump, load, sha
from .catalog import write
from .census import BATCH, source
from .epoch_checks import pin
from .aperture_levels import levels, images
from .roster import BATCHES


def change(original, data, negative, sap_negative):
    """Multiplication by −1 commutes with the linear fits and symmetric clipping."""
    obs=dict(original)
    curves=dict(data)
    if negative:
        for k in ('flux','search_flux'):
            curves[k]=-data[k]
        m=dict(original['sector'])
        if m.get('orbital_harmonic_coefficients'):
            m['orbital_harmonic_coefficients']=[-v for v in m['orbital_harmonic_coefficients']]
        obs['sector']=m
    if sap_negative:
        curves['sap']=-data['sap']
    events=[]
    for item in original['events'] if negative else ():
        e=dict(item)
        for k in ('amplitude_ppm','local_snr','score','sign'):
            e[k]=-item[k]
        if sap_negative:
            for k in ('sap_amplitude_ppm','sap_local_snr'):
                if item.get(k) is not None:
                    e[k]=-item[k]
        events.append(e)
    # Earlier singles have already been searched. Keep both signs from
    # the flipped sectors only. Every sector contributes to repeats.
    obs['events']=events
    return obs,curves


def series(t,flips,extra,view,pins):
    from .field_search import period
    sid=t['source_id']
    sample=t['sample']
    cat,ledger,_=BATCH[sample if sample in BATCH else 'main']
    base=BATCHES.get(sample,ledger)
    path=ledger/'ledger/targets'/(sid+'.json')
    pin(pins,path)
    info=load(path)
    target=base/'targets'/path.name
    pin(pins,target,info['source_sha256'])
    star=dict(load(target)['match'],supplied_sector_numbers='')
    assert star['source_id']==sid
    pin(pins,ROOT/star['orbit_sample_path'],star['sample_sha256'])
    old={r['sector']:r for r in info['sectors'] if r['usable']}
    additional={int(r['sector']):r for r in extra}
    assert len(old)==info['coverage']['searched']
    assert old.keys().isdisjoint(additional)
    all_sectors={**old,**additional}
    assert flips.keys()<=all_sectors.keys()
    for name in ('sectors','processed','targets','ledger/targets'):
        (view/name).mkdir(exist_ok=True,parents=True)
    survey,entries=[],[]
    sign_by_path={}
    n=0
    for s,r in sorted(all_sectors.items()):
        here=ledger/'field_search' if s in additional else base
        f=here/'sectors'/f'{sid}_s{s:04d}.json'
        assert sha(f)==r['sector_sha256'],f
        raw=load(f)
        m=raw['sector']
        assert raw['complete'] and m['source_id']==sid and m['sector']==s and m['label']==r['series']
        processed=here/'processed'/(m['label']+'.npz')
        assert sha(processed)==r['series_sha256'],processed
        with np.load(processed) as data:
            z=dict(data)
        sign=flips.get(s,{})
        negative=sign.get('negative')=='True'
        sap_negative=sign.get('raw_negative')=='True'
        obj,z=change(raw,z,negative,sap_negative)
        copy=view/'processed'/processed.name
        if negative or sap_negative:
            np.savez_compressed(copy,**z)
        else:
            copy.symlink_to(processed)
        if negative:
            sign_by_path[ROOT/m['path']]=(m['sha256'],sap_negative)
            assert m['provenance']=='TESScut aperture' and star['tic_id']==sign['tic_id']
            assert int(sign['negative_peaks'])==int(r['negative'])
            assert int(sign['positive'])==int(r['positive'])
        fn=view/'sectors'/f.name
        dump(fn,obj)
        scores=[q['score'] for q in obj['events']]
        n+=sum(x>=6. for x in scores)
        entries.append(dict(usable=True,sector=s,series=m['label'],series_sha256=sha(copy),
              sector_sha256=sha(fn),first_btjd=m['start_btjd'],last_btjd=m['stop_btjd'],
              search_bin_days=m['search_bin_days'],max_positive=max([0.]+scores),
              max_negative=-min([0.]+scores)))
        survey.append((obj['sector'],z))
    assert n==sum(int(a['negative_peaks']) for a in flips.values() if a['negative']=='True')
    bls,dip=period(star,survey)
    combined=dict(source_id=sid,match=star,coverage=dict(footprint_sectors=sorted(all_sectors)),
              requested_sectors=len(entries),searched_sectors=len(entries),positive_single_triggers=n,
              unusable_sectors=[],complete=True,periodic_result=bls)
    current=view/'targets'/path.name
    dump(current,clean(combined))
    dump(view/'ledger/targets'/path.name,
         dict(source_sha256=sha(current),sample_sha256=star['sample_sha256'],sectors=entries,
              coverage=dict(source_id=sid,searched=len(entries))))
    return combined,dip,sign_by_path


def native(r,path,sign_by_path):
    # review.isolated reads a fresh exposure series for its shape fits.
    # Every emitted single came from a sector with a negative PC reference.
    assert r['product']=='TESScut aperture'
    digest,sap_negative=sign_by_path[path]
    info,time,z=levels(*images(path,float(r['ra_deg']),float(r['dec_deg']),digest),1/86400)
    assert info['negative'] and info['raw_negative']==sap_negative
    return dict(time=time,flux=-z['flux'],sap=-z['sap'] if sap_negative else z['sap'])


def measure(task):
    from .field_search import lower, screen, review
    t,flips,extra,folder=task
    sid=t['source_id']
    pins={}
    with TemporaryDirectory(dir=folder) as directory:
        view=Path(directory)
        combined,dip,signs=series(t,flips,extra,view,pins)
        with patch.object(review.profiles,'native',lambda r,path:native(r,path,signs)):
            events,detail=screen(view,t)
        weak,check,profile=lower(view,t)
    bls=combined['periodic_result']
    sectors=sorted(s for s,r in flips.items() if r['negative']=='True')
    assert combined['positive_single_triggers']==sum(e['kind']=='single' for e in events)
    assert all(e['sector'] in sectors for e in events if e['kind']=='single')
    assert all(e['sector'] in sectors for e in weak)
    window=detail['windows']['counts']
    summary=dict(source_id=sid,tic_id=combined['match']['tic_id'],sample=t['sample'],
                 no_nss_solution=t['no_nss_solution'],new_source=t['new_source'],
                 flipped=' '.join(map(str,sectors)),sectors=len(sectors),additional=len(extra),
                 all_sectors=combined['searched_sectors'],positive=combined['positive_single_triggers'],
                 changed_sap=sum(r['raw_negative']=='True' for r in flips.values()),
                 negative=sum(int(r['positive']) for r in flips.values() if r['negative']=='True'),
                 bls=bls['formal_depth_snr'] if bls else None,dip_bls=dip['score'] if dip else None,
                 window_positive=window['pos_pass'],window_negative=window['neg_pass'],
                 stack_positive=sum(e['kind']=='stack' for e in events),
                 weak_up=sum(r['direction']=='up' for r in weak),
                 weak_down=sum(r['direction']=='down' for r in weak),
                 coherent_score=profile['source'].get('up_score') if profile else None,
                 coherent_inspect=check['inspect'] if check else None)
    path=folder/'fits'/(sid+'.json')
    dump(path,clean(dict(coverage=summary,positive_bls=bls,negative_bls=dip,epochs=combined['coverage'],
                         detail=detail,coherent=profile,lower=check,weak=weak,events=events)))
    return clean(dict(coverage=summary,events=events,weak=weak,review=check,pins=pins,sha256=sha(path)))


def targets(preview,pins):
    flipped=defaultdict(dict)
    first=(OUT/'smoke/aperture_levels' if preview else CAT)/'aperture_levels.csv.gz'
    for f in (first,CAT/'field_levels.csv'):
        for r in source(f,pins):
            if r['negative']=='True' or r['raw_negative']=='True':
                s=int(r['sector'])
                entry=flipped[r['source_id']]
                assert s not in entry and r['flux_err_max']!=''
                assert float(r['flux_err_max'])<1.e-8 and float(r['sap_err_max'])<1.e-8
                entry[s]=r
    stars={}
    added=defaultdict(list)
    for cat,base,_ in BATCH.values():
        for t in source(cat/'targets.csv',pins):
            if t['source_id'] in flipped:
                sid=t['source_id']
                assert sid not in stars and all(r['sample']==t['sample'] for r in flipped[sid].values())
                stars[sid]=t
        for r in source(cat/'field_recovery.csv',pins):
            if r['source_id'] in flipped and r['status']=='measured':
                added[r['source_id']].append(r)
    assert stars.keys()==flipped.keys()
    def order(k):
        tr=stars[k]
        return (tr['no_nss_solution']!='True', tr['no_astro_two_body']!='True',
                -max(float(m['negative_max']) for m in flipped[k].values()),int(k))
    return [(stars[k],flipped[k],added[k]) for k in sorted(stars,key=order)]


def run(smoke,preview,workers,limit):
    assert smoke or not (preview or limit)
    folder=OUT/('smoke/polarity' if smoke else 'polarity')
    (folder/'fits').mkdir(exist_ok=True,parents=True)
    pins={}
    for name in ('coherent.so','local_snr.so'):
        pin(pins,OUT/name)
    jobs=targets(preview,pins)
    print('Selected',len(jobs),flush=True)
    if limit:
        jobs=jobs[:limit]
    rows,events,weak,checked=[],[],[],[]
    outputs={}
    with ProcessPoolExecutor(workers) as pool:
        for i,q in enumerate(pool.map(measure,[(*e,folder) for e in jobs],chunksize=2),1):
            rows.append(q['coverage'])
            events.extend(q['events'])
            weak.extend(q['weak'])
            if q['review']:
                checked.append(q['review'])
            for name,h in q['pins'].items():
                assert pins.setdefault(name,h)==h
            outputs['fits/'+q['coverage']['source_id']+'.json']=q['sha256']
            if i%100==0:
                print('Checked',i,len(events),len(checked),flush=True)
    assert len({q['event_id'] for q in events})==len(events)
    assert sum(r['positive'] for r in rows)==sum(e['kind']=='single' for e in events)
    stats=dict(stars=len(rows),negative_references=sum(r['sectors'] for r in rows),
               sap_negative=sum(r['changed_sap'] for r in rows),
               tested=sum(r['all_sectors'] for r in rows),events=Counter(e['kind'] for e in events),
               priorities=Counter(e['priority'] for e in events),weak=Counter(e['direction'] for e in weak),
               coherent=len(checked),inspect=sum(e['inspect'] for e in checked),
               bls=sum(r['bls'] is not None for r in rows))
    tables=folder if smoke else CAT
    for name,items in [('polarity.csv',rows),('polarity_events.csv.gz',events),
                       ('polarity_weak.csv',weak),('polarity_coherent.csv',checked)]:
        write(tables/name,items)
        outputs[name]=sha(tables/name)
    dump(folder/'checks.json',dict(inputs=pins,files=outputs,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))
