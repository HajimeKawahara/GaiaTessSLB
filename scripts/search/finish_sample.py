"""Search a fixed Gaia target list; default to the remaining-231 batch.

Reuse the pilot detector and caches. Query, download, and search results are
checkpointed independently. Every available supported sector is searched;
there is no geometry/window threshold in this completion batch.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from scripts.common.archive import ROOT
from scripts.search.fetch_tess import inspect
from scripts.search.download_lcs import download
from scripts.common.pulse_search import prepare_spoc,search,fit_pulse,orbit_compatibility,actual_window_fraction,robust_sigma,write_csv,PROCESSED,BIN,DURATIONS

BATCH=os.environ.get('GAIA_TESS_BATCH','remaining231')
if not BATCH.replace('_','').isalnum():raise ValueError('Invalid batch name')
OUT=ROOT/'results'/BATCH
OUT.mkdir(parents=True,exist_ok=True)
for part in ['queries','products','sectors','plots']:(OUT/part).mkdir(exist_ok=True)
VERSION=hashlib.sha256((ROOT/'scripts/common/pulse_search.py').read_bytes()).hexdigest()
PARAMETERS={r['source_id']:r for r in csv.DictReader((OUT/'targets.csv').open())} if (OUT/'targets.csv').exists() else {}


def dump(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def targets():
    path=OUT/'targets.csv'
    if path.exists():return list(csv.DictReader(path.open()))
    if BATCH!='remaining231':raise ValueError('Create the fixed target list before starting this batch')
    searched={r['source_id'] for r in csv.DictReader((ROOT/'results/searched_sectors.csv').open())}
    rows=[r for r in csv.DictReader((ROOT/'results/ranked_candidates.csv').open()) if r['catalogue']!='control' and r['source_id'] not in searched]
    if len(rows)!=231:raise ValueError(f'Expected 231 fixed targets, found {len(rows)}')
    write_csv(path,rows);return rows


def query_one(row):
    path=OUT/'queries'/f"{row['source_id']}.json"
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('complete'):return old
    try:
        match,products=inspect(row)
        result={'source_id':row['source_id'],'complete':True,'match':match,'products':products}
    except Exception as exc:result={'source_id':row['source_id'],'complete':False,'error':str(exc)}
    dump(path,result);return result


def query_stage():
    rows=targets();results=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(query_one,r):r['source_id'] for r in rows}
        for k,future in enumerate(as_completed(jobs),1):
            result=future.result();results.append(result)
            print('QUERY',k,'/',len(rows),result['source_id'],'OK' if result['complete'] else result['error'][:150],flush=True)
    results.sort(key=lambda r:r['source_id'])
    write_csv(OUT/'tess_matches.csv',[r['match'] for r in results if r['complete']])
    write_csv(OUT/'tess_products.csv',[p for r in results if r['complete'] for p in r['products']])
    dump(OUT/'query_errors.json',[r for r in results if not r['complete']])
    print('QUERY COMPLETE',sum(r['complete'] for r in results),'matched;',sum(len(r.get('products',[])) for r in results),'sectors',flush=True)


def product_key(row):return f"{row['source_id']}_s{int(row['sector']):04d}"


def download_one(row):
    path=OUT/'products'/f'{product_key(row)}.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('complete') and (ROOT/old['product']['path']).exists():return old
    for attempt in range(2):
        try:
            product=download(row)
            result={'complete':True,'product':product};break
        except Exception as exc:
            result={'complete':False,'product':row,'error':str(exc)}
            if attempt==0:time.sleep(2)
    dump(path,result);return result


def download_stage():
    rows=list(csv.DictReader((OUT/'tess_products.csv').open()));results=[]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('GAIA_TESS_DOWNLOAD_WORKERS','4'))) as pool:
        jobs={pool.submit(download_one,r):r for r in rows}
        for k,future in enumerate(as_completed(jobs),1):
            result=future.result();results.append(result)
            if k%20==0 or not result['complete']:print('DOWNLOAD',k,'/',len(rows),'OK' if result['complete'] else result['error'][:180],flush=True)
    write_csv(OUT/'download_manifest.csv',[r['product'] for r in results if r['complete']])
    dump(OUT/'download_errors.json',[r for r in results if not r['complete']])
    print('DOWNLOAD COMPLETE',sum(r['complete'] for r in results),'/',len(rows),flush=True)


def download_live():
    target_count=len(targets());seen_queries=set();seen_products=set();pending={};results=[]
    with ThreadPoolExecutor(max_workers=int(os.environ.get('GAIA_TESS_DOWNLOAD_WORKERS','4'))) as pool:
        while True:
            for path in (OUT/'queries').glob('*.json'):
                if path.stem in seen_queries:continue
                query=json.loads(path.read_text());seen_queries.add(path.stem)
                for product in query.get('products',[]):
                    key=product_key(product)
                    if key in seen_products:continue
                    seen_products.add(key);pending[pool.submit(download_one,product)]=key
            if pending:
                done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    pending.pop(future);result=future.result();results.append(result)
                    if len(results)%20==0 or not result['complete']:
                        print('DOWNLOAD LIVE',len(results),'/',len(seen_products),'OK' if result['complete'] else result['error'][:150],flush=True)
            elif len(seen_queries)<target_count:time.sleep(5)
            if len(seen_queries)>=target_count and not pending:break
    write_csv(OUT/'download_manifest.csv',[r['product'] for r in results if r['complete']])
    dump(OUT/'download_errors.json',[r for r in results if not r['complete']])
    print('DOWNLOAD COMPLETE',sum(r['complete'] for r in results),'/',len(results),flush=True)


def search_one(row):
    sid=row['source_id'];sector=int(row['sector']);label=f"tic{row['tic_id']}_s{sector:04d}"
    if BATCH!='remaining231':label+=f'_gaia{sid}'
    path=OUT/'sectors'/f'{product_key(row)}.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old.get('complete') and old.get('version')==VERSION and old.get('sha256')==row['sha256']:return old
    try:
        expected_duration=float(PARAMETERS[sid]['duration_days'])
        requested_bin=1/144 if expected_duration<.12 else BIN
        data,meta=prepare_spoc(row,bin_days=requested_bin)
        bin_days=max(requested_bin,round(float(np.median(np.diff(data['time'])))*86400)/86400)
        durations=sorted(set([*DURATIONS,max(4*bin_days,min(1.8,expected_duration))]))
        meta.update(search_bin_days=bin_days,search_durations=json.dumps(durations))
        if len(data['time'])<50:raise ValueError('Fewer than 50 usable 30-minute bins')
        np.savez_compressed(PROCESSED/f'{label}.npz',**data)
        events,scales=search(data['time'],data['flux'],durations=durations,bin_days=bin_days)
        for e in events:
            e.update(source_id=sid,tic_id=row['tic_id'],sector=sector,label=label)
            e['orbit_overlap_fraction']=orbit_compatibility(sid,e['center_btjd'],e['duration_days'])
            sap=fit_pulse(data['time'],data['sap'],e['center_btjd'],e['duration_days'],bin_days=bin_days)
            e['sap_amplitude_ppm']=sap['amplitude_ppm'] if sap else None
            e['sap_local_snr']=sap['local_snr'] if sap else None
        summary={**row,**meta,'label':label,'usable_30min_bins':len(data['time']),
            'actual_window_fraction':actual_window_fraction(sid,data['time']),
            'point_to_point_ppm':robust_sigma(np.diff(data['flux']))/np.sqrt(2)*1e6,
            'largest_positive_score':max([e['score'] for e in events if e['sign']==1],default=0),
            'largest_negative_score':min([e['score'] for e in events if e['sign']==-1],default=0),
            'duration_scales':json.dumps(scales)}
        result={'complete':True,'version':VERSION,'sha256':row['sha256'],'sector':summary,'events':events}
    except Exception as exc:result={'complete':False,'product':row,'error':str(exc)}
    dump(path,result);return result


def search_stage():
    rows=list(csv.DictReader((OUT/'download_manifest.csv').open()));results=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('GAIA_TESS_SEARCH_WORKERS','6'))) as pool:
        jobs={pool.submit(search_one,r):r for r in rows}
        for k,future in enumerate(as_completed(jobs),1):
            result=future.result();results.append(result)
            if k%20==0 or not result['complete']:print('SEARCH',k,'/',len(rows),'OK' if result['complete'] else result['error'][:180],flush=True)
    save_search(results)


def save_search(results):
    events=[e for r in results if r['complete'] for e in r['events']]
    events.sort(key=lambda e:e['score'],reverse=True)
    write_csv(OUT/'pulse_events.csv',events)
    write_csv(OUT/'searched_sectors.csv',[r['sector'] for r in results if r['complete']])
    dump(OUT/'search_errors.json',[r for r in results if not r['complete']])
    print('SEARCH COMPLETE',sum(r['complete'] for r in results),'sectors;',sum(e['score']>=6 for e in events),'positive triggers',flush=True)


def search_live():
    target_count=len(targets());seen_queries=set();expected_products=set()
    seen=set();pending={};results=[]
    with ProcessPoolExecutor(max_workers=int(os.environ.get('GAIA_TESS_SEARCH_WORKERS','6'))) as pool:
        while True:
            for path in (OUT/'queries').glob('*.json'):
                if path.stem in seen_queries:continue
                query=json.loads(path.read_text());seen_queries.add(path.stem)
                expected_products.update(product_key(p) for p in query.get('products',[]))
            expected=len(expected_products)
            checkpoints=list((OUT/'products').glob('*.json'))
            for path in checkpoints:
                if path.stem in seen:continue
                item=json.loads(path.read_text())
                if not item.get('complete'):continue
                seen.add(path.stem)
                pending[pool.submit(search_one,item['product'])]=path.stem
            if pending:
                done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                for future in done:
                    key=pending.pop(future);result=future.result();results.append(result)
                    if len(results)%20==0 or not result['complete']:
                        print('SEARCH LIVE',len(results),'/',expected,key,'OK' if result['complete'] else result['error'][:150],flush=True)
            elif len(seen_queries)<target_count or len(checkpoints)<expected:
                time.sleep(5)
            if len(seen_queries)>=target_count and len(checkpoints)>=expected and not pending:break
    save_search(results)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['query','download','download-live','search','search-live'])
    stage=parser.parse_args().stage
    {'query':query_stage,'download':download_stage,'download-live':download_live,'search':search_stage,'search-live':search_live}[stage]()
