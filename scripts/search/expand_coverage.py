"""Audit every assessed target against TESScut and search missing sectors.

Keep the historical assessment ledger unchanged until new triggers are vetted.
Archive failures are unresolved, never equivalent to no observations.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlencode

from scripts.common.archive import ROOT, RAW, http, mast
from scripts.common.pulse_search import write_csv

BATCH = 'coverage_extension_20261207'
OUT = ROOT / 'results' / BATCH
CACHE = RAW / BATCH


def read(path):
    return list(csv.DictReader(path.open())) if path.exists() else []


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def audit_one(row):
    sid = row['source_id']
    path = CACHE / (sid + '.json')
    record_path = CACHE / (sid + '.request.json')
    result = None
    if path.exists() and record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get('complete'):
            result = json.loads(path.read_text())
    if result is None:
        url = 'https://mast.stsci.edu/tesscut/api/v0.1/sector?' + urlencode(
            {'ra': row['ra'], 'dec': row['dec']})
        for attempt in range(2):
            response = http(url, path)
            try:
                result = json.loads(path.read_text())
                valid = response['http_status'] == '200' and response['curl_exit'] == 0 and isinstance(result.get('results'), list)
            except (ValueError, OSError):
                valid = False
            dump(record_path, {**response, 'complete': valid, 'attempt': attempt + 1})
            if valid:
                break
        if not valid:
            return {'source_id': sid, 'tic_id': row['tic_id'], 'complete': False, 'error': str(response)}
    sectors = sorted({int(s['sector']) for s in result['results']})
    prior = set(map(int, row.get('searched_sector_numbers', '').split()))
    return {'source_id': sid, 'tic_id': row['tic_id'], 'complete': True,
            'footprint_sectors': sectors, 'previously_searched_sectors': sorted(prior),
            'missing_sectors': sorted(set(sectors) - prior),
            'searched_outside_footprint': sorted(prior - set(sectors)),
            'response_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'results/all_assessed_status.csv'
    prior = OUT / 'prior_assessed_status.csv'
    if not prior.exists():
        prior.write_bytes(source.read_bytes())
    rows = read(prior)
    write_csv(OUT / 'targets.csv', rows)
    results = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = {pool.submit(audit_one, row): row['source_id'] for row in rows}
        for count, future in enumerate(as_completed(jobs), 1):
            try:
                result = future.result()
            except Exception as exc:
                result = {'source_id': jobs[future], 'complete': False, 'error': str(exc)}
            results.append(result)
            if count % 100 == 0 or not result['complete']:
                print('COVERAGE', count, '/', len(rows), 'missing pairs', sum(len(r.get('missing_sectors', [])) for r in results), flush=True)
    results.sort(key=lambda r: int(r['source_id']))
    dump(OUT / 'coverage_audit.json', results)
    missing = [{'source_id': r['source_id'], 'tic_id': r['tic_id'], 'sector': s}
               for r in results if r['complete'] for s in r['missing_sectors']]
    write_csv(OUT / 'missing_sectors.csv', missing)
    summary = {'targets': len(rows), 'successful_queries': sum(r['complete'] for r in results),
               'unresolved_queries': sum(not r['complete'] for r in results),
               'targets_with_missing_sectors': len({r['source_id'] for r in missing}),
               'missing_target_sector_pairs': len(missing),
               'prior_ledger_sha256': hashlib.sha256(prior.read_bytes()).hexdigest(),
               'scope': 'Current TESScut footprint minus historically searched sectors; footprint is not a guarantee of usable photometry.'}
    dump(OUT / 'coverage_summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def products_for_missing(row, sectors):
    observations = mast(BATCH + '_tic_' + row['tic_id'], 'Mast.Caom.Filtered',
                        {'columns': '*', 'filters': [{'paramName': 'target_name', 'values': [row['tic_id'], 'TIC ' + row['tic_id']]}]})
    products = []
    for obs in observations:
        uri = obs.get('dataURL') or ''
        if not uri.lower().endswith(('_lc.fits', '_llc.fits', '-lc.fits')):
            continue
        sector = int(obs.get('sequence_number') or 0)
        if sector not in sectors:
            continue
        products.append({'source_id': row['source_id'], 'tic_id': row['tic_id'], 'sector': sector,
                         'provenance': obs.get('provenance_name'), 'uri': uri,
                         'obsid': obs.get('obsid'), 't_exptime': obs.get('t_exptime')})
    priority = {'SPOC': 0, 'TESS-SPOC': 1, 'TARS': 2, 'QLP': 3}
    chosen = {}
    for p in sorted(products, key=lambda p: (priority.get(p['provenance'], 9), float(p['t_exptime'] or 1e9))):
        chosen.setdefault(p['sector'], p)
    return chosen


def search_target(args):
    row, item = args
    os.environ['GAIA_TESS_BATCH'] = BATCH
    from scripts.search.finish_sample import download_one, search_one
    from scripts.search.ffi_remaining import one as search_ffi
    try:
        products = products_for_missing(row, item['missing_sectors'])
    except Exception as exc:
        products = {}
        dump(OUT / 'query_errors' / (row['source_id'] + '.json'), {'error': str(exc)})
    results = []
    for sector in item['missing_sectors']:
        result = None
        if sector in products:
            downloaded = download_one(products[sector])
            if downloaded['complete']:
                result = search_one(downloaded['product'])
        if not result or not result.get('complete'):
            result = search_ffi((row, sector))
        results.append(result)
    return results


def search_missing():
    os.environ['GAIA_TESS_BATCH'] = BATCH
    rows = {r['source_id']: r for r in read(OUT / 'targets.csv')}
    audit_results = json.loads((OUT / 'coverage_audit.json').read_text())
    all_jobs = [r for r in audit_results if r.get('complete') and r['missing_sectors']]
    start = int(os.environ.get('GAIA_TESS_FFI_START', '0'))
    stop = int(os.environ.get('GAIA_TESS_FFI_STOP', str(len(all_jobs))))
    jobs = all_jobs[start:stop]
    block_limit = int(os.environ.get('GAIA_TESS_FFI_MAX_SECTORS', '0'))
    if block_limit:
        pending = []
        used = 0
        for item in jobs:
            remaining = []
            for sector in item['missing_sectors']:
                resolved = False
                for suffix in ['', '_ffi']:
                    path = OUT/'sectors'/f"{item['source_id']}_s{sector:04d}{suffix}.json"
                    if path.exists():
                        old = json.loads(path.read_text())
                        resolved |= old.get('complete', False) or any(note in old.get('error', '') for note in ['outside the CCD science region', 'TESScut unavailable for this target and sector'])
                if not resolved and used < block_limit:
                    remaining.append(sector); used += 1
            if remaining:
                pending.append({**item, 'missing_sectors': remaining})
        jobs = pending
        print('BLOCK selected sectors', used, 'targets', len(jobs), flush=True)

    results = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get('GAIA_TESS_FFI_WORKERS','8'))) as pool:
        pending = [pool.submit(search_target, (rows[item['source_id']], item)) for item in jobs]
        for count, future in enumerate(as_completed(pending), 1):
            results.extend(future.result())
            print('ADDITIONAL SEARCH', count, '/', len(jobs), 'sectors', len(results), flush=True)
    suffix = '' if start == 0 and stop >= len(all_jobs) and not block_limit else f'_{start}_{stop}'
    if block_limit:
        suffix += '_block_' + hashlib.sha256(json.dumps(jobs,sort_keys=True).encode()).hexdigest()[:12]
    dump(OUT / ('additional_search_results' + suffix + '.json'), results)
    good = [r for r in results if r.get('complete')]
    write_csv(OUT / ('searched_sectors' + suffix + '.csv'), [r['sector'] for r in good])
    write_csv(OUT / ('pulse_events' + suffix + '.csv'), [e for r in good for e in r['events']])
    print('FINISHED', len(good), '/', len(results), 'sectors; triggers', sum(e['score'] >= 6 for r in good for e in r['events']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['audit', 'search'])
    args = parser.parse_args()
    {'audit': audit, 'search': search_missing}[args.stage]()
