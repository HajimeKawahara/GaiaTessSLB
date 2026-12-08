"""Small cached clients for public Gaia TAP and MAST archive requests."""
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw'
RAW.mkdir(parents=True, exist_ok=True)


def http(url, output, form=None, max_time=45):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    args = ['curl', '-sS', '--connect-timeout', '10', '--max-time', str(max_time),
            '-D', str(output)+'.headers', '-o', str(output), '-w', '%{http_code}']
    if form is None:
        args += ['-L']
    else:
        args += ['--data', urllib.parse.urlencode(form)]
    if 'mast.stsci.edu/tesscut/' in url:
        # Share a four-request/second start limit across all local worker pools.
        with (RAW/'.tesscut_rate.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            lock.seek(0);last=lock.read().strip()
            delay=max(0.,float(last or 0)+.25-time.time())
            if delay:time.sleep(delay)
            lock.seek(0);lock.truncate();lock.write(str(time.time()));lock.flush()
            fcntl.flock(lock,fcntl.LOCK_UN)
    response = subprocess.run(args+[url], text=True, capture_output=True)
    return {'http_status': response.stdout, 'curl_exit': response.returncode,
            'error': response.stderr, 'url': url}


def tap(name, query, maxrec=10000):
    path = RAW / f'{name}.csv'
    record_path = RAW / f'{name}.request.json'
    if path.exists() and record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get('complete') and record['query'] == query:
            return list(csv.DictReader(path.open()))
    record = {'query': query, 'requested_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    if record_path.exists():
        old = json.loads(record_path.read_text())
        if old['query'] != query:
            raise ValueError(f'Query changed for cached name {name}')
        record = old
    if 'job_url' not in record:
        response_path = RAW / f'{name}.submit'
        response = http('https://gea.esac.esa.int/tap-server/tap/async', response_path,
                        {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv',
                         'QUERY':query,'MAXREC':maxrec,'PHASE':'RUN'})
        headers = Path(str(response_path)+'.headers').read_text()
        locations = re.findall(r'^location:\s*(.*)$', headers, re.M|re.I)
        record['submission'] = response
        if response['http_status'] != '303' or not locations:
            record_path.write_text(json.dumps(record, indent=2)+'\n')
            raise RuntimeError(f'TAP submission failed: {response}')
        record['job_url'] = locations[-1].strip()
        record_path.write_text(json.dumps(record, indent=2)+'\n')
        print('Submitted', name, record['job_url'], flush=True)
    for attempt in range(30):
        job_path = RAW / f'{name}.job.xml'
        status = http(record['job_url'], job_path)
        if status['http_status'] != '200':
            print('Job status unavailable', name, status, flush=True)
            time.sleep(5)
            continue
        root = ET.parse(job_path).getroot()
        phase = next(e.text for e in root.iter() if e.tag.split('}')[-1] == 'phase')
        print('TAP', name, phase, flush=True)
        if phase in ('ERROR','ABORTED'):
            raise RuntimeError(job_path.read_text())
        if phase == 'COMPLETED':
            result = next(e for e in root.iter() if e.tag.split('}')[-1] == 'result')
            url = result.attrib['{http://www.w3.org/1999/xlink}href']
            response = http(url, path, max_time=180)
            if response['http_status'] != '200' or response['curl_exit'] != 0:
                record.update(complete=False, result_response=response)
                record_path.write_text(json.dumps(record, indent=2)+'\n')
                raise RuntimeError(f'Result download failed: {response}')
            reader = csv.DictReader(path.open()); rows = list(reader)
            if 'source_id' not in (reader.fieldnames or []):
                raise RuntimeError(f'Invalid CSV: {path}')
            if any(None in row or any(value is None for value in row.values()) for row in rows):
                raise RuntimeError(f'Incomplete CSV row: {path}')
            if len(rows) >= maxrec:
                raise RuntimeError('MAXREC reached; result may be truncated')
            record.update(complete=True, rows=len(rows), result_url=url, result_response=response,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            record_path.write_text(json.dumps(record, indent=2)+'\n')
            print('Retrieved', name, len(rows), 'rows', flush=True)
            return rows
        time.sleep(5)
    raise RuntimeError(f'Job still pending; rerun to resume {name}')


def mast(name, service, params, pagesize=10000):
    path = RAW / 'mast' / f'{name}.json'
    if path.exists():
        try:result = json.loads(path.read_text())
        except (json.JSONDecodeError,UnicodeDecodeError):result = {}
        if result.get('status') == 'COMPLETE':
            if result.get('paging', {}).get('pagesFiltered', 1) > 1:
                raise RuntimeError('MAST result requires pagination')
            return result.get('data', [])
    request = {'service': service, 'params': params, 'format': 'json',
               'pagesize': pagesize, 'page': 1}
    response = http('https://mast.stsci.edu/api/v0/invoke', path,
                    {'request': json.dumps(request)})
    if response['http_status'] != '200' or response['curl_exit'] != 0:
        raise RuntimeError(f'MAST request failed: {response}')
    result = json.loads(path.read_text())
    if result.get('status') != 'COMPLETE':
        raise RuntimeError(f'MAST incomplete: {result}')
    if result.get('paging', {}).get('pagesFiltered', 1) > 1:
        raise RuntimeError('MAST result requires pagination')
    Path(str(path)+'.request.json').write_text(json.dumps(request, indent=2)+'\n')
    return result.get('data', [])
