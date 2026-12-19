"""Retrieve the public preliminary SB1 + edge-on astrometry selection."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET

OUT = Path(os.environ.get('GAIA_SELECTION3_OUTPUT',
    str(Path(__file__).resolve().parents[2]/'results/selection3_edgeon_20261212/archive')))
OUT.mkdir(parents=True, exist_ok=True)
TABLES = {'main': 'nss_two_body_orbit', 'supp': 'nss_two_body_orbit_supp'}
MAXREC = 50000
BASE = """n.solution_type='SB1' AND n.significance>10 AND n.gof<5
AND g.phot_g_mean_mag<13 AND g.parallax>0 AND g.parallax/g.parallax_error>10
AND g.logg>=3.5 AND x.mass_flame>0.3 AND x.mass_flame<30
AND x.radius_flame>0.2 AND x.radius_flame<20
AND n.period>0 AND n.period>={lo} AND n.period<{hi}
AND n.period_error>0
AND n.semi_amplitude_primary>0 AND n.eccentricity>=0 AND n.eccentricity<0.99"""
ASTRO = """a.solution_type IN ('Orbital','AstroSpectroSB1')
AND a.subtype IN ('Elliptical','Circular')
AND a.significance>10 AND a.gof<5
AND a.parallax>0 AND a.parallax/a.parallax_error>10
AND a.inclination>=80 AND a.inclination<=100
AND a.inclination_error>0 AND a.inclination_error<5
AND a.period_error>0
AND ABS(n.period-a.period)<=3*SQRT(n.period_error*n.period_error+a.period_error*a.period_error)
AND ABS(n.period-a.period)<=0.05*n.period"""
COMMON = ['solution_type','subtype','bit_index','period','period_error',
 'eccentricity','eccentricity_error','semi_amplitude_primary','semi_amplitude_primary_error',
 'arg_periastron','arg_periastron_error','t_periastron','t_periastron_error',
 'significance','gof','flags','correlations']
SB1 = COMMON + ['center_of_mass_velocity','center_of_mass_velocity_error']
ASTROMETRY = COMMON + ['inclination','inclination_error','semi_major_axis','semi_major_axis_error','parallax','parallax_error']
COLUMNS = ['n.source_id','g.ra','g.dec','g.phot_g_mean_mag','g.logg','g.teff',
 'g.parallax AS source_parallax','g.parallax_error AS source_parallax_error']
COLUMNS += ['x.'+k for k in ['mass_flame','mass_flame_lower','mass_flame_upper','radius_flame','radius_flame_lower','radius_flame_upper']]
COLUMNS += ['n.'+k+' AS sb1_'+k for k in SB1]
COLUMNS += ['a.'+k+' AS astro_'+k for k in ASTROMETRY]


def http(url, path, form=None, max_time=45):
    args = ['curl','-sS','--connect-timeout','10','--max-time',str(max_time),
            '-D',str(path)+'.headers','-o',str(path),'-w','%{http_code}']
    args += ['--data',urllib.parse.urlencode(form)] if form else ['-L']
    r = subprocess.run(args+[url],text=True,capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.strip())
    return r.stdout


def query_record(name, query, metadata, is_count=False):
    dest = OUT/(name+'.csv')
    receipt = OUT/(name+'.json')
    record = dict(name=name,query=query,requested_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                  maxrec=MAXREC,**metadata)
    if receipt.exists():
        old = json.loads(receipt.read_text())
        assert old['query']==query, 'Do not reuse a cache name for another query'
        record = old
        if old.get('complete'):
            old['csv_path'] = str(dest)
            assert hashlib.sha256(dest.read_bytes()).hexdigest()==old['sha256']
            return old
    try:
        if 'job_url' not in record:
            submit = OUT/(name+'.submit')
            status=http('https://gea.esac.esa.int/tap-server/tap/async',submit,
                        {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':query,'MAXREC':MAXREC,'PHASE':'RUN'})
            locations=re.findall(r'^location:\s*(.*)$',Path(str(submit)+'.headers').read_text(),re.M|re.I)
            if status!='303' or not locations:
                raise RuntimeError(f'TAP submission HTTP {status}: {submit.read_text()[:500]}')
            record['job_url']=locations[-1].strip()
            receipt.write_text(json.dumps(record,indent=2)+'\n')
            print('SUBMITTED',name,flush=True)
        failures=0
        for _ in range(60):
            job=OUT/(name+'.xml')
            try:
                status=http(record['job_url'],job)
                if status!='200':raise RuntimeError('Job HTTP '+status)
                root=ET.parse(job).getroot()
                phase=next(e.text for e in root.iter() if e.tag.split('}')[-1]=='phase')
            except Exception:
                failures+=1
                if failures>=3:raise
                time.sleep(3)
                continue
            record['phase']=phase
            if phase in ('ERROR','ABORTED'):
                raise RuntimeError('TAP phase '+phase+'; '+job.read_text()[-1200:])
            if phase=='COMPLETED':
                result=next(e for e in root.iter() if e.tag.split('}')[-1]=='result')
                url=result.attrib['{http://www.w3.org/1999/xlink}href']
                status=http(url,dest,max_time=180)
                if status!='200':raise RuntimeError('Result HTTP '+status)
                with dest.open(newline='') as stream:
                    reader=csv.DictReader(stream)
                    rows=list(reader)
                    expected='source_count' if is_count else 'source_id'
                    if expected not in reader.fieldnames:raise RuntimeError('Unexpected CSV header')
                    if any(None in r or any(v is None for v in r.values()) for r in rows):raise RuntimeError('Incomplete CSV row')
                if len(rows)>=MAXREC:raise RuntimeError('MAXREC reached: potential overflow')
                record.update(complete=True,row_count=len(rows),result_url=url,
                              sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),csv_path=str(dest),
                              columns=reader.fieldnames)
                if is_count:record['count']=int(rows[0]['source_count'])
                else:record['unique_sources']=len({r['source_id'] for r in rows})
                record.pop('error',None)
                receipt.write_text(json.dumps(record,indent=2)+'\n')
                print('RESULT',name,'rows',len(rows),'count',record.get('count'),'unique',record.get('unique_sources'),flush=True)
                return record
            time.sleep(3)
        raise RuntimeError('Polling budget exhausted; job can be resumed')
    except Exception as exc:
        record.update(complete=False,error=str(exc))
        receipt.write_text(json.dumps(record,indent=2)+'\n')
        print('ERROR',name,str(exc)[:250],flush=True)
        return record


def fetch(sb1,astro,lo,hi):
    name=f'{sb1}_{astro}_p{lo}_{hi}'
    query='SELECT '+', '.join(COLUMNS)+f' FROM gaiadr4.{TABLES[sb1]} AS n JOIN gaiadr4.gaia_source AS g ON n.source_id=g.source_id JOIN gaiadr4.ap_xp AS x ON n.source_id=x.source_id JOIN gaiadr4.{TABLES[astro]} AS a ON n.source_id=a.source_id WHERE '+BASE.format(lo=lo,hi=hi)+' AND '+ASTRO
    return query_record(name,query,dict(sb1_catalogue=sb1,astro_catalogue=astro,period_lo_days=lo,
                        period_hi_days_exclusive=hi,scope='Period-associated preliminary edge-on parent; not compact-companion identity or same-orbit confirmation.'))


def supp_count():
    query='SELECT COUNT(*) AS source_count FROM gaiadr4.nss_two_body_orbit_supp AS n JOIN gaiadr4.gaia_source AS g ON n.source_id=g.source_id JOIN gaiadr4.ap_xp AS x ON n.source_id=x.source_id WHERE '+BASE.format(lo=0,hi=1000)
    return query_record('supp_sb1_parent_count',query,dict(scope='Broad supplementary SB1 parent before any astrometric join.'),is_count=True)


def assemble(records):
    records = sorted(records, key=lambda r: r['name'])
    rows=[]
    for r in records:
        if not r.get('complete') or 'sb1_catalogue' not in r:continue
        with (OUT/(r['name']+'.csv')).open(newline='') as stream:
            rows += [dict(x,sb1_catalogue=r['sb1_catalogue'],astro_catalogue=r['astro_catalogue']) for x in csv.DictReader(stream)]
    rows.sort(key=lambda r: (int(r['source_id']), tuple(sorted(r.items()))))
    if rows:
        with (OUT/'joined_orbits.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=dict(scope='Preliminary period-associated edge-on SB1/astrometric parent only; no TESS search.',
                 records=records,joined_rows=len(rows),unique_sources=len({r['source_id'] for r in rows}),
                 all_requested_queries_complete=all(r.get('complete') for r in records),
                 assembled_csv=str(OUT/'joined_orbits.csv') if rows else None)
    if rows:summary['assembled_sha256']=hashlib.sha256((OUT/'joined_orbits.csv').read_bytes()).hexdigest()
    (OUT/'fetch_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('SUMMARY',json.dumps({k:v for k,v in summary.items() if k!='records'}),flush=True)


def main():
    records=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(supp_count):'count',pool.submit(fetch,'main','main',50,1000):'first'}
        for future in as_completed(jobs):records.append(future.result())
    count=next(r for r in records if r['name']=='supp_sb1_parent_count')
    parents=['main'] if count.get('complete') and count.get('count')==0 else ['main','supp']
    cases=[(n,a,lo,hi) for n in parents for a in TABLES for lo,hi in [(0,10),(10,50),(50,1000)] if (n,a,lo,hi)!=('main','main',50,1000)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(fetch,*case) for case in cases]
        for future in as_completed(jobs):records.append(future.result())
    assemble(records)

if __name__=='__main__':main()
