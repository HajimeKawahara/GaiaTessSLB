"""Control light curves and an early MAST cache fill. No discovery decisions."""
import csv
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import argparse
from astropy.io import fits
import numpy as np
from . import CONTROL, OUT, FITS, ROOT, dump
from . import prepare
from .prior import baseline
from scripts.search.selection3_review import write_table

WORK = OUT/'pilot'


def targets():
    WORK.mkdir(parents=True,exist_ok=True)
    prepare.SAMPLES = WORK/'samples'
    prepare.SAMPLES.mkdir(exist_ok=True)
    prior = baseline()
    rows = defaultdict(list)
    for group in ('group000a','group000b'):
        with (OUT/'archive'/(group+'.csv')).open() as stream:
            for entry in csv.DictReader(stream):
                rows[int(entry['source_id'])].append(entry)
    # Use the same archived FLAME measurements as the previous work for the
    # one long-period control until its new TAP batch arrives.
    with (ROOT/'results/compact_extension_20261207/gaia_parameters.csv').open() as stream:
        for r in csv.DictReader(stream):
            sid = int(r['source_id'])
            if sid in CONTROL and not rows[sid] and r['solution_type']=='Orbital':
                rows[sid].append(r)
    jobs=[]
    with fits.open(FITS) as hdus:
        d = hdus[1].data.view(np.recarray)
        ids = d['source_id'].astype(np.int64)
        for sid,entries in rows.items():
            j = int(np.searchsorted(ids,sid))
            s = d[j]
            assert int(s['source_id'])==sid
            if sid not in CONTROL and (s['period_days']>=50 or sid in prior):
                continue
            meta = dict(source_id=str(sid),row_index=j,g_mag=float(s['phot_g_mean_mag']),
                        flag_bits=int(s['flag_bits']),period_days=float(s['period_days'])*prepare.TCB_RATE,
                        inclination_deg=float(s['inclination_deg']),
                        inclination_error_deg=float(s['sigma_inclination_deg']),other_types='',
                        nss_astro=prepare.nss(entries)['nss_astro'] if 'supp_type' in entries[0] else True)
            jobs.append((meta,entries[0]))
    jobs.sort(key=lambda v:int(v[0]['source_id']) not in CONTROL)
    result = []
    with ProcessPoolExecutor(8,initializer=prepare.initialize) as pool:
        for base,t in pool.map(prepare.select,jobs,chunksize=20):
            if t:
                result.append(t)
    assert set(CONTROL)<={int(x['source_id']) for x in result}
    result.sort(key=lambda r:(not r['control_tic'],-r['preliminary_score']))
    write_table(WORK/'stars.csv',result)
    print('Pilot rows',len(result),flush=True)


def inspect(row):
    from scripts.search.fetch_tess import inspect as lookup
    from scripts.search.expand_coverage import audit_one
    from scripts.search.download_lcs import download
    sid=row['source_id']
    path=WORK/'prefetch'/(sid+'.json')
    try:
        match,products=lookup(row,sample_path=ROOT/row['orbit_sample_path'])
        coverage=audit_one(dict(match,searched_sector_numbers=''))
        loaded = []
        for product in products:
            try:
                loaded.append(download(product)['path'])
            except Exception:
                continue
        item=dict(source_id=sid,tic_id=match['tic_id'],complete=coverage['complete'],
                  available=len(products),loaded=len(loaded))
    except Exception as exc:
        item=dict(source_id=sid,complete=False,error=str(exc)[:300])
    dump(path,item)
    return item


def prefetch():
    with (WORK/'stars.csv').open() as stream:
        jobs=[t for t in csv.DictReader(stream) if not t['control_tic']]
    with ProcessPoolExecutor(8) as pool:
        info=[]
        for x in pool.map(inspect,jobs,chunksize=1):
            info.append(x)
            if len(info)%100==0:
                print('Prefetch',len(info),sum(t['complete'] for t in info))
        write_table(WORK/'supplied_products.csv',info)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['targets','prefetch'])
    globals()[p.parse_args().stage]()
