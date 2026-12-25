"""Batch the public DR4 DataLink requests and check the split against the original.

Archive large responses once. Derive the nine columns used by the
astrometric model per source. Keep the original response and header.
CSV splits keep all fields as strings. No float conversion of Gaia IDs.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import time
from urllib.parse import urlencode

import numpy as np
from astropy.table import Table
from scripts.common.archive import http
from . import OUT, ROOT, dump, load, sha
from . import epoch_inputs as source
from .epoch_inputs import DEST, PRODUCTS

ARCHIVE = DEST/'bundles'
SPLITS = DEST/'split'
CHECK = DEST/'bundle_test'
AL = ('source_id transit_id obs_time_tcb scan_pos_angle centroid_pos_al '
      'centroid_pos_error_al used_by_agis_al obs_time_bary_corr parallax_factor_al').split()
KIND = {v[0]:k for k,v in PRODUCTS.items()}


def files():
    for folder in [CHECK, ARCHIVE]:
        for p in sorted(folder.glob('*.request.json')):
            r = load(p)
            if r.get('complete'):
                kind = KIND[r['parameters']['RETRIEVAL_TYPE']]
                yield kind,p,r


def read(path,kind,ids):
    if kind=='epoch_astrometry':
        t = Table.read(path,format='votable')
        cols = [np.asarray(t[k],str) for k in ('source_id','transit_id')]
        assert set(AL).issubset(t.colnames)
    else:
        with path.open(newline='') as f:
            t = list(csv.DictReader(f))
        assert all(None not in r and None not in r.values() for r in t)
        cols = [[r[k] for r in t] for k in ('source_id','transit_id')]
    assert set(cols[0])==set(ids)
    assert len(t)==len(set(zip(*cols,strict=True)))
    return t


def get(kind,ids,method):
    assert 1<=len(ids)<=40 and len(ids)==len(set(ids))
    stamp = datetime.now(timezone.utc)
    name = stamp.strftime('%Y%m%dT%H%M%S%f')+'_'+kind
    file = ARCHIVE/(name+('.csv' if kind=='epoch_rv' else '.vot'))
    form = dict(ID=','.join(ids),RELEASE='Gaia DR4',RETRIEVAL_TYPE=PRODUCTS[kind][0],
                LINKING_PARAMETER='SOURCE_ID',FORMAT=PRODUCTS[kind][1],DATA_STRUCTURE='DATAMODEL_GAIA')
    url = 'https://gea.esac.esa.int/data-server/data'
    if method=='GET':
        result = http(url+'?'+urlencode(form),file,max_time=750)
    else:
        result = http(url,file,form=form,max_time=750)
    report = dict(parameters=form,method=method,time_utc=stamp.isoformat(),response=result,
                  duration_s=(datetime.now(timezone.utc)-stamp).total_seconds(),complete=False)
    if result['http_status']=='200' and result['curl_exit']==0:
        try:
            table = read(file,kind,ids)
        except (AssertionError,KeyError,ValueError,OSError) as err:
            report['error'] = repr(err)
        else:
            report.update(complete=True,rows=len(table),sha256=sha(file),path=str(file.relative_to(ROOT)))
    dump(file.with_suffix('.request.json'),report)
    print(stamp.isoformat(),kind,len(ids),method,result['http_status'],result['curl_exit'],
          report.get('rows'),round(report['duration_s'],2),report.get('error',''),flush=True)
    return report['complete']


def fetch(passes,first):
    done = {(sid,kind) for kind,p,r in files() for sid in r['parameters']['ID'].split(',')}
    wanted = [r for r in source.inventory() if r['outcome']=='missing']
    priority = ['349091983','182273653','341688154','39389250','43049934','319259194','153838604',
                '8919204','157250996','398879802','22388285']
    wanted.sort(key=lambda r:(r['tic_id'] not in priority,r['no_nss_solution']!='True',
                              r['no_astro_two_body']!='True'))
    jobs = []
    for kind,size in [('epoch_rv',36),('epoch_astrometry',16)]:
        ids = [r['source_id'] for r in wanted if r['kind']==kind and (r['source_id'],kind) not in done]
        if first and kind=='epoch_astrometry':
            ids = [sid for sid in ids if sid not in first]
        print(kind,len(ids),flush=True)
        jobs.extend((kind,ids[i:i+size]) for i in range(0,len(ids),size))
    for j in range(passes):
        again = []
        for i,(kind,group) in enumerate(jobs):
            ids = [sid for sid in group if not source.locate(sid,kind)]
            if not ids:
                continue
            ok = get(kind,ids,'POST' if (i+j)%2==0 else 'GET')
            if not ok:
                again.append((kind,ids))
            time.sleep(10.)
        jobs = again
        print('pass',j+1,'pending in batches',sum(len(g) for k,g in jobs),flush=True)
        if not jobs:
            break
        if j+1<passes:
            time.sleep(65.)


def verify_al(a,b):
    for z in [a,b]:
        z.sort('transit_id')
    for k in AL:
        np.testing.assert_equal(np.ma.getmaskarray(a[k]),np.ma.getmaskarray(b[k]))
        if a[k].dtype.kind=='O' or b[k].dtype.kind=='O':
            for x,y in zip(a[k],b[k],strict=True):
                np.testing.assert_equal(x,y)
        else:
            np.testing.assert_equal(np.asarray(a[k]),np.asarray(b[k]))


def split(t,sid,kind):
    stream = io.BytesIO()
    if kind=='epoch_astrometry':
        one = t[np.asarray(t['source_id'],str)==sid][AL]
        one.write(stream,format='votable')
        stream.seek(0)
        check = Table.read(stream,format='votable')
        verify_al(one,check)
    else:
        one = [r for r in t if r['source_id']==sid]
        output = io.StringIO(newline='')
        writer = csv.DictWriter(output,fieldnames=list(t[0]))
        writer.writeheader()
        writer.writerows(one)
        stream.write(output.getvalue().encode())
        output.seek(0)
        assert list(csv.DictReader(output))==one
    return one,stream.getvalue()


def normalize(smoke):
    store = OUT/'smoke/epoch_split' if smoke else SPLITS
    pins = {}
    outputs = {}
    counts = Counter()
    duplicates = []
    sources = {}
    for kind,p,r in files():
        form = r['parameters']
        assert form['FORMAT']==PRODUCTS[kind][1] and form['RELEASE']=='Gaia DR4'
        assert form['LINKING_PARAMETER']=='SOURCE_ID' and form['DATA_STRUCTURE']=='DATAMODEL_GAIA'
        assert r['response']['http_status']=='200' and r['response']['curl_exit']==0
        file = ROOT/r['path']
        assert file.resolve().is_relative_to(DEST) and sha(file)==r['sha256']
        pins[str(p.relative_to(ROOT))] = sha(p)
        pins[r['path']] = r['sha256']
        ids = form['ID'].split(',')
        rows = read(file,kind,ids)
        assert len(rows)==r['rows']
        for sid in ids:
            assert sid.isdecimal() and str(int(sid))==sid
            one,data = split(rows,sid,kind)
            direct = source.locate(sid,kind)
            if direct is not None and direct[0]!=SPLITS:
                _,req,raw = direct
                for f in (req,raw):
                    pins[str(f.relative_to(ROOT))] = sha(f)
                alt = read(raw,kind,[sid])
                if kind=='epoch_astrometry':
                    verify_al(one,alt)
                else:
                    assert sorted(one,key=lambda x:x['transit_id'])==sorted(alt,key=lambda x:x['transit_id'])
                duplicates.append([kind,sid])
            assert (kind,sid) not in sources
            sources[kind,sid] = r['path']
            folder = store/sid
            folder.mkdir(parents=True,exist_ok=True)
            filename = folder/(kind+file.suffix)
            filename.write_bytes(data)
            output = dict(source_id=sid,complete=True,rows=len(one),parameters=dict(form,ID=sid),
                          path=str(filename.relative_to(ROOT)),sha256=sha(filename),
                          derived_from=r['path'],source_sha256=r['sha256'],
                          original_request=str(p.relative_to(ROOT)),original_request_sha256=sha(p),
                          projection=AL if kind=='epoch_astrometry' else None)
            q = filename.with_suffix('.request.json')
            dump(q,output)
            for f in (filename,q):
                outputs[str(f.relative_to(store))] = sha(f)
            counts[kind] += 1
        print(file.name,len(ids),len(rows),flush=True)
    print(counts,len(duplicates),'matching single products',flush=True)
    dump(store/'checks.json',dict(duplicates=duplicates,summary=counts,inputs=pins,outputs=outputs))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--passes',type=int,default=5)
    cli.add_argument('--omit-test',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    args = cli.parse_args()
    if args.fetch:
        first = load(CHECK/'epoch_astrometry1.request.json')['parameters']['ID'].split(',') if args.omit_test else []
        fetch(args.passes,first)
    else:
        normalize(args.smoke)
