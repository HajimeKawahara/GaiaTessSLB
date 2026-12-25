"""Query ZTF DR24 HATS for the TESS leads using public IRSA Parquet ranges.

Download the object positions first. Read light curves only from row groups
with at least one object in a 36 arcsec cone. Use no credentials. Preserve
every byte range, the range request and the source ETag for offline checks.
"""
import argparse
import csv
import tempfile
import time

import numpy as np
from astropy_healpix import HEALPix
import astropy_healpix
from astropy.coordinates import SkyCoord
import astropy.units as u
import pyarrow
import pyarrow.parquet as pq
import requests

from . import ROOT, OUT, load, dump, sha
from .ground_fetch import SOURCES

CATALOG = 'https://ipac-irsa-ztf.s3.us-east-1.amazonaws.com/ztf/enhanced/dr24/lc/hats/ztf_dr24_lc-hats'
DEST = OUT/'ground/DR24'
CONE = 36.
BLOCK = 20_000_000
POS = ['objra','objdec','objectid','filterid','nepochs','fieldid','rcid']
LIGHT = ['lightcurve.'+v for v in ['hmjd','mag','magerr','catflags']]


def block(session,url,dest,request,etag=None,fetch=False):
    dest.mkdir(exist_ok=True,parents=True)
    name = dest/('range'+request)
    info = name.with_suffix('.json')
    if not info.exists():
        if not fetch:
            raise FileNotFoundError(info)
        headers = {'Range':'bytes='+request}
        if etag is not None:
            headers['If-Match'] = etag
        for attempt in range(4):
            try:
                r = session.get(url,headers=headers,timeout=(20,160))
                r.raise_for_status()
                assert r.status_code==206
                low,whole = r.headers['Content-Range'].split('/')
                start,last = [int(n) for n in low.split()[1].split('-')]
                assert len(r.content)==last-start+1
                assert etag is None or r.headers['ETag']==etag
                name.write_bytes(r.content)
                dump(info,dict(request=request,first=start,stop=last+1,size=int(whole),
                               sha256=sha(name),etag=r.headers['ETag'],url=url))
                break
            except requests.RequestException as exc:
                if attempt==3:
                    raise
                print('retry',repr(exc)[:100],flush=True)
                time.sleep(8*(attempt+1))
    m = load(info)
    assert m['url']==url and m['request']==request and (etag is None or m['etag']==etag)
    if request.startswith('-'):
        assert m['first']==m['size']+int(request) and m['stop']==m['size']
    else:
        assert request==f"{m['first']}-{m['stop']-1}"
    assert sha(name)==m['sha256'] and name.stat().st_size==m['stop']-m['first']
    return name,m


def partitions(path,star):
    result = []
    with path.open() as f:
        parts = list(csv.DictReader(f))
    for order in sorted(set(int(q['Norder']) for q in parts)):
        hp = HEALPix(nside=2**order,order='nested',frame='icrs')
        sky = set(hp.cone_search_skycoord(star,CONE*u.arcsec))
        result.extend(q for q in parts if int(q['Norder'])==order and int(q['Npix']) in sky)
    return result


def chunks(meta,columns):
    ranges = []
    for j in range(meta.num_columns):
        col = meta.column(j)
        if not any(col.path_in_schema==s or col.path_in_schema.startswith(s+'.') for s in columns):
            continue
        lo = min(col.data_page_offset,col.dictionary_page_offset) if col.has_dictionary_page else col.data_page_offset
        hi = lo+col.total_compressed_size
        if ranges and ranges[-1][1]==lo:
            ranges[-1] = (ranges[-1][0],hi)
        else:
            ranges.append((lo,hi))
    for lo,hi in ranges:
        for pos in range(lo,hi,BLOCK):
            yield f'{pos}-{min(hi,pos+BLOCK)-1}'


def inspect(session,part,star,files,fetch):
    label = 'Norder={Norder}/Dir={Dir}/Npix={Npix}/part0.snappy.parquet'.format(**part)
    url = CATALOG+'/dataset/'+label
    dest = DEST/label
    print('checking',label,flush=True)
    with tempfile.TemporaryFile() as sparse:
        def obtain(request,tag=None):
            name,m = block(session,url,dest,request,tag,fetch)
            files[str(name.relative_to(ROOT))] = m['sha256']
            info = name.with_suffix('.json')
            files[str(info.relative_to(ROOT))] = sha(info)
            sparse.seek(m['first'])
            sparse.write(name.read_bytes())
            sparse.flush()
            return m
        sparse.write(b'PAR1')
        foot = obtain('-65536')
        tag = foot['etag']
        pf = pq.ParquetFile(sparse)
        assert pf.metadata.num_rows==int(part['num_rows'])
        found = []
        for j in range(pf.num_row_groups):
            group = pf.metadata.row_group(j)
            for request in chunks(group,POS):
                obtain(request,tag)
            table = pf.read_row_group(j,columns=POS,use_threads=False)
            assert set(table.column_names)==set(POS)
            sky = SkyCoord(table['objra'].to_numpy().astype(float),
                           table['objdec'].to_numpy().astype(float),unit='deg')
            sep = sky.separation(star).arcsec
            indices = np.flatnonzero(sep<=CONE)
            if not len(indices):
                continue
            print('row group',j,'separations',np.round(sep[indices],2),flush=True)
            for request in chunks(group,LIGHT):
                obtain(request,tag)
            lights = pf.read_row_group(j,columns=LIGHT,use_threads=False)['lightcurve']
            for k in indices:
                meta = {n:table[n][int(k)].as_py() for n in POS}
                values = lights[int(k)].as_py()
                assert set(values)=={q.split('.')[1] for q in LIGHT}
                assert {len(x) for x in values.values()}=={meta['nepochs']}
                found.append(dict(meta,objectid=str(meta['objectid']),sep_arcsec=sep[k],values=values))
            del lights
    return found


def run(fetch):
    DEST.mkdir(exist_ok=True,parents=True)
    session = requests.Session()
    catalog = DEST/'partition_info.csv'
    if not catalog.is_file() and fetch:
        r = session.get(CATALOG+'/partition_info.csv',timeout=90)
        r.raise_for_status()
        catalog.write_bytes(r.content)
    files = {str(catalog.relative_to(ROOT)):sha(catalog)}
    outputs = {}
    for sid in SOURCES:
        path = OUT/'targets'/(sid+'.json')
        t = load(path)['match']
        files[str(path.relative_to(ROOT))] = sha(path)
        star = SkyCoord(float(t['ra']),float(t['dec']),unit='deg')
        parts = partitions(catalog,star)
        print('TIC',t['tic_id'],len(parts),'HATS partitions',flush=True)
        found = []
        for part in parts:
            found.extend(inspect(session,part,star,files,fetch))
        assert len(found)==len({x['objectid'] for x in found})
        print(t['tic_id'],'objects',len(found),'observations',sum(r['nepochs'] for r in found))
        if not fetch:
            output = DEST/(sid+'.json')
            dump(output,dict(source_id=sid,tic_id=t['tic_id'],parts=parts,objects=found))
            outputs[output.name] = sha(output)
    meta = dict(inputs=files,base=CATALOG,outputs=outputs,cone_arcsec=CONE,
                reader=pyarrow.__version__,healpix=astropy_healpix.__version__)
    dump(DEST/('input.json' if fetch else 'checks.json'),meta)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    run(**vars(cli.parse_args()))
