"""Collect alternative public TESS light curves for the strongest forecasts.

For this check, select every source with a repeated positive prediction
on the held-season panel, plus the four controls, the two earlier follow-up
cases and the brightening that comes closest to the WD forecast filter.
TESS reductions share exposures. Download each public product only once.
"""
import argparse
from collections import Counter
import os
import math
import numpy as np
from pathlib import Path
import time
from urllib.parse import urlencode

from astropy.io import fits
from scripts.common.archive import RAW,http
from . import CAT,ROOT,OUT,dump,sha,load
from . import held_location
from .catalog import write
from .census import source
from .epoch_checks import pin

SERIES=('QLP','TESS-SPOC','SPOC','TARS','TASOC','TGLC','T16','GSFC-ELEANOR-LITE')
STORE=OUT/'alternate_lcs'
EXTRA={'274625582':'dense','382302753':'chord','441804342':'near threshold'}


def stars(pins):
    wanted={}
    for sid,clocks in held_location.panel(pins,False).items():
        r,=[v for v in clocks.values() if v['sign']=='1']
        if r['control_tic'] or 'forecast' in r['selection'].split():
            wanted[r['tic_id']]='reference' if r['control_tic'] else 'forecast'
    wanted.update(EXTRA)
    selected=[dict(r,selection=wanted[r['tic_id']]) for r in source(CAT/'census.csv.gz',pins) if r['tic_id'] in wanted]
    assert len(wanted)==len(selected) and {r['tic_id'] for r in selected}==set(wanted)
    return selected


def inventory(pins):
    plans=[]
    targets=[]
    filenames=set()
    for r in stars(pins):
        sid,tic=r['source_id'],r['tic_id']
        path=RAW/'mast'/('observations_tic_'+tic+'.json')
        pin(pins,path)
        data=load(path)
        assert data['status']=='COMPLETE'
        first=len(plans)
        for q in data['data']:
            uri=q.get('dataURL') or ''
            provider=q.get('provenance_name')
            if provider not in SERIES or not q.get('sequence_number'):
                continue
            if not uri.lower().endswith(('_lc.fits','_llc.fits','-lc.fits')):
                continue
            name=Path(uri).name
            assert uri.startswith('mast:') and name not in filenames and name.endswith('.fits')
            filenames.add(name)
            plans.append(dict(tic_id=tic,source_id=sid,sector=int(q['sequence_number']),
                         provenance=provider,uri=uri,filename=name,ra=r['ra'],dec=r['dec']))
        targets.append(dict(tic_id=tic,source_id=sid,selection=r['selection'],no_nss_solution=r['no_nss_solution'],
                            archive=len(data['data']),chosen=len(plans)-first))
    plans.sort(key=lambda x:(x['tic_id']!='140968070',int(x['tic_id']),x['sector'],x['provenance']))
    return targets,plans


def location(row):
    p=RAW/'lightcurves'/row['filename']
    return p if p.is_file() else STORE/row['filename']


def table(path):
    with fits.open(path) as hd:
        assert set(n.upper() for n in hd[1].columns.names) & {'TIME','TMID_BJD'}
        return len(hd[1].data)


def acquire(plans,examples=False):
    missing=[r for r in plans if not location(r).is_file()]
    if examples:
        missing=list({q['provenance']:q for q in reversed(missing)}.values())[::-1]
    print('Downloading',len(missing),flush=True)
    STORE.mkdir(parents=True,exist_ok=True)
    for attempt in range(4):
        retry=[]
        for i,row in enumerate(missing,1):
            p=location(row)
            if p.is_file():
                continue
            url='https://mast.stsci.edu/api/v0.1/Download/file?'+urlencode({'uri':row['uri']})
            tmp=p.with_suffix('.part')
            try:
                reply=http(url,tmp,max_time=120)
                if reply['http_status']!='200' or reply['curl_exit']!=0:
                    raise RuntimeError((reply['http_status'],reply['curl_exit']))
                n=table(tmp)
                os.replace(tmp,p)
                print('Got',attempt,i,row['tic_id'],row['provenance'],row['sector'],n,flush=True)
            except (OSError,RuntimeError,ValueError,AssertionError,IndexError,KeyError) as exc:
                print('Retry',attempt,i,row['filename'],str(exc)[:80],flush=True)
                retry.append(row)
        if not retry:
            return
        missing=retry
        if attempt<3:
            time.sleep(20.*(1+attempt))
    raise RuntimeError(str(len(missing))+' products are still missing')


def validate(row,file):
    with fits.open(file) as hd:
        head=hd[0].header
        tab=hd[1]
        names=[s.upper() for s in tab.columns.names]
        assert int(head['SECTOR'])==row['sector'],file
        key='TIC_ID' if 'TIC_ID' in head else 'TICID'
        tic=str(head.get(key,'')).strip()
        gaia=str(head.get('GAIADR3',head.get('GAIADR2',''))).strip()
        assert tic==row['tic_id'] or gaia==row['source_id'],(file,tic,gaia)
        ra,dec=float(head.get('RA_TARG',head.get('RA_OBJ'))),float(head.get('DEC_TARG',head.get('DEC_OBJ')))
        dx=(ra-float(row['ra'])+180.)%360.-180.
        sep=3600.*math.hypot(dx*math.cos(math.radians(dec)),dec-float(row['dec']))
        assert sep<15,(file,sep)
        timecol='TMID_BJD' if 'TMID_BJD' in names else 'TIME'
        time=np.asarray(tab.data[timecol],float)
        ok=np.isfinite(time)
        assert ok.any() and np.min(time[ok])>1300 and np.max(time[ok])<5000,file
        return dict(tic_header=tic,gaia_header=gaia,offset_arcsec=sep,samples=len(time),
                    first=np.min(time[ok]),last=np.max(time[ok]),time=timecol,columns=' '.join(names))


def run(check=False,fetch=False,examples=False,smoke=False):
    assert sum((check,fetch,examples,smoke))<=1
    pins={}
    targets,plans=inventory(pins)
    missing=Counter(q['provenance'] for q in plans if not location(q).is_file())
    print('Wanted',len(targets),len(plans),'missing',missing,flush=True)
    if fetch or examples:
        return acquire(plans,examples)
    if check:
        return
    assert not missing
    root=(OUT/'smoke' if smoke else OUT)/'pipeline_data'
    root.mkdir(exist_ok=True,parents=True)
    for row in plans:
        file=location(row)
        pin(pins,file)
        info=validate(row,file)
        row.update(path=file.relative_to(ROOT).as_posix(),sha256=sha(file),**info)
    files={}
    for name,items in [('candidates',targets),('products',plans)]:
        path=(root if smoke else CAT)/('pipeline_'+name+'.csv')
        write(path,items)
        files[path.name]=sha(path)
    counts=dict(stars=len(targets),available=sum(t['chosen']>0 for t in targets),products=len(plans),
                providers=Counter(q['provenance'] for q in plans),cadences=sum(q['samples'] for q in plans))
    dump(root/'checks.json',dict(files=files,inputs=pins,summary=counts))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('check','examples','fetch','smoke'):
        cli.add_argument('--'+arg,action='store_true')
    run(**vars(cli.parse_args()))
