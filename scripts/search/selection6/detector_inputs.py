"""Stage the PRF interpolation grid and full control-star observation sequences."""
import argparse
import re
import time
from unittest.mock import patch

from astropy.io import fits
import numpy as np

from scripts.common.archive import http
from . import CAT, OUT, ROOT, load, sha
from . import imaging, image_visits
from .epoch_checks import pin
from .roster import records


BASE=ROOT/'data/raw/prf'
SOURCE='https://archive.stsci.edu/missions/tess/models/prf_fitsfiles/'
FIELDS=OUT/'detector_inputs/controls'


def stage(url,path,check):
    if path.is_file():
        check(path)
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.s6part')
    for i in range(4):
        status=http(url,tmp,max_time=90)
        if status['http_status']=='200' and not status['curl_exit']:
            check(tmp)
            if path.exists():
                assert sha(path)==sha(tmp)
            else:
                tmp.replace(path)
            return
        time.sleep(5+8*i)
    raise RuntimeError((url,status))


def models(index):
    names=[f for f in re.findall(r'href="([^"/]+-row\d{4}-col\d{4}\.fits)"',index.read_text())
           if '-phot-' not in f]
    assert len(set(names))==len(names)==25,index
    assert all(re.fullmatch(r'[A-Za-z0-9._-]+',f) for f in names)
    return sorted(names)


def valid(path):
    with fits.open(path) as f:
        assert f[0].data.shape==(117,117) and np.isfinite(f[0].data).all()


def grid(pins,obtain=False):
    for epoch in ['start_s0004','start_s0001']:
        for cam in range(1,5):
            for ccd in range(1,5):
                part=f'cam{cam}_ccd{ccd}'
                url=SOURCE+epoch+'/'+part+'/'
                index=BASE/f'{epoch}_{part}.html'
                if obtain:
                    stage(url,index,models)
                pin(pins,index)
                for filename in models(index):
                    file=BASE/epoch/part/filename
                    if obtain:
                        stage(url+filename,file,valid)
                    pin(pins,file)
                if obtain:
                    print('PRF',epoch,part,len(pins),flush=True)


def locate(sid,s):
    name=f's{s:04d}.json'
    places=[*image_visits.SOURCES,OUT/'conditional/imaging',OUT/'alternative/imaging',FIELDS]
    return next((d/sid/name for d in places if (d/sid/name).is_file()),FIELDS/sid/name)


def controls(pins,obtain=False):
    output={}
    file=CAT/'controls.csv'
    pin(pins,file)
    for r in records(file):
        sid=r['source_id']
        ledger=OUT/'ledger/targets'/(sid+'.json')
        pin(pins,ledger)
        star=load(OUT/'targets'/ledger.name)['match']
        assert star['source_id']==sid and star['tic_id']==r['tic_id']
        keep={}
        for row in load(ledger)['sectors']:
            if not row['usable']:
                continue
            s=row['sector']
            path=locate(sid,s)
            if obtain and not path.is_file():
                path.parent.mkdir(exist_ok=True,parents=True)
                print('Control',star['tic_id'],s,flush=True)
                with patch.object(imaging,'FIELDS',FIELDS):
                    for i in range(4):
                        try:
                            imaging.cube(star,s)
                        except Exception as exc:
                            if i==3:
                                raise
                            print('Retry',repr(exc)[:100],flush=True)
                            time.sleep(5+5*i)
                        else:
                            break
            pin(pins,path)
            data=load(path)
            assert data['source_id']==sid and data['sector']==s
            pin(pins,ROOT/data['path'],data['sha256'])
            assert s not in keep
            keep[s]=dict(sector=s,file=data['path'],raw_sha256=data['sha256'],source_id=sid,
                         tic_id=r['tic_id'],control=True)
        output[sid]=keep
    assert len(output)==4
    return output


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['controls','grid'])
    cli.add_argument('--fetch',action='store_true')
    args=cli.parse_args()
    pins={}
    results=dict(controls=controls,grid=grid)[args.mode](pins,args.fetch)
    print(args.mode,len(pins),[len(v) for v in (results or {}).values()],flush=True)
