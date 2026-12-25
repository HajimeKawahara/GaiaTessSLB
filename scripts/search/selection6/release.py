"""Get the public OpenOrbit v2.4 files used by Selection 6, verifying the release."""
import json
import re

import requests

from . import RAW, sha
from .fetch import REFERENCE, DIGEST

MANIFEST='SHA256SUMS.txt'
PIN='8726caf01fff9bd7480ee0953d5c711655d08c953762a2117238b655abcea13e'
FILES=('README.txt','columns.csv','read_openorbit.py','covariance_precision.csv',
       'OpenOrbit_BH_candidates.csv','OpenOrbit_v2.4.fits')


def run():
    RAW.mkdir(parents=True,exist_ok=True)
    session=requests.Session()
    items={}
    def fetch(name,digest):
        path=RAW/name
        if path.exists():
            if sha(path)!=digest:
                raise ValueError(f'Inspect mismatched local file {name} before downloading again')
            return
        if not items:
            doc=session.get(REFERENCE,timeout=60)
            doc.raise_for_status()
            listing=json.JSONDecoder().raw_decode(doc.text.split('"items":',1)[1])[0]
            items.update({f['name']:f for f in listing if f['name'] in (*FILES,MANIFEST)})
        f=items[name]
        if not re.fullmatch(r'[0-9]+',str(f['id'])):
            raise ValueError('Unexpected file ID')
        link='https://caltech.app.box.com/index.php'
        params=dict(rm='box_download_shared_file',shared_name=REFERENCE.split('/')[-1],
                    file_id='f_'+str(f['id']))
        tmp=path.with_suffix(path.suffix+'.part')
        with session.get(link,params=params,timeout=(20,180),stream=True) as response:
            response.raise_for_status()
            with tmp.open('wb') as fp:
                for block in response.iter_content(1024**2):
                    fp.write(block)
        if tmp.stat().st_size!=int(f['itemSize']) or sha(tmp)!=digest:
            raise ValueError(f'Incorrect release bytes for {name}')
        tmp.replace(path)
    fetch(MANIFEST,PIN)
    digests={line.split()[1]:line.split()[0] for line in (RAW/MANIFEST).read_text().splitlines()}
    if digests[FILES[-1]]!=DIGEST:
        raise ValueError('Unexpected catalogue')
    for name in FILES:
        fetch(name,digests[name])
        print('Verified',name,digests[name],flush=True)


if __name__=='__main__':
    run()
