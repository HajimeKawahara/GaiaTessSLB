"""Acquire the missing atmosphere grid, comparison bands and survey cutouts."""
from scripts.common.archive import http,ROOT
from concurrent.futures import ThreadPoolExecutor
import json,hashlib
from pathlib import Path
from zipfile import ZipFile
src=ROOT/'data/raw/candidate_382044802_sed'
urls={}
for name in ['galex','gaia_dr3','twomass','allwise']:
    obj=json.loads((src/(name+'.request.json')).read_text())
    urls[name+('.xml' if 'url' in obj else '.csv')]=obj.get('response',obj)['url'].replace('79.35052259248339','102.07364220091273').replace('-56.55281937425922','-33.017858286790904')
for metal in ['ckp00','ckm05']:
    for t in [5000,5250,5500,5750]:
        name=f'{metal}_{t}.fits'
        urls[name]=f'https://ssb.stsci.edu/trds/grid/ck04models/{metal}/{name}'
for s in [108,109,110]:
    urls[f's{s}_exact.zip']=f'https://mast.stsci.edu/tesscut/api/v0.1/astrocut?ra=102.07364220091273&dec=-33.017858286790904&x=7&y=7&units=px&sector={s}'
def get(item):
    name,url=item
    dest=Path('raw')/name
    rec=http(url,dest,max_time=180)
    print(name,rec['http_status'],flush=True)
    if dest.exists():
        rec['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
        if name.endswith('.zip'):
            with ZipFile(dest) as z:dest.with_suffix('.fits').write_bytes(z.read(z.namelist()[0]))
    return rec
with ThreadPoolExecutor(4) as pool:
    Path('raw/extra.json').write_text(json.dumps(list(pool.map(get,urls.items())),indent=2))
