"""Download the 57 available sectors with a joint geometry/window fraction > 1%."""
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import re
from urllib.parse import urlencode
from astropy.io import fits
from scripts.common.archive import ROOT, RAW, http


def download(row):
    path=RAW/'lightcurves'/row['uri'].split('/')[-1]
    def validate(file):
        with fits.open(file) as hdul:
            if int(hdul[0].header.get('TICID',hdul[0].header.get('TIC_ID')))!=int(row['tic_id']):raise ValueError('TIC ID mismatch')
            if int(hdul[0].header['SECTOR'])!=int(row['sector']):raise ValueError('Sector mismatch')
            if not {'PDCSAP_FLUX','FLUX','SAP_FLUX','CORR_FLUX','FLUX_CORR'}.intersection(hdul[1].columns.names):raise ValueError('Unsupported flux columns')
            return len(hdul[1].data['TIME'])
    try:
        n=validate(path)
    except (OSError,ValueError,KeyError,IndexError):
        temporary=path.with_suffix('.fits.part')
        urls=[]
        match=re.fullmatch(r'tess\d+-s(\d{4})-(\d{16})-\d+-s_lc\.fits',path.name)
        if match:
            sector,tic=match.groups()
            folders='/'.join(tic[k:k+4] for k in range(0,16,4))
            urls.append('https://stpubdata.s3.amazonaws.com/tess/public/tid/s'+sector+'/'+folders+'/'+path.name)
        urls.append('https://mast.stsci.edu/api/v0.1/Download/file?'+urlencode({'uri':row['uri']}))
        failures=[]
        for url in urls:
            try:
                reply=http(url,temporary,max_time=45 if 's3.amazonaws.com' in url else 300)
                if reply['http_status']!='200' or reply['curl_exit']!=0:raise RuntimeError(str(reply))
                n=validate(temporary);temporary.replace(path)
                break
            except (OSError,ValueError,KeyError,IndexError,RuntimeError) as exc:
                failures.append(str(exc))
        else:raise RuntimeError('; '.join(failures))
    print('Downloaded',row['tic_id'],'sector',row['sector'],'cadences',n,flush=True)
    return {**row,'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    products=list(csv.DictReader((ROOT/'results/tess_products.csv').open()))
    selected=[p for p in products if float(p['joint_geometry_window_fraction'])>.01]
    manifest=[];errors=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(download,p):p for p in selected}
        for future in as_completed(jobs):
            try:manifest.append(future.result())
            except Exception as exc:errors.append({**jobs[future],'error':str(exc)})
    manifest.sort(key=lambda r:(r['source_id'],int(r['sector'])))
    with (ROOT/'results/download_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=manifest[0].keys());w.writeheader();w.writerows(manifest)
    (ROOT/'results/download_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    print('Finished',len(manifest),'sectors;',len(errors),'errors',flush=True)

if __name__=='__main__':main()
