"""Download two published TESS self-lensing events for an independent control."""
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile
from scripts.common.archive import RAW, http


def main():
    manifest=[]
    for sector,epoch in [(41,2424.734),(56,2843.449)]:
        path=RAW/'tesscut'/f'slb3_s{sector}.zip'
        url='https://mast.stsci.edu/tesscut/api/v0.1/astrocut?'+urlencode({
            'ra':289.3738401756204,'dec':50.93430434281395,'x':7,'y':7,'units':'px','sector':sector})
        if not path.exists():
            response=http(url,path)
            if response['http_status']!='200' or response['curl_exit']!=0:raise RuntimeError(str(response))
        with ZipFile(path) as z:
            name=next(n for n in z.namelist() if n.endswith('.fits'))
            output=path.parent/Path(name).name
            if not output.exists():output.write_bytes(z.read(name))
        manifest.append({'sector':sector,'known_epoch_btjd':epoch,'url':url,
                         'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                         'epoch_reference':'https://arxiv.org/html/2401.01477'})
    (RAW/'tesscut/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Control cutouts available:',len(manifest))

if __name__=='__main__':main()
