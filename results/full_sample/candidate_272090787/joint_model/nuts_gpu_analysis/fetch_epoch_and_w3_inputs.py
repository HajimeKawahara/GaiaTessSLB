import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import requests

root=Path('/home/kawahara/GaiaTessSLB/data/raw')
source='5213080743808714112'
query="""SELECT designation,ra,dec,w1mpro,w1sigmpro,w1snr,w2mpro,w2sigmpro,w2snr,w3mpro,w3sigmpro,w3snr,w4mpro,w4sigmpro,w4snr,ph_qual,cc_flags,ext_flg,w3rchi2,nb,na FROM allwise_p3as_psd WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',115.74719130977996,-77.18863482450332,0.001388888889))"""
jobs=[
    ('https://gea.esac.esa.int/data-server/data',
     {'ID':source,'RELEASE':'Gaia DR4','RETRIEVAL_TYPE':'EPOCH_ASTROMETRY','DATA_STRUCTURE':'RAW','FORMAT':'votable','LINKING_PARAMETER':'SOURCE_ID'},
     root/'candidate_272090787_epoch_astrometry/epoch_astrometry_response.bin'),
    ('https://irsa.ipac.caltech.edu/TAP/sync',
     {'REQUEST':'doQuery','LANG':'ADQL','FORMAT':'csv','QUERY':query,'MAXREC':'20'},
     root/'candidate_272090787_sed_check/allwise.csv'),
    ('https://svo2.cab.inta-csic.es/theory/fps/fps.php',{'ID':'WISE/WISE.W3'},
     root/'candidate_272090787_sed_check/wise_w3_response.xml'),
]
def fetch(job):
    url,params,path=job;path.parent.mkdir(parents=True,exist_ok=True)
    receipt=Path(str(path)+'.request.json')
    if path.exists() and receipt.exists():
        record=json.loads(receipt.read_text())
        if record.get('http_status')==200 and record.get('sha256')==hashlib.sha256(path.read_bytes()).hexdigest():
            return {'cached':True,'path':str(path),'bytes':path.stat().st_size}
    record={'url':url,'params':params,'requested_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        r=requests.get(url,params=params,timeout=(10,40))
        if len(r.content)>20*1024*1024:raise RuntimeError('Unexpectedly large single-target response')
        path.write_bytes(r.content)
        record.update(final_url=r.url,http_status=r.status_code,content_type=r.headers.get('Content-Type'),
                      bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest())
    except Exception as exc:record['error']=str(exc)
    receipt.write_text(json.dumps(record,indent=2)+'\n')
    return dict(record,path=str(path))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    for result in executor.map(fetch,jobs):print(json.dumps(result),flush=True)
