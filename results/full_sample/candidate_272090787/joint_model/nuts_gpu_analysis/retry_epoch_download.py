import concurrent.futures, datetime, hashlib, json
from pathlib import Path
import requests
base=Path('/home/kawahara/GaiaTessSLB/data/raw/candidate_272090787_epoch_astrometry')
jobs=[
 ('https://gea.esac.esa.int/data-server/data',
  dict(ID='5213080743808714112',RELEASE='Gaia DR4',RETRIEVAL_TYPE='EPOCH_ASTROMETRY',DATA_STRUCTURE='INDIVIDUAL',FORMAT='votable',USE_ZIP_ALWAYS='true'),
  'epoch_astrometry_individual.zip'),
 ('https://gea.esac.esa.int/tap-server/tap/sync',
  dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY='SELECT source_id,has_epoch_astrometry FROM gaiadr4.all_source_flags WHERE source_id=5213080743808714112',MAXREC='2'),
  'availability_flags.csv'),
]
def fetch(job):
    url,params,name=job;path=base/name
    record=dict(url=url,params=params,requested_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    try:
        r=requests.get(url,params=params,timeout=(10,40));path.write_bytes(r.content)
        record.update(final_url=r.url,http_status=r.status_code,bytes=len(r.content),content_type=r.headers.get('Content-Type'),sha256=hashlib.sha256(r.content).hexdigest())
    except Exception as exc:record['error']=str(exc)
    Path(str(path)+'.request.json').write_text(json.dumps(record,indent=2)+'\n')
    return dict(path=str(path),**record)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    for result in pool.map(fetch,jobs):print(json.dumps(result),flush=True)
