from xpgrab import *
from astropy.table import Table
def work(pair):
    i,ids=pair
    path=R/f'xp4_control_{i:02}.vot'
    req=Path(str(path)+'.req')
    if req.is_file() and path.exists() and not json.loads(req.read_text())['curl_exit']:return
    u=dl('MEAN_SPECTRUM_XP').replace(sid,','.join(map(str,ids)))
    meta=http(u,path,max_time=600)
    meta.update(date=datetime.now(timezone.utc).isoformat(),sha256=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None)
    req.write_text(json.dumps(meta,indent=2))
    print(path,len(ids),meta['http_status'],meta['curl_exit'],flush=True)
    if not meta['curl_exit'] and meta['http_status']=='200':
        t=Table.read(path,format='votable')
        print('recovered',len(t),flush=True)
if __name__=='__main__':
    ids=candidates().source_id.to_numpy()
    with ThreadPoolExecutor(2) as pool:list(pool.map(work,[(i,ids[i:i+10]) for i in range(0,len(ids),10)]))
