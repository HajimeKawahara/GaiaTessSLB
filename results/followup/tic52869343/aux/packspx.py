"""Check the footprint join, downloads and hashes before archiving SPHEREx cutouts."""
import tarfile
from getspx import *
from acquire import hashlib,json
def fixed(t):
    t.uid=t.gid=t.mtime=0
    t.uname=t.gname=''
    t.mode=0o644
    return t
pairs=sorted(data())
paths=[]
for name,url in pairs:
    p,q=R/name,R/(name+'.req')
    a=json.loads(q.read_text())
    if not (p.is_file() and a['url']==url and a['http_status']=='200' and not a['curl_exit']):
        print('missing',name)
        continue
    assert p.read_bytes()[:8]==b'SIMPLE  ' and hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256']
    paths.extend([q,p])
assert len(paths)==2*506, len(paths)//2
with tarfile.open(R/'spx.tar','w',format=tarfile.GNU_FORMAT) as tar:
    for p in paths:tar.add(p,arcname=p.relative_to(R),filter=fixed)
print(len(paths)//2,(R/'spx.tar').stat().st_size)
