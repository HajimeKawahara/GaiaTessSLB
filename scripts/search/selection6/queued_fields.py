"""Resume public Gaia DR4 field queries using the archive queue.

Use exactly the original cone and columns. Retry only missing fields and
wait for each job before submitting the next. Work on the raw acquisition
area. The measurement jobs hash the resulting CSV and receipt together.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import time
from unittest.mock import patch

from scripts.common import archive
from . import load,sha,dump,imaging
from . import opportunity_images as images,opportunity_input as oi


def roster(group):
    if group=='opportunity':
        return images.STORE,oi.subset({})
    from . import pulse_input
    wd=group=='wd'
    stars,_=pulse_input.sample({},False,wd)
    store=(pulse_input.WD if wd else pulse_input.DATA)/'imaging'
    return store,[q for q in stars if not pulse_input.part(q)]


def retrieve(star,store):
    sid=star['source_id']
    dest=store/sid
    dest.mkdir(exist_ok=True,parents=True)
    csv=dest/'field.csv'
    rec=dest/'field.json'
    assert not rec.exists() and not csv.exists()
    query=imaging.QUERY.format(ra=float(star['ra']),dec=float(star['dec']))
    work=dest/'queued'
    work.mkdir(exist_ok=True)
    # A crowded cone can exceed the synchronous 30,000 row limit.
    # Keep truncated responses separate and never use them for a fit.
    old=work/'cone.csv'
    label='cone' if (work/'cone.request.json').is_file() else 'full'
    if old.is_file():
        with old.open('rb') as previous:
            if sum(1 for _ in previous)>=30001:
                label='full'
    limit=30000 if label=='cone' else 200000
    with patch.object(archive,'RAW',work),redirect_stdout(StringIO()):
        rows=archive.tap(label,query,maxrec=limit)
    resp=load(work/(label+'.request.json'))
    body=work/(label+'.csv')
    assert resp['query']==query and resp['complete'] and resp['sha256']==sha(body)
    ids={r['source_id'] for r in rows}
    assert sid in ids and len(ids)==resp['rows']==len(rows)<limit
    assert all(None not in r and None not in r.values() for r in rows)
    assert all(float(r['separation_deg'])<=.05000001 for r in rows)
    with csv.open('xb') as file:
        file.write(body.read_bytes())
    dump(rec,dict(query=query,sha256=sha(csv),rows=len(rows),maxrec=limit,method='TAP async',
                  requested_at_utc=resp['requested_at_utc']))
    check=images.neighbors(star,{})
    assert len(check)==len(rows)
    return len(rows)


def run(group,stop,check):
    store,stars=roster(group)
    with patch.object(images,'STORE',store):
        todo=[]
        for star in stars:
            try:
                images.neighbors(star,{})
            except FileNotFoundError:
                todo.append(star)
        print('Missing fields',len(todo),flush=True)
        if check:
            return
        errors=[]
        for i,r in enumerate(todo[:stop],1):
            sid=r['source_id']
            try:
                n=retrieve(r,store)
            except RuntimeError as exc:
                errors.append(sid)
                print('Retry queued',i,sid,str(exc).splitlines()[0][:95],flush=True)
                if 'still pending' in str(exc):
                    break
            else:
                print('Field queued',i,sid,n,flush=True)
            time.sleep(5.)
        if errors:
            raise RuntimeError('Still missing '+str(errors))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('group',choices=['opportunity','pulse','wd'])
    cli.add_argument('--stop',type=int)
    cli.add_argument('--check',action='store_true')
    run(**vars(cli.parse_args()))
