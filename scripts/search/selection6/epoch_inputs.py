"""Resolve the Gaia epoch inputs of the repeated image sample without changing earlier trials.

Prefer existing exact-identity measurements. For uncached transits use
the same DR4 DataLink request as in the blind search. The two accepted
transport methods query the same product and are used one at a time.
"""
import argparse
from collections import Counter
from pathlib import Path
import time
from urllib.parse import parse_qsl, urlsplit

from . import OUT, CAT, ROOT, sha, load, dump
from .roster import records, index
from .catalog import write
from scripts.common.archive import http

DEST = OUT/'repeat_epochs'
CACHE = DEST/'followup'
PRODUCTS = {'epoch_astrometry':('EPOCH_ASTROMETRY','VOTABLE','epoch_astrometry_flag'),
            'epoch_rv':('EPOCH_PARAMETERS_RVS_SINGLE','CSV','epoch_rv_flag')}


def locate(sid,kind):
    for folder in [OUT/'followup',OUT/'windows/velocity/followup',OUT/'coherent/followup',CACHE,DEST/'split']:
        path = folder/sid/(kind+'.request.json')
        if not path.exists():
            continue
        x = load(path)
        if not x.get('complete'):
            continue
        assert x['source_id']==x['parameters']['ID']==sid and x['rows']
        assert x['parameters']['RELEASE']=='Gaia DR4' and x['parameters']['RETRIEVAL_TYPE']==PRODUCTS[kind][0]
        data = path.with_suffix('').with_suffix('.vot' if kind=='epoch_astrometry' else '.csv')
        assert data.name==Path(x['path']).name and sha(data)==x['sha256']
        return folder,path,data
    return None


def inventory():
    stars = index(CAT/'targets.csv')
    done = set()
    result = []
    for r in records(CAT/'repeated.csv'):
        sid = r['source_id']
        if sid in done:
            continue
        done.add(sid)
        t = stars[sid]
        assert r['sample']==t['sample']=='primary'
        for kind,(_,_,flag) in PRODUCTS.items():
            test = dict(source_id=sid,tic_id=r['tic_id'],kind=kind,flag=t[flag].lower()=='true',
                        no_nss_solution=t['no_nss_solution'],no_astro_two_body=t['no_astro_two_body'])
            hit = locate(sid,kind)
            if hit:
                folder,path,data = hit
                test.update(outcome='available',folder=str(folder.relative_to(ROOT)),rows=load(path)['rows'],
                            response=str(path.relative_to(ROOT)),digest=sha(path),
                            path=str(data.relative_to(ROOT)),sha256=sha(data))
            else:
                test['outcome'] = 'missing' if test['flag'] else 'unflagged'
            result.append(test)
    assert len(result)==518 and len(done)==259
    return result


def submit(url,path,max_time):
    target = urlsplit(url)
    assert target.netloc=='gea.esac.esa.int' and target.path=='/data-server/data'
    response = http('https://gea.esac.esa.int/data-server/data',path,form=dict(parse_qsl(target.query)),
                    max_time=max(max_time,180))
    return dict(response,method='POST')


def request(todo,passes):
    from scripts.fitting import fetch_candidate_epochs as get
    log = DEST/'progress.json'
    priority = ('349091983','182273653','341688154','39389250','43049934','319259194',
                '153838604','8919204','157250996','398879802','22388285')
    def score(r):
        tic = r['tic_id']
        return (priority.index(tic) if tic in priority else len(priority),
                r['no_nss_solution']!='True',r['no_astro_two_body']!='True')
    todo = sorted(todo,key=score)
    for k in range(passes):
        left = []
        for i,r in enumerate(todo):
            sid,kind = r['source_id'],r['kind']
            get.OUT = get.RAWOUT = CACHE/sid
            get.OUT.mkdir(parents=True,exist_ok=True)
            get.SID = sid
            get.http = submit if k%2 else http
            if not locate(sid,kind):
                status = get.fetch(kind,*PRODUCTS[kind][:2])
                if not status['complete']:
                    left.append(r)
                else:
                    assert locate(sid,kind)
                print('epoch',k,i,r['tic_id'],kind,status.get('rows'),status['response']['http_status'],flush=True)
                time.sleep(4)
            dump(log,dict(attempt=k+1,initial=len(todo),attempted=i+1,retry=len(left),pending=len(todo)-i-1+len(left)))
        todo = left
        if not todo:
            break
        if k+1<passes:
            time.sleep(75.)
    print('unresolved',len(todo),flush=True)


def run(fetch,passes,check):
    rows = inventory()
    stats = Counter((r['kind'],r['outcome']) for r in rows)
    print('products',stats,flush=True)
    todo = [r for r in rows if r['outcome']=='missing']
    if fetch:
        request(todo,passes)
        return
    if check:
        return
    assert not todo
    DEST.mkdir(parents=True,exist_ok=True)
    write(DEST/'inputs.csv',rows)
    pins = {str(f.relative_to(ROOT)):sha(f) for f in [CAT/'targets.csv',CAT/'repeated.csv']}
    for r in rows:
        if r['outcome']=='available':
            pins[r['response']] = r['digest']
            pins[r['path']] = r['sha256']
    dump(DEST/'inputs.json',dict(products={' '.join(k):v for k,v in stats.items()},inputs=pins,
                 sha256=sha(DEST/'inputs.csv')))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--passes',type=int,default=3)
    cli.add_argument('--check',action='store_true')
    run(**vars(cli.parse_args()))
