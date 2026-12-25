"""Cache additional Gaia transits for follow-up of the direct image survey.

Per product queries are serial. A list of individual source IDs can be staged while
the search is running. Include the preliminary RVS follow-up by exact
Gaia ID with --lia. The two reviews use their own clocks.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import time
from unittest.mock import patch

from . import CAT, OUT, ROOT, load
from . import epoch_bundles, epoch_inputs
from .census import BATCH,source
from .faint_epochs import batches

PLACE=OUT/'direct_inputs'


def locate(star,kind,smoke=False):
    sid=star['source_id']
    cat,root,_=BATCH.get(star['sample'],BATCH['main'])
    bundle=PLACE/('smoke/epoch_split' if smoke else 'split')
    for folder in [root/'repeat_epochs/followup',root/'repeat_epochs/split',
                   root/'alternative/split',bundle]:
        with patch.multiple(epoch_inputs,OUT=root,CACHE=folder,DEST=folder.parent):
            found=epoch_inputs.locate(sid,kind)
            if found:
                return found
    return None


@contextmanager
def storage():
    with patch.multiple(epoch_bundles,OUT=PLACE,DEST=PLACE,ARCHIVE=PLACE/'bundles',
                        SPLITS=PLACE/'split',CHECK=PLACE/'trial'):
        yield epoch_bundles


def selected(tics,pins,lia=False):
    if tics:
        assert not lia
        targets=[r for r in source(CAT/'census.csv.gz',pins) if r['tic_id'] in tics]
        assert len(targets)==len(set(tics)) and {r['tic_id'] for r in targets}==set(tics)
    else:
        wanted={q['source_id'] for q in source(CAT/'direct_targets.csv',pins)}
        if lia:
            wanted.update(q['source_id'] for q in source(CAT/'lia_follow.csv',pins))
        targets=[r for r in source(CAT/'census.csv.gz',pins) if r['source_id'] in wanted]
        targets.sort(key=lambda r:(r['no_nss_solution']!='True',r['no_astro_two_body']!='True',int(r['source_id'])))
        assert len(targets)==len(wanted)
    return targets


def acquire(tics,passes,check,lia=False,only=None):
    stars=selected(tics,{},lia)
    with storage() as bundle:
        if not check:
            bundle.ARCHIVE.mkdir(parents=True,exist_ok=True)
        done={(k,sid) for k,_,r in bundle.files() for sid in r['parameters']['ID'].split(',')}
        missing=[]
        for kind,number in [('epoch_astrometry',10),('epoch_rv',12)]:
            if only and kind!=only:
                continue
            key=epoch_inputs.PRODUCTS[kind][-1]
            ids=[s['source_id'] for s in stars if s[key].lower()=='true'
                 and (kind,s['source_id']) not in done and not locate(s,kind)]
            print('Products',kind,len(ids),'of',len(stars),flush=True)
            missing.extend((kind,group) for group in batches(ids,number))
        if check:
            return
        for i in range(passes):
            retry=[]
            print('Pending',i,len(missing),flush=True)
            for j,(kind,group) in enumerate(missing):
                if not bundle.get(kind,group,'POST' if (i+j)%2==0 else 'GET'):
                    if i>=2 and len(group)>1:
                        retry.extend((kind,g) for g in batches(group,(len(group)+1)//2))
                    else:
                        retry.append((kind,group))
                time.sleep(12)
            missing=retry
            if not missing:
                return
            time.sleep(30.)
        raise RuntimeError('Missing archive products: '+str(Counter(k for k,_ in missing)))


def run(step,tic,passes,smoke,lia,only):
    if step=='split':
        assert not tic and not lia and not only
        with storage() as bundle:
            bundle.normalize(smoke)
        return
    assert not smoke
    acquire(tic,passes,step=='check',lia,only)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('step',choices=['check','fetch','split'])
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--lia',action='store_true')
    cli.add_argument('--only',choices=['epoch_astrometry','epoch_rv'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--passes',type=int,default=5)
    run(**vars(cli.parse_args()))
