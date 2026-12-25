"""An independent RV follow-up for the draw-by-draw photometric scan."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil
import time

from . import ROOT,OUT,CAT,sha,load,dump
from . import follow,rv
from .roster import BATCHES

DEST=OUT/'windows/velocity'
EVENTS=DEST/'events'
INPUTS=DEST/'followup'


def eligible(a):
    if 'event' not in a:
        return False
    e,x=a['event'],a['review']
    if follow.selected(e,x):
        return True
    # Additional raw/alternate repeat outside the primary orbit-draw cut.
    return bool(x['follow'] and not x['negative_flag']
                and (x['alternate_repeat'] or x['side_pass'] or e['strong_repeat']))


def job(a,flags,archive):
    r=a['counts']
    sid=r['source_id']
    e=a['event']
    pred=e['diagnostic']!='compatible' and e['pred_diagnostic']=='compatible'
    rows=a['detail']['expected' if pred else 'measured']['fits']
    if pred:
        e=dict(e,duration_days=e['expected_duration_days'])
    centers=[z['center_btjd'] for z in rows]
    available=flags[sid]['has_epoch_rv'].lower()=='true'
    return r['sample'],(sid,available,archive[sid],[(e,centers)])


def examine(task):
    part,args=task
    base=BATCHES[part]
    sid=args[0]
    follow.OUT=base
    follow.DEST=DEST
    rv.FOLDER=INPUTS
    req=base/'followup'/sid/'epoch_rv.request.json'
    file=req.with_name('epoch_rv.csv')
    if args[1] and req.exists() and not (INPUTS/sid/req.name).exists():
        try:
            r=load(req)
        except ValueError:
            r={}
        if r.get('complete') and r['source_id']==sid and r['sha256']==sha(file):
            (INPUTS/sid).mkdir(exist_ok=True,parents=True)
            shutil.copyfile(file,INPUTS/sid/file.name)
            shutil.copyfile(req,INPUTS/sid/req.name)
    follow.examine(args)


def run(watch,workers):
    windows=OUT/'windows'
    EVENTS.mkdir(exist_ok=True,parents=True)
    files=[Path(__file__),Path(follow.__file__),Path(rv.__file__),windows/'manifest.json',
           ROOT/'scripts/search/selection4_epoch.py',ROOT/'scripts/fitting/fetch_candidate_epochs.py',
           *[base/name for base in BATCHES.values() for name in ('archive.json','flags.csv')]]
    state={str(f.relative_to(ROOT)):sha(f) for f in files}
    marker=DEST/'manifest.json'
    if marker.exists():
        assert state==load(marker)
    else:
        dump(marker,state)
    flags={}
    archive={}
    for base in BATCHES.values():
        follow.OUT=base
        f,c=follow.sources()
        assert not set(f).intersection(flags)
        flags.update(f)
        archive.update({sid:c[sid] for sid in f})
    follow.OUT=OUT
    seen=set()
    expected=set()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            final=(windows/'summary.json').exists() and (OUT/'review/summary.json').exists()
            batch=[]
            for file in sorted((windows/'targets').glob('*.json')):
                if file.stem in seen:
                    continue
                a=load(file)
                seen.add(file.stem)
                if not eligible(a):
                    continue
                expected.add(file.stem)
                path=EVENTS/(file.stem+'_window.json')
                if not path.exists() or load(path)['outcome']=='unavailable':
                    batch.append(job(a,flags,archive))
            print('Read',len(seen),'eligible',len(expected),'new',len(batch),flush=True)
            list(pool.map(examine,batch))
            if final:
                break
            if not watch:
                return
            time.sleep(240)
        for _ in range(2):
            bad=[job(load(windows/'targets'/(sid+'.json')),flags,archive)
                 for sid in sorted(expected) if load(EVENTS/(sid+'_window.json'))['outcome']=='unavailable']
            if not bad:
                break
            list(pool.map(examine,bad))
    assert expected=={p.stem.split('_')[0] for p in EVENTS.glob('*.json')}
    assert len(seen)==len(flags)
    follow.DEST=DEST
    follow.collect()


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--watch',action='store_true')
    run(**vars(cli.parse_args()))
