"""Relax only the final faint-screen cut for missing astrometric NSS orbits.

Take the parent table as frozen. Do not repeat a member of the original
survey or the disjoint extension containing the published BH candidates.
There is no use of flux measurements to admit targets to this extension.
"""
import argparse
import csv
import shutil
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import write_table
from . import ROOT, OUT, SAMPLES, BATCH, load, dump, sha
from . import prepare
from .extra import MAIN
from .extra_targets import one
from .orbits import DRAWS, TCB_RATE

EXT = ROOT/'results/selection6_supplement_20261223'


def rows(path):
    with path.open() as f:
        yield from csv.DictReader(f)


def candidates():
    assert OUT not in {MAIN,EXT}
    excluded = {r['source_id'] for path in [MAIN,EXT] for r in rows(path/'targets.csv')}
    assert len(excluded)==70219
    parent = {r['source_id']:r for r in rows(MAIN/'parent.csv')
              if r['nss_astro']=='False' and r['outcome']=='faint_screen'}
    todo = set(parent)-excluded
    assert len(parent)==4022 and len(todo)==4021
    groups = defaultdict(list)
    for name,digest in load(MAIN/'archive.json')['responses'].items():
        file = MAIN/'archive'/(name+'.csv')
        assert sha(file)==digest
        for r in rows(file):
            if r['source_id'] in todo:
                groups[r['source_id']].append(r)
    assert groups.keys()==todo
    tasks = []
    for sid in sorted(todo,key=int):
        q = parent[sid]
        star = groups[sid][0]
        nss = prepare.nss(groups[sid])
        assert all(q[k]==str(v) for k,v in nss.items())
        assert all(star[k]==r[k] for r in groups[sid] for k in ('mass_flame','radius_flame'))
        assert float(q['g_mag'])>=14 and q['prior']=='0' and q['prior_searched']=='0'
        item = dict(source_id=sid,row_index=int(q['row_index']),**nss,prior=0,prior_searched=0,
                    prior_tic='',prior_period_days=None,bh_table_name='',in_bright_parent=False)
        tasks.append((item,star))
    return parent,groups,tasks


def run(workers,check):
    assert BATCH=='selection6_faint_20261223' and not (OUT/'run_manifest.json').exists()
    parent,groups,tasks = candidates()
    print('Original faint exclusions',len(parent),'new candidates',len(tasks),flush=True)
    (OUT/'archive').mkdir(exist_ok=True,parents=True)
    SAMPLES.mkdir(exist_ok=True,parents=True)
    selected = []
    with ProcessPoolExecutor(workers,initializer=prepare.initialize) as pool:
        for t in pool.map(one,tasks,chunksize=32):
            q = parent[t['source_id']]
            assert t['primary_scale']=='FLAME' and not t['nss_astro']
            for k in ['rough_repeated_snr','transit_positive_fraction','white_draws','massive_draws',
                      'primary_mass_msun','primary_radius_rsun','period_days','inclination_deg','flag_bits']:
                expected = float(q[k])
                if k=='rough_repeated_snr':
                    # Only the approximate ranking used P(TCB) in prepare.select.
                    # The supplemental ranking and actual ephemerides use TDB.
                    p = t['period_days']
                    expected *= np.sqrt(max(1.,50/p)/max(1.,50*TCB_RATE/p))
                assert np.isclose(expected,float(t[k]),rtol=1.e-9,atol=1.e-12),(t['source_id'],k,expected,t[k])
            t['channel'] = 'relaxed_faint'
            selected.append(t)
    assert set(groups)=={t['source_id'] for t in selected} and len(selected)==len(groups)
    if check:
        print('Verified all draws and ranking values',len(selected),flush=True)
        return
    selected.sort(key=lambda t:(t['nss_class']!='none',t['flag_bits']!=0,-t['preliminary_score'],int(t['source_id'])))
    f = OUT/'archive/faint.csv'
    write_table(f,[r for t in selected for r in groups[t['source_id']]])
    dump(OUT/'archive.json',dict(main=sha(MAIN/'archive.json'),responses={'faint':sha(f)}))
    write_table(OUT/'targets.csv',selected)
    (OUT/'pilot').mkdir(exist_ok=True)
    (OUT/'pilot/stars.csv').write_text('source_id,control_tic\n')
    shutil.copyfile(MAIN/'local_snr.so',OUT/'local_snr.so')
    x = dict(total=len(selected),prior=Counter(r['prior'] for r in selected),
             nss=Counter(r['nss_class'] for r in selected),
             flagged=sum(bool(r['flag_bits']) for r in selected),short=sum(r['period_days']<50 for r in selected),
             fallback=sum(r['duration_fallback'] for r in selected),
             wd=sum(r['white_draws']>0 for r in selected),massive=sum(r['massive_draws']>0 for r in selected))
    info = dict(batch=BATCH,targets=len(tasks),selection=x,draws=DRAWS,targets_sha256=sha(OUT/'targets.csv'),
          archive_sha256=sha(OUT/'archive.json'),parent=sha(MAIN/'parent.csv'),
          excluded=[sha(p/'targets.csv') for p in [MAIN,EXT]],excluded_count=len(parent)-len(tasks))
    dump(OUT/'selection.json',info)
    print(info,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--check',action='store_true')
    run(**vars(cli.parse_args()))
