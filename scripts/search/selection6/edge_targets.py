"""Prepare the recovery sample with the frozen catalog cut and original search kernel."""
import argparse
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scripts.search.selection3_review import write_table
from . import ROOT, OUT, SAMPLES, BATCH, CAT, load, dump, sha
from . import boundaries, prepare, roster
from .extra import MAIN
from .bright_boundary import AREA
from .extra_targets import one
from .prior import baseline
from .orbits import DRAWS


def candidates():
    assert BATCH=='selection6_edge_20261223' and CAT.name=='edge'
    info = load(AREA/'boundaries.json')
    roster.verify(AREA/'boundaries.csv',AREA/'boundaries.json','table')
    selected = {r['source_id']:r for r in roster.records(AREA/'boundaries.csv') if r['chosen']=='True'}
    assert len(selected)==info['summary']['selected']==380
    boundaries.OUT, boundaries.CAT = MAIN,CAT.parent
    pins = {}
    _,groups = boundaries.archive(pins,False)
    assert all(info['inputs'][k]==h for k,h in pins.items())
    old = baseline()
    tasks = []
    for sid,q in selected.items():
        star = groups[sid][0]
        nss = prepare.nss(groups[sid])
        previous = old.get(int(sid),dict(prior=0,prior_searched=0,prior_tic='',prior_period_days=None))
        assert all(q[k]==str(v) for k,v in nss.items())
        assert all(q[k]==str(v if v is not None else '') for k,v in previous.items())
        item = dict(source_id=sid,row_index=int(q['row_index']),**nss,**previous,
                    bh_table_name='',in_bright_parent=False)
        tasks.append((item,star))
    return selected,groups,tasks


def run(workers,check):
    assert not (OUT/'run_manifest.json').exists()
    parent,groups,tasks = candidates()
    (OUT/'archive').mkdir(exist_ok=True,parents=True)
    SAMPLES.mkdir(exist_ok=True,parents=True)
    selected = []
    with ProcessPoolExecutor(workers,initializer=prepare.initialize) as pool:
        for t in pool.map(one,tasks,chunksize=8):
            q = parent[t['source_id']]
            assert t['primary_scale']=='FLAME' and not t['duration_fallback']
            for key,a in [('rough_repeated_snr','nominal_snr'),('transit_positive_fraction','fraction'),
                          ('white_draws','wd_draws'),('duration_days','width'),('pulse_ppm','amplitude_ppm')]:
                assert np.isclose(t[key],float(q[a]),rtol=1.e-10,atol=1.e-12),(t['source_id'],key)
            t['channel'] = q['outcome']
            selected.append(t)
    assert set(parent)=={t['source_id'] for t in selected} and len(selected)==len(parent)
    selected.sort(key=lambda t:(t['nss_class']!='none',t['flag_bits']!=0,-t['preliminary_score'],int(t['source_id'])))
    counts = dict(total=len(selected),prior=Counter(r['prior'] for r in selected),
                  nss=Counter(r['nss_class'] for r in selected),channels=Counter(r['channel'] for r in selected),
                  flagged=sum(bool(r['flag_bits']) for r in selected),short=sum(r['period_days']<50 for r in selected),
                  wd=sum(r['white_draws']>0 for r in selected),massive=sum(r['massive_draws']>0 for r in selected))
    print(counts,flush=True)
    if check:
        return
    f = OUT/'archive/edge.csv'
    write_table(f,[r for t in selected for r in groups[t['source_id']]])
    dump(OUT/'archive.json',dict(parent=sha(AREA/'boundaries.json'),responses={'edge':sha(f)}))
    write_table(OUT/'targets.csv',selected)
    (OUT/'pilot').mkdir(exist_ok=True)
    (OUT/'pilot/stars.csv').write_text('source_id,control_tic\n')
    shutil.copyfile(MAIN/'local_snr.so',OUT/'local_snr.so')
    dump(OUT/'selection.json',dict(batch=BATCH,targets=len(tasks),selection=counts,draws=DRAWS,
         targets_sha256=sha(OUT/'targets.csv'),archive_sha256=sha(OUT/'archive.json'),
         parent=sha(AREA/'boundaries.csv')))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--check',action='store_true')
    run(**vars(cli.parse_args()))
