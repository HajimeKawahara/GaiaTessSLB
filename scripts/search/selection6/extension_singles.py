"""Check individual pulse candidates from either disjoint extension.

Keep each single event that entered the review queue and the same positive
subthreshold rank cut (10) as the main search. Measure the source and
strongest nearby alternative together, keeping failed and partial visits.
Use the original epoch for the Gaia timing check, even for displaced signals.
"""
import argparse
from collections import Counter,defaultdict
import time

import numpy as np
from scripts.search.selection3_review import clean
from . import ROOT,sha,load,dump


def configure(sample):
    if sample=='edge':
        from .edge_context import paths
        paths()
        from .edge_audit import activate
    else:
        from .faint_context import paths
        paths()
        from .faint_checks import activate
    activate()


def select(preview,pins):
    from . import CAT,OUT
    from .epoch_checks import pin
    from .roster import records
    official = CAT/'review.csv',CAT/'weak_singles.csv'
    files = (OUT/'smoke/catalog/review.csv',OUT/'smoke/weak_singles/weak_singles.csv') if preview else official
    for path in files:
        pin(pins,path)
    queue = [('queue',r) for r in records(files[0]) if r['kind']=='single']
    weak = [('weak',r) for r in records(files[1]) if r['direction']=='up' and float(r['rank'])>=10]
    cases = queue+weak
    assert len({r['event_id'] for _,r in cases})==len(cases)
    assert all(r['sample']==CAT.name and r['source_id'].isdigit() for _,r in cases)
    return cases


def obtain(cases):
    from . import imaging
    need = defaultdict(set)
    for _,r in cases:
        need[r['source_id']].add(int(r['sector']))
    print('Fields requested',len(need),flush=True)
    for j in range(4):
        pending = {}
        for sid,sectors in need.items():
            try:
                imaging.collect(sid,sectors=sorted(sectors))
            except Exception as exc:
                if j==3:
                    raise
                print('Retry',sid,str(exc)[:120],flush=True)
                pending[sid] = sectors
        if not pending:
            break
        need = pending
        time.sleep(30.)


def coincidence(r,pins):
    from . import OUT,weak_singles
    from .diagnose import sectors
    from .recurrence import repeats
    from .epoch_checks import pin
    sid = r['source_id']
    data = load(OUT/'targets'/(sid+'.json'))
    star = data['match']
    f = ROOT/star['orbit_sample_path']
    pin(pins,f,star['sample_sha256'])
    with np.load(f) as block:
        z = dict(block)
    event = {k:float(r[k]) for k in ('raw_ppm','duration_days','center_btjd')}
    err = float(r['raw_err'])
    aligned,_,_,_ = weak_singles.consensus(z,event['center_btjd'],event['duration_days'],event['raw_ppm'],err)
    assert aligned.sum()==int(r['core'])
    time_series = [(a['sector'],b) for a,b in sectors(data,OUT)]
    rec,others = repeats(event,z,aligned,time_series,dict(raw_error=err))
    return rec,others


def run(sample,fetch,smoke,preview,only):
    assert smoke or not (preview or only)
    configure(sample)
    from . import CAT,OUT,FITS
    from . import single_images,single_fields,single_extra,epoch_checks as ep,epoch_inputs
    from .catalog import write
    from .roster import index
    pins,outputs = {},{}
    cases = select(preview,pins)
    if only:
        cases = [(g,r) for g,r in cases if r['source_id'] in only]
        assert set(only)=={r['source_id'] for _,r in cases}
    if fetch:
        obtain(cases)
        return
    dest = OUT/('smoke/extension_singles' if smoke else 'extension_singles')
    dest.mkdir(exist_ok=True,parents=True)
    table = dest if smoke else CAT
    stars = index(CAT/'targets.csv')
    for path in (CAT/'targets.csv',FITS,ep.ASTEROID):
        ep.pin(pins,path)
    images,fields,epochs,visits,details = [],[],[],[],{}
    for g,r in cases:
        sid,k = r['source_id'],r['event_id']
        t = stars[sid]
        data = single_images.evaluate((g,r))
        q = data['row']
        assert q['event_id']==k
        deblended = single_fields.examine((q,single_fields.DRAWS))
        for obj in (data,deblended):
            for path,h in obj['inputs'].items():
                assert pins.setdefault(path,h)==h
        images.append(q)
        fields.extend(deblended['rows'])
        details[k] = dict(image=data['detail'],fields=deblended['details'])
        missing = []
        for product,(_,_,flag) in epoch_inputs.PRODUCTS.items():
            m = epoch_inputs.locate(sid,product)
            if m:
                assert m[0]==OUT/'followup'
            else:
                assert t[flag].lower()=='false'
                missing.append(product)
        if missing:
            ep.lightcurves(sid,sample,r['tic_id'],pins)
            row = dict(event_id=k,source_id=sid,tic_id=r['tic_id'],missing='|'.join(missing))
        else:
            orbit_input = {k:q.get(k) for k in ('event_id','source_id','tic_id','group','sector','sample',
                'center_btjd','duration_days','period_days','status','native_snr','pc4_ppm',
                'pc4_error','pc4_snr','pc8_snr')}
            extra = single_extra.examine((orbit_input,t,dict(within_radius=None)))
            for path,h in extra['inputs'].items():
                assert pins.setdefault(path,h)==h
            row = extra['row']
            visits.extend(extra['visits'])
            details[k]['orbits'] = extra['orbits']
        if g=='weak':
            rec,others = coincidence(r,pins)
            row.update(rank=r['rank'],score=r['score'],core=r['core'],with_other=rec['with_other'],
                       weak_other=rec['weak_other'],supported=rec['supported'],other_snr=rec.get('observed_other_snr'))
            details[k].update(recurrence=rec,other_measurements=others)
        epochs.append(row)
        print(r['tic_id'],g,q['status'],*[round(float(v),3) if v is not None else '-' for v in (
              q.get('pc4_snr'),q.get('pc8_snr'),row.get('within_delta'),row.get('fixed_delta'),
              row.get('gaia_snr'),row.get('other_snr'))],flush=True)
    assert len(images)==len(epochs)==len(details)==len(cases) and len(fields)==2*len(cases)
    for filename,rows in [('single_images.csv',images),('single_fields.csv',fields),('single_epochs.csv',epochs),
                          ('single_probes.csv.gz',visits)]:
        path = table/filename
        write(path,clean(rows))
        outputs[filename] = sha(path)
    dump(dest/'details.json',clean(details))
    outputs['details.json'] = sha(dest/'details.json')
    stats = dict(events=len(cases),stars=len({r['source_id'] for _,r in cases}),
                 groups=Counter(g for g,_ in cases),images=Counter(r['status'] for r in images),
                 measured_orbits=sum('fixed_delta' in r for r in epochs),visits=len(visits))
    print(stats,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=outputs,summary=stats))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sample',choices=['faint','edge'])
    cli.add_argument('--fetch',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--only',nargs='+')
    run(**vars(cli.parse_args()))
