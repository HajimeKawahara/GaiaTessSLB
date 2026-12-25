"""Check the two sides of Gaia LIA rises and trace the foreground convention.

Only the stars with an initial positive LIA test and the four controls
are examined here. Measure the local one-sided contrasts using the
pre-harmonic flux and the archived comparison series. Measure four
control velocity curves for both node conventions. These share inputs
with the catalog solution. Never substitute the secondary eclipse for a
foreground pulse.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.search.selection3_review import clean
from . import CAT, OUT, dump, sha, load, ROOT
from . import epoch_inputs, rv, local_contrasts as lc, lia_search as search
from .census import source
from .epoch_checks import pin
from .catalog import write


def control_check(task,control,pins):
    star,orbit=task[:2]
    sid=star['source_id']
    folder,receipt,file=epoch_inputs.locate(sid,'epoch_rv')
    pin(pins,receipt)
    meta=load(receipt)
    pin(pins,file,meta['sha256'])
    for key,h in [('original_request','original_request_sha256'),('derived_from','source_sha256')]:
        if key in meta:
            pin(pins,ROOT/meta[key],meta[h])
    rv.FOLDER=folder
    t,y,sigma,mask=rv.read_velocity(sid)
    assert len(t)>0 and control['source_id']==sid
    epoch=float(control['center_btjd'])
    p,e,w,tp,k=search.elements(orbit)
    gamma=float(orbit['center_of_mass_velocity'])
    for n,name in enumerate(search.BRANCH):
        om=w+n*np.pi
        model=rv.rv([p,k,e,om,tp,gamma],t)
        tc=tp+rv.fore(p,e,om)
        diff=rv.wrap(epoch-tc,p)
        yield dict(source_id=sid,tic_id=star['tic_id'],branch=name,rv=len(t),clean=int(mask.sum()),
                   rms_kms=np.mean((model-y)**2)**.5,correlation=np.corrcoef(model,y)[0,1],
                   period_days=p,reference_btjd=tc,pulse_btjd=epoch,delta_days=diff,phase=diff/p)


def tasks(pins,preview,calibration):
    base=OUT/'smoke/lia_search' if preview else CAT
    signals=defaultdict(list)
    controls={r['source_id']:r for r in source(CAT/'controls.csv',pins)}
    for r in source(base/'lia_measurements.csv.gz',pins):
        if r['sign']=='rise' and (r['triggered']=='True' or r['control_tic']):
            signals[r['source_id']].append(r)
    assert controls.keys()<=signals.keys()
    negative=defaultdict(set)
    for path in [CAT/'aperture_levels.csv.gz',CAT/'field_levels.csv']:
        for q in source(path,pins):
            if q['source_id'] in signals and q['raw_negative']=='True':
                negative[q['source_id']].add(int(q['sector']))
    for task in search.inputs(pins,preview):
        sid=task[0]['source_id']
        if sid in controls:
            calibration.extend(control_check(task,controls[sid],pins))
        if sid in signals:
            yield task,signals.pop(sid),negative[sid]
    assert not signals


def changed(d):
    return {k.replace('pc4_','flux_').replace('native_','sap_'):v for k,v in d.items()}


def measure(entry):
    job,tests,negative=entry
    track=search.read_series(job,negative)
    events,visits=[],[]
    for q in tests:
        p,c,w=map(float,[q[k] for k in ['period_days','center_btjd','duration_days']])
        epochs=set(map(int,q['cycles'].split()))
        info={key:q[key] for key in ['source_id','tic_id','test_id','branch','clock','control_tic']}
        modes={}
        for label,side in [('near',lc.NEAR),('far',lc.FAR)]:
            rows=[]
            for meta,array in track:
                t=array['time']
                s=meta['sector']
                data=np.stack((t,array['flux'],array['sap']))
                for cycle in sorted(epochs):
                    epoch=c+cycle*p
                    if not t[0]<=epoch<=t[-1]:
                        continue
                    r=lc.scan(data,1.,epoch,p,w,c,side)
                    rows.append(dict(info,mode=label,duration_days=w,period_days=p,cycle=cycle,sector=s,**r))
            assert {r['cycle'] for r in rows}==epochs
            result=changed(lc.combine(rows))
            visits.extend(changed(r) for r in rows)
            modes.update({label+'_'+k:v for k,v in result.items()})
        row=dict(q,**modes)
        significant=[]
        for label in ('near','far'):
            r=lambda col:row.get(label+'_'+col)
            if (r('flux_mean_other') is not None and r('flux_mean_other')>=2 and
                    r('flux_lower_snr')>=2 and r('flux_mean_snr')>=3):
                significant.append(label)
        # Only prioritize. A mass that is inconsistent with a WD is not
        # grounds for excluding a massive lens or a component with light.
        scale=float(q['point_ppm'] or 0.)
        photons=float(q['ppm'])
        matches=bool(scale>0 and 0<photons<=4*scale)
        aligned=bool(q['impact'] and float(q['impact'])<1)
        why=[]
        if q['control_tic']:
            why.append('control')
        if q['no_nss_solution']=='True':
            why.append('absent')
        if significant:
            if matches or 0<photons<3000:
                why.append('scale')
            if aligned:
                why.append('geometry')
        if matches and q['clock']=='nominal':
            why.append('nominal')
        row.update(n_epochs=len(epochs),shoulders=' '.join(significant),scale_match=matches,aligned=aligned,
                   selection=' '.join(why),follow=bool(why))
        events.append(row)
    return clean((events,visits))


def run(smoke,preview,workers):
    assert smoke or not preview
    dest=OUT/('smoke/lia_sides' if smoke else 'lia_sides')
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    pins={}
    calibration=[]
    jobs=list(tasks(pins,preview,calibration))
    assert len(calibration)==8
    print('Preselected',len(jobs),flush=True)
    events,visits=[],[]
    with ProcessPoolExecutor(workers) as pool:
        for a,b in pool.map(measure,jobs):
            events+=a
            visits+=b
    follow=[r for r in events if r['follow']]
    assert len(events)==len({r['test_id'] for r in events})
    assert len(visits)==sum(r['near_visits']+r['far_visits'] for r in events)
    files={}
    for name,data in [('lia_sides.csv.gz',events),('lia_contrasts.csv.gz',visits),
                      ('lia_controls.csv',calibration),('lia_follow.csv',follow)]:
        path=out/name
        write(path,clean(data))
        files[name]=sha(path)
    stats=dict(stars=len(jobs),tests=len(events),visits=len(visits),
               significant=Counter((r['shoulders'] or 'neither') for r in events),
               selected=len(follow),chosen=len({q['source_id'] for q in follow}),
               no_nss=len({q['source_id'] for q in follow if q['no_nss_solution']=='True'}))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
