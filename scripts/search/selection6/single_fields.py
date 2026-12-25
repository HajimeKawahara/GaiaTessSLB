"""Check source position and temporal sensitivity for the single-pulse samples.

Relate the blind survey to the uniform image remeasurement. Keep entries
with missing frames. Compare a single-source location fit to the nearest
strong field alternative, conditional on the already selected event.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import warnings
import numpy as np
from scripts.search.selection3_review import clean
from . import OUT, CAT, ROOT, dump, sha, load, prf
from .catalog import write
from .roster import records
from .single_images import inputs
from .long_stability import check, field_scores
from .repeat_images import prepare
from .long_blend import decompose
from .reselect import pin

WORK = OUT/'single_fields'
SEED = 152388
DRAWS = 2000


def measure(row,draws):
    source,star,cat,cube = inputs(row)
    members = sorted(records(cat.with_suffix('.csv')),key=lambda m:m['source_id']!=row['source_id'])
    assert members[0]['source_id']==row['source_id'] and sha(cat.with_suffix('.csv'))==load(cat)['sha256']
    t,w,p = (float(row[k]) for k in ['center_btjd','duration_days','period_days'])
    assert star['tic_id']==row['tic_id'] and float(star['period_days'])==p
    half = min(.39*p,max(.75,2.5*w))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',RuntimeWarning)
        a = prf.calibrate(cube,members,t,p,w)
    for warning in caught:
        if not (not len(a.t) and str(warning.message) in
                ('Mean of empty slice','invalid value encountered in scalar divide')):
            warnings.warn(str(warning.message),warning.category)
    prepare(a)
    epoch = 'start_s0001' if a.s<4 else 'start_s0004'
    html = ROOT/f'data/raw/prf/{epoch}_cam{a.cam}_ccd{a.ccd}.html'
    files = pin([source,cat,cat.with_suffix('.csv'),cube,html])
    files.update(a.cal['inputs'])
    y,x = np.indices((9,9))
    r = np.hypot(x.ravel()-a.xy[0],y.ravel()-a.xy[1])
    im = ((a.raw[1]-a.ref)/a.noise)[:,r>2.5]
    im -= im.mean(axis=0)
    u,s,_ = np.linalg.svd(im,full_matrices=False)
    assert s[3]>1.e-8*s[0]
    a.remote = u[:,:4]
    a.light = dict(prf=a.flux)
    data = dict(visit_btjd=t,center_btjd=t,period_days=p,cycle=0,ppm=row['pc4_ppm'],error=row['pc4_error'])
    visits,models = [],{}
    seed = SEED+int(row['source_id'])+a.s
    for label in ['full','remote']:
        values,diagnostic = check(a,data,(w,half,2,4,label,False,True))
        visit = values[0]
        if label=='full':
            assert visit['status']=='measured' and np.isclose(visit['snr'],float(row['pc4_snr']))
        entry = dict(method=label,status=visit['status'])
        if diagnostic is not None:
            result,details = field_scores([a],[diagnostic],members,seed,draws)
            assert np.isclose(visit['snr'],result['target'])
            entry.update(result)
            target = details['field'][0]
            others = [r for r in details['field'][1:] if r['arcsec']>2.]
            if others:
                # Condition on the rival with highest signed field score.
                rival = max(others,key=lambda r:r['snr'])
                j = next(i for i,m in enumerate(members) if m['source_id']==rival['source_id'])
                z = decompose(a,diagnostic,[0,j])
                v = z['value']
                e = np.diag(z['cov'])**.5
                entry.update(neighbor=rival['source_id'],separation=rival['arcsec'],g_neighbor=rival['g_mag'],
                             neighbor_snr=rival['snr'],neighbor_ge=rival['injected_beats_target'],
                             target_joint=v[0],target_error=e[0],target_snr=v[0]/e[0],
                             rival_joint=v[1],rival_error=e[1],rival_snr=v[1]/e[1],
                             contamination=z['cross'][1],condition=z['condition'])
            assert target['source_id']==row['source_id']
            models[label] = dict(details,curve=diagnostic['curve'],halves=diagnostic['limits'].tolist(),
                                 source=a.cal,controls=len(diagnostic['noise']))
        visits.append(entry)
    return visits,models,files


def examine(arg):
    row,draws = arg
    base = {k:row[k] for k in ['event_id','source_id','tic_id','sample','group','sector','center_btjd','duration_days']}
    if row['status']!='measured':
        return dict(rows=[dict(base,method=m,status=row['status']) for m in ['full','remote']],details={},inputs={})
    entries,details,files = measure(row,draws)
    return clean(dict(rows=[dict(base,**e) for e in entries],details=details,inputs=files))


def run(smoke,draws,workers):
    assert draws>0 and (smoke or draws==DRAWS)
    work = OUT/'smoke/single_fields' if smoke else WORK
    work.mkdir(exist_ok=True,parents=True)
    dest = (work if smoke else CAT)/'single_fields.csv'
    files = pin([CAT/'single_images.csv',OUT/'single_images/checks.json'])
    known = load(OUT/'single_images/checks.json')['inputs']
    tasks = [(r,draws) for r in records(CAT/'single_images.csv')]
    result,details = [],{}
    with ProcessPoolExecutor(workers) as pool:
        for j,q in enumerate(pool.map(examine,tasks),1):
            for k,h in q['inputs'].items():
                assert files.setdefault(k,h)==known[k]==h
            result.extend(q['rows'])
            details[q['rows'][0]['event_id']] = q['details']
            if j%10==0:
                print('localized',j,flush=True)
    assert len(result)==140 and len(details)==70
    write(dest,result)
    dump(work/'checks.json',dict(inputs=files,results=details,draws=draws,seed=SEED,sha256=sha(dest)))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--draws',type=int,default=DRAWS)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
