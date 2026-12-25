"""Compare repeated events on identical TESS visits with a field decorrelation.

Regress the target PRF contrast on a local quadratic in time. Also allow
four and eight sector-level principal components derived from the part of
the images orthogonal to the target PRF. Measure the scatter of each
estimator away from the two approximate conjunction phases, on the same
native quality-zero cadences. All checks use a fixed photometric clock.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import traceback
from unittest.mock import patch

import numpy as np
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from scripts.pixels.tic52869343 import mad, contrast
from . import CAT, OUT, ROOT, dump, load, sha
from . import prf
from .image_visits import AREA, visits, find, rank
from .roster import records
from .catalog import write

TRIAL = OUT/'smoke/repeat_images'
MODES = {'native':0, 'pc4':4, 'pc8':8}
MIN_SHIFT = 25


def task_list(keys):
    events, wanted = visits()
    assert set(keys)<=events.keys()
    for event in sorted(events.values(),key=rank):
        key = event['event_id']
        if not keys or key in keys:
            yield event, wanted[key]


def orthogonal(pixels, profile, noise):
    """Whiten then remove the target direction before estimating components."""
    unit = profile/noise
    unit /= np.linalg.norm(unit)
    y = pixels/noise[None,:]
    y -= np.outer(y@unit,unit)
    y -= y.mean(axis=0)
    return y


def prepare(a):
    # The stable-frame flag is informative but not a cut in this comparison.
    a.times, y = a.raw
    a.stable = np.isin(a.times,a.t)
    residuals = y-a.ref
    a.flux = residuals@a.op['prf'][0]*a.units
    q = orthogonal(residuals,a.prf,a.noise)
    values, vectors = np.linalg.eigh(q.T@q)
    if values[-8]<=1.e-14*values[-1]:
        raise ValueError('Insufficient rank in the projected images')
    a.components = (q@vectors[:,-8:])/np.sqrt(values[-8:])
    a.components = a.components[:,::-1]
    test = residuals[:64]
    verify = orthogonal(test+np.arange(len(test))[:,None]*a.prf,a.prf,a.noise)
    assert np.allclose(verify,q[:64]-q[:64].mean(axis=0),atol=1.e-8)
    assert np.isclose(a.prf@a.op['prf'][0],1.)


def regression(m, flux, components):
    """Return amplitudes and the inverse white noise amplification."""
    comps = components[m.sl]
    # Normalize nuisance columns first. Use least squares to allow columns
    # that are collinear on just this interval.
    norms = np.linalg.norm(comps,axis=0)
    comps = comps/np.where(norms>0,norms,1.)
    k = np.column_stack((m.base,comps))
    info0 = (m.h@m.h)
    values = []
    for n in MODES.values():
        a = k[:,:m.base.shape[1]+n]
        h = m.h-a@np.linalg.lstsq(a,m.h,rcond=1.e-10)[0]
        power = h@h
        if power<.002*info0:
            return None
        op = h/power
        assert abs(op@m.h-1.)<1.e-7 and np.max(abs(op@a))<1.e-7
        if n==0:
            assert np.allclose(op,m.w)
        values.append([op@flux[m.sl],np.sqrt(power)])
    return np.asarray(values)


def background(a, c, p, w, half):
    controls, stamps = [], []
    for t in np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,w/5)):
        if abs(prf.offset(t,c,p/2))<min(.20*p,half+w/2):
            continue
        m,_ = contrast(a.times,t,a.cad,w,half)
        if m is None:
            continue
        q = regression(m,a.flux,a.components)
        if q is not None:
            stamps.append(t)
            controls.append(q[:,0]*q[:,1])
    if len(controls)<MIN_SHIFT:
        raise ValueError('Fewer than 25 usable comparison windows')
    y = np.array(controls)
    bias = np.median(y,axis=0)
    scale = np.array([mad(v) for v in y.T])
    if not (np.isfinite(y).all() and np.all(scale>0)):
        raise ValueError('Zero or nonfinite dispersion in comparison windows')
    return dict(time=stamps,values=y,bias=bias,scale=scale)


def one(a, v, ctrl, w, half):
    t = float(v['center_btjd'])
    m,counts = contrast(a.times,t,a.cad,w,half)
    row = dict(v,**counts)
    if m is None:
        row['status'] = 'insufficient frames'
        return row, None
    values = regression(m,a.flux,a.components)
    if values is None:
        row['status'] = 'template lost to regressors'
        return row, None
    row.update(status='measured',stable_core=sum(a.stable[m.sl]&(abs(m.dt)<w/2)),
               shifts=len(ctrl['time']),reference_eps=a.level)
    for j,(name,n) in enumerate(MODES.items()):
        height,power = values[j]
        offset = ctrl['bias'][j]/power
        sigma = ctrl['scale'][j]/power
        ge = int((ctrl['values'][:,j]>=height*power).sum())
        info = (power/values[0,1])**2
        assert 0 < info <= 1.000001
        data = dict(height=height,offset=offset,ppm=height-offset,error=sigma,
                    snr=(height-offset)/sigma,ge=ge,power_root=power,information=info)
        row.update({name+'_'+k:x for k,x in data.items()})
    # Binned display of the same, joint fit at four components.
    basis = np.column_stack((m.base,a.components[m.sl,:4]))
    beta = np.linalg.lstsq(basis,a.flux[m.sl]-values[1,0]*m.h,rcond=1.e-10)[0]
    series = a.flux[m.sl]-basis@beta
    b = np.floor(m.dt/max(w/16,a.cad)).astype(int)
    valid = abs(m.dt)<1.7*w
    phase = np.array([[np.mean(x[b==z]) for x in (m.dt,series,m.h)] for z in np.unique(b[valid])])
    return row, phase


def sector(star, members, cube, selected, inputs, data, tc, p, w):
    """Capture the actual PRF inputs even for a field with a failed scene fit."""
    def add(path,expected=None):
        h = sha(path)
        assert expected is None or expected==h
        inputs[str(path.relative_to(ROOT))] = h
    get_model = prf.get_prf
    def model(cam,chip,s,*args):
        label = 'start_s0001' if s<4 else 'start_s0004'
        x = get_model(cam,chip,s,*args)
        add(ROOT/f'data/raw/prf/{label}_cam{cam}_ccd{chip}.html')
        for f in x[1]:
            add(ROOT/f['path'],f['sha256'])
        return x
    meta = load(cube)
    assert meta['source_id']==star['source_id']
    add(cube)
    add(ROOT/meta['path'],meta['sha256'])
    half = min(.39*p,max(.75,2.5*w))
    try:
        with patch.object(prf,'get_prf',model):
            a = prf.calibrate(cube,members,tc,p,w)
        prepare(a)
        controls = background(a,tc,p,w,half)
    except AssertionError as exc:
        frame = traceback.extract_tb(exc.__traceback__)[-1]
        if frame.name!='scene':
            raise
        error = 'scene fit failed'
    except (ValueError,np.linalg.LinAlgError) as exc:
        error = str(exc)
    else:
        data.update(calibration=a.cal,controls=controls,phases={})
        rows = []
        for v in selected:
            result,phase = one(a,v,controls,w,half)
            rows.append(result)
            if phase is not None:
                data['phases'][v['cycle']] = phase.tolist()
        data['controls'] = {k:np.asarray(v).tolist() for k,v in controls.items()}
        return rows
    data['problem'] = error
    return [dict(v,status=error) for v in selected]

def compile_summary(event, rows):
    good = [v for v in rows if v['status']=='measured']
    output = {k:event[k] for k in ('event_id','source_id','tic_id','kind','priority','no_astro_two_body',
              'no_nss_solution','new_source','period_days','center_btjd','preferred_width','fit_duration_days',
              'fit_snr','fit_cycles','warnings')}
    output.update(wanted=len(rows),measured=len(good),sectors=len({v['sector'] for v in good}),
                  reference=event['priority']=='reference',
                  failures=','.join(sorted(set(v['status'] for v in rows if v['status']!='measured'))))
    for label in ('survey',*MODES):
        tests = []
        for v in good:
            a,e = ('amplitude_ppm','error_ppm') if label=='survey' else (label+'_ppm',label+'_error')
            tests.append(dict(cycle=int(v['cycle']),sector=int(v['sector']),
                              amplitude_ppm=float(v[a]),error_ppm=float(v[e])))
        state = summary(tests)
        assert state['cycles']==len(tests)
        for k in ('positive','ppm','err','snr','other_snr','min_sector_snr','chi2dof'):
            output[label+'_'+k] = state.get(k)
    return output


def check(arg):
    e, keep = arg
    key,sid = e['event_id'],e['source_id']
    target = OUT/'targets'/(sid+'.json')
    t = load(target)['match']
    assert t['source_id']==sid and t['tic_id']==e['tic_id']
    c,p,w = [float(e[k]) for k in ('center_btjd','period_days','fit_duration_days')]
    field = find(sid,'field.json')
    members = sorted(records(field.with_suffix('.csv')),key=lambda r:r['source_id']!=sid)
    assert members[0]['source_id']==sid and load(field)['sha256']==sha(field.with_suffix('.csv'))
    pins = {str(f.relative_to(ROOT)):sha(f) for f in [target,field,field.with_suffix('.csv')]}
    groups = defaultdict(list)
    for v in keep:
        assert np.isclose(float(v['duration_days']),w)
        assert abs(c+int(v['cycle'])*p-float(v['center_btjd']))<1.e-6
        groups[int(v['sector'])].append(v)
    results,detail = [],{}
    for s, group in groups.items():
        cube = find(sid,f's{s:04d}.json')
        detail[str(s)] = {}
        rows = sector(t,members,cube,group,pins,detail[str(s)],c,p,w)
        results.extend(rows)
    combined = compile_summary(e,results)
    return clean(dict(summary=combined,visits=results,inputs=pins,details=detail))


def run(keys,smoke,workers):
    assert not keys or smoke
    dest = TRIAL if smoke else CAT
    out = TRIAL if smoke else AREA
    (out/'fits').mkdir(exist_ok=True,parents=True)
    a = dest/'repeat_images.csv'
    b = dest/'image_visits.csv.gz'
    summary_rows,rows,inputs,files = [],[],{},{}
    for path in [CAT/'repeated.csv',CAT/'visits.csv.gz']:
        inputs[str(path.relative_to(ROOT))] = sha(path)
    with ProcessPoolExecutor(workers) as pool:
        for i,obj in enumerate(pool.map(check,task_list(keys)),1):
            r = obj['summary']
            key = r['event_id']
            summary_rows.append(r)
            rows.extend(obj['visits'])
            for name,h in obj['inputs'].items():
                assert inputs.setdefault(name,h)==h
            name = key+'.json.gz'
            f = out/'fits'/name
            blob = json.dumps(obj,allow_nan=False,separators=(',',':')).encode()
            f.write_bytes(gzip.compress(blob,compresslevel=5,mtime=0))
            files[name] = sha(f)
            if keys or not i%10 or r['priority']=='reference':
                print(i,key,r['tic_id'],r['wanted'],r['measured'],
                      *[round(r[q+'_snr'],2) if r.get(q+'_snr') is not None else None
                        for q in ('survey','native','pc4','pc8')],r['failures'],flush=True)
    write(a,summary_rows)
    write(b,rows)
    choice = Counter(v['status'] for v in rows)
    stats = dict(events=len(summary_rows),stars=len({r['source_id'] for r in summary_rows}),
                 visits=len(rows),status=choice,measured=sum(r['measured']>0 for r in summary_rows),
                 table=sha(a),visits_table=sha(b))
    print(stats)
    dump(out/'checks.json',dict(**stats,inputs=inputs,files=files))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('keys',nargs='*')
    run(**vars(parser.parse_args()))
