"""Local control stars at four epochs with sparse or conflicting checks.

Each comparison star is selected without using its flux. Fit a common
clock and width in the same detector, with the 7-by-7 aperture search.
Use the original detection series on the target and repeat the exercise
on its aperture when the discovery product used a separate reduction.
Reference shifts overlap and are diagnostic only.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.common.pulse_search import fit_pulse,robust_sigma
from scripts.search.selection3_review import clean
from . import OUT, CAT, ROOT, dump, load, sha, survey
from . import nearby_inputs as peers
from .camera import summarize
from .epoch_checks import pin
from .roster import records
from .catalog import write
from .single_images import inputs as source_files

GRID = 241


def heights(t,y,grid,w,cad):
    work = np.full((len(grid),3),np.nan)
    for i,x in enumerate(grid):
        h = fit_pulse(t,y,x,w,bin_days=cad)
        if h is not None:
            work[i] = [h[k] for k in ('amplitude_ppm','error_ppm','local_snr')]
    return work


def shifted_grid(t,c,w):
    half = max(1.5,2.5*w)
    g = np.linspace(t.min()+half,t.max()-half,GRID)
    return np.r_[c,g[abs(g-c)>half+w/2.]]


def robust_fit(design,y):
    X = np.column_stack([np.ones(len(design)),design])
    # Exclude the selected epoch from every coefficient fit.
    keep = np.arange(len(y))>0
    for _ in range(4):
        beta = np.linalg.lstsq(X[keep],y[keep],rcond=1.e-10)[0]
        error = y-X@beta
        sigma = robust_sigma(error[keep])
        use = (np.arange(len(y))>0)&(abs(error-np.median(error[keep]))<=4.*sigma)
        if use.sum()<10 or np.array_equal(use,keep):
            break
        keep = use
    return X@beta


def column_summary(amp):
    ref = amp[1:]
    zero = np.median(ref)
    err = robust_sigma(ref)
    assert np.isfinite(amp).all() and err>0
    return dict(ppm=amp[0]-zero,error=err,snr=(amp[0]-zero)/err,ge=int(sum(ref>=amp[0])))


def regress(t,control):
    """Condition the fitted amplitude on off-time comparison-star behavior."""
    m = np.median(control[1:],axis=0)
    sig = np.array([robust_sigma(a) for a in control[1:].T])
    assert np.all(sig>0)
    std = np.clip((control-m)/sig,-20,20)
    common = np.median(std,axis=1)
    # Fit directions on comparison stars using the shifted times only.
    _,_,basis = np.linalg.svd(std[1:],full_matrices=False)
    score = std@basis[:3].T
    result = dict(controls=len(t)-1,n_comparison=control.shape[1],
                  median_z=common[0],max_off_z=max(common[1:]),
                  min_off_z=min(common[1:]),common_ge=int(sum(common[1:]>=common[0])),
                  outside_shift_range=bool(common[0]>max(common[1:]) or common[0]<min(common[1:])))
    curves = dict(raw=t,common=common)
    for mode,r in [('raw',t),('median',t-robust_fit(common,t)),('pc3',t-robust_fit(score,t))]:
        result.update({mode+'_'+k:v for k,v in column_summary(r).items()})
        curves[mode] = r
    return result,curves


def target(r,pins):
    sid,s = r['source_id'],int(r['sector'])
    path = OUT/'sectors'/f'{sid}_s{s:04d}.json'
    pin(pins,path)
    m = load(path)['sector']
    assert (m['source_id'],m['tic_id'],m['sector'])==(sid,r['tic_id'],s)
    cad = m['search_bin_days']
    lc = OUT/'processed'/(m['label']+'.npz')
    pin(pins,lc)
    pin(pins,ROOT/m['path'],m['sha256'])
    raw = dict(np.load(lc))
    t = load(OUT/'targets'/(sid+'.json'))['match']
    pin(pins,OUT/'targets'/(sid+'.json'))
    if m['provenance']=='TESScut aperture':
        aperture,_ = survey.extract(ROOT/m['path'],float(t['ra']),float(t['dec']),cad)
        assert np.allclose(raw['time'],aperture['time'],atol=1.e-9,rtol=0.)
        assert np.allclose(raw['flux'],aperture['flux'],atol=1.e-9,rtol=0.)
        return dict(aperture=raw),cad
    _,_,_,cube = source_files(r)
    info = load(cube)
    pin(pins,cube)
    pin(pins,ROOT/info['path'],info['sha256'])
    aperture,_ = survey.extract(ROOT/info['path'],float(t['ra']),float(t['dec']),cad)
    return dict(pipeline=raw,aperture=aperture),cad


def case(job):
    r,entries = job
    sid,s = r['source_id'],int(r['sector'])
    info = dict(source_id=sid,tic_id=r['tic_id'],sector=s,center_btjd=float(r['center_btjd']),
                duration_days=float(r['duration_days']),event_id=r['event_id'])
    c,w = info['center_btjd'],info['duration_days']
    pins = {}
    pin(pins,peers.cone(sid))
    pin(pins,peers.cone(sid).with_suffix('.json.request.json'))
    data,dt = target(r,pins)
    grid = shifted_grid(data['aperture']['time'],c,w)
    rows,ref = [],[]
    for q in entries:
        path = peers.location(q)/'receipt.json'
        pin(pins,path)
        rec = load(path)
        assert rec['source']==q
        pin(pins,ROOT/rec['archive'],rec['digest'])
        row = dict(q,center_btjd=c,duration_days=w,status=rec['status'])
        rows.append(row)
        if rec['status']!='same CCD':
            continue
        file = ROOT/rec['path']
        pin(pins,file,rec['sha256'])
        assert peers.camera(file)==(q['camera'],q['ccd'])
        try:
            d,_ = survey.extract(file,q['ra'],q['dec'],dt)
        except (ValueError,np.linalg.LinAlgError) as exc:
            row.update(status='photometry',error=str(exc))
            continue
        z = heights(d['time'],d['flux'],grid,w,dt)
        if not np.isfinite(z[0]).all():
            row['status'] = 'missed'
            continue
        row.update(status='measured',local_snr=z[0,2],ppm=z[0,0],error_ppm=z[0,1])
        ref.append(z[:,0])
    stats = summarize([(x['local_snr'],x['ppm']) for x in rows if x['status']=='measured'])
    if stats['n']<12:
        raise RuntimeError(f"Only {stats['n']} controls in S{s}")
    controls = np.asarray(ref).T
    outcomes = []
    traces = dict(grid=grid,amplitudes=controls)
    for name,lc in data.items():
        x = heights(lc['time'],lc['flux'],grid,w,dt)
        valid = np.isfinite(x[:,0])&np.isfinite(controls).all(axis=1)
        if not valid[0]:
            outcomes.append(dict(info,product=name,status='missed',**stats))
            continue
        assert valid.sum()>=30
        result,curves = regress(x[valid,0],controls[valid])
        z = dict(info,product=name,status='measured',total=len(rows),local_ppm=x[0,0],local_error=x[0,1],
                 local_snr=x[0,2],target_ge=int(sum(item['local_snr']>=x[0,2] for item in rows if 'local_snr' in item)),
                 **stats,**result)
        for k in ('sap','background','cx','cy'):
            if k not in lc:
                continue
            value = fit_pulse(lc['time'],lc[k],c,w,bin_days=dt)
            z[k+'_snr'] = value['local_snr'] if value else None
        outcomes.append(z)
        traces[name+'_use'] = valid
        traces.update({name+'_'+k:v for k,v in curves.items()})
    return clean(dict(rows=rows,outcomes=outcomes,pins=pins)),traces


def run(smoke,workers):
    dest = OUT/'smoke/nearby' if smoke else peers.PLACE
    dest.mkdir(exist_ok=True,parents=True)
    fields = defaultdict(list)
    for q in peers.jobs():
        fields[q['source_id'],q['sector']].append(q)
    first = CAT/'single_epochs.csv'
    second = CAT/'single_pairs.csv'
    trials = {}
    for r in records(first):
        k = (r['source_id'],int(r['sector']))
        if k in fields:
            trials[k] = r
    for r in records(second):
        k = (r['source_id'],int(r['second_sector']))
        if k in fields:
            trials[k] = dict(source_id=k[0],sector=k[1],tic_id=r['tic_id'],sample='primary',
                             center_btjd=r['second_center_btjd'],duration_days=r['second_duration_days'],
                             event_id=r['second'])
    assert trials.keys()==fields.keys() and len(trials)==4
    places,files = {},{}
    for p in (first,second):
        pin(places,p)
    jobs = [(trials[k],entries) for k,entries in fields.items()
            if not smoke or all((peers.location(q)/'receipt.json').is_file() for q in entries)]
    outcomes,peers_all = [],[]
    assert jobs
    with ProcessPoolExecutor(workers) as pool:
        for item,traces in pool.map(case,jobs):
            outcomes.extend(item['outcomes'])
            peers_all.extend(item['rows'])
            for k,v in item['pins'].items():
                assert places.setdefault(k,v)==v
            for z in item['outcomes']:
                print(z['tic_id'],z['sector'],z['product'],z['n'],z['pos'],z['median'],
                      *[z.get(k) for k in ('local_snr','common_ge','controls','raw_snr','median_snr','pc3_snr')],flush=True)
            path = dest/(z['event_id']+'.npz')
            np.savez_compressed(path,**traces)
            files[path.name] = sha(path)
    where = dest if smoke else CAT
    for tag,data in [('nearby.csv',outcomes),('comparison_stars.csv',peers_all)]:
        path = where/tag
        write(path,data)
        files[tag] = sha(path)
    stats = dict(epochs=len(jobs),fields=len({t['source_id'] for t,q in jobs}),
                 controls=len(peers_all),outcomes=Counter(q['status'] for q in peers_all))
    dump(dest/'checks.json',dict(inputs=places,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
