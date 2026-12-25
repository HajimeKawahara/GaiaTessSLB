"""Fixed-ephemeris image tests in crowded fields with weak or missing PRF fits.

Measure one common astrometric translation per sector on the out-of-event
reference, allowing up to 1.2 pixels in either direction. Prefer bright
neighbors when two catalog positions compete for one model component.
No pulse, positive or negative, changes the translation search. Use
the two historical sky estimates independently of the target PRF fit.
"""
import argparse
from collections import defaultdict
from unittest.mock import patch
import warnings

import numpy as np
from scipy.optimize import least_squares,nnls
from scripts.pixels import tic52869343 as scene
from scripts.search.selection3_review import clean

TRIALS = 3000
SEED = 241665


def mag(row):
    return float(row['phot_rp_mean_mag'] or row['phot_g_mean_mag'] or 99.)


def offsets(a,members,limit):
    """Coarse grid and a bounded subpixel fit. Use only the median reference."""
    pos = scene.catalog_positions(members,a.year,a.wcs)
    keep = [0]
    for i,r in enumerate(members[1:],1):
        if mag(r)<17.5 and max(abs(pos[i]-4.))<5.1:
            if min(np.linalg.norm(pos[keep]-pos[i],axis=1))>.55:
                keep.append(i)
    x = pos[keep]
    sig = np.hypot(.6,.01*np.maximum(0.,a.ref-np.median(a.ref)))
    q = np.linalg.qr(scene.SKY/sig[:,None])[0]
    op = (np.eye(81)-q@q.T)/sig[None,:]
    target = op@a.ref
    def residual(shift):
        m = op@np.column_stack([a.model(pt) for pt in x+shift])
        return target-m@nnls(m,target)[0]
    grid = np.linspace(-.85,.85,5)
    candidates = [np.array([i,j]) for i in grid for j in grid]
    z = min(candidates,key=lambda v:np.linalg.norm(residual(v)))
    trials = [least_squares(residual,start,bounds=(-limit,limit)) for start in [z,[0.,0.]]]
    best = min(trials,key=lambda w:w.cost)
    if not best.success or max(abs(best.x))>=limit-.01:
        raise ValueError('No interior reference solution')
    a.wcs.wcs.crpix += best.x
    a.wcs.wcs.set()
    scene.scene(a,members)
    shift = best.x+np.array([a.cal['dx'],a.cal['dy']])
    assert np.allclose(a.xy,pos[0]+shift,atol=1.e-6)
    assert max(abs(shift))<limit
    a.cal.update(dx=shift[0],dy=shift[1],reference_cost=best.cost,ncomponents=len(keep),
                 model_limit=limit)


def calibration(v,rows,period,center,width,pins):
    from . import prf,ROOT,load
    from .image_visits import find
    from .epoch_checks import pin
    from .repeat_images import prepare
    from .long_stability import remote
    cube = find(v['source_id'],f"s{int(v['sector']):04d}.json")
    pin(pins,cube)
    raw = load(cube)
    assert raw['source_id']==v['source_id'] and raw['sector']==int(v['sector'])
    pin(pins,ROOT/raw['path'],raw['sha256'])
    def solve(a,members):
        offsets(a,members,1.2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',RuntimeWarning)
        with patch.object(prf,'scene',solve):
            a = prf.calibrate(cube,rows,center,period,width)
    for w in caught:
        if len(a.t) or str(w.message) not in ['Mean of empty slice','invalid value encountered in scalar divide']:
            warnings.warn(str(w.message),w.category)
    prepare(a)
    remote(a)
    label = 'start_s0001' if a.s<4 else 'start_s0004'
    pin(pins,ROOT/f'data/raw/prf/{label}_cam{a.cam}_ccd{a.ccd}.html')
    for f,h in a.cal['inputs'].items():
        pin(pins,ROOT/f,h)
    return a


def scene_members(members):
    # Resolve the first 5 bright alternatives within 36 arcsec.
    from astropy.coordinates import SkyCoord
    sky = SkyCoord([float(m['ra']) for m in members],[float(m['dec']) for m in members],unit='deg')
    ids = [0]
    for i,m in enumerate(members[1:],1):
        if float(m['separation_deg'])*3600.<=36. and mag(m)<17.5 and min(sky[ids].separation(sky[i]).arcsec)>5.:
            ids.append(i)
        if len(ids)>=6:
            break
    return ids


def location(images,details,rows,meta,seed,draws):
    from .long_stability import field_scores
    from .long_blend import decompose,combine
    mark,d = field_scores(images,details,rows,seed,draws)
    results = []
    ids = scene_members(rows)
    if len(ids)>1:
        data = [decompose(a,b,ids) for a,b in zip(images,details,strict=True)]
        z = combine(data,draws,seed)
        for j,i in enumerate(ids):
            m = rows[i]
            record = dict(meta,member=m['source_id'],rp=m['phot_rp_mean_mag'],g=m['phot_g_mean_mag'],
                          separation=3600*float(m['separation_deg']),primary=j==0,highest=j==z['winner'],
                          ppm=z['joint'][j],error=z['error'][j],snr=z['joint'][j]/z['error'][j],
                          only_snr=z['scores'][j],trials=draws,**z['diagnostics'][j])
            results.append(record)
        d['blend'] = dict(members=[rows[i]['source_id'] for i in ids],
            correlation=z['correlation'].tolist(),cost=z['cost'],dof=z['conditional_dof'],
            visits=[dict(sector=a.s,value=b['value'].tolist(),covariance=b['cov'].tolist(),
                         leakage=b['cross'].tolist(),condition=b['condition'])
                    for a,b in zip(images,data,strict=True)])
        mark.update(joint_ppm=results[0]['ppm'],joint_error=results[0]['error'],joint_snr=results[0]['snr'],
                    favored=results[z['winner']]['member'])
    d['profiles'] = [dict(sector=a.s,curve=b['curve'],ge=b['ge'],controls=len(b['times']),
                          early_late=b['limits'].tolist(),delta=b['delta'].tolist())
                     for a,b in zip(images,details,strict=True)]
    return dict(meta,**mark),results,d


def examine(star,visits,pins,draws):
    from . import load,sha,image_gaps
    from .image_visits import find
    from .roster import records
    from .long_stability import check,combine
    from .epoch_checks import pin
    sid = star['source_id']
    tic = star['tic_id']
    meta = dict(source_id=sid,tic_id=tic,event_id=star['event_id'])
    c,p,w = [float(star[k]) for k in ('center_btjd','period_days','fit_duration_days')]
    field = find(sid,'field.json')
    table = field.with_suffix('.csv')
    pin(pins,field)
    pin(pins,table,load(field)['sha256'])
    rows = sorted(records(table),key=lambda m:(m['source_id']!=sid,mag(m)))
    assert rows[0]['source_id']==sid
    images,apertures,results,localization,blend = [],[],[],[],[]
    for v in visits:
        assert v['source_id']==sid and v['tic_id']==tic
        assert np.isclose(float(v['duration_days']),w,rtol=0,atol=1.e-9)
        assert abs(float(v['center_btjd'])-c-int(v['cycle'])*p)<1.e-7
        a = calibration(v,rows,p,c,w,pins)
        images.append(a)
        records_here,files = image_gaps.examine(('repeat',v,p))
        for k,h in files.items():
            assert pins[k]==h
        apertures.extend(records_here)
        print(tic,a.s,*[round(a.cal[k],3) for k in ['dx','dy','residual_rms_e_s','reference_e_s']],flush=True)
    profile = dict(fits=[a.cal for a in images],measurements={},summaries=[])
    for method,pc in [('full',0),('full',4),('remote',4),('remote',8)]:
        half = min(.39*p,max(.75,2.5*w))
        recipe = w,half,2,pc,method,False,True
        trial = method+str(pc)
        by_product = defaultdict(list)
        maps,taken = [],[]
        for a,v in zip(images,visits,strict=True):
            r = dict(visit_btjd=v['center_btjd'],center_btjd=c,period_days=p,cycle=int(v['cycle']))
            if method=='full' and pc==4:
                first = check(a,r,recipe[:-1]+(False,))[0][0]
                r.update(ppm=first.get('ppm'),error=first.get('error'))
            values,extra = check(a,r,recipe)
            for z in values:
                results.append(dict(meta,variant=trial,**z))
                by_product[z['product']].append(z)
            if extra:
                maps.append(extra)
                taken.append(a)
        for data in by_product.values():
            profile['summaries'].append(dict(meta,variant=trial,**combine(data)))
        if not taken:
            continue
        info = dict(meta,variant=trial,cycles=len(taken))
        mark,deblend,d = location(taken,maps,rows,info,SEED+int(tic),draws)
        localization.append(mark)
        blend.extend(deblend)
        profile['measurements'][trial] = d
        print(tic,trial,*[round(mark[k],3) for k in ['target','best','radius','ppm']],
              mark.get('favored'),mark.get('joint_snr'),flush=True)
    return clean(dict(apertures=apertures,visits=results,positions=localization,blend=blend,detail=profile))


def run(sample,ids,smoke,preview,draws):
    if sample=='faint':
        from .faint_context import paths
        paths()
        from .faint_checks import activate
        activate()
    from . import CAT,OUT,sha,dump
    from .roster import index
    from .faint_repeats import groups
    from .catalog import write
    from .epoch_checks import pin
    assert smoke or (not preview and draws==TRIALS)
    source = OUT/'smoke/catalog' if preview else CAT
    place = OUT/('smoke/crowded' if smoke else 'crowded')
    place.mkdir(exist_ok=True,parents=True)
    target = place if smoke else CAT
    inputs,files = {},{}
    for fn in ('repeated.csv','image_visits.csv.gz'):
        pin(inputs,source/fn)
    events = index(source/'repeated.csv','event_id')
    wanted = groups(source,events,True)
    assert len(set(ids))==len(ids)
    assert set(ids)<=events.keys()
    outputs = defaultdict(list)
    for key in ids:
        obj = examine(events[key],wanted[key],inputs,draws)
        detail = obj.pop('detail')
        outputs['summary'].extend(detail.pop('summaries'))
        for name,values in obj.items():
            outputs[name].extend(values)
        fn = key+'.json'
        dump(place/fn,detail)
        files[fn] = sha(place/fn)
    for name,values in outputs.items():
        fn = 'crowded_'+name+'.csv'
        write(target/fn,values)
        files[fn] = sha(target/fn)
    stats = dict(events=len(ids),draws=draws,visits=len(outputs['apertures'])//2,
                 positions=len(outputs['positions']),sources=len({events[k]['source_id'] for k in ids}))
    dump(place/'checks.json',dict(inputs=inputs,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample',choices=['faint','main'])
    parser.add_argument('ids',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--draws',type=int,default=TRIALS)
    run(**vars(parser.parse_args()))
