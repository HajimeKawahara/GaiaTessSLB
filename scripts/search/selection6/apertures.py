"""Inspect normalization of TESScut apertures for image-checked single events."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.search.selection3_review import clean
from . import OUT, CAT, ROOT, sha, load, dump
from . import dynamics, rv, solo, prf
from .catalog import write
from .roster import BATCHES, records

ANOMALOUS = 'tic333247308_s0109_gaia2946935842435800704_compact_t4328.177675_d0.200000'
VARIABLE = 'tic405029985_s0108_gaia3028384640173052288_compact_t4301.331612_d0.200000'
CUSTOM = 'TESScut aperture'


def aperture(pixels, x, y):
    """Check the native aperture before any correction by the background PCs."""
    yy,xx = np.indices(pixels.shape[1:])
    distance = np.hypot(xx-x,yy-y)
    inside, outside = distance<1.6, distance>2.5
    assert inside.any() and outside.any()
    sky = np.median(pixels[:,outside],axis=1)
    net = pixels[:,inside].sum(axis=1) - inside.sum()*sky
    image = np.median(pixels,axis=0)
    core = image.flat[distance.argmin()]
    return dict(n_images=len(pixels), n_core=inside.sum(), n_sky=outside.sum(),
                median_net=np.median(net), fraction_negative=np.mean(net<=0),
                median_background=np.median(sky), median_center=core,
                median_min=np.min(image), median_max=np.max(image),
                all_negative=bool(np.max(image)<=0), nonpositive=bool(np.median(net)<=0))


def group(task):
    (part, sid, sector), events = task
    base = BATCHES[part]
    path = base/'sectors'/f'{sid}_s{sector:04d}.json'
    m = load(path)['sector']
    assert m['source_id']==sid and m['sector']==sector
    info = dict(product=m['provenance'], bin_days=m['search_bin_days'], point_to_point_ppm=m.get('point_to_point_ppm'),
                file=m['path'], raw_sha256=m['sha256'], sector_sha256=sha(path))
    if m['provenance']==CUSTOM:
        star = load(base/'targets'/(sid+'.json'))['match']
        file = ROOT/m['path']
        assert sha(file)==m['sha256'] and star['source_id']==sid
        with fits.open(file) as h:
            d = h[1].data
            x,y = WCS(h[2].header).world_to_pixel_values(float(star['ra']),float(star['dec']))
            good = (d['QUALITY']==0) & np.isfinite(d['TIME']) & np.isfinite(d['FLUX']).all(axis=(1,2))
            check = aperture(d['FLUX'][good].astype(float),float(x),float(y))
            assert check['n_core']==m['aperture_pixels'] and check['n_sky']==m['background_pixels']
            info.update(check)
    out=[]
    for e in events:
        assert e['source_id']==sid and e['tic_id']==m['tic_id']
        out.append(dict(event_id=e['event_id'],source_id=sid,tic_id=e['tic_id'],sector=sector,
                        image_status=e['image_status'], **info))
    return clean(out)


def signed(sid, key):
    star=load(OUT/'targets'/(sid+'.json'))['match']
    record=load(OUT/'velocity/events'/(key+'.json'))['fit']
    extra=solo.fit(star,record,dynamics.astrometric_epochs(sid),rv.read_velocity(sid))
    return clean(extra)


def similar():
    """Use all peaks above 4.5 of the same duration in S108, including subthreshold ones."""
    sid = VARIABLE.split('_gaia')[1].split('_')[0]
    prior = load(OUT/'solo'/VARIABLE/'result.json')
    assert prior['source_id']==sid and prior['tic_id']=='405029985'
    file = OUT/'sectors'/(sid+'_s0108.json')
    m = load(file)
    d = m['sector']
    assert d['provenance']==CUSTOM
    best = load(OUT/'velocity/events'/(VARIABLE+'.json'))['fit']
    c,p,width = best['centers'][0],best['period'],best['duration']
    broad = prior['gaia']['fits']['exact']['duration']
    peaks = sorted((v for v in m['events'] if v['duration_days']==width and v['score']>4.5),
                   key=lambda v:v['center_btjd'])
    assert len(peaks)>=3 and sum(v['center_btjd']==c for v in peaks)==1
    field=OUT/'imaging'/sid
    members=sorted(records(field/'field.csv'),key=lambda r:r['source_id']!=sid)
    assert members[0]['source_id']==sid and sha(field/'field.csv')==load(field/'field.json')['sha256']
    a=solo.native(prf.calibrate(field/'s0108.json',members,c,p,width))
    assert a.cal['inputs']==prior['images']['calibrations'][0]['inputs']
    rows=[]
    for e in peaks:
        tc=e['center_btjd']
        for label,w in [('detected',width),('gaia_constrained',broad)]:
            trials=prf.measure(a,tc,p,w,max(1.5,2.5*w))
            [r]=[x for x in trials if x['cycle']==0 and x['used']]
            signal=dict(source_id=sid,tic_id=d['tic_id'],sector=d['sector'],btjd=tc,offset_days=tc-c,
                        threshold=e['score']>=6,score=e['score'],width=w,model=label,
                        aperture_ppm=e['amplitude_ppm'],prf_ppm=r['prf'],prf_err=r['prf_error'],
                        background_z=r['background_z'],horizontal_z=r['move_x_z'],vertical_z=r['move_y_z'])
            rows.append(signal)
    return clean(rows)


def run(smoke, workers):
    directory = OUT/'smoke/apertures' if smoke else CAT
    directory.mkdir(exist_ok=True,parents=True)
    image = OUT/'image_checks'
    if smoke:
        data = [load(image/'results'/(k+'.json')) for k in (ANOMALOUS,VARIABLE)]
    else:
        data = list(records(image/'measurements.csv'))
        assert len(data)==load(image/'summary.json')['events']
    groups = defaultdict(list)
    for e in data:
        if e['sample'] in BATCHES:
            groups[e['sample'],e['source_id'],int(e['sector'])].append(e)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for i,group_rows in enumerate(pool.map(group,sorted(groups.items()),chunksize=8),1):
            rows.extend(group_rows)
            if i%500==0:
                print('Checked',i,'of',len(groups),flush=True)
    assert len({v['event_id'] for v in rows})==len(rows)
    flagged = [v for v in rows if v.get('nonpositive') or v.get('all_negative')]
    special = next(v for v in rows if v['event_id']==ANOMALOUS)
    assert special['all_negative'] and special['image_status']=='invalid_norm'
    clock = signed(special['source_id'],ANOMALOUS)
    examples = similar()
    write(directory/'image_apertures.csv.gz',rows)
    write(directory/'s108_visits.csv',examples)
    result = dict(preliminary=smoke, observations=len(groups), triggers=len(rows),
        custom=sum(r['product']==CUSTOM for r in rows),
        flagged=len(flagged), affected=len({r['source_id'] for r in flagged}),
        sample=special, free_orbit=clock, evidence=[v['event_id'] for v in flagged],
        files={k:sha(directory/k) for k in ('image_apertures.csv.gz','s108_visits.csv')})
    dump((directory if smoke else OUT)/'apertures.json',result)
    print({k:v for k,v in result.items() if isinstance(v,int)},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
