"""Read-only review of Selection 4 search products. Keep the running survey separate."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from scripts.common.pulse_search import PROCESSED, fit_pulse
from scripts.search.selection3_review import write_table
from scripts.search.selection4_parent import ROOT, OUT, read, sha
from scripts.search.selection4_coherence import joint

BASE = OUT/'catalog_review_20261215'
CAT = ROOT/'catalogs/selection4_review'
INPUT = BASE/'input'
FRAMES = BASE/'frames'
FOLDS = BASE/'folds'


def inputs():
    for path, h in json.loads((INPUT/'record.json').read_text())['sha256'].items():
        assert sha(INPUT/path) == h, path
    records = read(INPUT/'checks/priority_checks.csv') + read(INPUT/'checks/supplement.csv')
    assert len({r['event_id'] for r in records}) == len(records)
    return records


def meta(sid, sector):
    return json.loads((OUT/'sectors'/f'{sid}_s{int(sector):04d}.json').read_text())['sector']


def frames(row):
    from scripts.search import selection12_single_frames as images
    from scripts.search.selection12_single_metrics import camera
    images.PIX, images.FRAMES = OUT/'pixels', FRAMES
    key = row['event_id']
    m = meta(row['source_id'],row['sector'])
    assert m['source_id']==row['source_id'] and m['label'] in key
    cam, ccd = camera(ROOT/m['path'])
    meas = images.measure(dict(row,review_id=key))
    return dict(tic_id=row['tic_id'],sector=row['sector'],camera=cam,ccd=ccd,
                product=m['provenance'],flux_column=m['flux_column'],lc_uri=m['uri'],**meas)


def extended(key):
    """Longer baseline for six ambiguous stamps, at 0.25 trigger-width spacing."""
    from astropy.io import fits
    rec = json.loads((OUT/'pixels'/(key+'.json')).read_text())
    assert rec['event_id']==key
    with fits.open(ROOT/rec['cutout_path']) as hd:
        h = hd[1].data
        q = (h['TIME']-rec['center_btjd'])/rec['duration_days']
        sel = (np.abs(q)<5) & (h['QUALITY']==0)
        cube = h['FLUX'][sel].astype(float)
        q = q[sel]
    x,y = rec['target_pixel']
    yy,xx = np.indices((9,9))
    outer = np.hypot(xx-x,yy-y)>3
    baseline = np.nanmedian(cube,axis=0)
    sky = outer & (baseline<=np.nanpercentile(baseline[outer],40))
    series = cube - np.nanmean(cube[:,sky],axis=1)[:,None,None]
    design = np.stack([np.ones_like(q),q],axis=1)
    ok = abs(q)>2.7
    trend = np.linalg.lstsq(design[ok],series[ok].reshape(-1,81),rcond=None)[0]
    res = series - (design@trend).reshape(-1,9,9)
    frames = np.stack([np.nanmean(res[(q>=k/4-.125)&(q<k/4+.125)],axis=0)
                       for k in range(-9,10)])
    assert np.isfinite(frames).all()
    return frames - np.median(frames,axis=0), x, y


def controls(item):
    # Same sector, camera, epoch, width and photometric fit as the existing control test.
    from scripts.search.selection12_single_metrics import series
    stars, events = item
    out = []
    for star in stars:
        z = series(star['label'])
        for r in events:
            if star['tic_id']==r['tic_id'] or star['source_id']==r['source_id']:
                continue
            fit = fit_pulse(z['time'],z['flux'],float(r['discovery_btjd']),float(r['hours'])/24,
                            bin_days=float(star['search_bin_days']))
            if fit:
                out.append((r['event_id'],star['source_id'],fit['local_snr'],fit['amplitude_ppm']))
    return out


def singles(rows, pool):
    FRAMES.mkdir(exist_ok=True)
    records = [r for r in rows if r['kind']=='single']
    stamps = list(pool.map(frames,records,chunksize=4))
    write_table(BASE/'stamps.csv',stamps)
    print('Image records',Counter(r['image_status'] for r in stamps),flush=True)
    groups, stars = defaultdict(list), defaultdict(list)
    for r, s in zip(records,stamps):
        assert r['event_id']==s['event_id']
        groups[int(s['sector']),s['camera']].append(r)
    for star in read(ROOT/'results/selection12_single_review_20261212/sectors.csv'):
        stars[int(star['sector']),int(star['camera'])].append(star)
    # Bound I/O for the broad screen. Keep full camera comparisons for the atlas.
    tasks = []
    for k,events in groups.items():
        band = sorted(stars[k],key=lambda r:r['source_id'])
        assert len({r['source_id'] for r in band})==len(band)
        full = [r for r in events if r['native_pass']=='True' or r['repeat']=='True']
        other = [r for r in events if r not in full]
        for targets, sample in [(full,band),(other,band[::max(1,(len(band)+63)//64)])]:
            if targets:
                tasks.extend((sample[i:i+32],targets) for i in range(0,len(sample),32))
    fits=defaultdict(list)
    for result in pool.map(controls,tasks):
        for key,source,snr,amplitude in result:
            fits[key].append((source,snr,amplitude))
    report=[]
    for r in records:
        key = r['event_id']
        values = fits[key]
        report.append(dict(event_id=key,controls_n=len(values),controls_pos=sum(v[1]>3 for v in values),
                           median_ppm=round(float(np.median([v[2] for v in values])),2) if values else None))
    write_table(BASE/'controls.csv',report)
    print('Control fits',sum(map(len,fits.values())),flush=True)


def fold(row):
    sid, key = row['source_id'],row['event_id']
    screen = json.loads((OUT/'screen/targets'/(sid+'.json')).read_text())
    event = screen['periodic']
    assert event['event_id']==key
    p, mid = event['period_days'], event['center_btjd']
    assert np.isclose(p, float(row['detected_days']), rtol=1e-9)
    assert np.isclose(mid, float(row['discovery_btjd']), rtol=1e-9)
    target = json.loads((OUT/'targets'/(sid+'.json')).read_text())
    assert target['complete'] and target['searched_sectors']>0
    sectors = set(target['coverage']['footprint_sectors'])
    if len(sectors)!=target['requested_sectors']:
        sectors = {int(f.stem.split('_s')[-1]) for f in (OUT/'sectors').glob(sid+'_s*.json')}
    assert len(sectors)==target['requested_sectors']
    data=[]
    for sec in sorted(sectors):
        rec=json.loads((OUT/'sectors'/f'{sid}_s{sec:04d}.json').read_text())
        if not rec['complete']:
            continue
        with np.load(PROCESSED/(rec['sector']['label']+'.npz')) as z:
            phase=((z['time']-mid)/p+.5)%1-.5
            # Inspect prepared photometry before subtraction of orbital harmonics.
            y=z['flux']
            data.append(np.column_stack((phase,1e6*(y-np.nanmedian(y)),np.full(len(y),sec))))
    assert len(data)==target['searched_sectors']
    phase,flux,sec=np.concatenate(data).T
    good=np.isfinite(flux)
    nbin=120
    x=(np.arange(nbin)+.5)/nbin-.5
    idx=np.minimum(nbin-1,((phase[good]+.5)*nbin).astype(int))
    order=np.argsort(idx)
    bins=np.split(flux[good][order],np.cumsum(np.bincount(idx,minlength=nbin))[:-1])
    med=np.array([np.median(b) if len(b) else np.nan for b in bins])
    fits=next(g['fits'] for g in screen['repeated_local_fits'] if g['event_id']==key)
    rows=[r for r in fits if r['series']=='raw']
    assert len(rows)==int(row['cycles'])
    amp,err,cyc=np.array([[r['amplitude_ppm'],r['error_ppm'],r['cycle']] for r in rows]).T
    snr=amp/err
    np.savez_compressed(FOLDS/(sid+'.npz'),phase=x,flux=med,n=[len(b) for b in bins],
                        cycle=cyc,amp=amp,err=err)
    rv=joint(row)
    return dict(tic_id=row['tic_id'],source_id=sid,event_id=key,gaia_days=float(row['period_days']),
                fold_days=p,center_btjd=mid,width_phase=event['duration_days']/p,
                photometric_orbit=row['known_eb'],n_sectors=len(data),n_cycles=len(set(cyc)),
                positive=sum(amp>0),n_fits=len(amp),n_snr3=sum(snr>=3),best_snr=max(snr),
                other_snr=rv['other_snr'],amp_ppm=rv['mean_ppm'],amp_err_ppm=rv['error_ppm'],
                draws=rv['rv_total'],geometry=rv['geometry'],compact=rv['compact'],
                point_q995_ppm=rv['point_ppm_995'],
                matched_point=rv['point_joint_scale'],matched_compact=rv['compact_joint'],
                min_phase=x[np.nanargmin(med)],fold_min_ppm=np.nanmin(med),fold_max_ppm=np.nanmax(med))


def repeats(rows,pool):
    FOLDS.mkdir(exist_ok=True)
    seen={r['event_id'] for r in read(INPUT/'followup/manual.csv')}
    todo=[r for r in rows if r['kind']=='periodic' and r['repeat']==r['rv_priority']=='True']
    todo.sort(key=lambda r:(r['event_id'] in seen,-float(r['period_days']),r['source_id']))
    report=list(pool.map(fold,todo,chunksize=2))
    write_table(BASE/'repeat_metrics.csv',report)
    print(len(report),'periodic targets',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--only',choices=['single','periodic'])
    args=cli.parse_args()
    rows=inputs()
    with ProcessPoolExecutor(args.workers) as pool:
        if args.only!='periodic':
            singles(rows,pool)
        if args.only!='single':
            repeats(rows,pool)
