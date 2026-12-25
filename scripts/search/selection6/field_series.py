"""Search newly projected sectors without modifying the main survey.

Images use the current archive WCS and QUALITY=0. Apply the same
extraction as the main survey first. If the outer stamp is truncated,
retry on pixels with nearly complete coverage. Report aperture losses
and keep these secondary measurements separate from the frozen census.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from scripts.common.pulse_search import BIN,DURATIONS,bin_series,robust_sigma,fit_pulse
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,dump,load,sha
from . import survey,fast,field_cubes
from .epoch_checks import pin
from .catalog import write

FAINT = ROOT/'results/selection6_faint_20261223'


def paths(part,smoke):
    base = OUT if part=='main' else FAINT
    dest = base/('smoke/field_search' if smoke else 'field_search')
    table = CAT if part=='main' else CAT/'faint'
    return dest,table


def finite_aperture(file,cube,dt):
    """Fit a three-component sky model in a partly truncated stamp."""
    with fits.open(file) as h:
        d = h[1].data
        ok = (d['QUALITY']==0)&np.isfinite(d['TIME'])&np.any(np.isfinite(d['FLUX'])&(d['FLUX']!=0),axis=(1,2))
        t = d['TIME'][ok].astype(float)
        pixels = d['FLUX'][ok].astype(float)
        total = len(ok)
    if len(t)<50:
        raise ValueError('few unflagged frames')
    valid = np.mean(np.isfinite(pixels),axis=0)>.985
    y,x = np.indices(pixels.shape[1:])
    distance = np.hypot(x-cube['x'],y-cube['y'])
    aperture = valid&(distance<1.6)
    sky = valid&(distance>2.5)&(distance<5.5)
    if aperture.sum()<3 or sky.sum()<8:
        raise ValueError('few finite pixels')
    use = np.isfinite(pixels[:,aperture|sky]).all(axis=1)
    if use.sum()<50:
        raise ValueError('few finite frames')
    t,a = t[use],pixels[use]
    b = np.median(a[:,sky],axis=1)
    raw = a[:,aperture].sum(axis=1)-b*aperture.sum()
    sky_data = a[:,sky]-b[:,None]
    z = (sky_data-np.median(sky_data,axis=0))/np.maximum(1.,np.std(sky_data,axis=0))
    u,s,_ = np.linalg.svd(z,full_matrices=False)
    if s[2]<=1.e-8*s[0]:
        raise ValueError('degenerate background')
    X = np.column_stack([np.ones(len(t)),u[:,:3]])
    keep = np.ones(len(t),bool)
    for _ in range(3):
        if keep.sum()<20:
            raise ValueError('sparse background model')
        coef = np.linalg.lstsq(X[keep],raw[keep],rcond=None)[0]
        res = raw-X@coef
        keep = abs(res-np.median(res))<5*robust_sigma(res)
    flux = raw-X[:,1:]@coef[1:]
    if min(np.median(raw),np.median(flux))<=0:
        raise ValueError('nonpositive baseline')
    weight = np.maximum(a[:,aperture]-b[:,None],0.)
    norm = weight.sum(axis=1)
    def centroid(q):
        return np.divide(weight@q[aperture],norm,out=np.full(len(t),np.nan),where=norm>0)
    time,data = bin_series(t,dict(flux=flux/np.median(flux)-1.,sap=raw/np.median(raw)-1.,
                                 background=b,cx=centroid(x),cy=centroid(y)),dt)
    return dict(time=time,**data),dict(quality_zero_fraction=len(t)/total,aperture_pixels=int(aperture.sum()),
              background_pixels=int(sky.sum()),flux_column='finite aperture + 3 outer-pixel PCs',
              lost_aperture=int(np.count_nonzero((distance<1.6)&~valid)))


def valid(data):
    t,y = data['time'],data['flux']
    return bool(len(t)>=50 and np.all(np.diff(t)>=0) and np.isfinite(t+y).all() and robust_sigma(np.diff(y))>0.)


def photometry(file,cube,star,dt):
    try:
        if cube['size']>11 or cube.get('height',0)>11:
            raise ValueError('rectangular recovery stamp')
        with np.errstate(divide='ignore',invalid='ignore'):
            data,meta = survey.extract(file,float(star['ra']),float(star['dec']),dt)
        if not valid(data):
            raise ValueError('unstable primary extraction')
        return data,meta,'standard'
    except (ValueError,np.linalg.LinAlgError):
        data,meta = finite_aperture(file,cube,dt)
        if not valid(data):
            raise ValueError('unstable finite extraction')
        return data,meta,'finite'


def analyze(job):
    r,t,dest = job
    pins,outputs = {},{}
    receipt = field_cubes.location(r)/'product.json'
    pin(pins,receipt)
    info = load(receipt)
    retry = receipt.with_name('retry.json')
    interior = info['status']=='no cutout' and retry.is_file()
    if interior:
        pin(pins,ROOT/info['archive'],info['digest'])
        pin(pins,retry)
        info = load(retry)
        assert info['original_sha256']==sha(receipt)
    assert info['projection']==r
    sid,s,tic = r['source_id'],int(r['sector']),r['tic_id']
    assert info['source_id']==t['source_id']==sid and info['sector']==s and info['tic_id']==tic
    base = dict(source_id=sid,tic_id=tic,sample=r['sample'],sector=s,searched=int(r['searched']),
         no_nss_solution=t['no_nss_solution'],new_source=t['new_source'],reason=r['reason'],margin=r['margin'],
         projected_camera=r['camera'],projected_ccd=r['ccd'],archive=info['archive'],archive_sha256=info['digest'],
         status=info['status'],reused=info['reused'],interior=interior)
    archive = ROOT/info['archive']
    pin(pins,archive,info['digest'])
    if info['status']=='no cutout':
        return base,pins,outputs
    assert info['status'] in ('inside','outside')
    for item in info['candidates']:
        pin(pins,ROOT/item['path'],item['sha256'])
    cube = info['candidates'][info['chosen']]
    file = ROOT/cube['path']
    actual = field_cubes.field(file,t,s)
    assert all(cube[k]==v for k,v in actual.items())
    base.update(**actual,file=cube['path'],raw_sha256=cube['sha256'])
    if not actual['inside']:
        return base,pins,outputs
    period,expected = float(t['period_days']),float(t['duration_days'])
    dt = max(1/720,min(BIN,expected/6)) if period<50 else (1/144 if expected<.12 else BIN)
    try:
        data,meta,method = photometry(file,cube,t,dt)
    except (ValueError,np.linalg.LinAlgError) as exc:
        return dict(base,status='unusable',failure=str(exc)),pins,outputs
    tm,flux = data['time'],data['flux']
    cadence = max(dt,round(float(np.median(np.diff(tm)))*86400)/86400)
    data['search_flux'] = flux.copy()
    coeff = None
    if period<50:
        data['search_flux'],coeff = survey.sc.harmonic_residual(tm,flux,period)
    assert np.isfinite(data['search_flux']).all()
    label = f'tic{tic}_s{s:04d}_gaia{sid}_compact'
    series = dest/'processed'/(label+'.npz')
    path = dest/'sectors'/f'{sid}_s{s:04d}.json'
    np.savez_compressed(series,**data)
    events,scales = [],[]
    if period>=10:
        widths = sorted({*DURATIONS,max(4*cadence,min(.2*period,expected))})
        events,scales = fast.search(tm,data['search_flux'],durations=widths,bin_days=cadence)
        for e in events:
            e.update(source_id=sid,tic_id=tic,sector=s,label=label)
            sap = fit_pulse(tm,data['sap'],e['center_btjd'],e['duration_days'],bin_days=cadence)
            e['sap_amplitude_ppm'] = sap['amplitude_ppm'] if sap else None
            e['sap_local_snr'] = sap['local_snr'] if sap else None
    noise = robust_sigma(np.diff(flux))/np.sqrt(2)*1.e6
    record = dict(**meta,source_id=sid,tic_id=tic,sector=s,provenance='TESScut aperture',
                  path=cube['path'],sha256=cube['sha256'],label=label,search_bin_days=cadence,
                  usable_30min_bins=len(tm),expected_duration_resolved=expected>=4*cadence,
                  start_btjd=tm[0],stop_btjd=tm[-1],point_to_point_ppm=noise,
                  orbital_harmonic_coefficients=coeff.tolist() if coeff is not None else None,
                  single_event_search_performed=period>=10,duration_scales=scales,method=method)
    dump(path,clean(dict(complete=True,sector=record,events=events)))
    outputs = {str(f.relative_to(dest)):sha(f) for f in (series,path)}
    scores = [q['score'] for q in events]
    base.update(status='measured',method=method,series=label,series_sha256=outputs[str(series.relative_to(dest))],
                sector_sha256=outputs[str(path.relative_to(dest))],cadence=cadence,bins=len(tm),
                aperture=meta['aperture_pixels'],lost=meta.get('lost_aperture',0),scatter_ppm=noise,
                positive=sum(v>=6 for v in scores),negative=sum(v<=-6 for v in scores),
                largest=max([0]+scores),deepest=-min([0]+scores),first_btjd=tm[0],last_btjd=tm[-1])
    return clean(base),pins,outputs


def run(part,smoke,workers,limit):
    dest,cat = paths(part,smoke)
    assert smoke or not limit
    for sub in ('sectors','processed'):
        (dest/sub).mkdir(parents=True,exist_ok=True)
    jobs = [(r,t,dest) for r,t in field_cubes.plan(part) if not smoke or
            (field_cubes.location(r)/'product.json').is_file()]
    if limit:
        jobs = jobs[:limit]
    pins,outputs,rows = {},{},[]
    for f in (cat/'field_gaps.csv',cat/'targets.csv'):
        pin(pins,f)
    print(part,len(jobs),flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for i,(r,data,files) in enumerate(pool.map(analyze,jobs),1):
            rows.append(r)
            for k,h in data.items():
                assert pins.setdefault(k,h)==h
            assert outputs.keys().isdisjoint(files)
            outputs.update(files)
            if i%100==0:
                print(i,Counter(r['status'] for r in rows),flush=True)
    measured = [r for r in rows if r['status']=='measured']
    path = (dest if smoke else cat)/'field_recovery.csv'
    write(path,rows)
    stats = dict(checks=len(rows),status=Counter(r['status'] for r in rows),measured=len(measured),
                 sources=len({r['source_id'] for r in measured}),methods=Counter(r['method'] for r in measured),
                 no_nss=sum(r['no_nss_solution']=='True' for r in measured),
                 previously_unmeasured=len({r['source_id'] for r in measured if not r['searched']}),
                 positive=sum(r['positive'] for r in measured),negative=sum(r['negative'] for r in measured))
    dump(dest/'series.json',dict(inputs=pins,outputs=outputs,summary=stats,table=sha(path)))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('part',choices=['main','faint'])
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int,default=0)
    cli.add_argument('--workers',type=int,default=2)
    run(**vars(cli.parse_args()))
