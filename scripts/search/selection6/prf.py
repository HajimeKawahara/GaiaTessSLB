"""Independent TESS PRF reductions at frozen survey ephemerides."""
import argparse
import csv
from types import SimpleNamespace

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from scripts.pixels.tic52869343 import catalog_positions, contrast, get_prf, mad, scene, stack
from scripts.pixels.selection5_pair import extract
from scripts.search.selection3_review import clean, write_table
from . import OUT, ROOT, load, dump, sha
from .imaging import FIELDS


def offset(t,epoch,period):
    return (t-epoch+period/2)%period-period/2


def calibrate(file,rows,epoch,period,width):
    m=load(file)
    path=ROOT/m['path']
    assert sha(path)==m['sha256']
    a=SimpleNamespace(s=m['sector'])
    with fits.open(path) as h:
        hdr=h[1].header
        a.cam,a.ccd,a.cad=hdr['CAMERA'],hdr['CCD'],hdr['TIMEDEL']
        assert hdr['SECTOR']==a.s and hdr['TIMESYS']=='TDB'
        d=h[1].data
        g=(d['QUALITY']==0) & np.isfinite(d['TIME'])
        for k in ['FLUX','FLUX_ERR']:
            g &= np.isfinite(d[k]).all(axis=(1,2))
        g &= (d['FLUX']!=0).any(axis=(1,2)) & (d['FLUX_ERR']>0).all(axis=(1,2))
        a.t=d['TIME'][g].astype(float)
        a.y=d['FLUX'][g].astype(float).reshape(-1,81)
        if len(a.t)<50 or not (np.diff(a.t)>0).all():
            raise ValueError('Incomplete field or fewer than 50 usable cadences')
        a.noise=np.median(d['FLUX_ERR'][g].astype(float),axis=0).ravel()
        a.wcs=WCS(h[2].header)
        col,row=hdr['1CRV4P'],hdr['2CRV4P']
    a.year=Time(2457000+np.median(a.t),format='jd',scale='tdb').jyear
    xy=catalog_positions(rows[:1],a.year,a.wcs)[0]
    prf,refs,_=get_prf(a.cam,a.ccd,a.s,col+xy[0],row+xy[1])
    a.model=lambda z:prf.locate(*z,(9,9)).ravel()
    radius=min(.18*period,max(.75,width*1.5))
    keep=(abs(offset(a.t,epoch,period))>radius)&(abs(offset(a.t,epoch+.5*period,period))>radius)
    if keep.sum()<50:
        raise ValueError('No reference baseline')
    a.ref=np.median(a.y[keep],axis=0)
    scene(a,rows)
    extract(a)
    a.cal.update(inputs={m['path']:m['sha256'],**{f['path']:f['sha256'] for f in refs}})
    return a


def measure(a,epoch,period,width,half,order=2):
    """Normalize per-sector uncertainties by measuring off-conjunction contrasts."""
    controls=[]
    aperture={k:[] for k in a.lcs if k not in ['plain','prf']}
    for tc in np.arange(a.t[0],a.t[-1],max(.04,width/5)):
        if abs(offset(tc,epoch,period/2))<min(.2*period,half+width/2):
            continue
        m,_=contrast(a.t,tc,a.cad,width,half,order)
        if m is not None:
            controls.append(m.w@(a.y[m.sl]-a.ref)*a.units/m.norm)
            for k in aperture:
                aperture[k].append(m.w@a.lcs[k][m.sl]/m.norm)
    if len(controls)<25:
        raise ValueError('Fewer than 25 off-conjunction reference windows')
    a.ctrl=np.array(controls)
    ls={}
    for k in ['plain','prf']:
        ls[k]=a.ctrl@a.op[k][0]
    # Fixed apertures receive the same treatment, including the median background.
    ls.update({k:np.asarray(v) for k,v in aperture.items()})
    a.std={k:mad(v) for k,v in ls.items()}
    if not all(np.isfinite(z) and z>0 for z in a.std.values()):
        raise ValueError('Degenerate control variance')
    result=[]
    for cycle in np.unique(np.rint((a.t-epoch)/period).astype(int)):
        tc=epoch+cycle*period
        m,counts=contrast(a.t,tc,a.cad,width,half,order)
        if counts['core']==0:
            continue
        row=dict(sector=a.s,cycle=cycle,center_btjd=tc,**counts,used=m is not None)
        result.append(row)
        if not m:
            continue
        for k,f in a.lcs.items():
            row[k]=m.w@f[m.sl]
            row[k+'_error']=a.std[k]*m.norm
        row.update(error=row['prf_error'],norm=m.norm,controls=len(a.ctrl))
        im=m.w@(a.y[m.sl]-a.ref)*a.units
        row['_delta']=im
        co=a.op['prf']@im
        assert np.isclose(co[0],row['prf'])
        signed=a.ctrl@a.op['prf'].T
        for j,name in ((1,'background'),(4,'move_x'),(5,'move_y')):
            row[name+'_z']=(co[j]/m.norm-np.median(signed[:,j]))/mad(signed[:,j])
    return result


def unique(measurements):
    """Use one contrast per orbital cycle even on overlapping sector edges."""
    by_cycle={}
    for r in measurements:
        if r['used']:
            k=int(r['cycle'])
            if k not in by_cycle or by_cycle[k]['error']>r['error']:
                by_cycle[k]=r
    return sorted(by_cycle.values(),key=lambda r:r['cycle'])


def astrometry(series,good,rows,seed,trials=1000):
    """Fit difference PRFs at field stars and on a common tangent plane.

    Normalize each sector to its own empirical control scatter. The position
    injections calibrate localization conditional on a source at the target.
    """
    rng=np.random.default_rng(seed)
    grid=np.arange(-60.,60.1,3.)
    small=np.arange(-14.,14.1,.7)
    def mesh(x):
        return np.stack(np.meshgrid(x,x),axis=-1).reshape(-1,2)
    offsets=np.vstack([mesh(grid),mesh(small)])
    stars=[k for k,r in enumerate(rows) if float(r['separation_deg'])*3600<64]
    assert stars[0]==0
    target=len(offsets)
    length=target+len(stars)
    numerator=np.zeros(length)
    weight=np.zeros(length)
    null=np.zeros((trials,length),dtype=np.float32)
    signal=np.zeros(length)
    for a in series:
        data=[f for f in good if f['sector']==a.s]
        if not data:
            continue
        locations=np.vstack((a.xy+offsets@np.linalg.inv(a.sky).T,a.xyz[stars]))
        profiles=np.array([a.model(xy) for xy in locations])
        proj=a.proj['prf']
        spatial=profiles@proj.T
        scale=spatial[target]@spatial[target]
        operator=spatial@proj/scale
        norm=np.sum(spatial**2,axis=1)/scale
        mock=np.zeros((trials,81))
        for f in data:
            w=f['error']**-2
            numerator+=w*(operator@f['_delta'])
            weight+=w*norm
            signal+=w*(operator@a.prf)
            mock+=w*f['norm']*a.ctrl[rng.integers(len(a.ctrl),size=trials)]
        null+=mock.astype('f')@operator.astype('f').T
    score=numerator/np.sqrt(weight)
    assert np.isclose(score[target],stack(good)['snr'],rtol=1.e-5)
    amp=numerator[target]/weight[target]
    peak=np.argmax(score[:target])
    dist=np.linalg.norm(offsets[peak])
    noise=null[:,target]/np.sqrt(weight[target])
    mock=(null+max(0.,amp)*signal[None,:])/np.sqrt(weight)
    winners=np.argmax(mock[:,:target],axis=1)
    radius=np.linalg.norm(offsets[winners],axis=1)
    field=[]
    for j,k in enumerate(stars):
        f=rows[k]
        field.append(dict(source_id=f['source_id'],arcsec=float(f['separation_deg'])*3600,
                          G=f['phot_g_mean_mag'],score=score[target+j],
                          amp_target_ppm=numerator[target+j]/weight[target+j],
                          beats_target_in_injections=int(np.sum(mock[:,target+j]>mock[:,target]))))
    return dict(target_score=score[target],best_score=score[peak],
                east_north_arcsec=offsets[peak].tolist(),radial_offset=dist,
                injections=trials,calibration_ppm=max(0.,amp),controls_ge=int(sum(noise>=score[target])),
                radial_50_90_95=np.quantile(radius,[.5,.9,.95]).tolist(),as_far=int(sum(radius>=dist)),
                field=field)


def assess(sid,key,base=OUT,custom_width=None):
    item=load(base/'screen/targets'/(sid+'.json'))
    e=next(x for x in item['events'] if x['event_id']==key)
    c=e['center_btjd']
    p=e.get('period_days') or e['gaia_period_days']
    width=custom_width or e['duration_days']
    half=min(.39*p,max(.75,2.5*width))
    directory=FIELDS/sid
    assert sha(directory/'field.csv')==load(directory/'field.json')['sha256']
    with (directory/'field.csv').open(encoding='utf-8-sig') as f:
        rows=sorted(csv.DictReader(f),key=lambda r:r['source_id']!=sid)
    assert rows[0]['source_id']==sid
    series=[]
    tested=[]
    problems={}
    dest=base/'prf'/key
    for file in sorted(directory.glob('s[0-9][0-9][0-9][0-9].json')):
        try:
            a=calibrate(file,rows,c,p,width)
            r=measure(a,c,p,width,half)
            tested.extend(r)
            series.append(a)
            print(key,a.s,len(r),sum(x['used'] for x in r),flush=True)
        except (ValueError,AssertionError,RuntimeError,np.linalg.LinAlgError) as exc:
            problems[file.stem]=repr(exc)
            print(file,exc,flush=True)
    used=unique(tested)
    assert used,(key,problems)
    result=dict(source_id=sid,tic_id=e['tic_id'],event_id=key,center=c,period=p,width=width,
                half=half,available=len(series),problems=problems,field=sha(directory/'field.csv'),
                calibrations=[a.cal for a in series],stack={k:stack(used,k) for k in series[0].lcs})
    result['position']=astrometry(series,used,rows,[int(sid),20261223])
    alt={}
    for factor,order,w in [(.75,2,width),(1.6,2,width),(1,1,width),(1,2,e['expected_duration_days'])]:
        adjusted=min(.4*p,max(.32,half*factor,1.4*w))
        r=[]
        for a in series:
            if not any(f['sector']==a.s for f in used):
                continue
            try:
                r+=measure(a,c,p,w,adjusted,order)
            except ValueError:
                continue
        alt[f'{factor}:{order}:{w:.6f}']=stack(unique(r))
    result.update(alternatives=alt)
    dest.mkdir(exist_ok=True,parents=True)
    write_table(dest/'cycles.csv',[{k:v for k,v in r.items() if k!='_delta'} for r in tested])
    write_table(dest/'field_scores.csv',result['position']['field'])
    dump(dest/'result.json',clean(result))
    print(key,clean(result['stack']),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('event_id',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--duration',type=float)
    args=parser.parse_args()
    for key in args.event_id:
        base=OUT/'smoke' if args.smoke else OUT
        if key.startswith('tic'):
            sid=key.split('_gaia')[1].split('_')[0]
        else:
            sid=key.split('_')[0]
        assess(sid,key,base,args.duration)
