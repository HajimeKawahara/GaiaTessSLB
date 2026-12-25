"""Compare the inspected clocks with independent ZTF DR24 photometry.

All sky positions and comparison stars come from the downloaded HATS ranges.
Exposure matching uses HMJD and a common field, filter and readout channel.
Possible TESS source confusion is tested separately with individual frames.
"""
import argparse
import tempfile
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from astropy.coordinates import SkyCoord,get_body_barycentric
from astropy.time import Time
from astropy.constants import c as lightspeed
import astropy.units as u

from scripts.pixels.tic52869343 import mad, pulse
from scripts.search.selection3_review import clean
from . import OUT, ROOT, CAT, load, dump, sha, prf
from .catalog import write
from .roster import records
from .reselect import pin
from . import ground_parquet as ztf

PLACE = OUT/'ground/checks'
MATCH = 2.
PEER_RADIUS = 720.
TIME_MATCH = 8./86400
MIN_REFERENCE = 8


def unpack(obj):
    v = obj['values']
    u0 = np.stack([np.array(v[k],float) for k in ['hmjd','mag','magerr','catflags']])
    ok = (u0[3]==0)&np.all(np.isfinite(u0),axis=0)&(u0[2]>0)
    z = u0[:3,ok]
    return z[:,np.argsort(z[0])]


def group(obj):
    return tuple(obj[k] for k in ['filterid','fieldid','rcid'])


def peers(part,star,wanted,files):
    """Return nearby reference light curves from already cached row groups."""
    label = 'Norder={Norder}/Dir={Dir}/Npix={Npix}/part0.snappy.parquet'.format(**part)
    url = ztf.CATALOG+'/dataset/'+label
    dest = ztf.DEST/label
    with tempfile.TemporaryFile() as sparse:
        def read(request,tag=None):
            name,q = ztf.block(None,url,dest,request,tag,False)
            sparse.seek(q['first'])
            sparse.write(name.read_bytes())
            sparse.flush()
            files.update(pin([name,name.with_suffix('.json')]))
            return q
        sparse.write(b'PAR1')
        head = read('-65536')
        data = pq.ParquetFile(sparse)
        for j in range(data.num_row_groups):
            meta = data.metadata.row_group(j)
            for r in ztf.chunks(meta,ztf.POS):
                read(r,head['etag'])
            t = data.read_row_group(j,columns=ztf.POS,use_threads=False)
            arr = {k:t[k].to_numpy() for k in ztf.POS}
            sky = SkyCoord(arr['objra'].astype(float),arr['objdec'].astype(float),unit='deg')
            d = star.separation(sky).arcsec
            if np.min(d)>MATCH:
                continue
            for r in ztf.chunks(meta,ztf.LIGHT):
                read(r,head['etag'])
            v = data.read_row_group(j,columns=ztf.LIGHT,use_threads=False)['lightcurve']
            for i in np.flatnonzero((d>ztf.CONE)&(d<=PEER_RADIUS)&(arr['nepochs']>=30)):
                item = {k:arr[k][i].item() for k in ztf.POS}
                channel = group(item)
                if channel not in wanted:
                    continue
                x = unpack(dict(values=v[int(i)].as_py()))
                if x.shape[1]<30:
                    continue
                mag = np.median(x[1])
                if abs(mag-wanted[channel])>1.5 or mad(x[1])>.04:
                    continue
                yield (channel,str(item['objectid']),d[i],x)
            del v


def btjd(hmjd,star):
    # Treat the published heliocentric exposure midpoint as based on UTC.
    # The Sun's barycentric displacement is evaluated at the HJD timestamp.
    # The small convention ambiguity is checked separately at the window edges.
    tm = Time(hmjd,format='mjd',scale='utc').tdb
    correction = (get_body_barycentric('sun',tm).dot(star.cartesian)/lightspeed).to_value(u.day)
    return tm.jd-2457000+correction


def local(t,y,allow):
    # No in-window magnitude is used to set its own reference.
    n = np.zeros(len(t),int)
    med = np.full(len(t),np.nan)
    for i,c in enumerate(t):
        k = (abs(t-c)<60.)&(abs(t-c)>1.)&allow
        n[i] = k.sum()
        if n[i]>=MIN_REFERENCE:
            med[i] = np.median(y[k])
    return n,med


def compare(data,refs,allow):
    t,mag,err = data
    m,b = local(t,mag,allow)
    # Use all available peer observations except the central +/- 1 day
    # for the reference brightness of each comparison star.
    check = []
    for _,_,x in refs:
        axis,y,_ = x
        k = np.searchsorted(axis,t)
        a,b1 = np.maximum(0,k-1),np.minimum(k,len(axis)-1)
        nearest = np.where(abs(axis[a]-t)<abs(axis[b1]-t),a,b1)
        ok = abs(axis[nearest]-t)<=TIME_MATCH
        if not ok.any():
            continue
        out = np.full(len(t),np.nan)
        for i in np.flatnonzero(ok):
            usable = (abs(axis-t[i])>1.)&(abs(axis-t[i])<60.)
            if usable.sum()>=MIN_REFERENCE:
                out[i] = np.median(y[usable])-y[nearest[i]]
        check.append(out)
    if check:
        signals = np.asarray(check)
        count = np.isfinite(signals).sum(axis=0)
        correction = np.array([np.nanmedian(y) if k>=MIN_REFERENCE else np.nan
                               for y,k in zip(signals.T,count)])
    else:
        count = np.zeros(len(t),int)
        correction = np.full(len(t),np.nan)
    return m,b,count,correction


def clocks(sid):
    sets = [r for r in records(CAT/'long_profiles.csv') if r['source_id']==sid and r['mode']=='central']
    if sets:
        e, = sets
        yield 'selected',float(e['center_btjd']),float(e['period_days']),float(e['width'])
        t, = [r for r in records(CAT/'long_timing.csv') if r['pc']=='4' and r['source_id']==sid]
        yield 'local',float(t['center_btjd']),float(t['period']),float(t['width'])
    else:
        e, = [r for r in records(CAT/'repeated.csv') if r['source_id']==sid and r['kind']=='periodic']
        yield 'selected',float(e['center_btjd']),float(e['period_days']),float(e['fit_duration_days'])


def process(sid,star,parts,catalog,files):
    selected = [v for v in catalog if v['sep_arcsec']<MATCH]
    ref = defaultdict(list)
    wanted = {}
    for obj in selected:
        x = unpack(obj)
        if x.shape[1]:
            wanted[group(obj)] = float(np.median(x[1]))
    if wanted:
        for part in parts:
            for ch,key,r,x in peers(part,star,wanted,files):
                ref[ch].append((key,r,x))
    for ch,rr in ref.items():
        rr.sort(key=lambda x:x[1])
        ref[ch] = rr[:80]
    references = {str(ch):[k for k,_,_ in v] for ch,v in ref.items()}
    print(sid,'curves',len(selected),'comparisons',{str(k):len(v) for k,v in ref.items()},flush=True)
    times = list(clocks(sid))
    raw_count = sum(o['nepochs'] for o in selected)
    result = []
    for obj in selected:
        z = unpack(obj)
        if z.shape[1]==0:
            continue
        t = btjd(z[0],star)
        off = np.ones(len(t),bool)
        for _,c,p,w in times:
            off &= abs(prf.offset(t,c,p))>w/2+.002
        nr,med,npeer,bias = compare(z,ref[group(obj)],off)
        delta = med-z[1]
        residual = delta-bias
        robust = []
        for series in [delta,residual]:
            use = np.isfinite(series)&off
            robust.append(max(1.,mad(series[use]/z[2,use])) if use.sum()>=15 else 1.)
        for i,x in enumerate(t):
            result.append(dict(source_id=sid,objectid=obj['objectid'],filterid=obj['filterid'],
                 field=obj['fieldid'],channel=obj['rcid'],sep_arcsec=obj['sep_arcsec'],hmjd=z[0,i],
                 approx_btjd=x,mag=z[1,i],error_mag=z[2,i],baseline_n=nr[i],baseline=med[i],peers=npeer[i],
                 bright_mmag=1.e3*delta[i],zero_mmag=1.e3*bias[i],corrected_mmag=1.e3*residual[i],
                 raw_error_scale=robust[0],peers_error_scale=robust[1]))
    summaries,events = [],[]
    for label,c,p,w in times:
        q = []
        for r in result:
            d = prf.offset(r['approx_btjd'],c,p)
            item = dict(r,clock=label,cycle=int(np.rint((r['approx_btjd']-c)/p)),offset_days=d,
                        near_boundary=abs(abs(d)-w/2)<=.002,inside=abs(d)<w/2)
            q.append(item)
            if abs(d)<w/2+.002:
                events.append(item)
        inside = [a for a in q if a['inside']]
        base = dict(source_id=sid,clock=label,period_days=p,center_btjd=c,width_days=w,objects=len(selected),
                    measurements=raw_count,usable=len(q),inside=len(inside),visits=len({a['cycle'] for a in inside}),
                    edge=sum(a['near_boundary'] for a in q),
                    nearest_days=min((abs(a['offset_days']) for a in q),default=None))
        for name,field in [('raw','bright_mmag'),('peers','corrected_mmag')]:
            y = [a for a in inside if np.isfinite(a[field])]
            base[name+'_n'] = len(y)
            if not y:
                continue
            flux = np.array([np.expm1(.4*np.log(10)*a[field]*.001)*1.e6 for a in y])
            sigma = np.array([a['error_mag']*.4*np.log(10)*1.e6 for a in y])
            h = pulse(np.array([a['offset_days'] for a in y]),w,30./86400.)
            weight = np.sum((h/sigma)**2)
            if weight>0:
                base[name+'_ppm'] = np.sum(h*flux/sigma**2)/weight
                base[name+'_formal_error'] = weight**-.5
                adj = sigma*np.array([a[name+'_error_scale'] for a in y])
                weighted = np.sum((h/adj)**2)
                base[name+'_scaled_ppm'] = np.sum(h*flux/adj**2)/weighted
                base[name+'_scaled_error'] = weighted**-.5
        summaries.append(base)
        print(label,base,flush=True)
    return summaries,events,result,references


def neighbors(sid,catalog):
    """Resolved ZTF points near Gaia neighbors in the conditional three-star fit.

    Report actual measurements only. In particular the detections of faint
    sources are a censored sample. Do not treat their absence as a flux limit.
    """
    from .image_visits import find
    cases = [r for r in records(CAT/'long_blend.csv') if r['source_id']==sid
             and r['case']=='remote4_nominal' and r['primary']=='False']
    if not cases:
        return [],{}
    path = find(sid,'field.json').with_suffix('.csv')
    field = {r['source_id']:r for r in records(path)}
    result = []
    for case in cases:
        member = field[case['member']]
        star = SkyCoord(float(member['ra']),float(member['dec']),unit='deg')
        for obj in catalog:
            pos = SkyCoord(obj['objra'],obj['objdec'],unit='deg')
            dist = pos.separation(star).arcsec
            if dist>=MATCH:
                continue
            z = unpack(obj)
            if z.shape[1]==0:
                continue
            t = btjd(z[0],star)
            times = list(clocks(sid))
            off = np.ones(len(t),bool)
            for _,c,p,w in times:
                off &= abs(prf.offset(t,c,p))>w/2+.002
            nr,med = local(t,z[1],off)
            for label,c,p,w in times:
                for i in np.flatnonzero(abs(prf.offset(t,c,p))<w/2+.002):
                    dt = prf.offset(t[i],c,p)
                    result.append(dict(source_id=sid,tic_id=case['tic_id'],member=case['member'],
                         target_separation=case['separation'],objectid=obj['objectid'],sep_arcsec=dist,
                         filterid=obj['filterid'],clock=label,offset_days=dt,inside=abs(dt)<w/2,
                         near_boundary=abs(abs(dt)-w/2)<=.002,approx_btjd=t[i],hmjd=z[0,i],
                         mag=z[1,i],error_mag=z[2,i],baseline_n=nr[i],baseline=med[i],
                         bright_mmag=1.e3*(med[i]-z[1,i])))
    return result,pin([path])


def run(smoke):
    inputs = pin([CAT/'long_profiles.csv',CAT/'long_timing.csv',CAT/'long_blend.csv',CAT/'repeated.csv',ztf.DEST/'checks.json'])
    work = OUT/'smoke/ground_check' if smoke else PLACE
    work.mkdir(exist_ok=True,parents=True)
    dest = work if smoke else CAT
    result,events,records0,comparisons,near = [],[],[],{},[]
    for sid in ztf.SOURCES:
        path = ztf.DEST/(sid+'.json')
        assert sha(path)==load(ztf.DEST/'checks.json')['outputs'][path.name]
        source = OUT/'targets'/(sid+'.json')
        inputs.update(pin([path,source]))
        data = load(path)
        target = load(source)['match']
        star = SkyCoord(float(target['ra']),float(target['dec']),unit='deg')
        s,e,r,comparison = process(sid,star,data['parts'],data['objects'],inputs)
        for rows,rr in [(result,s),(events,e),(records0,r)]:
            for v in rr:
                v['tic_id'] = target['tic_id']
                rows.append(v)
        comparisons[sid] = comparison
        more,pins = neighbors(sid,data['objects'])
        near.extend(more)
        inputs.update(pins)
    products = [dest/'ztf_coverage.csv',dest/'ztf_windows.csv',work/'curves.csv.gz',dest/'ztf_neighbors.csv']
    for path,rr in zip(products,[result,events,records0,near],strict=True):
        write(path,clean(rr))
    dump(work/'checks.json',dict(inputs=inputs,selected=comparisons,files={p.name:sha(p) for p in products}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
