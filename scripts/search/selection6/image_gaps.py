"""A fixed-aperture sensitivity check for visits lost to PRF or coverage cuts.

Keep the original failures and inspect exactly the same sectors, centers
and widths. Report a second quality mask separately. It permits only bit
2048 in addition to the normal unflagged frames. No datum from this check
is substituted into a primary measurement.
"""
import argparse
from collections import Counter
import csv
import gzip
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.time import Time
from scripts.pixels.tic52869343 import pulse, catalog_positions, mad
from scripts.search.selection3_review import clean
from . import CAT, OUT, ROOT, dump, load, sha
from .image_visits import find
from .single_images import inputs
from .roster import index,records
from .catalog import write
from .prf import offset
from .reselect import pin

DEST = OUT/'image_gaps'


def weights(t,tc,w,cad,half):
    lo,hi = np.searchsorted(t,[tc-half,tc+half])
    sl = slice(lo,hi)
    u = t[sl]-tc
    inside = int(sum(abs(u)<w/2))
    before,after = (int(sum(u*j>w/2)) for j in [-1,1])
    count = dict(inside=inside,before=before,after=after,nominal=w/cad)
    if inside<max(3,.5*w/cad) or min(before,after)<max(3,.25*w/cad):
        return count,None
    h = pulse(u,w,cad)
    b = np.stack([np.ones(len(u)),u/half],axis=1)
    resid = h-b@np.linalg.lstsq(b,h,rcond=None)[0]
    if resid@resid<=.2:
        return count,None
    z = resid/(resid@resid)
    assert np.isclose(z@h,1.) and max(abs(z@b))<1.e-8
    return count,(sl,z,np.linalg.norm(z))


def aperture(t,frames,xy,tc,w,p,cad):
    """Choose finite pixels only. Compare two off-target sky estimates."""
    half = min(.39*p,max(.45,2.*w))
    count,fit = weights(t,tc,w,cad,half)
    report = dict(**count,half=half)
    if fit is None:
        return dict(report,reason='insufficient coverage')
    x,y = xy
    iy,ix = np.indices(frames.shape[1:])
    rho = np.hypot(ix-x,iy-y)
    good = np.isfinite(frames).mean(axis=0)>=.99
    all_ap = rho<1.6
    ap = good&all_ap
    sky = good&(rho>3.)
    report.update(pixels=int(ap.sum()),lost=int((all_ap&~good).sum()),sky=int(sky.sum()))
    if ap.sum()<3 or sky.sum()<6:
        return dict(report,reason='too few pixels')
    valid = np.isfinite(frames[:,ap|sky]).all(axis=1)
    t,frames = t[valid],frames[valid]
    count,fit = weights(t,tc,w,cad,half)
    report.update(count)
    if fit is None or len(t)<50:
        return dict(report,reason='too few finite frames')
    sl,z,norm = fit
    off = abs(offset(t,tc,p/2))>min(.2*p,.8*w)
    if off.sum()<30:
        return dict(report,reason='insufficient baseline')
    level = np.median(frames[off][:,sky],axis=0)
    quiet = level<=np.percentile(level,40.)
    fixed = frames[:,sky][:,quiet].mean(axis=1)
    med = np.median(frames[:,sky],axis=1)
    raw = frames[:,ap].sum(axis=1)
    series = raw[:,None]-ap.sum()*np.stack([med,fixed],axis=1)
    scale = np.median(series[off],axis=0)
    if min(scale)<=0:
        return dict(report,reason='nonpositive aperture')
    series *= 1.e6/scale
    central = z@series[sl]
    controls = []
    for x0 in np.arange(t[0],t[-1],max(2.*cad,.035,w/6.)):
        if abs(offset(x0,tc,p/2))<min(.2*p,half+w/2):
            continue
        _,result = weights(t,x0,w,cad,half)
        if result is not None:
            seg,v,n = result
            controls.append((v@series[seg])/n)
    report.update(controls=len(controls))
    if len(controls)<20:
        return dict(report,reason='few shifts')
    for prefix,a,h,b in zip(['median','fixed'],np.asarray(controls).T,central,scale,strict=True):
        mu,scatter = np.median(a),mad(a)
        if scatter<=0:
            return dict(report,reason='no variance')
        result = dict(ppm=h-norm*mu,error=norm*scatter,snr=(h/norm-mu)/scatter,
                      baseline_eps=b,ge=int(sum(a>=h/norm)))
        report.update({prefix+'_'+k:v for k,v in result.items()})
    return dict(report,reason='measured')


def examine(task):
    group,r,period = task
    sid,key = r['source_id'],r['event_id']
    s = int(r['sector'])
    if group=='single':
        _,_,field,cube = inputs(r)
    else:
        field,cube = find(sid,'field.json'),find(sid,f's{s:04d}.json')
    table = field.with_suffix('.csv')
    assert sha(table)==load(field)['sha256']
    star = index(table)[sid]
    meta = load(cube)
    file = ROOT/meta['path']
    assert meta['source_id']==sid and sha(file)==meta['sha256']
    c,w = float(r['center_btjd']),float(r['duration_days'])
    with fits.open(file) as h:
        head = h[1].header
        assert head['SECTOR']==s and head['TIMESYS']=='TDB'
        cad = float(head['TIMEDEL'])
        pos, = catalog_positions([star],Time(2457000+c,format='jd',scale='tdb').jyear,WCS(h[2].header))
        assert max(abs(pos-4.))<4.
        t = h[1].data['TIME'].astype(float)
        flag = h[1].data['QUALITY'].astype(int)
        frames = h[1].data['FLUX'].astype(float)
    rows = []
    for permitted in [0,2048]:
        allow = np.isfinite(t)&((flag&~permitted)==0)&np.any(np.isfinite(frames)&(frames!=0),axis=(1,2))
        used = t[allow]
        assert np.all(np.diff(used)>0)
        item = dict(group=group,event_id=key,source_id=sid,tic_id=r['tic_id'],sector=s,
                    cycle=int(r['cycle']),center_btjd=c,duration_days=w,period_days=period,
                    x=pos[0],y=pos[1],prf_status=r['status'],allowed=permitted,
                    added_core=int(sum(allow&(flag==2048)&(abs(t-c)<w/2))))
        rows.append(dict(item,**aperture(used,frames[allow],pos,c,w,period,cad)))
    return clean(rows),pin([field,table,cube,file])


def run(workers,smoke):
    table = CAT/'image_visits.csv.gz'
    if smoke and not table.is_file():
        table = OUT/'smoke/repeat_images/image_visits.csv.gz'
    repeated = index(CAT/'repeated.csv','event_id')
    singles = CAT/'single_images.csv'
    ledger = pin([table,singles,CAT/'repeated.csv'])
    with gzip.open(table,'rt') as f:
        jobs = [('repeat',v,float(repeated[v['event_id']]['period_days']))
                for v in csv.DictReader(f) if v['status']!='measured']
    jobs.extend(('single',r,float(r['period_days'])) for r in records(singles) if r['status']!='measured')
    assert Counter(g for g,_,_ in jobs)=={'repeat':117,'single':2}
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for rr,files in pool.map(examine,jobs):
            rows.extend(rr)
            for k,v in files.items():
                assert ledger.setdefault(k,v)==v
    assert len(rows)==len({(r['event_id'],r['sector'],r['cycle'],r['allowed']) for r in rows})
    dest = OUT/'smoke/image_gaps' if smoke else DEST
    dest.mkdir(exist_ok=True,parents=True)
    table = (dest if smoke else CAT)/'image_gaps.csv'
    write(table,rows)
    stats = {str(mask):Counter(r['group']+' '+r['reason'] for r in rows if r['allowed']==mask)
             for mask in (0,2048)}
    print(stats)
    for r in rows:
        if r['tic_id'] in ('43049934','39389250','382044802','63082902') or r['group']=='single':
            print(r['tic_id'],r['sector'],r['allowed'],r['reason'],r.get('median_ppm'),r.get('median_error'))
    dump(dest/'checks.json',dict(inputs=ledger,table=sha(table),results=stats))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
