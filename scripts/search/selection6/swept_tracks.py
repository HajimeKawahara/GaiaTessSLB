"""Follow moving objects throughout the brightening, at fixed stellar times.

The window sweep uses the tabulated JPL velocities only to choose objects
to inspect. The final analysis uses a time series for the spacecraft itself.
Test a moving PRF and the reverse direction while projecting out all changes
of the target brightness. Also remove arbitrary flux and first-order
positional errors at every exposure, simultaneously for overlapping tracks.
"""
import argparse
from collections import defaultdict,Counter
from datetime import datetime
import re
import time

from astropy.coordinates import SkyCoord
from astropy.time import Time
from astropy import units as u
import numpy as np
import requests

from scripts.pixels.tic52869343 import contrast,mad
from scripts.search.selection3_review import clean
from . import CAT,ROOT,OUT,load,sha,dump,prf,motion,moving_flux,crossings
from .single_images import inputs as locate
from .epoch_checks import pin
from .overview import rows
from .roster import records
from .catalog import write
from .crossing_images import quality_check

DEST = OUT/'swept_tracks'
RES = 120.   # seconds


def folder(r):
    num = r['number'] or re.sub(r'[^A-Z0-9]+','',r['object'].upper())
    assert num.isalnum()
    return DEST/'ephemerides'/r['query_sha256']/num


def selected(source):
    groups = defaultdict(list)
    for r in rows(source/'moving_objects.csv.gz'):
        if r['window_hit']=='True':
            groups[r['sample_test'],r['event_id'],r['query_sha256']].append(r)
    return {k:g for k,g in groups.items()
            if k[0]=='repeat' or any(q['additional']=='True' for q in g)}


def horizon(r,d,mid):
    name = r['number'] or r['object'].strip('()')
    with_name = r['number']+';' if r['number'] else 'DES='+name+';'
    assert re.fullmatch(r'[0-9]+;|DES=[0-9]{4} [A-Za-z]+[0-9]*;',with_name)
    extent = max(.92,1.55*float(r['duration_days'])+.22)
    def utc(t):
        return Time(t,format='jd',scale='utc').isot[:19].replace('T',' ')
    par = dict(COMMAND=with_name,CENTER='500@-95',OBJ_DATA='YES',EPHEM_TYPE='OBSERVER',
               START_TIME=utc(mid-extent),STOP_TIME=utc(mid+extent),STEP_SIZE=f'{int(RES/60)} m',
               TIME_DIGITS='SECONDS',ANG_FORMAT='DEG',QUANTITIES='1,9',EXTRA_PREC='YES',CSV_FORMAT='YES')
    path = d/'request.json'
    answer = d/'horizons.json'
    if not path.exists():
        d.mkdir(exist_ok=True,parents=True)
        url,data = crossings.request('https://ssd.jpl.nasa.gov/api/horizons.api',
                       {'format':'json',**{k:"'"+v+"'" for k,v in par.items()}})
        if '$$SOE' not in data.get('result','') or '$$EOE' not in data['result']:
            raise ValueError(str(data)[:180])
        dump(answer,data)
        dump(path,dict(object=r['object'],url=url,parameters=par,sha256=sha(answer)))
    receipt = load(path)
    assert receipt['parameters']==par and receipt['object']==r['object'] and sha(answer)==receipt['sha256']


def trajectory(r,d,mid,pins):
    receipt = d/'request.json'
    data = d/'horizons.json'
    pin(pins,receipt)
    info = load(receipt)
    pin(pins,data,info['sha256'])
    assert info['parameters']['CENTER']=='500@-95' and info['object']==r['object']
    report = load(data)['result']
    target = next(v for v in report.splitlines() if 'Target body name:' in v)
    if r['number']:
        assert target.split('Target body name:')[1].strip().split()[0]==r['number']
    else:
        assert r['object'].strip('()') in target
    assert 'TESS (spacecraft) (-95)' in report and 'Date__(UT)' in report and 'ICRF' in report
    lines = [v.split(',') for v in report.split('$$SOE')[1].split('$$EOE')[0].strip().splitlines()]
    t = Time([datetime.strptime(q[0].strip(),'%Y-%b-%d %H:%M:%S') for q in lines],scale='utc').tdb.jd-2457000.
    assert np.allclose(np.diff(t)*86400,RES,atol=.001)
    ra,dec,mag = np.array([q[3:6] for q in lines],float).T
    assert np.isfinite(t+ra+dec+mag).all()
    ra = np.unwrap(ra,period=360.)
    pos = SkyCoord(float(np.interp(mid,t,ra)),float(np.interp(mid,t,dec)),unit='deg')
    sep = pos.separation(sky(r)).arcsec
    assert sep<3.,(r['object'],sep)
    return (t,np.array([ra,dec,mag])),sep


def sky(r):
    dec = r['dec'].replace("'",' ').replace('"','')
    return SkyCoord(r['ra'],dec,unit=('hourangle','deg'))


def linear(r,mid):
    """Quick look only. Never used for the final image fit."""
    hours = np.linspace(-96.,96.,193)
    xy = sky(r).spherical_offsets_by(float(r['east_arcsec_h'])*hours*u.arcsec,
                                    float(r['north_arcsec_h'])*hours*u.arcsec)
    v = float(r['vmag'].rstrip('N'))
    return mid+hours/24.,np.array([np.unwrap(xy.ra.degree,period=360.),xy.dec.degree,np.full(len(hours),v)])


def fetch(selected,passes):
    todo = {folder(r):r for g in selected.values() for r in g}
    for i in range(passes):
        pending = {}
        for d,r in sorted(todo.items(),key=lambda w:w[1]['tic_id']!='8919204'):
            target,star,field,cube = locate(r)
            mid = crossings.clock(r,cube)[0]
            try:
                horizon(r,d,mid.utc.jd)
            except (requests.exceptions.RequestException,ValueError) as exc:
                pending[d] = r
                print('Retry',r['tic_id'],r['object'],str(exc)[:160],flush=True)
                continue
            _,sep = trajectory(r,d,mid.tdb.jd-2457000.,{})
            print(r['tic_id'],r['sector'],r['object'],round(sep,3),flush=True)
        todo = pending
        if not todo:
            break
        time.sleep(15)
    assert not todo


def controls(t,local,c,cad,half):
    for stamp in np.arange(t[0]+half,t[-1]-half,max(.06,2.*cad)):
        if abs(stamp-c)<=2*half:
            continue
        other = local-c+stamp
        hi = np.searchsorted(t,other)
        lo,hi = np.maximum(hi-1,0),np.minimum(hi,len(t)-1)
        j = np.where(abs(t[hi]-other)<abs(t[lo]-other),hi,lo)
        if np.mean(abs(t[j]-other)<.53*cad)>=.97:
            yield j


def operator(projection,bodies,h,focus):
    """Remove a quadratic per pixel. Fit all forward tracks simultaneously."""
    n = len(h)
    basis = np.linalg.qr(np.vander(np.asarray(h),3,increasing=True),mode='reduced')[0]
    stacks = []
    for j,profile in enumerate(bodies):
        data = profile@projection.T
        if focus==j:
            data = data[::-1].copy()
        stacks.append((data-basis@(basis.T@data)).ravel())
    A = np.column_stack(stacks)
    assert np.linalg.matrix_rank(A)==len(stacks)
    op = np.linalg.pinv(A).reshape(len(bodies),n,-1)@projection
    return op


def statistics(z,ref):
    scale = mad(ref)
    zero = np.median(ref)
    assert scale>0.
    return dict(ppm=z-zero,error=scale,snr=(z-zero)/scale,baseline=zero,ge=int(np.sum(ref>=z)))


def frames(a,m,amplitudes,profiles,stacks,star):
    local = a.raw[0][m.sl]
    data = (a.raw[1][m.sl]-a.ref)*a.units
    delta = []
    for i,stack in enumerate(stacks):
        x = stack['time']
        at = np.argmin(stack['distance'])
        tc = x[at]
        dt = min(.085,2.4/np.median(np.linalg.norm(np.diff(stack['positions'],axis=0),axis=1)/np.diff(x)))
        # An approximate image for visual orientation only. Preserve the star.
        use = abs(local-tc)>.22
        if use.sum()<12:
            use = abs(local-tc)>.12
        design = np.vander(m.dt,2,increasing=True)
        baseline = design@np.linalg.lstsq(design[use],data[use],rcond=None)[0]
        panels = []
        for shift in [-dt,0.,dt]:
            q = abs(local-tc-shift)<=max(.014,1.05*a.cad)
            if not q.any():
                continue
            residual = np.mean((data-baseline)[q],axis=0)
            image = (a.noise*(a.proj['prf']@residual)).reshape((9,9))
            panels.append(dict(image=image,xy=np.mean(stack['positions'][q],axis=0),
                           time=np.mean(local[q]),relative_hours=(np.mean(local[q])-tc)*24))
        delta.append(panels)
    fixed = data@a.op['prf'][0]
    model = sum(val*(profile@a.op['prf'][0]) for val,profile in zip(amplitudes,profiles,strict=True))
    trend = m.base@np.linalg.lstsq(m.base,fixed-model-star*m.h,rcond=None)[0]
    return dict(target=a.xy,stamps=delta,time=local,original=fixed-trend,modeled=model,
                residual=fixed-model-trend,shape=m.h)


def examine(group,pins,preview,clock=None):
    r = group[0]
    def setup(q):
        return tuple(q[k] for k in ('source_id','tic_id','sector','center_btjd','duration_days'))
    assert all(setup(q)==setup(r) for q in group)
    target,star,field,cube = locate(r)
    t0 = crossings.clock(r,cube)[0].tdb.jd-2457000.
    for file in (target,field,cube):
        pin(pins,file)
    pin(pins,field.with_suffix('.csv'),load(field)['sha256'])
    stars = sorted(records(field.with_suffix('.csv')),key=lambda x:x['source_id']!=r['source_id'])
    assert stars[0]['source_id']==r['source_id']
    key = clock['event_id'] if clock else r['event_id']
    c,w = [float((clock or r)[k]) for k in ('center_btjd','duration_days')]
    half = max(.7,w*1.5)
    meta = dict(tic_id=r['tic_id'],source_id=r['source_id'],sector=r['sector'],event_id=key,
        association=r['event_id'],query_sha256=r['query_sha256'],center_btjd=c,duration_days=w,
        track_model='linear' if preview else 'Horizons',tracks=len(group),half_days=half)
    a = prf.calibrate(cube,stars,c,float(star['period_days']),w)
    for f,h in a.cal['inputs'].items():
        pin(pins,ROOT/f,h)
    label = 'start_s0001' if a.s<4 else 'start_s0004'
    pin(pins,ROOT/f'data/raw/prf/{label}_cam{a.cam}_ccd{a.ccd}.html')
    quality = quality_check(a,cube,c,w)
    t,y = a.raw
    m,counts = contrast(t,c,a.cad,w,half)
    meta.update(**quality,**counts)
    if m is None:
        return dict(meta,status='insufficient core or baseline'),[],{}
    local = t[m.sl]
    checks = list(controls(t,local,c,a.cad,half))
    if len(checks)<15:
        return dict(meta,status='insufficient shifts',controls=len(checks)),[],{}
    meta.update(status='measured',controls=len(checks))
    data = (y-a.ref)*a.units
    trails,kernels,records_out = [],[],[]
    for q in group:
        if preview:
            track,sep = linear(q,t0),None
        else:
            track,sep = trajectory(q,folder(q),t0,pins)
        xy,mag,_ = motion.positions(cube,a,local,*track)
        distance = np.linalg.norm(xy-a.xy,axis=1)
        i = np.argmin(distance)
        trails.append(dict(time=local,positions=xy,distance=distance))
        tmp = moving_flux.templates(a,cube,local,track)
        kernels.append(tmp)
        records_out.append(dict(meta,object=q['object'],number=q['number'],vmag=mag[i],
            predicted_minimum=q['minimum_arcsec'],distance_pixels=distance[i],closest_btjd=local[i],
            id_separation_arcsec=sep,query_separation=q['separation']))
    profiles = [q[:,0] for q in kernels]
    span = local-c
    projection = motion.spatial(a.proj['prf'],a.prf)
    direct = operator(projection,profiles,span,None)
    backwards = np.stack([operator(projection,profiles,span,i)[i] for i in range(len(profiles))])
    # The object's brightness comes from the component perpendicular to
    # the target PRF. Regression over all bodies keeps the target weights fixed.
    assert np.max(abs(direct@a.prf))<1.e-8
    assert np.max(abs(np.einsum('jik,k->ji',backwards,a.prf)))<1.e-8
    assert np.allclose(np.einsum('kij,lij->kl',direct,profiles),np.eye(len(profiles)),atol=1.e-7)
    star_weight = m.w[:,None]*a.op['prf'][0]
    fractions = np.einsum('ij,kij->k',star_weight,profiles)
    fixed = star_weight-np.einsum('k,kij->ij',fractions,direct)
    weights = [star_weight,fixed]
    methods = ['raw','constant','variable','derivative']
    assert abs(np.sum(fixed*(m.h[:,None]*a.prf))-1.)<1.e-7
    for n,tag in zip([1,3],methods[2:],strict=True):
        nuisance = np.concatenate([q[:,:n] for q in kernels],axis=1)
        W,fraction = moving_flux.weights(a.proj['prf'],a.prf,nuisance,m.h,m.base)
        weights.append(W)
        meta[tag+'_power'] = fraction
        # Retain a 500 ppm pulse with flux-varying tracks in the same image.
        added = 500.*m.h[:,None]*a.prf+sum((9500.+7000.*np.cos(70*span+j))[:,None]*prof
                                         for j,prof in enumerate(profiles))
        assert np.isclose(np.sum(added*W),500.,atol=.0002,rtol=0.)
    weights = np.stack(weights)
    W = np.concatenate([weights,direct,backwards])
    def apply(data):
        return np.einsum('kij,ij->k',W,data)
    observed = apply(data[m.sl])
    ref = np.asarray([apply(data[idx]) for idx in checks])
    for j,tag in enumerate(methods):
        meta.update({tag+'_'+key:val for key,val in statistics(observed[j],ref[:,j]).items()})
    n = len(group)
    for i,out in enumerate(records_out):
        j = i+len(methods)
        x,z = observed[j],observed[j+n]
        out['coupling'] = fractions[i]
        for tag,v,r0 in [('moving',x,ref[:,j]),('reversed',z,ref[:,j+n]),
                         ('direction',x-z,ref[:,j]-ref[:,j+n])]:
            out.update({tag+'_'+key:val for key,val in statistics(v,r0).items()})
        out['contribution_ppm'] = out['coupling']*out['moving_ppm']
    display = frames(a,m,observed[4:4+n],profiles,trails,observed[1])
    return meta,records_out,dict(inputs=trails,display=display,controls=ref,measurements=observed)


def serial(obj):
    if isinstance(obj,np.ndarray):
        return obj.tolist()
    if isinstance(obj,dict):
        return {k:serial(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return [serial(v) for v in obj]
    return obj


def run(smoke,ongoing,approximate,download,passes):
    assert smoke or not (ongoing or approximate)
    base = OUT/'smoke/swept' if ongoing else CAT
    dest = OUT/('smoke/swept_tracks' if smoke else 'swept_tracks')
    dest.mkdir(exist_ok=True,parents=True)
    table = dest if smoke else CAT
    (dest/'fits').mkdir(exist_ok=True)
    groups = selected(base)
    if download:
        fetch(groups,passes)
        return
    pins,files = {},{}
    pin(pins,base/'moving_objects.csv.gz')
    # A distinct check at the independent full light curve single-event
    # time when it overlaps a repeat hit. Use the exact same spacecraft path.
    ids = {g[0]['source_id'] for k,g in groups.items() if k[0]=='repeat'}
    singles = defaultdict(list)
    pin(pins,CAT/'events.csv.gz')
    for r in rows(CAT/'events.csv.gz'):
        if r['source_id'] in ids and r['kind']=='single':
            singles[r['source_id'],r['sector']].append(r)
    data,bodies = [],[]
    for group in groups.values():
        r = group[0]
        tc = float(r['center_btjd'])
        width = float(r['duration_days'])
        others = []
        if r['sample_test']=='repeat':
            others = [q for q in singles[r['source_id'],r['sector']]
                      if abs(float(q['center_btjd'])-tc)<=min(.25,width/2) and float(q['duration_days'])<=.4]
        for h in [None]+others:
            answer,targets,record = examine(group,pins,approximate,h)
            key = 'fits/case_%04d.json'%len(data)
            answer['file'] = key
            for q in targets:
                q['file'] = key
            data.append(answer)
            bodies.extend(targets)
            dump(dest/key,clean(serial(dict(row=answer,tracks=targets,**record))))
            files[key] = sha(dest/key)
            print(answer['tic_id'],answer['sector'],answer['event_id'],answer['status'],
                  *[round(answer.get(n+'_snr',0.),2) for n in ['raw','constant','variable','derivative']],flush=True)
            for x in targets:
                print(x['object'],*[round(x[k],3) for k in ['distance_pixels','closest_btjd','moving_snr',
                    'direction_snr','contribution_ppm']],flush=True)
    for name,info in [('swept_pulses.csv',data),('swept_bodies.csv',bodies)]:
        write(table/name,clean(info))
        files[name] = sha(table/name)
    stats = dict(windows=len(groups),checks=len(data),bodies=len(bodies),
                 objects=len({q['object'] for q in bodies}),status=Counter(z['status'] for z in data))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--ongoing',action='store_true')
    cli.add_argument('--approximate',action='store_true')
    cli.add_argument('--download',action='store_true')
    cli.add_argument('--passes',type=int,default=4)
    run(**vars(cli.parse_args()))
