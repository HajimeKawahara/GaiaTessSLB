"""Contrast the two long-period leads using different local image regressions.

Sky and jitter terms are spatial, the image components are temporal. Repeat
localization with off-target pixels driving the correction. All estimates
reuse the TESS exposures. A central pulse is not evidence for the origin of
a variable signal unless the image features also support it.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import numpy as np

from scripts.pixels.tic52869343 import contrast, mad
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT, OUT, sha, dump, prf
from .catalog import write
from .roster import records
from .long_timing import load_visit, sources, pin

PLACE = OUT/'long_stability'
SEED = 81152
INJECTIONS = 4000


def remote(a):
    """Use pixels outside a 2.5-pixel radius around the target."""
    y,x = np.indices((9,9))
    r = np.hypot(x.ravel()-a.xy[0],y.ravel()-a.xy[1])
    raw = a.raw[1]
    other = r>2.5
    im = ((raw-a.ref)/a.noise)[:,other]
    im -= im.mean(axis=0)
    u,s,_ = np.linalg.svd(im,full_matrices=False)
    assert s[7]>1.e-8*s[0]
    a.remote = u[:,:8]
    # Add two aperture sums with their own median sky and reference level.
    a.light = dict(prf=a.flux,plane=(raw-a.ref)@a.op['plain'][0]*a.units)
    for radius in [1.1,1.6,2.1]:
        k = r<radius
        curve = np.sum(raw[:,k],axis=1)-np.median(raw[:,r>3],axis=1)*sum(k)
        ref = np.median(curve)
        assert ref>0
        a.light[f'ap{radius}'] = 1.e6*(curve/ref-1.)
    a.remote_wing = float(np.linalg.norm((a.prf/a.noise)[other])/np.linalg.norm(a.prf/a.noise))


def weights(a,t,w,half,order=2,pc=4,method='full',box=False):
    m,counts = contrast(a.times,t,a.cad,w,half,order,box)
    if m is None:
        return None
    x = (a.remote if method=='remote' else a.components)[m.sl,:pc]
    x = x/np.maximum(np.linalg.norm(x,axis=0),1.e-15)
    des = np.column_stack([m.base,x])
    h = m.h-des@np.linalg.lstsq(des,m.h,rcond=1.e-10)[0]
    power = h@h
    if power<.002*(m.h@m.h):
        return None
    v = h/np.sqrt(power)
    assert np.isclose(v@m.h,np.sqrt(power)) and np.max(abs(v@des))<1.e-7
    return v,np.sqrt(power),m,des,counts


def check(a,r,recipe):
    w,half,order,pc,method,box,extra = recipe
    t0 = float(r['visit_btjd'])
    c,p = float(r['center_btjd']),float(r['period_days'])
    labels = list(a.light) if extra else ['prf']
    flux = np.stack([a.light[l] for l in labels],axis=1)
    raw, times = [],[]
    for t in np.arange(a.times[0],a.times[-1],max(.04,2*a.cad,w/5)):
        if abs(prf.offset(t,c,p/2))<min(.20*p,half+w/2):
            continue
        q = weights(a,t,w,half,order,pc,method,box)
        if q is None:
            continue
        v,_,m,_,_ = q
        row = [*(v@flux[m.sl])]
        if extra:
            row.extend((v@(a.raw[1][m.sl]-a.ref))*a.units)
        raw.append(row)
        times.append(t)
    q = weights(a,t0,w,half,order,pc,method,box)
    rec = dict(sector=a.s,cycle=int(r['cycle']),visit_btjd=t0,order=order,pc=pc,
               method=method,box=box,width=w,half=half,controls=len(raw))
    if q is None or len(raw)<25:
        return [dict(rec,product=l,status='insufficient') for l in labels],None
    v,root,m,des,counts = q
    sample = np.array(raw)
    series = flux[m.sl]
    observed = v@series
    ctrl = sample[:,:len(labels)]
    center = np.median(ctrl,axis=0)
    scale = np.array([mad(y) for y in ctrl.T])
    assert np.all(scale>0)
    values = (observed-center)/root
    errors = scale/root
    detail = []
    for i,label in enumerate(labels):
        row = dict(rec,product=label,status='measured',**counts,stable=sum(a.stable[m.sl] & (abs(m.dt)<w/2)),
                   power=root**2/(m.h@m.h),ppm=values[i],error=errors[i],snr=values[i]/errors[i],
                   ge=sum(ctrl[:,i]>=observed[i]),max_fraction=np.max(v**2))
        detail.append(row)
    if not extra:
        return detail,None
    if method=='full' and pc==4:
        assert np.isclose(values[0],float(r['ppm'])) and np.isclose(errors[0],float(r['error']))
    # Off-phase projected images. Remove the component along the target
    # PRF that corresponds to the empirical flux baseline, in event units.
    observed_image = v@(a.raw[1][m.sl]-a.ref)*a.units
    ctrl_images = sample[:,len(labels):]
    zero = np.median(ctrl_images,axis=0)
    zero += (center[0]-zero@a.op['prf'][0])*a.prf
    delta = (observed_image-zero)/root
    assert np.isclose(delta@a.op['prf'][0],values[0])
    noise = (ctrl_images-zero)/root
    # Fit a rising/falling asymmetry at fixed shape. This is a check of
    # the two halves, and no maximization over centers is involved.
    y = a.flux[m.sl]
    split = np.column_stack((m.h*(m.dt<0),m.h*(m.dt>=0)))
    limits = np.linalg.lstsq(np.column_stack([split,des]),y,rcond=1.e-10)[0][:2]
    trend = des@np.linalg.lstsq(des,y-(observed[0]/root)*m.h,rcond=1.e-10)[0]
    curve = y-trend-m.h*center[0]/root
    groups = np.floor(m.dt/max(a.cad,w/16))
    lc = []
    for j in np.unique(groups[abs(m.dt)<min(1.8*w,half)]):
        use = groups==j
        lc.append(dict(days=np.mean(m.dt[use]),flux=np.mean(curve[use]),model=np.mean(m.h[use]),
                       error=mad(curve[use])/np.sqrt(use.sum()),n=sum(use)))
    return detail,dict(delta=delta,noise=noise,error=errors[0],ppm=values[0],limits=limits,curve=lc,
                       ge=detail[0]['ge'],times=times,zero=zero,root=root)


def field_scores(images,details,rows,seed,nreal):
    """PRF positions in the common east/north tangent plane.

    Use empirical controls separately at every grid point. The camera roll
    varies between sectors. Evaluate contributions at the same sky position
    in all images. Compare maxima to resampling with and without a target
    signal, keeping the PCA regressors fixed for the injected contrasts.
    """
    coord = np.arange(-48.,48.1,2.)
    grid = np.stack(np.meshgrid(coord,coord),axis=-1).reshape(-1,2)
    ngrid = len(grid)
    stars = [i for i,r in enumerate(rows) if float(r['separation_deg'])*3600<=60]
    assert stars[0]==0
    loc = ngrid+len(stars)
    mock = np.zeros((nreal,loc),dtype='f')
    numerator,weight,unit = np.zeros((3,loc))
    rng = np.random.default_rng(seed)
    stack = []
    for a,r in zip(images,details,strict=True):
        xy = np.vstack((a.xy+grid@np.linalg.inv(a.sky).T,a.xyz[stars]))
        spatial = np.array([a.model(point) for point in xy])
        z = a.proj['prf']
        u = spatial@z.T
        op = (u@z)/np.maximum(1.e-14,(u*u).sum(axis=1))[:,None]
        x = op@r['delta']
        y = r['noise']@op.T
        offset = np.median(y,axis=0)
        disp = 1.4826*np.median(abs(y-offset),axis=0)
        assert np.all(disp>0)
        x -= offset
        assert np.isclose(x[ngrid],r['ppm']) and np.isclose(disp[ngrid],r['error'])
        z = disp**-2
        numerator += x*z
        weight += z
        unit += (op@a.prf)*z
        jj = rng.integers(len(y),size=nreal)
        ips = ((y-offset)*z).astype('f')
        mock += ips[jj]
        stack.append(dict(sector=a.s,peak_east_north=grid[np.argmax((x/disp)[:ngrid])].tolist(),
                          at_target=x[ngrid]/disp[ngrid],peak=np.max((x/disp)[:ngrid])))
    score = numerator/np.sqrt(weight)
    ppm = numerator/weight
    err = weight**-.5
    k = np.argmax(score[:ngrid])
    zero = np.linalg.norm(grid,axis=1)==0.
    assert np.isclose(score[:ngrid][zero][0],score[ngrid])
    peak = np.linalg.norm(grid[k])
    amp = max(0.,ppm[ngrid])
    null = mock/np.sqrt(weight)
    injected = null+amp*unit/np.sqrt(weight)
    winners = np.argmax(injected[:,:ngrid],axis=1)
    distance = np.linalg.norm(grid[winners],axis=1)
    field = [dict(source_id=rows[i]['source_id'],arcsec=3600*float(rows[i]['separation_deg']),
                  g_mag=rows[i]['phot_g_mean_mag'],snr=score[j],ppm=ppm[j],error=err[j],
                  injected_beats_target=sum(injected[:,j]>injected[:,ngrid]))
             for j,i in enumerate(stars,ngrid)]
    q = dict(target=score[ngrid],ppm=ppm[ngrid],error=err[ngrid],best=score[k],
             east=grid[k,0],north=grid[k,1],radius=peak,injections=nreal,
             injected_amp=amp,injected_radius_ge=sum(distance>=peak),
             at_boundary=np.max(abs(grid[k]))==coord[-1],
             field_max_ge=sum(null[:,:ngrid].max(axis=1)>=score[k]),
             fixed_ge=sum(null[:,ngrid]>=score[ngrid]),
             radius90=np.quantile(distance,.90))
    return q,dict(field=field,visits=stack,coord=coord.tolist(),score=score[:ngrid].reshape(len(coord),-1).tolist())


def options(w,nom):
    for method,pc in [('full',0),('full',2),('full',4),('full',6),('full',8),
                      ('remote',4),('remote',8)]:
        yield method+str(pc),(w,2.5*w,2,pc,method,False,(method,pc) in [('full',0),('full',4),('remote',4)])
    for h in [1.75,2.,3.,4.,5.]:
        yield 'half'+str(h),(w,h*w,2,4,'full',False,False)
    for order in [1,3]:
        yield 'trend'+str(order),(w,2.5*w,order,4,'full',False,False)
    yield 'box',(w,2.5*w,2,4,'full',True,False)
    for value in [.25,.40,.55,.70,.85,1.15,1.30,1.45,1.60]:
        width = value*w
        yield 'width'+str(value),(width,2.5*w,2,4,'full',False,False)
    yield 'survey_width',(nom,2.5*w,2,4,'full',False,False)


def combine(rows):
    v = [r for r in rows if r['status']=='measured']
    q = summary([dict(sector=r['sector'],cycle=r['cycle'],amplitude_ppm=r['ppm'],error_ppm=r['error']) for r in v])
    first = rows[0]
    info = {k:first[k] for k in ['method','pc','product','width','half','order','box']}
    return dict(info,**{k:q.get(k) for k in ['cycles','positive','ppm','err','snr','other_snr','min_sector_snr','chi2dof']})


def study(arg):
    (star,rows),nreal = arg
    key = star['event_id']
    meta = dict(event_id=key,source_id=star['source_id'],tic_id=star['tic_id'])
    nom = next(float(r['width']) for r in records(CAT/'long_profiles.csv')
               if r['event_id']==key and r['mode']=='selected')
    w = float(star['width'])
    images,pins,groups,positions = [],{},defaultdict(list),[]
    for r in rows:
        a,members,files = load_visit(r)
        pins.update(files)
        remote(a)
        images.append(a)
    contrast_rows,results,fields = [],[],{}
    for label,recipe in options(w,nom):
        maps = []
        for a,r in zip(images,rows,strict=True):
            data,extras = check(a,r,recipe)
            for row in data:
                contrast_rows.append(dict(meta,variant=label,**row))
                groups[label,row['product']].append(row)
            if extras is not None:
                maps.append(extras)
        if recipe[-1]:
            assert len(maps)==len(images)
            data,other = field_scores(images,maps,members,SEED+int(star['tic_id']),nreal)
            positions.append(dict(meta,variant=label,**data))
            print(star['tic_id'],label,clean(data),flush=True)
            other['curves'] = {str(a.s):dict(bins=m['curve'],early_late=m['limits'].tolist(),
                                ge=m['ge'],n=len(m['times']),remote_wing=a.remote_wing,
                                delta=m['delta'].tolist()) for a,m in zip(images,maps)}
            fields[label] = other
    for (label,_),items in groups.items():
        results.append(dict(meta,variant=label,**combine(items)))
    return clean(dict(results=results,measurements=contrast_rows,positions=positions,details=fields,inputs=pins))


def run(smoke,workers,injections):
    assert injections>0 and (smoke or injections==INJECTIONS)
    work = OUT/'smoke/long_stability' if smoke else PLACE
    work.mkdir(exist_ok=True,parents=True)
    table = work if smoke else CAT
    inputs = pin([CAT/'long_visits.csv',CAT/'long_profiles.csv',OUT/'long_profiles/checks.json'])
    results,visits,positions,fields = [],[],[],{}
    tasks = [(test,injections) for test in sources()]
    with ProcessPoolExecutor(workers) as pool:
        for result in pool.map(study,tasks):
            for k,h in result['inputs'].items():
                assert inputs.setdefault(k,h)==h
            results.extend(result['results'])
            visits.extend(result['measurements'])
            positions.extend(result['positions'])
            fields[result['results'][0]['event_id']] = result['details']
    products = [table/'long_stability.csv',table/'long_locations.csv',work/'measurements.csv']
    for path,rows in zip(products,[results,positions,visits],strict=True):
        write(path,rows)
    dump(work/'checks.json',dict(inputs=inputs,images=fields,seed=SEED,
                                 files={p.name:sha(p) for p in products}))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=2)
    cli.add_argument('--injections',type=int,default=INJECTIONS)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
