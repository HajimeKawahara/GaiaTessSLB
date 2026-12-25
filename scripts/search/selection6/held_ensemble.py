"""Contemporaneous photometric controls for the 17 fixed aperture tests.

Use other pre-existing FFI cutouts on exactly the same detector at the same
cadences. Fixed unmasked quadratic fits give linear rate contrasts for the
target, its calibrated aperture difference, and nearby stars. Subtract a
median detector signal scaled by a robust slope learned only at comparison
times. Measure each channel separately. This is a diagnostic, with no
change to any search decision or ephemeris. The quiet subset is a
post-selection sensitivity check using only the comparison stars.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import re

import numpy as np
from astropy.io import fits

from scripts.pixels.tic52869343 import pulse
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump,load
from . import ccd,differential,detector_inputs,held_apertures as ap,image_ensemble as base,prf
from .catalog import write
from .census import source
from .epoch_checks import ASTEROID,pin

LIMIT=16
MINIMUM=6
PRODUCTS=('small','large','difference','projection')
TABLES=('detector_sectors','opportunity_images','wd_images','pulse_images','pair_images','arc_frames')


def detector(r):
    m=re.search(r'tess-s(\d+)-(\d)-(\d)_',r['file'])
    if m:
        key=tuple(map(int,m.groups()))
        assert key[0]==int(r['sector'])
        return key


def jobs(pins,tic):
    detector_inputs.grid(pins)
    pin(pins,ASTEROID)
    asteroid=float(load(ASTEROID)['center_btjd'])
    cases=[r for r in source(CAT/'held_aperture_frames.csv.gz',pins)
           if r['product']=='small' and (not tic or r['tic_id'] in tic)]
    visits=defaultdict(list)
    for r in source(CAT/'held_aperture_visits.csv.gz',pins):
        if r['product']=='small':
            visits[r['test_id'],r['sector']].append(r)
    tests={r['test_id']:r for r in source(CAT/'held_aperture_tests.csv.gz',pins) if r['product']=='small'}
    groups={detector(r):{} for r in cases}
    assert None not in groups
    stars={r['source_id']:dict(source_id=r['source_id'],tic_id=r['tic_id'],ra=r['ra'],dec=r['dec'],
                         xyz=ccd.vector(r)) for r in source(CAT/'census.csv.gz',pins)}
    for table in TABLES:
        for r in source(CAT/(table+'.csv.gz'),pins):
            if r.get('status','measured')!='measured' or not r.get('file'):
                continue
            key=detector(r)
            if key in groups:
                sid=r['source_id']
                groups[key].setdefault(sid,dict(stars[sid],record=r,group=key))
    for r in cases:
        sid=r['source_id']
        key=detector(r)
        target=dict(stars[sid],record=r,group=key)
        group=list(groups[key].values())
        others=ccd.choose(target,group,np.array([v['xyz'] for v in group]))
        support=[(v,d) for v,d in others if d>=240.][:LIMIT]
        for star,d in [(target,0.),*support]:
            a=star['record']
            file=ROOT/a['file']
            # The detector reader also verifies the full content on load.
            assert file.is_file() and pins.setdefault(a['file'],a['raw_sha256'])==a['raw_sha256']
        selected=visits[r['test_id'],r['sector']]
        assert selected
        yield target,support,tests[r['test_id']],selected,asteroid


def matrix(t,cad,c,w,half):
    i,j=np.searchsorted(t,[c-half,c+half])
    dt=t[i:j]-c
    if len(dt)<24:
        return
    h=pulse(dt,w,cad)
    area=cad*h.sum()/((.4+.15*np.pi)*w)
    exterior=abs(dt)>.6*w+.5*cad
    if not (.85<=area<=1.15) or (h>.02).sum()<2 or min(sum(exterior&(dt<0.)),sum(exterior&(dt>0.)))<6:
        return
    design=np.vander(dt/half,3)
    q=h-design@np.linalg.lstsq(design,h,rcond=1.e-10)[0]
    norm=np.linalg.norm(q)
    if norm**2<.12*(h@h):
        return
    weights=np.zeros(len(t))
    weights[i:j]=q/norm
    assert abs(weights.sum())<1.e-7 and np.isclose(q@h,norm**2)
    return weights,norm


def series(star,pins,main=False):
    row=star['record']
    header=fits.getheader(ROOT/row['file'],1)
    assert tuple(int(header[k]) for k in ('SECTOR','CAMERA','CCD'))==star['group']
    a=differential.detector(star,row,pins)
    pos=(float(row['x']),float(row['y'])) if main else a.center
    profile=a.profile(pos)
    small,large=[ap.integrate(a.shape,pos,profile,a.noise,radius)[0] for radius in ap.RADII.values()]
    g=a.proj@profile
    op=(g@a.proj)/(g@g)
    W=np.column_stack((small,large,small-large,op))
    assert np.allclose(profile@W,[1.,1.,0.,1.])
    data=(a.pixels-a.ref)@W
    return a.times,a.cad,data


def scores(X):
    z=X-np.median(X[1:],axis=0)
    sigma=1.4826*np.median(abs(z[1:]),axis=0)
    if not (np.isfinite(sigma).all() and (sigma>0.).all()):
        raise ValueError('dispersion')
    return z/sigma,sigma


def combine(rows):
    groups=defaultdict(list)
    quiet={(v['test_id'],v['cycle']) for v in rows if v['product']=='projection' and
           v['status']=='measured' and abs(v['common'])<1.}
    for r in rows:
        r['quiet']=(r['test_id'],r['cycle']) in quiet
        groups[r['test_id'],r['product']].append(r)
    for (key,p),group in groups.items():
        g=[r for r in group if r['status']=='measured']
        s={k:group[0][k] for k in ('source_id','tic_id','test_id','product')}
        s.update(visits=len(group),measured=len(g))
        if g:
            s.update(sectors=len({v['sector'] for v in g}),
                     common_high=sum(abs(v['common'])>=1. for v in g),
                     common_max=max(abs(v['common']) for v in g))
            s['quiet']=sum(v['quiet'] for v in g)
            for mode in ('raw','trained','median','quiet'):
                keep=g if mode!='quiet' else [v for v in g if v['quiet']]
                if not keep:
                    continue
                sector=np.array([v['sector'] for v in keep])
                method=mode if mode!='quiet' else 'raw'
                ppm=np.array([v[method+'_ppm'] for v in keep])
                inv=np.array([v[method+'_error'] for v in keep])**-2
                h=ppm@inv/inv.sum()
                peak=np.argmax(ppm*np.sqrt(inv))
                data=dict(ppm=h,error=inv.sum()**-.5,z=h*inv.sum()**.5,
                         chi2=((ppm-h)**2)@inv,positive=sum(ppm>0.),best=sector[peak])
                for k,take in [('drop1',np.arange(len(keep))!=peak),('away',sector!=sector[peak])]:
                    if take.any():
                        data[k]=ppm[take]@inv[take]/np.sqrt(inv[take].sum())
                s.update({mode+'_'+k:v for k,v in data.items()})
        yield clean(s)


def work(task):
    target,support,test,visits,asteroid=task
    pins={}
    sector,cam,chip=target['group']
    info=dict(source_id=target['source_id'],tic_id=target['tic_id'],test_id=test['test_id'],
              sector=sector,camera=cam,ccd=chip)
    p,c,w=[float(test[k]) for k in ('period_days','center_btjd','duration_days')]
    half=min(.39*p,max(.9,3.5*w))
    time,cad,data=series(target,pins,True)
    ok=np.ones(len(time),bool)
    if info['tic_id']=='63082902' and sector==46:
        ok=abs(time-asteroid)>.35
    t=time[ok]
    rec=target['record']
    assert len(t)==int(rec['exposures'])
    scale=1.e6/float(rec['nominal_eps'])
    others=[]
    refs=[]
    attempts=[]
    for star,d in support:
        item=dict(info,other=star['source_id'],other_tic=star['tic_id'],separation=d)
        try:
            other,dt,v=series(star,pins)
        except (ValueError,np.linalg.LinAlgError) as exc:
            attempts.append(dict(item,status=str(exc)))
            continue
        if not np.array_equal(time,other):
            attempts.append(dict(item,status='different times'))
            continue
        assert dt==cad
        attempts.append(dict(item,status='paired'))
        refs.append(item)
        others.append(v[ok])
    blank=[]
    times=[]
    for x in np.linspace(t[0],t[-1],ap.robust.PROBES):
        if abs(prf.offset(x,c,p))<min(.44*p,half+.55*w):
            continue
        fit=matrix(t,cad,x,w,half)
        if fit is not None:
            blank.append(fit[0])
            times.append(x)
    fits=[]
    pairs=[]
    offsets=[]
    for e in visits:
        pos=float(e['center_btjd'])
        row=dict(info,cycle=e['cycle'],center_btjd=pos,probes=len(times),paired=len(refs))
        measured=matrix(t,cad,pos,w,half)
        if measured is None or len(times)<=20 or len(others)<MINIMUM:
            status='sampling' if measured is None else 'probes' if len(times)<=20 else 'paired'
            fits.extend(dict(row,product=k,status=status) for k in PRODUCTS)
            continue
        vec,amplitude=measured
        operator=np.stack([vec,*blank])
        values=(operator@data[ok])*scale
        if e['plain']:
            assert np.isclose(values[0,0],float(e['plain']),atol=1.e-6)
        y,sigma=scores(values)
        students=[]
        for v,ref in zip(others,refs,strict=True):
            try:
                z,_=scores(operator@v)
            except ValueError:
                continue
            students.append(z)
            pairs.append(dict(row,other=ref['other'],separation=ref['separation'],
                              **dict(zip(PRODUCTS,z[0],strict=True))))
        ref=np.asarray(students)
        for i,product in enumerate(PRODUCTS):
            if len(students)<MINIMUM:
                fits.append(dict(row,product=product,status='controls'))
                continue
            stats,common=base.compare(y[:,i],ref[:,:,i])
            rate=sigma[i]/amplitude
            terms=dict(raw_contrast=values[0,i],norm=amplitude,off_mad=sigma[i],ppm_scale=rate,
                       others=len(ref),negative=sum(ref[:,0,i]<0.),common_min=min(ref[:,0,i]),
                       common_max=max(ref[:,0,i]),common_le=sum(common[1:]<=common[0]))
            for method in ('raw','trained','median'):
                terms.update({method+'_ppm':rate*stats[method+'_score'],method+'_error':rate*stats[method+'_noise']})
            fits.append(dict(row,product=product,status='measured',**terms,**stats))
            offsets.extend(dict(info,cycle=e['cycle'],product=product,time=x,target=b,common=v)
                           for x,b,v in zip([pos,*times],y[:,i],common,strict=True))
    return clean((fits,pairs,offsets,attempts)),pins


def run(smoke,tic,workers):
    assert smoke or not tic
    root=(OUT/'smoke' if smoke else OUT)/'held_ensemble'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(pins,tic))
    print('Sectors',len(tasks),flush=True)
    tables=defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for n,(series,used) in enumerate(pool.map(work,tasks),1):
            assert all(pins[k]==v for k,v in used.items())
            for k,items in zip(('visits','fits','times','stars'),series,strict=True):
                tables[k]+=items
            if n%5==0:
                print(n,len(tables['fits']),flush=True)
    tables['summary']=list(combine(tables['visits']))
    files={}
    for k,data in tables.items():
        path=(root if smoke else CAT)/('held_ensemble_'+k+'.csv.gz')
        write(path,data)
        files[path.name]=sha(path)
    counts=dict(stars=len({r['tic_id'] for r in tables['summary']}),sectors=len(tasks),
                considered=len(tables['stars']),paired=sum(q['status']=='paired' for q in tables['stars']),
                tests=len(tables['summary']),fits=len(tables['fits']),times=len(tables['times']),
                visits=len(tables['visits']),status=Counter(r['status'] for r in tables['visits']))
    dump(root/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
