"""Check solar system interlopers on all matched additional target cutouts.

Use TESS-centered Horizons. Follow the raw signed detector reductions,
with each star at the catalog position and no division by an aperture
median. The moving-source fit has zero response to a pulse at that
position. Refit the pulse while allowing arbitrary brightness changes
of each moving source. Compare fixed, variable and differentiated PRFs.
"""
import argparse
from datetime import datetime
from collections import Counter,defaultdict
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import requests

from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,load,sha,dump
from . import direct_objects as selection,swept_tracks as tracks,crossings,swept
from . import differential,six_visits,moving_flux,motion
from .catalog import write
from .census import source
from .epoch_checks import pin


def early(stage,stamps):
    """Only for testing on completed queries while other queries are pending."""
    def where(r):
        return selection.location(r,stamps,False)
    with patch.object(crossings,'paths',where):
        for r,a in selection.targets(stage,{}):
            try:
                _,_,base,alt=where(r)
            except FileNotFoundError:
                continue
            path=alt/'jpl_id.json' if (alt/'jpl_id.json').is_file() else base/'jpl_id.json'
            if not path.is_file():
                continue
            q,_,_=crossings.inspect(r,False)
            q.update(a)
            _,rows=swept.inspect(stage,q,path,{})
            for v in rows:
                if v['window_hit']:
                    yield dict(v,pc4_snr=a['pc4_snr'],why=a['why'])


def groups(stage,pins,stamps,preview):
    data=defaultdict(list)
    if preview:
        rows=early(stage,stamps)
    else:
        rows=source(CAT/(stage+'_moving_objects.csv.gz'),pins)
    for q in rows:
        if str(q['window_hit'])=='True':
            data[q['event_id'],q['query_sha256']].append(q)
    clocks={q['test_id']:q for q in source(CAT/('lia_follow.csv' if stage=='lia' else 'direct_clocks.csv'),pins)}
    for key,group in data.items():
        test=clocks[key[0]]
        w,p=float(test['duration_days']),float(test['period_days'])
        center=float(group[0]['center_btjd'])
        s=int(group[0]['sector'])
        for r in group:
            assert r['source_id']==test['source_id'] and float(r['duration_days'])==w
            assert int(r['sector'])==s and float(r['center_btjd'])==center
            assert abs(center-float(test['center_btjd'])-p*int(r['cycle']))<1.e-7
        yield group,min(.39*p,max(.75,2.5*w))


def path(r,half):
    # Request sufficient time on each side even for a wide baseline.
    duration=max(float(r['duration_days']),(half+.10)/1.5)
    key=tracks.folder(r).name
    loc=selection.STORE/'ephemerides'/r['query_sha256']/('%.9f'%duration)/key
    return dict(r,duration_days=duration),loc


def trajectory(r,d,mid,pins):
    """Accept the minute-only column when the start is an exact UTC minute.

    Horizons omits the seconds field in some responses on such grids.
    Keep the pinned report unchanged. Check the requested start and the
    unrounded time in the response before interpreting missing seconds.
    """
    receipt=load(d/'request.json')
    start=receipt['parameters']['START_TIME']
    report=load(d/'horizons.json')['result']
    if 'Date__(UT)__HR:MN,' not in report:
        return tracks.trajectory(r,d,mid,pins)
    base=datetime.fromisoformat(start)
    assert base.second==0 and not base.microsecond and tracks.RES%60==0
    assert receipt['parameters']['STEP_SIZE']==f'{int(tracks.RES/60)} m'
    assert base.strftime('%Y-%b-%d %H:%M:00.0000 UT') in next(
           line for line in report.splitlines() if line.startswith('Start time'))
    class ExplicitMinute:
        @staticmethod
        def strptime(text,fmt):
            assert fmt=='%Y-%b-%d %H:%M:%S'
            return datetime.strptime(text,'%Y-%b-%d %H:%M')
    with patch.object(tracks,'datetime',ExplicitMinute):
        result=tracks.trajectory(r,d,mid,pins)
    assert abs((result[0][0][0]+2457000.)-tracks.Time(base,scale='utc').tdb.jd)<1.e-9
    return result


def fetch(tasks,stamps,passes):
    todo={}
    for g,h in tasks:
        for r in g:
            request,folder=path(r,h)
            todo[folder]=request
    print('Ephemerides',len(todo),'events',len(tasks),flush=True)
    for j in range(passes):
        failed={}
        for i,(folder,r) in enumerate(todo.items(),1):
            cube=selection.location(r,stamps,False)[1]
            t=crossings.clock(r,cube)[0]
            try:
                tracks.horizon(r,folder,t.utc.jd)
                _,sep=trajectory(r,folder,t.tdb.jd-2457000.,{})
                print('Checked',i,r['tic_id'],r['sector'],r['object'],round(sep,3),flush=True)
            except (requests.RequestException,ValueError) as exc:
                if j+1==passes:
                    raise
                print('Retry',i,r['tic_id'],r['object'],str(exc)[:150],flush=True)
                failed[folder]=r
        if not failed:
            return
        todo=failed
        time.sleep(25.)
    raise RuntimeError('no fetch passes')


def templates(a,cube,local,track):
    # Integrate over exposure with five subsamples, as for moving_flux.
    h,w=a.shape
    assert h==w
    def model(p):
        center=np.floor(p+.5)
        if np.any(center< -6.) or np.any(center>w+5):
            return np.zeros(w*h)
        return a.profile(p)
    basis=np.zeros((len(local),3,w*h))
    for dt in (np.arange(5)-2)*a.cad/5:
        xy=motion.positions(cube,a,local+dt,*track)[0]
        for j,q in enumerate(xy):
            basis[j,0]+=model(q)/5.
            for k,step in enumerate(np.eye(2)*.04):
                basis[j,k+1]+=(model(q+step)-model(q-step))/.40
    return basis


def operators(a,m,kernels):
    profile=[q[:,0] for q in kernels]
    u=a.profile(a.center)
    P=a.proj
    g=P@u
    pulse=m.w[:,None]*((g@P)/(g@g))
    Q=motion.spatial(P,u)
    forward=tracks.operator(Q,profile,m.dt,None)
    reverse=np.stack([tracks.operator(Q,profile,m.dt,j)[j] for j in range(len(profile))])
    assert np.max(abs(forward@u))<1.e-8 and np.max(abs(reverse@u))<1.e-8
    assert np.allclose(np.einsum('ijk,ljk->il',forward,profile),np.eye(len(profile)),atol=1.e-7)
    leakage=np.einsum('ij,kij->k',pulse,profile)
    constant=pulse-np.einsum('k,kij->ij',leakage,forward)
    assert np.max(abs(np.einsum('ij,kij->k',constant,profile)))<1.e-7
    W=[pulse,constant]
    powers={}
    for name,n in [('variable',1),('derivative',3)]:
        nuisance=np.concatenate([q[:,:n] for q in kernels],axis=1)
        op,power=moving_flux.weights(P,u,nuisance,m.h,m.base)
        W.append(op)
        powers[name+'_power']=power
        test=500.*m.h[:,None]*u+sum((9500.+7000.*np.cos(70*m.dt+j))[:,None]*v for j,v in enumerate(profile))
        assert np.isclose(np.sum(op*test),500.,atol=.0002,rtol=0.)
    assert np.max(abs((np.stack(W)@u)@m.h-1.))<1.e-7
    return np.concatenate((np.stack(W),forward,reverse)),leakage,powers


def examine(group,half,stamps,pins,preview=False):
    r=group[0]
    target,cube,_,_=selection.location(r,stamps,False)
    for f in [target,cube]:
        pin(pins,f)
    star=load(target)['match']
    t0=crossings.clock(r,cube)[0].tdb.jd-2457000.
    rec=load(cube)
    pin(pins,ROOT/rec['path'],rec['sha256'])
    raw=dict(sector=r['sector'],file=rec['path'],raw_sha256=rec['sha256'])
    a=differential.detector(star,raw,pins)
    a.cal=dict(dx=0.,dy=0.)
    c,w=float(r['center_btjd']),float(r['duration_days'])
    level=10.**(.4*(20.44-float(star.get('tmag') or star['g_mag'])))
    meta={k:r[k] for k in ['source_id','tic_id','event_id','sector','cycle','center_btjd','duration_days',
                             'query_sha256','sample_test','pc4_snr','why']}
    meta.update(half_days=half,tracks=len(group),size=a.shape[0],scale_eps=level,
                track_model='linear' if preview else 'Horizons')
    m=six_visits.fit(a.times,c,a.cad,w,half)
    if m is None:
        return dict(meta,status='no local baseline'),[],{}
    t=a.times[m.sl]
    off=list(tracks.controls(a.times,t,c,a.cad,half))
    meta.update(controls=len(off),samples=len(t))
    if len(off)<15:
        return dict(meta,status='insufficient shifts'),[],{}
    trails,kernels,bodies=[],[],[]
    for v in group:
        if preview:
            track,sep=tracks.linear(v,t0),None
        else:
            track,sep=trajectory(v,path(v,half)[1],t0,pins)
        xy,mag,_=motion.positions(cube,a,t,*track)
        distance=np.linalg.norm(xy-a.center,axis=1)
        j=np.argmin(distance)
        trails.append(dict(xy=xy,distance=distance))
        kernels.append(templates(a,cube,t,track))
        bodies.append(dict(meta,object=v['object'],number=v['number'],vmag=mag[j],distance_pixels=distance[j],
                           closest_btjd=t[j],linear_min_arcsec=v['minimum_arcsec'],id_separation_arcsec=sep))
    try:
        W,coupling,power=operators(a,m,kernels)
    except (ValueError,np.linalg.LinAlgError) as exc:
        return dict(meta,status=str(exc)),[],{}
    meta.update(power,status='measured')
    y=(a.pixels-a.ref)*(1.e6/level)
    def apply(index):
        return np.einsum('kij,ij->k',W,y[index])
    z=apply(m.sl)
    ctrl=np.asarray([apply(i) for i in off])
    for j,label in enumerate(['raw','constant','variable','derivative']):
        meta.update({label+'_'+k:v for k,v in tracks.statistics(z[j],ctrl[:,j]).items()})
    n=len(group)
    for i,b in enumerate(bodies):
        j=4+i
        for label,x,ref in [('moving',z[j],ctrl[:,j]),('reversed',z[j+n],ctrl[:,j+n]),
                            ('direction',z[j]-z[j+n],ctrl[:,j]-ctrl[:,j+n])]:
            b.update({label+'_'+k:v for k,v in tracks.statistics(x,ref).items()})
        b.update(coupling=coupling[i],contribution_ppm=coupling[i]*b['moving_ppm'])
    # Uncorrected pulse amplitudes have an exact additive response.
    assert np.isclose(z[0],z[1]+coupling@z[4:4+n],atol=1.e-6)
    g=a.proj@a.profile(a.center)
    op=g@a.proj/(g@g)
    direct=y[m.sl]@op
    predicted=sum(z[4+i]*(v[:,0]@op) for i,v in enumerate(kernels))
    base=m.base@np.linalg.lstsq(m.base,direct-predicted-z[1]*m.h,rcond=None)[0]
    return meta,bodies,dict(time=t,center=a.center,tracks=trails,observed=direct-base,moving=predicted,
                            corrected=direct-predicted-base,template=m.h,measurements=z,controls=ctrl)


def run(stage,download,smoke,preview,passes,limit):
    assert not preview or (smoke and not download)
    assert not limit or smoke
    pins={}
    stamps=selection.stamps(pins)
    tasks=list(groups(stage,pins,stamps,preview))
    if limit:
        tasks=tasks[:limit]
    print('Matched',len(tasks),'bodies',sum(len(g) for g,h in tasks),flush=True)
    if download:
        return fetch(tasks,stamps,passes)
    dest=(OUT/'smoke' if smoke else OUT)/(stage+'_tracks')
    (dest/'fits').mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    files={}
    rows,bodies=[],[]
    for j,(g,h) in enumerate(tasks,1):
        result,objects,detail=examine(g,h,stamps,pins,preview)
        file=Path('fits')/('case_%04d.json'%j)
        result['file']=str(file)
        for v in objects:
            v['file']=str(file)
        dump(dest/file,clean(tracks.serial(dict(row=result,bodies=objects,**detail))))
        files[str(file)]=sha(dest/file)
        rows.append(result)
        bodies.extend(objects)
        print(j,result['tic_id'],result['sector'],result['status'],
              *[round(result.get(x+'_snr',0.),2) for x in ['raw','constant','variable','derivative']],flush=True)
        for v in objects:
            print('  ',v['object'],*[round(v[k],3) for k in ['vmag','distance_pixels','moving_snr','direction_snr',
                                                           'contribution_ppm']],flush=True)
    for suffix,table in [('pulses.csv',rows),('bodies.csv',bodies)]:
        path=out/(stage+'_tracks_'+suffix)
        write(path,clean(table))
        files[path.name]=sha(path)
    counts=dict(events=len(rows),tracks=sum(len(g) for g,h in tasks),measured=len(bodies),
                objects=len({r['object'] for r in bodies}),status=Counter(v['status'] for v in rows))
    dump(dest/'checks.json',dict(summary=counts,inputs=pins,files=files))
    print(counts,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=selection.PHASES)
    for arg in ['download','smoke','preview']:
        cli.add_argument('--'+arg,action='store_true')
    cli.add_argument('--passes',type=int,default=5)
    cli.add_argument('--limit',type=int)
    run(**vars(cli.parse_args()))
