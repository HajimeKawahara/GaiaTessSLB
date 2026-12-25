"""Measure calibrated pixel differences at fixed Kepler and K2 pulse times.

Use exactly the cadence list of the earlier two flux checks. Fit the
exposure-integrated template together with local baseline, pointing
and sky terms. Compare an aperture sum and the projection onto the
median image. Neither the profile nor the aperture identifies an
unblended primary. A centered first moment and halo are veto diagnostics.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np
from astropy.io import fits

from scripts.pixels.tic52869343 import mad,pulse
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump
from . import earlier_native as native,kepler_light as kl,dip_masks,prf
from .catalog import write
from .census import source
from .epoch_checks import pin

MIN_CONTROL=20
PROBES=125


def prepare(file,light,info):
    section=int(info['section'])
    q=kl.read(light,{section:info},True)[section]
    with fits.open(file,memmap=False) as hd:
        d=hd[1].data
        j=np.searchsorted(d['CADENCENO'],q['cadence'])
        assert np.array_equal(d['CADENCENO'][j],q['cadence'])
        mask=hd[2].data
        f=np.array(d['FLUX'][j],float)
        e=np.array(d['FLUX_ERR'][j],float)
        use=d['QUALITY'][j]==0
    ok=np.isfinite(f)&np.isfinite(e)&(e>0)
    keep=((mask&1)>0)&(np.mean(ok,axis=0)>=.98)
    opt=(mask&2)>0
    if not keep.any() or not opt.any() or (opt&~keep).any():
        return
    use&=ok[:,keep].all(axis=1)
    if use.sum()<80:
        return
    f=f[use][:,keep]
    e=e[use][:,keep]
    body=opt[keep]
    typical=np.median(f,axis=0)
    total=np.sum(typical[body])
    if total<=0:
        return
    # Pixel coordinates start at the center of the first column/row.
    y,x=np.nonzero(keep)
    flux=1.e6/total
    profile=typical.clip(0)*body
    profile/=np.sum(profile)
    xc,yc=x@profile,y@profile
    op=np.stack((profile/(profile@profile),body,~body,(x-xc)*body,(y-yc)*body))
    return SimpleNamespace(t=q['time'][use],cad=q['cad'],basis=native.components(q)[use],
                           y=(f-typical)*flux,error=e*flux,profile=profile,op=op,keep=keep,opt=opt,
                           typical=typical,xc=xc,yc=yc,scale=total)


def contrast(scene,c,w,half,mask):
    j,k=np.searchsorted(scene.t,[c-half,c+half])
    dt=scene.t[j:k]-c
    i=np.arange(j,k)
    if mask:
        ok=~dip_masks.exclusion(dt,w,*mask)
        dt=dt[ok]
        i=i[ok]
    h=pulse(dt,w,scene.cad)
    cover=h.sum()*scene.cad/((.4+.15*np.pi)*w)
    if not (.85<=cover<=1.15 and (h>.02).sum()>=2 and len(dt)>=30):
        return
    if min(np.count_nonzero(dt*s>w/2) for s in (1,-1))<7:
        return
    raw=np.column_stack((np.ones(len(dt)),dt/half,(dt/half)**2,scene.basis[i]))
    z=raw/np.maximum(1.e-12,np.linalg.norm(raw,axis=0))
    proj=h-z@np.linalg.lstsq(z,h,rcond=1.e-9)[0]
    norm=proj@proj
    efficiency=norm/(h@h)
    if efficiency<.05:
        return
    weights=proj/norm
    amp=weights@scene.y[i]
    err=np.sqrt((weights*weights)@(scene.error[i]**2))
    assert np.isfinite(amp).all() and (err>0).all()
    return amp,err,np.sqrt(norm),len(i),efficiency,cover


def calibrated(x,control,sigma):
    offset=np.median(control)
    scatter=mad(control)
    error=max(float(sigma),float(scatter))
    if error<=0:
        return {}
    measured=x-offset
    ge=np.count_nonzero(control>=x)
    return dict(raw=x,offset=offset,formal=sigma,scatter=scatter,ppm=measured,error=error,
                z=measured/error,ge=ge,tail=(1.+ge)/(1+len(control)))


def differences(s,epoch,q,dip):
    fields='source_id tic_id test_id number mission sector cycle center_btjd original'
    out={k:epoch[k] for k in fields.split()}
    p,c,w=[float(q[k]) for k in ('period_days','center_btjd','duration_days')]
    when=float(epoch['center_btjd'])
    assert np.isclose(c+p*int(epoch['cycle']),when,rtol=0,atol=1.e-7)
    cut=dip['masked']=='True'
    mask=(float(dip['offset']),float(dip['span'])) if cut else None
    out.update(kind=q['kind'],duration_days=w,period_days=p,masked=cut)
    if s is None:
        return dict(out,status='pixels'),None
    half=min(.39*p,max(.89,3.*w))
    out.update(half=half,xc=s.xc,yc=s.yc,scale=s.scale,pixels=int(s.keep.sum()),optimal=int(s.opt.sum()))
    anchor=contrast(s,when,w,half,mask)
    if not anchor:
        return dict(out,status='sampling'),None
    a,e,n,m,eff,cover=anchor
    out.update(coverage=cover,samples=m,efficiency=eff)
    if cut:
        before=contrast(s,when,w,half,None)
        if before:
            out['uncut_projection']=s.op[0]@before[0]
    # Match the template attenuation at the event. Off-time points are
    # overlapping local comparisons, not independent timing experiments.
    samples=[]
    for t in np.linspace(s.t[0],s.t[-1],PROBES):
        if abs(prf.offset(t,c,p))<half+.55*w:
            continue
        v=contrast(s,t,w,half,mask)
        if v:
            samples.append(v[0]*(v[2]/n))
    out.update(comparisons=len(samples))
    if len(samples)<MIN_CONTROL:
        return dict(out,status='controls'),None
    controls=np.array(samples)
    readings=controls@s.op.T
    for h,key in enumerate(('profile','sum','halo','mx','my')):
        u=s.op[h]
        r=calibrated(a@u,readings[:,h],np.linalg.norm(e*u))
        out.update({key+'_'+k:v for k,v in r.items()})
    if 'mx_z' in out and 'my_z' in out:
        # Estimate an off-pulse radial rank with both axes from each
        # common cadence sequence. A ratio is unstable near zero flux.
        radius=np.hypot(out['mx_z'],out['my_z'])
        ctrl=np.hypot(*[(readings[:,j]-out[f'm{k}_offset'])/out[f'm{k}_error']
                        for j,k in [(3,'x'),(4,'y')]])
        out.update(radius=radius,location_ge=int((ctrl>=radius).sum()),
                   location_tail=(1+np.sum(ctrl>=radius))/(1+len(ctrl)))
        if out['sum_z']>=3:
            dx=out['mx_ppm']/out['sum_ppm']
            dy=out['my_ppm']/out['sum_ppm']
            out.update(dx=dx,dy=dy,delta=np.hypot(dx,dy))
    # Store the linear images along with off-time bias and per-pixel
    # noise. Never search for a preferred coordinate or move an epoch.
    median=np.median(controls,axis=0)
    uncertainty=np.maximum(e,1.4826*np.median(abs(controls-median),axis=0))
    arr=np.full((7,)+s.keep.shape,np.nan)
    arr[0]=s.opt
    arr[1:,s.keep]=np.stack((s.typical,s.profile,a,median,e,uncertainty))
    return dict(out,status='measured'),arr


def stack(rows):
    out=dict(epochs=len(rows),masked=sum(q['masked'] for q in rows))
    used=[q for q in rows if q['status']=='measured']
    out.update(measured=len(used),sectors=len({q['sector'] for q in used}),
               shifts=sum(q.get('location_tail',1.)<=.01 for q in used))
    for method in ['profile','sum','halo']:
        vals=[r for r in used if method+'_ppm' in r]
        if not vals:
            continue
        v=np.array([r[method+'_ppm'] for r in vals])
        e=np.array([r[method+'_error'] for r in vals])
        inv=1./e**2
        amp=v@inv/inv.sum()
        err=inv.sum()**-.5
        best=np.argmax(v/e)
        s=dict(n=len(vals),ppm=amp,error=err,z=amp/err,positive=int((v>0).sum()),
               chi2=float(np.sum(((v-amp)/e)**2)),peak_cycle=vals[best]['cycle'])
        if len(v)>1:
            ok=np.arange(len(v))!=best
            s['drop1']=v[ok]@inv[ok]/inv[ok].sum()**.5
        out.update({method+'_'+k:x for k,x in s.items()})
    return out


def tasks(pins,preview):
    where=kl.table('earlier_frames',preview)
    clocks={q['test_id']:q for q in source(CAT/'earlier_panel.csv',pins)}
    groups=defaultdict(list)
    for v in source(where/'earlier_anchors.csv.gz',pins):
        groups[v['source_id'],v['sector']].append(v)
    masks={(v['test_id'],v['cycle']):v for v in source(CAT/'earlier_local.csv.gz',pins)
           if v['mode']=='pdc'}
    files={(r['source_id'],r['section']):r for r in source(CAT/'kepler_files.csv.gz',pins)
           if r['status']=='usable'}
    seen=set()
    for meta in source(where/'earlier_frames.csv',pins):
        sid=meta['source_id']
        key=sid,meta['section']
        assert key not in seen
        seen.add(key)
        data=files[key]
        assert data['file']==meta['file'] and meta['number']==data['number']
        url=light=None
        if meta['status']=='listed':
            url=ROOT/meta['filename']
            light=OUT/'kepler_light/series'/(sid+'.npz')
            pin(pins,url,meta['sha256'])
            pin(pins,light)
        items=[]
        for q in groups[key]:
            k=q['test_id']
            m=masks[k,q['cycle']]
            assert m['center_btjd']==q['center_btjd'] and m['sector']==q['sector']
            items.append((q,clocks[k],m))
        assert len(items)==int(meta['anchors'])
        yield url,light,data,items
    assert seen==groups.keys()


def inspect(task):
    file,light,info,items=task
    s=prepare(file,light,info) if file else None
    records=[]
    for v,q,dip in items:
        r,data=differences(s,v,q,dip)
        if not file:
            r['status']='unlisted'
        records.append((clean(r),data))
    return records


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    root=kl.archive('earlier_difference',smoke)
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    jobs=list(tasks(pins,preview))
    visits=[]
    clouds=defaultdict(list)
    images={}
    with ProcessPoolExecutor(workers) as pool:
        for j,entries in enumerate(pool.map(inspect,jobs[:limit]),1):
            for r,data in entries:
                if data is not None:
                    key='i'+str(len(images))
                    images[key]=data
                    r['image']=key
                visits.append(r)
                clouds[r['test_id']].append(r)
            if j<=3 or j%20==0:
                print(j,len(visits),len(clouds),len(images),flush=True)
    stats=[]
    for q in source(CAT/'earlier_panel.csv',pins):
        k=q['test_id']
        if k in clouds:
            stats.append(dict(q,**stack(clouds[k])))
    assert len(clouds)==len(stats)
    saves=root/'pixels.npz'
    np.savez_compressed(saves,**images)
    files={saves.name:sha(saves)}
    for name,data in [('earlier_contrasts.csv.gz',visits),('earlier_differences.csv',stats)]:
        path=(root if smoke else CAT)/name
        write(path,clean(data))
        files[name]=sha(path)
    result=dict(stars=len({q['source_id'] for q in stats}),frames=len(jobs[:limit]),epochs=len(visits),
                tests=len(stats),images=len(images),statuses=Counter(q['status'] for q in visits),
                masked=sum(q['masked'] for q in visits))
    dump(root/'checks.json',dict(inputs=pins,summary=result,files=files))
    print(result,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))
