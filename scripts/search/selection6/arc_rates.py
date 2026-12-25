"""Native-cadence image rates on the entire retained Gaia timing interval.

Use a catalog-position target and include up to eight close emitters in
the complement for the four time components. Keep single-template rates
and simultaneous fits separately. A possible neighbor's signal is not
removed by the time components, but may blend in the former rates. Apply
the documented minor planet mask in advance in TIC 63082902.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.search.selection3_review import clean
from . import ROOT,CAT,OUT,sha,load,dump
from . import differential as df,scene_fit as scene,detector_inputs
from .catalog import write
from .census import source
from .epoch_checks import pin,ASTEROID


def rectangle(finite):
    """Keep a contiguous measured region with the same support at every cadence."""
    if not len(finite):
        raise ValueError('no acceptable exposures')
    valid=finite[0]
    if valid.all() or not np.all(finite==valid):
        raise ValueError('no fixed missing border')
    y,x=np.nonzero(valid)
    if not len(y):
        raise ValueError('no usable pixels')
    rows=slice(y.min(),y.max()+1)
    cols=slice(x.min(),x.max()+1)
    if min(valid[rows,cols].shape)<5 or not valid[rows,cols].all():
        raise ValueError('not a measured rectangle of at least five by five pixels')
    return rows,cols


def border(star,stamp,pins):
    """Mirror differential.detector on the recorded part of a cutout.

    Keep WCS, centroids and PRFs in their original coordinates. Crop the
    PSFs *after* rendering without renormalizing the remaining pixels.
    The reference derivatives are taken inside the actual detector.
    """
    path=ROOT/stamp['file']
    assert sha(path)==stamp['raw_sha256']
    with fits.open(path) as h:
        d=h[1].data
        hdr=h[1].header
        wcs=WCS(h[2].header)
        shape=d['FLUX'].shape[1:]
        ok=(d['QUALITY']==0)&np.isfinite(d['TIME'])
        t=d['TIME'][ok].astype(float)
        flux=d['FLUX'][ok]
        rows,cols=rectangle(np.isfinite(flux))
        frames=flux[:,rows,cols].astype(float)
    sector=int(stamp['sector'])
    assert int(hdr['SECTOR'])==sector and hdr['TIMESYS']=='TDB'
    cam,ccd=int(hdr['CAMERA']),int(hdr['CCD'])
    x,y=map(float,wcs.world_to_pixel_values(float(star['ra']),float(star['dec'])))
    if not (cols.start-.5<=x<cols.stop-.5 and rows.start-.5<=y<rows.stop-.5):
        raise ValueError('position outside the measured rectangle')
    prf,refs,epoch=df.get_prf(cam,ccd,sector,hdr['1CRV4P']+x,hdr['2CRV4P']+y)
    pin(pins,ROOT/f'data/raw/prf/{epoch}_cam{cam}_ccd{ccd}.html')
    for v in refs:
        pin(pins,ROOT/v['path'],v['sha256'])
    def profile(pos):
        return prf.locate(*pos,shape)[rows,cols].ravel()
    ref=np.median(frames,axis=0)
    pixels=frames.reshape(len(t),-1)
    noise=np.median(abs(np.diff(pixels,axis=0)),axis=0)*1.4826/np.sqrt(2)
    if not np.all(np.isfinite(noise)) or np.median(noise)<=0:
        raise ValueError('unusable pixel noise')
    noise=np.maximum(noise,np.median(noise)*.05)
    proj=df.projector(ref,noise,(x-cols.start,y-rows.start))
    return SimpleNamespace(times=t,pixels=pixels,cad=hdr['TIMEDEL'],
                           sky=df.sky_matrix(wcs,np.array([x,y])),wcs=wcs,
                           profile=profile,proj=proj,noise=noise,ref=ref.ravel())


def prepare(star,level,stamp,field,asteroid,pins):
    s=int(stamp['sector'])
    row=dict(source_id=star['source_id'],tic_id=star['tic_id'],sector=s,
             original=stamp['original'],nominal_eps=level)
    try:
        try:
            a=df.detector(star,stamp,pins)
            row['cropped']=False
        except ValueError as exc:
            try:
                a=border(star,stamp,pins)
            except ValueError as check:
                raise exc from check
            row['cropped']=True
        row['pixels']=a.pixels.shape[1]
        x,members,sep=scene.design(a,field,'close')
        model,rates,leak,gain,error=scene.fit(a,x)
    except (ValueError,np.linalg.LinAlgError) as exc:
        return dict(row,status=str(exc)),None
    v=a.proj@x[:,0]
    op=(v@a.proj)/(v@v)
    target=(a.pixels-a.ref)@op
    assert np.isclose(op@x[:,0],1.) and np.allclose(target,rates@leak,atol=1.e-5)
    mask=np.ones(len(a.times),bool)
    if star['tic_id']=='63082902' and s==46:
        mask=abs(a.times-asteroid)>.35
        assert not mask.all()
    data=np.column_stack((a.times,target*1.e6/level,model.flux*1.e6/level,
                          model.components[:,:4]))[mask]
    if len(data)<50:
        return dict(row,status='sparse'),None
    assert np.all(np.isfinite(data)) and (np.diff(data[:,0])>0.).all()
    row.update(status='measured',cadence_days=a.cad,nearest=min(sep[1:],default=999.),
               members=' '.join(r['member'] for r in members),n_stars=len(members),
               maximum_leak=max(abs(leak[1:]),default=0.),leverage=gain,identity=error,
               masked=int(sum(~mask)),n=len(data),first_btjd=data[0,0],last_btjd=data[-1,0])
    return row,data


def process(task):
    star,level,stamps,field,asteroid,path=task
    data={}
    table=[]
    pins={}
    for stamp in stamps:
        row,series=prepare(star,level,stamp,field,asteroid,pins)
        table.append(row)
        if series is not None:
            data[str(row['sector'])]=series
    np.savez_compressed(path,**data)
    return clean(table),pins,sha(path)


def jobs(preview,pins,path):
    detector_inputs.grid(pins)
    pin(pins,ASTEROID)
    center=float(load(ASTEROID)['center_btjd'])
    root=OUT/'smoke' if preview else CAT
    table=source((root/'arc_frames' if preview else root)/'arc_frames.csv.gz',pins)
    frames=defaultdict(list)
    for v in table:
        if v['requested']=='True':
            pin(pins,ROOT/v['file'],v['raw_sha256'])
            frames[v['source_id']].append(v)
    levels={r['source_id']:float(r['nominal_eps']) for r in
            source((root/'rank_frames' if preview else root)/'rank_clocks.csv',pins)}
    assert levels.keys()==frames.keys()
    for r in source(CAT/'census.csv.gz',pins):
        sid=r['source_id']
        if sid in frames:
            field=scene.fields.read(r,pins)
            yield r,levels[sid],frames[sid],field,center,path/(sid+'.npz')


def run(smoke,preview,workers,limit):
    assert smoke or not (preview or limit)
    root=(OUT/'smoke' if smoke else OUT)/'arc_rates'
    series=root/'series'
    series.mkdir(exist_ok=True,parents=True)
    pins={}
    tasks=list(jobs(preview,pins,series))
    print('Fields',len(tasks),flush=True)
    rows=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(data,refs,digest) in enumerate(pool.map(process,tasks[:limit]),1):
            for p,h in refs.items():
                assert pins[p]==h
            sid=data[0]['source_id']
            files['series/'+sid+'.npz']=digest
            rows+=data
            if i<4 or i%20==0:
                print('Measured',i,len(rows),flush=True)
    assert len(files)==len(tasks[:limit])
    assert len(rows)==sum(len(r[2]) for r in tasks[:limit])
    path=(root if smoke else CAT)/'arc_rates.csv.gz'
    write(path,rows)
    files[path.name]=sha(path)
    stats=dict(stars=len(tasks[:limit]),sectors=len(rows),status=Counter(r['status'] for r in rows),
               cropped=sum(bool(r.get('cropped')) for r in rows),
               exposures=sum(r.get('n',0) for r in rows),masked=sum(r.get('masked',0) for r in rows))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=3)
    run(**vars(cli.parse_args()))
