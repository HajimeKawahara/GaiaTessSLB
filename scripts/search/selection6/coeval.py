"""Contemporaneous detector checks for the additional image searches.

Repeat the measurement in nearby stars on the same camera and CCD,
using the original binned light curves with the sign audit applied.
Group by the original photometric product in addition to the pooled
comparisons. Use the exact same FFI time tag for TESScut stars on the same CCD.
For externally processed products, approximate a target-specific correction
with the Earth's position, ignoring the small geocentric spacecraft term.
See the MAST TESS data product overview for the CCD-center convention.
"""
import argparse
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from astropy.io import fits

from scripts.common.pulse_search import fit_pulse
from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,sha,dump
from . import ccd,camera,stack_frames,lia_images
from .catalog import write
from .census import BATCH,source
from .roster import BATCHES

LIGHT_SECONDS=149597870.7/299792.458


def visits(pins):
    for r in source(CAT/'direct_opportunities.csv.gz',pins):
        yield dict(stage='direct',sign=1,test_id=r['test_id'],source_id=r['source_id'],tic_id=r['tic_id'],
                   sector=int(r['sector']),cycle=int(r['cycle']),width=float(r['duration_days']),
                   btjd=float(r['center_btjd']))
    for name,groups in [('lia',lia_images.visits(False,pins)),('stack',stack_frames.groups(pins))]:
        for item in groups:
            star,epochs=item[0],item[-2]
            for s,group in epochs.items():
                for q,n,t in group:
                    yield dict(stage=name,sign=int(q.get('sign',1)),test_id=q['test_id'],source_id=star['source_id'],
                               tic_id=star['tic_id'],sector=int(s),cycle=int(n),width=float(q['duration_days']),btjd=t)


def prepares(pins,tic):
    star={r['source_id']:dict(xyz=ccd.vector(r),sample=r['sample']) for r in source(CAT/'census.csv.gz',pins)}
    schedule=[dict(q,epoch=i) for i,q in enumerate(visits(pins)) if not tic or q['tic_id'] in tic]
    assert len(schedule)==len({(r['stage'],r['test_id'],r['cycle'],r['sector']) for r in schedule})
    times=Time(2457000.,np.array([q['btjd'] for q in schedule]),format='jd',scale='tdb')
    # TDB at the Solar System barycenter differs from observation TDB by
    # at most about 8 minutes. The correction to this differential delay
    # is below 0.02 seconds for a single CCD.
    position=get_body_barycentric('earth',times,ephemeris='builtin').xyz.to_value('AU').T*LIGHT_SECONDS
    wanted=defaultdict(list)
    for q,vector in zip(schedule,position,strict=True):
        q.update(line=vector.tolist())
        wanted[q['source_id'],q['sector']].append(q)
    flipped={(q['source_id'],int(q['sector'])) for file in ('aperture_levels.csv.gz','field_levels.csv')
             for q in source(CAT/file,pins) if q['negative']=='True'}
    fields=defaultdict(list)
    targets=defaultdict(list)
    images={}
    sectors={v['sector'] for v in schedule}
    for cat,base,_ in BATCH.values():
        for added,path in [(False,base/'ledger/sectors.csv.gz'),(True,cat/'field_recovery.csv')]:
            for q in source(path,pins):
                s=int(q['sector'])
                if s not in sectors or (q['status']!='measured' if added else q['usable']!='True'):
                    continue
                sid=q['source_id']
                key=s,int(q['camera'] or 0),int(q['ccd'] or 0)
                info=star[sid]
                where=base/'field_search' if added else BATCHES.get(info['sample'],base)
                name=str((where/'processed'/(q['series']+'.npz')).relative_to(ROOT))
                provenance='TESScut aperture' if added else q['provenance']
                item=dict(source_id=sid,tic_id=q['tic_id'],xyz=info['xyz'],group=key,
                          provenance=provenance,flip=(sid,s) in flipped,file=name,sha256=q['series_sha256'],
                          cadence=float(q['cadence'] if added else q['search_bin_days']))
                if key[1] and key[2]:
                    fields[key].append(item)
                    if provenance=='TESScut aperture':
                        images.setdefault(key,(q['file'],q['raw_sha256']))
                for ev in wanted.pop((sid,s),[]):
                    targets[key].append((ev,item))
    assert not wanted
    yield from ((key,group,fields[key],images.get(key)) for key,group in sorted(targets.items()))


def choose(job):
    key,group,refs,_=job
    xyz=np.asarray([r['xyz'] for r in refs])
    for e,m in group:
        yield e,m,ccd.choose(m,refs,xyz) if refs else []


def correction(job):
    key,_,_,stamp=job
    if stamp is None:
        return None,{}
    f,digest=stamp
    assert sha(ROOT/f)==digest
    with fits.open(ROOT/f) as h:
        hdr=h[1].header
        assert key==tuple(int(hdr[k]) for k in ('SECTOR','CAMERA','CCD'))
        t=h[1].data['TIME'].astype(float)
        dt=h[1].data['TIMECORR'].astype(float)*86400.
        good=np.isfinite(t+dt)
        assert np.diff(t[good]).min()>0
        return (t[good],dt[good]),{f:digest}


def measure(job):
    clock,source_files=correction(job)
    cache={}
    evidence={}
    records=[]
    details=[]
    def fit(r,tc,width):
        f=r['file']
        if f not in cache:
            assert sha(ROOT/f)==r['sha256'],f
            evidence[f]=r['sha256']
            with np.load(ROOT/f,allow_pickle=False) as d:
                cache[f]=d['time'],d['flux']*(-1 if r['flip'] else 1)
        t,y=cache[f]
        o=fit_pulse(t,y,tc,width,bin_days=r['cadence'])
        if o is not None:
            return o['local_snr'],o['amplitude_ppm']
    for e,m,refs in choose(job):
        c,w=e['btjd'],e['width']
        satellite=e['line']
        row={k:v for k,v in e.items() if k!='line'}
        row.update(camera=m['group'][1],ccd=m['group'][2],product=m['provenance'],selected=len(refs))
        # The clock being tested is applied to the image stamps.
        ref=np.interp(c,*clock) if clock is not None else np.dot(satellite,m['xyz'])
        row.update(correction=ref,ccd_times=clock is not None)
        original=fit(m,c,w)
        if original:
            row.update(formal_snr=original[0],ppm=original[1])
        same=[]
        all_data=[]
        for r,distance in refs:
            shift=0. if r['provenance']=='TESScut aperture' else float(np.dot(satellite,r['xyz'])-ref)
            assert abs(shift)<200.,(m['group'],shift,ref)
            value=fit(r,c+shift/86400.,w)
            if not value:
                continue
            same_kind=r['provenance']==m['provenance']
            details.append(dict(epoch=e['epoch'],other=r['source_id'],arcsec=distance,
                                shift_s=shift,same=same_kind,snr=value[0],ppm=value[1]))
            all_data.append(value)
            if same_kind:
                same.append(value)
        a,b=camera.summarize(all_data),camera.summarize(same)
        row['bright']=ccd.flags(a,1) or ccd.flags(b,1)
        row['dim']=ccd.flags(a,-1) or ccd.flags(b,-1)
        for label,stats in [('all',a),('same',b)]:
            row.update({label+'_'+k:v for k,v in stats.items()})
        records.append(row)
    return clean((records,details,evidence,source_files))


def summarize(data):
    groups=defaultdict(list)
    for q in data:
        groups[q['stage'],q['test_id']].append(q)
    for (stage,key),series in sorted(groups.items()):
        sign=series[0]['sign']
        v={k:series[0][k] for k in ('stage','test_id','tic_id','source_id','sign')}
        useful=[q for q in series if q['all_n']>=12]
        z=np.array([q['all_median'] for q in useful])
        v.update(epochs=len(series),checked=len(useful),fewer=len(series)-len(useful),
                 bright=sum(q['bright'] for q in series),dim=sum(q['dim'] for q in series))
        if len(z):
            worst=max(useful,key=lambda q:q['all_median']*sign)
            v.update(ensemble_mean=sign*np.mean(z),ensemble_peak=sign*worst['all_median'],
                     worst_sector=worst['sector'],worst_cycle=worst['cycle'])
        yield clean(v)


def run(smoke,tic,workers,limit):
    assert smoke or not (tic or limit)
    dest=(OUT/'smoke' if smoke else OUT)/'coeval'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    jobs=list(prepares(pins,tic))
    print('Detectors',len(jobs),'epochs',sum(len(e) for k,e,_,_ in jobs),flush=True)
    if limit:
        jobs=jobs[:limit]
    table=[]
    comparisons=[]
    evidence={}
    with ProcessPoolExecutor(workers) as pool:
        for j,(block,v,files,stamps) in enumerate(pool.map(measure,jobs),1):
            for f,digest in stamps.items():
                assert pins.setdefault(f,digest)==digest
            table+=block
            comparisons+=v
            assert evidence.keys().isdisjoint(files)
            evidence.update(files)
            if j<=3 or j%100==0:
                print('Measured',j,len(table),len(comparisons),len(evidence),flush=True)
    assert len(table)==len({q['epoch'] for q in table})
    assert sum(r['all_n'] for r in table)==len(comparisons)
    clocks=list(summarize(table))
    ledger=[dict(file=k,sha256=h) for k,h in sorted(evidence.items())]
    files={}
    for name,items in [('epochs',table),('comparisons',comparisons),('clocks',clocks),('inputs',ledger)]:
        path=(dest if smoke else CAT)/('coeval_'+name+'.csv.gz')
        write(path,items)
        files[path.name]=sha(path)
    counts=dict(tests=len(clocks),epochs=len(table),detectors=len(jobs),fits=len(comparisons),
                series=len(evidence),fewer=sum(q['all_n']<12 for q in table),
                same=sum(q['same_n']>=12 for q in table),bright=sum(q['bright'] for q in table),
                dim=sum(q['dim'] for q in table),stage=Counter(q['stage'] for q in table))
    print(counts,flush=True)
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=counts))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--tic',nargs='+')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))
