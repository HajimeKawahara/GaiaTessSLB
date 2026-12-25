"""Check and freeze earlier Kepler and K2 photometry for the matched roster.

Keep all time, flux and quality arrays. Pair the aperture and pipeline
results on exactly the same unflagged cadences for cross checks. Use
BTJD on the TDB time scale, including negative values. Report each
listing even when the pipeline provides no light curve.
"""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor

from astropy.io import fits
import numpy as np

from . import CAT,OUT,ROOT,dump,sha
from . import kepler_raw as raw
from .catalog import write
from .census import source
from .epoch_checks import pin


COLUMNS={'time':'TIME','cadence':'CADENCENO','flags':'SAP_QUALITY','sap':'SAP_FLUX',
         'esap':'SAP_FLUX_ERR','pdc':'PDCSAP_FLUX','epdc':'PDCSAP_FLUX_ERR',
         'background':'SAP_BKG','cx':'MOM_CENTR1','cy':'MOM_CENTR2',
         'dx':'POS_CORR1','dy':'POS_CORR2'}
MINIMUM=80


def extract(file,r,part):
    with fits.open(file,memmap=False) as hdus:
        a=hdus[0].header
        b=hdus[1].header
        table=hdus[1].data
        assert a['KEPLERID']==int(r['number']) and a['OBSMODE'].strip().lower()=='long cadence'
        assert (b['BJDREFI'],b['BJDREFF'],b['TIMESYS'].strip().upper())==(2454833,0.,'TDB')
        assert abs(b['TIMEDEL']-.0204336)<1.e-6
        if r['mission']=='Kepler':
            section=int(a['QUARTER'])
            assert 0<=section<=17
        else:
            section=int(a['CAMPAIGN'])
            assert section==int(part)
        meta=dict(section=section,cadence_days=b['TIMEDEL'],crowding=b.get('CROWDSAP'),
                  flux_fraction=b.get('FLFRCSAP'),channel=a.get('CHANNEL'),
                  image_ra=a.get('RA_OBJ'),image_dec=a.get('DEC_OBJ'))
        records={k:np.asarray(table[v],dtype=np.int64 if k in ('cadence','flags') else float)
                 for k,v in COLUMNS.items()}
        records['time']+=float(b['BJDREFI']-2457000)+b['BJDREFF']
        return records,meta


def which(data,strict=True):
    ok=np.isfinite(data['time'])
    if strict:
        ok&=data['flags']==0
    for name in ('pdc','sap'):
        ok&=np.isfinite(data[name])&np.isfinite(data['e'+name])&(data['e'+name]>0.)
    return ok


def assess(data):
    good=which(data)
    assert np.all(np.diff(data['cadence'])>0)
    t=data['time'][good]
    assert np.all(np.diff(t)>0)
    meta=dict(samples=len(good),finite=int(which(data,False).sum()),clean=len(t),retained=0)
    if not len(t):
        return dict(meta,status='empty')
    for k in ('sap','pdc'):
        x=data[k][good]
        center=float(np.median(x))
        meta[k+'_median']=center
        if center>0.:
            meta[k+'_mad']=float(1.e6*np.median(abs(x-center))/center)
        else:
            return dict(meta,status='nonpositive')
    meta.update(first=float(t[0]),last=float(t[-1]))
    if len(t)<MINIMUM:
        return dict(meta,status='short')
    if any(meta[k+'_mad']==0. for k in ('sap','pdc')):
        return dict(meta,status='constant')
    return dict(meta,status='usable',retained=len(t))


def jobs(pins,preview,limit,root):
    group=defaultdict(list)
    for r in raw.targets(pins):
        group[r['source_id']].append(r)
    for ix,(sid,matches) in enumerate(group.items()):
        if limit and ix>=limit:
            break
        rows=[]
        finished=True
        for r in matches:
            for part,path,pattern in raw.catalog(r):
                index,http=raw.record(path,pins,preview)
                if index is None:
                    finished=False
                    break
                items=[]
                if http==200:
                    for name in raw.links(index.read_text(errors='replace'),pattern):
                        f,status=raw.record(path+name,pins,preview)
                        if f is None:
                            finished=False
                            break
                        assert status==200
                        items.append(f)
                rows.append((r,part,http,items))
        if finished:
            yield sid,rows,root


def build(task):
    sid,group,root=task
    fields=('source_id','tic_id','mission','number','campaign','no_nss_solution',
            'new_source','precise','total_sectors','flag_bits')
    info={k:group[0][0][k] for k in fields if k!='campaign'}
    assert all(all(v==r[k] for k,v in info.items()) for r,_,_,_ in group)
    info['reference']=info['number'] in raw.KNOWN and info['mission']=='Kepler'
    series={}
    records=[]
    for r,part,http,items in group:
        base=dict(info,campaign=r['campaign'],part=part,http=http)
        if not items:
            records.append(dict(base,file='',status='unlisted' if http==200 else 'directory_missing',
                                samples=0,finite=0,clean=0,retained=0))
        for file in items:
            data,q=extract(file,r,part)
            key=q['section']
            assert key not in series
            series[key]=data
            records.append(dict(base,file=file.name,**q,**assess(data)))
    file=None
    if series:
        f=root/'series'/(sid+'.npz')
        np.savez_compressed(f,**{str(k)+'.'+name:v for k,d in sorted(series.items()) for name,v in d.items()})
        file=('series/'+f.name,sha(f))
    accepted=[q for q in records if q['status']=='usable']
    meta=dict(info,requests=len(group),files=len(series),usable=len(accepted),
              missing=sum(not q['file'] for q in records))
    for key in ('samples','finite','clean','retained'):
        meta[key]=sum(q[key] for q in records)
    if accepted:
        meta.update(first=min(q['first'] for q in accepted),last=max(q['last'] for q in accepted))
    return meta,records,file


def table(stem,preview):
    return OUT/'smoke'/stem if preview else CAT


def archive(stem,preview):
    return (OUT/'smoke' if preview else OUT)/stem


def used(pins,preview):
    groups=defaultdict(dict)
    for r in source(table('kepler_light',preview)/'kepler_files.csv.gz',pins):
        if r['status']=='usable':
            sid=r['source_id']
            i=int(r['section'])
            assert i not in groups[sid]
            groups[sid][i]=r
    for star in source(table('kepler_light',preview)/'kepler_coverage.csv',pins):
        sid=star['source_id']
        assert len(groups[sid])==int(star['usable'])
        file=archive('kepler_light',preview)/'series'/(sid+'.npz')
        if groups[sid]:
            pin(pins,file)
        yield star,file,groups[sid]


def read(file,group,all_fields=False):
    if not group:
        return {}
    data={}
    with np.load(file) as f:
        for k,meta in sorted(group.items()):
            raw={name:f[str(k)+'.'+name] for name in COLUMNS if all_fields or
                 name in ('time','flags','pdc','sap','epdc','esap')}
            keep=which(raw)
            assert keep.sum()==int(meta['retained'])
            q={key:v[keep] for key,v in raw.items()}
            q['cad']=float(meta['cadence_days'])
            data[k]=q
    return data


def run(smoke,preview,limit,workers):
    assert smoke or not (preview or limit)
    root=archive('kepler_light',smoke)
    (root/'series').mkdir(parents=True,exist_ok=True)
    pins={}
    queue=list(jobs(pins,preview,limit,root))
    print('Stars',len(queue),'pins',len(pins),flush=True)
    assert queue
    stars=[]
    records=[]
    files={}
    with ProcessPoolExecutor(workers) as pool:
        for i,(q,entries,f) in enumerate(pool.map(build,queue),1):
            stars.append(q)
            records.extend(entries)
            if f is not None:
                files[f[0]]=f[1]
            if i%100==0:
                print(i,len(records),flush=True)
    for filename,items in [('kepler_coverage.csv',stars),('kepler_files.csv.gz',records)]:
        path=(root if smoke else CAT)/filename
        write(path,items)
        files[filename]=sha(path)
    obs=[q for q in stars if q['usable']]
    summary=dict(stars=len(stars),files=sum(r['files'] for r in stars),usable=len(obs),
                 groups=sum(r['usable'] for r in obs),points=sum(r['retained'] for r in obs),
                 kepler=sum(q['mission']=='Kepler' for q in obs),k2=sum(q['mission']=='K2' for q in obs),
                 outside=sum(not int(q['total_sectors']) for q in obs),
                 missing_nss=sum(q['no_nss_solution']=='True' for q in obs),
                 new=sum(q['new_source']=='True' for q in obs),
                 status=Counter(q['status'] for q in records))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--limit',type=int)
    cli.add_argument('--workers',type=int,default=4)
    run(**vars(cli.parse_args()))
