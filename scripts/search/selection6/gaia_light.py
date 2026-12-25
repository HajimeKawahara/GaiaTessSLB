"""Read Gaia DR4 FoV photometry for the additional pulse diagnostics.

Check the exact source list and assignment flags before the DataLink
transfers. Preserve the original files as received. Group, compare
and rejoin them by the DR4 source and transit identifiers.
"""
import argparse
from collections import Counter,defaultdict
import csv
from datetime import datetime,timezone
import math
import time
from urllib.parse import urlencode
from unittest.mock import patch

from astropy.time import Time
import numpy as np

from scripts.common.archive import http
from . import CAT,ROOT,OUT,load,dump,sha
from . import flags
from .catalog import write
from .census import source
from .epoch_checks import pin

STORE=OUT/'gaia_light'
AREA=STORE/'bundles'
ENDPOINT='https://gea.esac.esa.int/data-server/data'
QUERY="""SELECT u.source_id,x.non_single_star,x.has_epoch_rv,x.has_epoch_photometry,x.has_epoch_rvs,x.has_rvs
FROM tap_upload.sel AS u JOIN gaiadr4.all_source_flags AS x ON u.source_id=x.source_id"""
TABLES=('dispositions.csv','faint/dispositions.csv','edge/dispositions.csv','repeat_support.csv',
        'alternative_summary.csv','direct_clocks.csv','lia_follow.csv','direct_null.csv.gz')
FIRST=('193869596','382302753','63082902','440909981','398879802','255546835','408388950','332914134',
       '52869343','382044802','272090787','274625582','232617745','425703690','47641816',
       '353782850','7415956','337181672','306783828','176040805')
BANDS=('g','bp','rp')


def roster(pins):
    own=defaultdict(set)
    for name in TABLES:
        for r in source(CAT/name,pins):
            own[r['source_id']].add(name)
    targets=[dict(q,tables=' '.join(sorted(own[q['source_id']]))) for q in source(CAT/'census.csv.gz',pins)
             if q['source_id'] in own]
    assert len(targets)==len(own)
    def order(q):
        tic=q['tic_id']
        return (FIRST.index(tic) if tic in FIRST else len(FIRST),
                q['no_nss_solution']!='True',q['no_astro_two_body']!='True',int(q['source_id']))
    return sorted(targets,key=order)


def requested(pins,fetch=False):
    data=roster(pins)
    if fetch:
        AREA.mkdir(exist_ok=True,parents=True)
    f=STORE/'flags.csv'
    if not f.exists() and not fetch:
        raise FileNotFoundError(f)
    with patch.multiple(flags,QUERY=QUERY,FOLDER=STORE):
        rows=flags.collect(('flags',[s['source_id'] for s in data]))
    pin(pins,f)
    pin(pins,f.with_suffix('.json'))
    all_flags={r['source_id']:r for r in rows}
    out=[]
    for q in data:
        v=all_flags[q['source_id']]
        assert q['non_single_star']==v['non_single_star']
        assert v['has_epoch_rv'].lower()==q['epoch_rv_flag'].lower()
        assert v['has_epoch_photometry'].lower() in ('true','false')
        out.append(dict(q,**{k:v[k] for k in ('has_epoch_photometry','has_epoch_rvs','has_rvs')}))
    return out


def inspect():
    stars=requested({},True)
    print('Stars',len(stars),Counter((q['has_epoch_photometry'],q['has_epoch_rvs']) for q in stars))
    for r in stars:
        if r['tic_id'] in FIRST:
            print(r['tic_id'],r['source_id'],r['has_epoch_photometry'],r['has_epoch_rvs'],r['has_rvs'])


def input_table(path,ids):
    with path.open(newline='') as f:
        rows=list(csv.DictReader(f))
    assert rows and {r['source_id'] for r in rows}==set(ids)
    assert len(rows)==len({(r['source_id'],r['transit_id']) for r in rows})
    assert all(None not in r and None not in r.values() for r in rows)
    assert all(b+'_'+k in rows[0] for b in BANDS for k in ['obs_time','flux','flux_error'])
    assert all(str(int(r['transit_id']))==r['transit_id'] for r in rows)
    return rows


def parameters(ids):
    assert len(set(ids))==len(ids) and 0<len(ids)<=24
    assert all(str(int(sid))==sid for sid in ids)
    return dict(ID=','.join(ids),RELEASE='Gaia DR4',RETRIEVAL_TYPE='EPOCH_PHOTOMETRY',
                LINKING_PARAMETER='SOURCE_ID',FORMAT='CSV',DATA_STRUCTURE='DATAMODEL_GAIA')


def bundles(pins):
    seen=set()
    for file in sorted(AREA.glob('*_photometry.request.json')):
        r=load(file)
        if not r.get('complete'):
            continue
        ids=r['parameters']['ID'].split(',')
        assert r['parameters']==parameters(ids)
        assert r['response']['curl_exit']==0 and r['response']['http_status']=='200'
        assert r['method'] in ('POST','GET')
        assert seen.isdisjoint(ids)
        seen.update(ids)
        p=ROOT/r['path']
        assert p.resolve().is_relative_to(AREA) and p.with_suffix('.request.json')==file
        pin(pins,file)
        pin(pins,p,r['sha256'])
        data=input_table(p,ids)
        assert r['rows']==len(data)
        for sid in ids:
            yield sid,[v for v in data if v['source_id']==sid],p.name


def download(ids,verb):
    form=parameters(ids)
    stamp=datetime.now(timezone.utc)
    p=AREA/(stamp.strftime('%Y%m%dT%H%M%S%f')+'_photometry.csv')
    if verb=='GET':
        flag=http(ENDPOINT+'?'+urlencode(form),p,max_time=810)
    else:
        flag=http(ENDPOINT,p,form=form,max_time=810)
    receipt=dict(parameters=form,method=verb,time_utc=stamp.isoformat(),response=flag,complete=False,
                 duration_s=(datetime.now(timezone.utc)-stamp).total_seconds())
    if flag['http_status']=='200' and flag['curl_exit']==0:
        try:
            data=input_table(p,ids)
        except (OSError,UnicodeError,KeyError,AssertionError,csv.Error,ValueError) as err:
            receipt['error']=repr(err)
        else:
            receipt.update(complete=True,rows=len(data),sha256=sha(p),path=str(p.relative_to(ROOT)))
    dump(p.with_suffix('.request.json'),receipt)
    print(stamp.isoformat(),len(ids),verb,flag['http_status'],flag['curl_exit'],
          receipt.get('rows'),round(receipt['duration_s'],1),receipt.get('error',''),flush=True)
    return receipt['complete']


def acquire(fetch,limit,size,passes):
    assert 1<=size<=24
    data=requested({},fetch)
    ids=[r['source_id'] for r in data if r['has_epoch_photometry'].lower()=='true']
    done={sid for sid,_,_ in bundles({})}
    assert done<=set(ids)
    pending=[sid for sid in ids if sid not in done]
    print('Gaia DR4 epochs',len(ids),'ready',len(done),'remaining',len(pending),flush=True)
    if not fetch:
        return
    if limit:
        pending=pending[:limit]
    for i in range(passes):
        errors=0
        retry=[]
        for j in range(0,len(pending),size):
            group=pending[j:j+size]
            ok=download(group,'POST' if i%2==0 else 'GET')
            if ok:
                errors=0
                done.update(group)
            else:
                errors+=1
                retry.extend(group)
            print('Processed',len(done),len(ids),flush=True)
            if errors>=3:
                retry.extend(pending[j+size:])
                break
            time.sleep(12.)
        pending=retry
        if not pending:
            return
        if i+1<passes:
            size=max(1,size//2)
            time.sleep(120.+i*60.)
    raise RuntimeError(('remaining after retries',len(pending)))


def btjd(tcb):
    # TCB BJD relative to 2010-01-01. Keep two-part JD through conversion.
    t=Time(2455197.5,np.asarray(tcb,float),scale='tcb',format='jd').tdb
    return (t.jd1-2457000.)+t.jd2


def flag_array(value,n):
    core=value.strip().strip('()[]')
    flags=[int(x.strip()) if x.strip() else None for x in core.split(',')] if core else [None]*n
    assert len(flags)==n
    return flags


def samples(sid,tic,rows):
    """One entry per transit and available band. Retain flagged points.

    DR4 phot_ccd_proc_flags is ordered SM, AF1..9, BP, RP. Avoid cuts on
    Bit 7 (removed from the source mean as outlier). Report it separately.
    """
    tmp=[]
    for q in rows:
        f=flag_array(q['phot_ccd_proc_flags'],12)
        xp=flag_array(q['xp_ccd_info_flags'],2)
        for j,b in enumerate(BANDS):
            fields=[q[b+'_'+k] for k in ('obs_time','flux','flux_error')]
            t,y,e=(float(x or 'nan') for x in fields)
            if not all(map(math.isfinite,(t,y,e))) or e<=0:
                continue
            if b=='g':
                n=int(q['g_n_obs'])
                assert 1<=n<=9
                flags=[v for v in f[1:10] if v is not None]
                extra=0
            else:
                n=1
                flags=[] if f[9+j] is None else [f[9+j]]
                extra=xp[j-1]
            mask=0
            for v in flags:
                mask|=(v&0xffff)
            full=(n>=5 or b!='g') and mask&256==0 and mask&8192==0 and extra in (None,0)
            strict=full and len(flags)==(9 if b=='g' else 1) and (
                sum((v&0x17b)==0 for v in flags)>=min(n,5)) and extra==0
            tmp.append(dict(source_id=sid,tic_id=tic,transit_id=q['transit_id'],band=b,
                     tcb_time=t,flux=y,flux_error=e,n_ccd=n,ccd_flags_or=mask,xp_flags=extra,
                     source_outlier=bool(mask&128),use=full,strict=strict,
                     proc_flags=q['transit_proc_flags'],acq_flags=q['transit_acq_flags']))
    for r,t in zip(tmp,btjd([r['tcb_time'] for r in tmp]),strict=True):
        r['btjd']=float(t)
    return sorted(tmp,key=lambda r:r['btjd'])


def clocks(pins):
    """De-duplicate the same P, t0 and width. Keep every table's key as a link."""
    events=defaultdict(dict)
    links=defaultdict(list)
    for name in TABLES:
        for q in source(CAT/name,pins):
            sid=q['source_id']
            if name=='direct_null.csv.gz':
                p,c,w=map(float,[q['period'],q['center'],q['width']])
                key=q['subset']
                kind='stack'
                side=-1 if key.startswith('negative') else 1
            else:
                p,c,w=map(float,[q['period_days'],q['center_btjd'],q.get('duration_days') or q['fit_duration_days']])
                key=q.get('test_id') or q['event_id']
                kind=q.get('kind') or ('lia' if name=='lia_follow.csv' else 'coherent')
                side=-1 if q.get('sign')=='fall' else 1
            assert c>0. and p>4*w>0.
            k=(p,c,w)
            if k not in events[sid]:
                ref=sid+'.'+str(len(events[sid])+1)
                events[sid][k]=dict(source_id=sid,clock=ref,tic_id=q['tic_id'],period_days=p,center_btjd=c,width_days=w)
            clock=events[sid][k]
            assert clock['tic_id']==q['tic_id']
            links[sid].append(dict(source_id=sid,tic_id=q['tic_id'],clock=clock['clock'],
                                   origin=name,key=key,kind=kind,sign=side))
    assert sum(map(len,links.values()))==len({(v['origin'],v['source_id'],v['key'])
                                               for ls in links.values() for v in ls})
    return events,links


def contrast(values,errors,off):
    """Use median reference outside the pulse, with an error floor from its scatter."""
    y=values[off]
    level=np.median(y)
    if len(y)<10 or level<=0:
        return
    rms=1.482602218505602*np.median(abs(y-level))
    scale=1.e6/level
    sigma=np.maximum(errors,rms)*scale
    return dict(off=len(y),level=level,mad_ppm=rms*scale,
                base_error_ppm=1.2533141373155*np.median(sigma[off])/math.sqrt(len(y))), (values-level)*scale,sigma


def measure(event,b,samples,mask):
    center,period,width=[event[k] for k in ('center_btjd','period_days','width_days')]
    keep=[r for r in samples if r['band']==b and r[mask]]
    t,y,s=[np.array([r[k] for r in keep],float) for k in ('btjd','flux','flux_error')]
    cycle=np.rint((t-center)/period).astype(int)
    delta=t-(center+period*cycle)
    inside=np.abs(delta)<width/2
    off=abs(delta)>width
    joined=dict(event,band=b,mask=mask,usable=len(t),inside=int(inside.sum()),visits=len(set(cycle[inside])),
                nearest_days=min(abs(delta),default=None),off=int(off.sum()))
    result=contrast(y,s,off) if off.sum()>=10 else None
    windows=[]
    if result is not None:
        info,ppm,sigma=result
        joined.update(info)
    for i in np.flatnonzero(abs(delta)<=width):
        q=keep[i]
        m=dict(source_id=q['source_id'],tic_id=q['tic_id'],clock=event['clock'],band=b,mask=mask,
               transit_id=q['transit_id'],btjd=t[i],cycle=cycle[i],offset_days=delta[i],
               inside=inside[i],source_outlier=q['source_outlier'])
        if result is not None:
            m.update(ppm=ppm[i],error_ppm=sigma[i],formal_ppm=s[i]*1.e6/info['level'])
        windows.append(m)
    if result is not None and inside.any():
        weight=1./sigma[inside]**2
        avg=np.average(ppm[inside],weights=weight)
        err=math.hypot(1./math.sqrt(weight.sum()),joined['base_error_ppm'])
        joined.update(ppm=avg,error_ppm=err,snr=avg/err,positive=int((ppm[inside]>0).sum()))
        if joined['visits']>=2:
            # Remove a whole visit, not just one Gaia transit.
            loo=[]
            for j in sorted(set(cycle[inside])):
                sel=inside&(cycle!=j)
                wt=1./sigma[sel]**2
                mu=np.average(ppm[sel],weights=wt)
                loo.append(mu/math.hypot(1./math.sqrt(wt.sum()),joined['base_error_ppm']))
            joined.update(min_loo_snr=min(loo),max_loo_snr=max(loo))
    return joined,windows


def run(smoke,preview):
    from scripts.search.selection3_review import clean
    assert not preview or smoke
    pins={}
    targets=requested(pins)
    ev,links=clocks(pins)
    ids={r['source_id'] for r in targets if r['has_epoch_photometry'].lower()=='true'}
    assert ev.keys()=={r['source_id'] for r in targets}
    data={sid:(sample,bundle) for sid,sample,bundle in bundles(pins)}
    assert data.keys()<=ids and (preview or data.keys()==ids)
    print('Stars',len(targets),'downloaded',len(data),'clocks',sum(map(len,ev.values())),flush=True)
    dest=OUT/('smoke/gaia_light' if smoke else 'gaia_light')
    dest.mkdir(exist_ok=True,parents=True)
    groups=defaultdict(list)
    for i,q in enumerate(targets,1):
        sid,tic=q['source_id'],q['tic_id']
        if sid not in data and sid in ids:
            continue
        raw,bundle=data.get(sid,([],''))
        pts=samples(sid,tic,raw)
        record={k:q[k] for k in ('source_id','tic_id','new_source','no_nss_solution','has_epoch_photometry',
                                  'has_epoch_rvs','has_rvs','tables')}
        record.update(bundle=bundle,transits=len(raw),clocks=len(ev[sid]),links=len(links[sid]))
        for b in BANDS:
            for key in ['use','strict']:
                record[b+'_'+key]=sum(r['band']==b and r[key] for r in pts)
        groups['targets'].append(record)
        groups['links']+=links[sid]
        groups['samples']+=pts
        for event in ev[sid].values():
            for b in BANDS:
                for key in ['use','strict']:
                    row,win=measure(event,b,pts,key)
                    groups['tests'].append(row)
                    groups['windows']+=win
        if i%100==0:
            print(i,len(groups['samples']),len(groups['windows']),flush=True)
    assert len(groups['targets'])>0
    stats={name:len(data) for name,data in groups.items()}
    stats.update(transits=sum(q['transits'] for q in groups['targets']),
                 covered=Counter(q['band'] for q in groups['tests'] if q['mask']=='use' and q['inside']),
                 repeats=Counter(q['band'] for q in groups['tests'] if q['mask']=='use' and q['visits']>=2))
    files={}
    for name,rows in groups.items():
        path=(dest if smoke else CAT)/('gaia_light_'+name+'.csv.gz')
        write(path,clean(rows))
        files[path.name]=sha(path)
    dump(dest/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    group.add_argument('--fetch',action='store_true')
    group.add_argument('--remaining',action='store_true')
    group.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    cli.add_argument('--size',type=int,default=12)
    cli.add_argument('--limit',type=int)
    cli.add_argument('--passes',type=int,default=4)
    args=cli.parse_args()
    if args.fetch or args.remaining:
        acquire(args.fetch,args.limit,args.size,args.passes)
    else:
        run(args.smoke,args.preview)
