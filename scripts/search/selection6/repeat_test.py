"""Sensitivity of fixed-time pulse measurements to archive processing and timing.

Never combine different reductions of the same photons. The relaxed
quality and unmasked image checks are diagnostics only. The secondary box
uses the opposite conjunction of the Gaia solution constrained by the
photometric ephemeris, not a refit to any negative photometric events.
"""
import argparse
from collections import Counter,defaultdict

import numpy as np
from astropy.io import fits

from scripts.pixels.tic52869343 import contrast,mad
from scripts.search.selection3_review import clean,write_table
from . import OUT,ROOT,load,dump,sha
from .roster import BATCHES,records
from .rv import fore,wrap
from .prf import calibrate


def reductions(row):
    k=row['provenance']
    s=int(row['sector'])
    file=ROOT/row['path']
    assert sha(file)==row['sha256']
    with fits.open(file) as h:
        d=h[1].data
        time=d['TIME'].astype(float)
        assert np.nanmin(time)>1000 and np.nanmax(time)<6000
        dt=h[1].header.get('TIMEDEL') or np.nanmedian(np.diff(time))
        if k in ('TESS-SPOC','SPOC'):
            variants={'PDC':'PDCSAP_FLUX','SAP':'SAP_FLUX'}
        elif k=='QLP':
            variants={'SAP':'SAP_FLUX','corrected':('SYS_RM_FLUX' if 'SYS_RM_FLUX' in d.columns.names
                                                     else 'KSPSAP_FLUX')}
        else:
            assert k=='TARS'
            variants={'flux':'FLUX'}
        quality=d['QUALITY'].astype('i8') if 'QUALITY' in d.columns.names else np.zeros(len(d),'i8')
        for name,col in variants.items():
            y=d[col].astype(float)
            valid=np.isfinite(time)&np.isfinite(y)&(y>0)
            for allow in ([0,32768|4096] if k in ('TESS-SPOC','SPOC') else [0]):
                use=valid & ((quality & ~allow)==0)
                if use.sum()<50:
                    continue
                label=k+'_'+name+('_relax' if allow else '')
                f=(y[use]/np.median(y[use])-1)*1.e6
                assert np.all(np.diff(time[use])>0)
                yield (s,label,time[use],f,dt,quality[use])


def images(dest,record):
    sid=record['source_id']
    rows=sorted(records(dest/'field.csv'),key=lambda row:row['source_id']!=sid)
    assert rows[0]['source_id']==sid and sha(dest/'field.csv')==record['field']
    for meta in record['calibrations']:
        s=meta['sector']
        a=calibrate(dest/f's{s:04d}.json',rows,record['center'],record['period'],record['width'])
        assert a.cal['inputs']==meta['inputs']
        yield (s,'PRF_mask',a.t,a.lcs['prf'],a.cad,np.zeros(len(a.t),int))
        t,y=a.raw
        unmasked=(y-a.ref)@a.op['prf'][0]*a.units
        yield (s,'PRF_q0',t,unmasked,a.cad,np.zeros(len(t),int))


def ephemerides(record,gaia):
    c,p,w=[record[k] for k in ('center','period','width')]
    yield ('pulse',c,p,w,False)
    exact=gaia['valid']['fits']['exact']
    free=gaia['valid']['fits']['free']
    width=exact['duration_days'] or w
    yield ('predicted',free['t0_btjd'],free['theta'][0],width,False)
    pe,_,e,omega,tp,_=exact['theta']
    delay=(fore(pe,e,omega+np.pi)-fore(pe,e,omega))%pe
    yield ('opposite',exact['t0_btjd']+delay,pe,width,True)


def fixed(series,plans):
    s,product,t,y,cad,quality=series
    for label,epoch,p,width,box in plans:
        half=min(.39*p,max(.75,2.5*width))
        events=[]
        for n in np.unique(np.rint((t-epoch)/p).astype(int)):
            c=epoch+n*p
            m,counts=contrast(t,c,cad,width,half,2,box)
            if counts['core']<1:
                continue
            event=dict(sector=s,product=product,epoch=label,cycle=n,btjd=c,
                       width=width,passed=m is not None,**counts,
                       quality_extra=int(np.sum((abs(t-c)<width/2)&(quality!=0))))
            if m is not None:
                event.update(height=m.w@y[m.sl],norm=m.norm)
            events.append(event)
        if not events:
            continue
        scatter=[]
        # Estimate empirical errors from on-sector, out-of-conjunction windows.
        for c in np.arange(t[0],t[-1],max(.04,width/5)):
            if any(abs(wrap(c-c0,p0))<half+w0/2 for _,c0,p0,w0,_ in plans):
                continue
            m,_=contrast(t,c,cad,width,half,2,box)
            if m is not None:
                scatter.append(m.w@y[m.sl]/m.norm)
        sigma=mad(np.array(scatter)) if len(scatter)>=25 else None
        for e in events:
            e['controls']=len(scatter)
            if e['passed'] and sigma and sigma>0:
                e['error']=e['norm']*sigma
                e['snr']=e['height']/e['error']
            else:
                e.update(passed=False)
            yield e


def combine(rows):
    best={}
    for r in rows:
        if not r['passed']:
            continue
        k=r['cycle']
        if k not in best or r['error']<best[k]['error']:
            best[k]=r
    if not best:
        return dict(n=0)
    data=sorted(best.values(),key=lambda r:r['btjd'])
    h,e=np.array([[r['height'],r['error']] for r in data]).T
    def est(f,d):
        amp=np.average(f,weights=d**-2)
        err=np.sum(d**-2)**-.5
        return amp,err
    a,b=est(h,e)
    sign=-1 if data[0]['epoch']=='opposite' else 1
    most=np.argmax(sign*h/e)
    use=np.arange(len(h))!=most
    rec=dict(n=len(h),positive=sum(h>0),height=a,error=b,snr=a/b,
             chi2=np.sum(((h-a)/e)**2),dropped_sector=data[most]['sector'],
             sectors=' '.join(str(r['sector']) for r in data))
    if use.any():
        x,y=est(h[use],e[use])
        rec.update(omit_amp=x,omit_snr=x/y)
    return rec


def run(sid,base,folder='variants'):
    dest=base/'variants'/sid
    products=dest/'products.csv'
    assert sha(products)==load(dest/'receipt.json')['sha256']
    key=sid+'_periodic'
    record=load(base/'prf'/key/'result.json')
    gaia=load(base/'gaia_checks'/(key+'.json'))
    plans=list(ephemerides(record,gaia))
    rows=[]
    for product in records(products):
        for series in reductions(product):
            rows.extend(fixed(series,plans))
    for series in images(base/'imaging'/sid,record):
        rows.extend(fixed(series,plans))
    obs=defaultdict(list)
    for r in rows:
        obs[r['epoch'],r['product']].append(r)
    summary=[]
    for (k,label),group in sorted(obs.items()):
        stats=combine(group)
        rec=dict(epoch=k,product=label,**stats)
        summary.append(rec)
        if k=='pulse' and stats['n'] and not label.endswith('relax'):
            print(record['tic_id'],label,stats['n'],stats['positive'],round(stats['height'],2),
                  round(stats['error'],2),round(stats['snr'],2),flush=True)
    output=base/folder/sid
    output.mkdir(exist_ok=True,parents=True)
    write_table(output/'cycles.csv',clean(rows))
    write_table(output/'stack.csv',clean(summary))
    dump(output/'summary.json',clean(dict(sid=sid,tic=record['tic_id'],
                          ephemerides=plans,products=Counter(r['provenance'] for r in records(products)),
                          stacks=summary)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources',nargs='+')
    cli.add_argument('--batch',default='primary',choices=list(BATCHES))
    cli.add_argument('--smoke',action='store_true')
    args=cli.parse_args()
    for source in args.sources:
        run(source,BATCHES[args.batch],'smoke/variants' if args.smoke else 'variants')
