"""Independent phase and grouping checks for DR4 G at archived clocks."""
from collections import defaultdict
from math import sqrt
from statistics import median
import numpy as np

from . import OUT,CAT
from .rechecks import by_columns
from .validate import rows,yes,close


def group(samples,mask):
    clusters=[]
    for q in sorted(samples):
        if mask!='use' and not q[3]:
            continue
        if mask=='late' and q[0]<0.:
            continue
        if not clusters or q[0]-clusters[-1][0][0]>1./1440.:
            clusters.append([])
        clusters[-1].append(q)
    result=[]
    for c in clusters:
        result.append((*[median(x[i] for x in c) for i in range(3)],' '.join(r[4] for r in c)))
    return result,sum(map(len,clusters))


def score(x):
    s=sum(x)
    return min(s/sqrt(len(x)),(s-max(x))*sqrt(2./(len(x)-1)))


def cells(q,arr,mode):
    """Integrate conditional phase by enumerating only covered circular arcs."""
    c,p,w=map(float,[q['center_btjd'],q['period_days'],q['width_days']])
    direction=-1 if mode=='dip' else 1
    width=w/(2.*p)
    edges={0.,1.}
    records=[]
    for t,_,_,z,_ in arr:
        y=(t-c)/p
        records.append((y,direction*z))
        edges.update(((y-width)%1.,(y+width)%1.))
    assert len(edges)-1==int(q['cells'])
    limits=sorted(edges)
    ref=float(q[mode+'_score'])
    span=ge=long=high=0.
    for a,b in zip(limits[:-1],limits[1:],strict=True):
        mid=(a+b)*.5
        cycles=defaultdict(list)
        for y,z in records:
            j=round(y-mid)
            if abs(y-mid-j)<width:
                cycles[j].append(z)
        if len(cycles)<2:
            continue
        v=score([sum(ls)/len(ls) for ls in cycles.values()])
        span+=b-a
        if v>=ref-1.e-10:
            ge+=b-a
        if len(cycles)>=int(q['visits']):
            long+=b-a
            if v>=ref-1.e-10:
                high+=b-a
    close(span,q['repeat_fraction'])
    close(ge/span,q[mode+'_tail'])
    if long:
        close(high/long,q[mode+'_matched_tail'])


def review(preview=False):
    def where(stage):
        if preview and stage not in ('gaia_light','gaia_windows'):
            return OUT/'smoke'/stage
        return CAT
    root=where('gaia_phase')
    path=(OUT/'smoke' if preview else OUT)/'gaia_phase'
    peaks=by_columns(root/'gaia_phase_stars.csv.gz','source_id mask kind')
    tests=by_columns(root/'gaia_phase_clocks.csv.gz','phase_id mask')
    points=by_columns(root/'gaia_phase_visits.csv.gz','phase_id mask transit_ids')
    links=by_columns(root/'gaia_phase_links.csv.gz','prefix origin source_id key')
    extreme=by_columns(root/'gaia_phase_extremes.csv.gz','group mask kind')
    modes=defaultdict(set)
    lookup={}
    n=0
    for prefix,stage in (('gaia_light','gaia_light'),('gaia_extra','gaia_windows'),
                         ('pulse_light','pulse_light'),('coverage','coverage_windows')):
        original={r['clock']:r for r in rows(where(stage)/(prefix+'_tests.csv.gz'))
                  if r['band']=='g' and r['mask']=='use'}
        for r in rows(where(stage)/(prefix+'_links.csv.gz')):
            a=links[prefix,r['origin'],r['source_id'],r['key']]
            k=a['phase_id']
            assert a['clock']==r['clock']
            u=original[a['clock']]
            kind={'':'projection','1':'rise','-1':'dip'}[r['sign']]
            assert kind==a['kind']
            modes[k].add(kind)
            t=tuple(float(u[key]) for key in ('period_days','center_btjd','width_days'))
            assert lookup.setdefault((r['source_id'],t),k)==k
            n+=1
    assert len(lookup)==len(modes)==len(tests)//3 and n==len(links)
    sources={s for s,_ in lookup}
    flux=defaultdict(list)
    for name in ('gaia_light','extra_light','coverage_light'):
        for r in rows(where(name)/(name+'_samples.csv.gz')):
            if r['band']=='g' and r['source_id'] in sources and yes(r['use']):
                # Original and supplemental archives may share all samples.
                flux[r['source_id']].append((float(r['btjd']),float(r['flux']),float(r['flux_error']),
                                                yes(r['strict']),r['transit_id']))
    special={(a['phase_id'],mask,kind) for (_,mask,kind),a in extreme.items() if a['phase_id']}
    arrays={}
    copies={}
    references={}
    checked=0
    matched=0
    repeated=0
    members=defaultdict(list)
    for (s,t),phase_id in lookup.items():
        p,c,w=t
        for mask in ('use','strict','late'):
            q=tests[phase_id,mask]
            assert q['source_id']==s and q['mask']==mask and set(q['kinds'].split())==modes[phase_id]
            for key,x in zip(('period_days','center_btjd','width_days'),t,strict=True):
                close(q[key],x)
            if (s,mask) not in arrays:
                samples,total=group(set(flux[s]),mask)
                arr=[]
                if len(samples)>=10 and median(a[1] for a in samples)>0:
                    base=median(a[1] for a in samples)
                    mad=1.482602218505602*median(abs(a[1]-base) for a in samples)
                    references[s,mask]=base,mad
                    for when,y,err,ids in samples:
                        err=max(err,mad)
                        z=max(-7.,min(7.,(y-base)/err))
                        arr.append((when,(y-base)*1.e6/base,err*1.e6/base,z,ids))
                arrays[s,mask]=arr
                copies[s,mask]=(total,len(samples))
            arr=arrays[s,mask]
            num,left=copies[s,mask]
            assert yes(q['usable'])==bool(arr)
            assert num==int(q['raw_count']) and left==int(q['unique']) and num-left==int(q['combined'])
            if arr:
                ref,mad=references[s,mask]
                close(q['baseline'],ref)
                close(q['scatter'],mad*1.e6/ref)
            seen=defaultdict(list)
            for when,delta,err,z,ids in arr:
                j=round((when-c)/p)
                d=when-(c+j*p)
                if abs(d)>=w/2.:
                    continue
                v=points[phase_id,mask,ids]
                assert v['source_id']==s and int(v['cycle'])==j
                for key,x in [('offset_days',d),('btjd',when),('ppm',delta),('error_ppm',err),('clipped_z',z)]:
                    close(v[key],x)
                seen[j].append((delta,z))
                matched+=1
            assert len(seen)==int(q['visits']) and sum(map(len,seen.values()))==int(q['inside'])
            if seen:
                u=[sum(x for x,z in case)/len(case) for case in seen.values()]
                close(sum(u)/len(u),q['mean_ppm'])
                assert sum(x>0 for x in u)==int(q['positive'])
            if mask=='strict' and len(seen)>=2:
                repeated+=1
            for kind in modes[phase_id]:
                members[s,mask,kind].append(q)
                if len(seen)<2:
                    assert not q[kind+'_score']
                    continue
                direction=-1 if kind=='dip' else 1
                x=[direction*sum(z for y,z in case)/len(case) for case in seen.values()]
                close(score(x),q[kind+'_score'])
                assert 0.<=float(q[kind+'_tail'])<=1.0000000001
                if (phase_id,mask,kind) in special:
                    cells(q,arr,kind)
                    checked+=1
    assert checked==len(special) and matched==len(points)
    assert peaks.keys()==members.keys()
    for k,block in members.items():
        r=peaks[k]
        assert len(block)==int(r['clocks'])
        usable=[q for q in block if int(q['visits'])>=2]
        assert len(usable)==int(r['eligible'])
        if usable:
            j=k[2]+'_score'
            best=max(usable,key=lambda q:float(q[j]))
            close(best[j],r['score'])
            assert r['phase_id']==best['phase_id']
            close(r['tail'],(1+int(r['ge']))/(1+int(r['trials'])))
            close(r['supported_tail'],(1+int(r['ge']))/(1+int(r['supported'])))
        else:
            assert not r['score']
    with np.load(path/'maxima.npz') as bank:
        assert len(bank.files)==len(extreme)
        for (g,mask,kind),q in extreme.items():
            ref=bank['.'.join((g,mask,kind))]
            n=int(q['trials'])
            assert (n==4095 or preview) and len(ref)==n+1 and np.all(np.isfinite(ref))
            subset=[r for r in peaks.values() if g in r['groups'].split()
                    and (r['mask'],r['kind'])==(mask,kind)]
            assert len(subset)==int(q['stars'])
            assert sum(int(v['clocks']) for v in subset)==int(q['tests'])
            a=[r for r in subset if r['score']]
            assert len(a)==int(q['eligible_stars'])
            assert sum(int(v['eligible']) for v in a)==int(q['eligible_tests'])
            if a:
                top=max(a,key=lambda x:float(x['score']))
                close(top['score'],ref[0])
                close(q['score'],ref[0])
                assert q['phase_id']==top['phase_id']
                close(q['tail'],top[g+'_tail'])
            for v in a:
                hits=(ref[1:]>=float(v['score'])-1.e-10).sum()
                assert hits==int(v[g+'_ge'])
                close((1+hits)/(1+n),v[g+'_tail'])
    return dict(stars=len(sources),clocks=len(lookup),trials=n,strict_repeats=repeated,
                links=len(links),tests=len(tests),visits=matched,groups=len(extreme),checked=checked,
                merged=sum(a-b for (s,k),(a,b) in copies.items() if k=='strict'))
