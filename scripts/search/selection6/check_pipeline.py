"""Recount the alternative archive reductions and the per-channel stacks."""
from collections import Counter,defaultdict
from pathlib import Path
import math

import numpy as np
from astropy.io import fits

from . import ROOT,OUT,CAT,sha,load
from .epoch_checks import ASTEROID
from .validate import rows,table,yes,close,REFERENCE


def stage(preview,label):
    return OUT/'smoke'/('pipeline_'+label) if preview else CAT


def products(preview=False):
    root=stage(preview,'data')
    stars=table(root/'pipeline_candidates.csv','tic_id')
    files=table(root/'pipeline_products.csv','filename')
    assert set(REFERENCE)=={k for k,r in stars.items() if r['selection']=='reference'}
    assert len(stars)==16 and all(r['selection']!='forecast' or yes(r['no_nss_solution']) for r in stars.values())
    for r in rows(CAT/'census.csv.gz'):
        if r['tic_id'] in stars and stars[r['tic_id']]['source_id']==r['source_id']:
            stars[r['tic_id']].update(ra=float(r['ra']),dec=float(r['dec']))
    counts=Counter()
    providers=set()
    samples=0
    for key,r in files.items():
        path=ROOT/r['path']
        t=r['tic_id']
        star=stars[t]
        assert r['source_id']==star['source_id']
        assert path.name==key==Path(r['uri']).name and sha(path)==r['sha256']
        with fits.open(path) as f:
            head=f[0].header
            assert int(head['SECTOR'])==int(r['sector'])
            assert str(head.get('TICID',head.get('TIC_ID')))==t or star['source_id']==r['gaia_header']
            ra=math.radians(head.get('RA_OBJ',head.get('RA_TARG')))
            dec=math.radians(head.get('DEC_OBJ',head.get('DEC_TARG')))
            u=math.radians(star['ra'])
            v=math.radians(star['dec'])
            h=math.sin((dec-v)/2)**2+math.cos(dec)*math.cos(v)*math.sin((ra-u)/2)**2
            sep=7200.*math.degrees(math.asin(math.sqrt(h)))
            assert abs(sep-float(r['offset_arcsec']))<.002 and sep<15.
            col='TMID_BJD' if r['provenance']=='T16' else 'TIME'
            times=f[1].data[col]
            assert col==r['time'] and len(times)==int(r['samples'])
            close(r['first'],np.nanmin(times))
            close(r['last'],np.nanmax(times))
            samples+=len(times)
        counts[t]+=1
        providers.add(r['provenance'])
    assert all(counts[t]==int(star['chosen'])<=int(star['archive']) for t,star in stars.items())
    assert len(providers)==8 and len(counts)==14
    return dict(stars=len(stars),available=len(counts),products=len(files),cadences=samples,providers=len(providers))


def weighted(q,group):
    measured=[v for v in group if v['status']=='measured']
    assert int(q['measured'])==len(measured)==len({v['cycle'] for v in measured})
    assert q['cycles'].split()==[v['cycle'] for v in measured]
    assert q['observed'].split()==[v['sector'] for v in measured]
    if not measured:
        assert not q['ppm'] and not q['error'] and not q['z']
        return
    x=np.array([float(r['ppm']) for r in measured])
    e=np.array([float(r['error']) for r in measured])
    z=x/e
    h=sum(x/e**2)/sum(1/e**2)
    err=1/math.sqrt(sum(1/e**2))
    for k,v in [('ppm',h),('error',err),('z',h/err),('peak',max(z)),('chi2',sum(((x-h)/e)**2))]:
        close(q[k],v)
    s=np.array([r['sector'] for r in measured])
    assert int(q['positive'])==sum(x>0.) and q['best']==s[np.argmax(z)]
    ix=sorted(range(len(x)),key=lambda i:-z[i])
    for k,v in [('drop1',ix[1:]),('drop2',ix[2:]),('away',np.where(s!=q['best'])[0])]:
        if len(v):
            close(q[k],sum(x[v]/e[v]**2)/math.sqrt(sum(1/e[v]**2)))
        else:
            assert not q[k]


def results(preview=False,raw_preview=False):
    root=stage(preview,'photometry')
    products=table(stage(raw_preview,'data')/'pipeline_products.csv','filename')
    plan=table(root/'pipeline_timing.csv.gz','tic_id')
    assert set(plan)==set(table(stage(raw_preview,'data')/'pipeline_candidates.csv','tic_id'))
    for r in rows(CAT/'controls.csv'):
        q=plan[r['tic_id']]
        for k in ('center_btjd','period_days','duration_days'):
            close(q[k],r[k])
        close(q['impact'],.5)
    summary={}
    for q in rows(root/'pipeline_summary.csv.gz'):
        k=q['tic_id'],q['product']
        assert k not in summary
        summary[k]=q
        assert all(q[n]==v for n,v in plan[k[0]].items())
    flats={}
    counts=Counter()
    channels=Counter()
    asteroid=float(load(ASTEROID)['center_btjd'])
    for q in rows(root/'pipeline_series.csv.gz'):
        k=q['tic_id'],q['product']
        pair=k,q['sector']
        assert pair not in flats and k in summary
        flats[pair]=q
        counts[k]+=1
        raw=products[q['filename']]
        channels[q['filename']]+=1
        assert all(raw[n]==q[n] for n in ['tic_id','source_id','sector','provenance'])
        assert int(q['raw'])==int(raw['samples'])>=int(q['quality'])>=int(q['used'])+int(q['masked'])
        assert q['column'] in raw['columns'].split()
        if q['tic_id']=='63082902' and q['sector']=='46':
            with fits.open(ROOT/raw['path']) as f:
                t=f[1].data[raw['time']]
                in_mask=np.isfinite(t)&(np.abs(t-asteroid)<=.35)
                if 'QUALITY' in raw['columns'].split():
                    in_mask&=f[1].data['QUALITY']==0
                assert int(q['masked'])==sum(in_mask)
        else:
            assert int(q['masked'])==0
        if q['status']=='fit':
            assert int(q['samples'])==int(q['used'])
            assert float(q['scatter'])>=1. and int(q['comparison'])>=80
    assert set(channels)==set(products)
    for key,r in products.items():
        assert channels[key]=={'TGLC':4,'TARS':1}.get(r['provenance'],2)
    visits=defaultdict(list)
    seen=Counter()
    useful=set()
    total=0
    for v in rows(root/'pipeline_visits.csv.gz'):
        k=v['tic_id'],v['product']
        pair=k,v['sector']
        q=flats[pair]
        assert q['clock']==v['clock'] and v['source_id']==q['source_id']
        close(v['btjd'],float(q['center_btjd'])+int(v['cycle'])*float(q['period_days']))
        if v['status']=='measured':
            assert .78<=float(v['continuous_coverage'])<=1.22 and q['status']=='fit'
            e=float(v['formal_ppm'])
            close(v['ppm'],float(v['raw_ppm'])-e*float(q['bias']))
            close(v['error'],e*float(q['scatter']))
            close(v['z'],float(v['ppm'])/float(v['error']))
            useful.add(v['tic_id'])
            total+=1
        seen[pair]+=1
        visits[k].append(v)
    assert all(int(r['events'])==seen[p] for p,r in flats.items())
    for k,q in summary.items():
        assert int(q['products'])==counts[k]>0 and int(q['visits'])==len(visits[k])
        weighted(q,visits[k])
    return dict(clocks=len(plan),series=len(flats),products=len(products),groups=len(summary),
                visits=sum(seen.values()),measured=total,stars=len(useful))


def common(preview=False):
    root=stage(preview,'common')
    registered={}
    phases=table(CAT/'pipeline_timing.csv.gz','tic_id')
    for q in rows(root/'pipeline_alignment.csv.gz'):
        key=q['tic_id'],q['sector']
        assert key not in registered and key[0] in (set(REFERENCE)|{'140968070'})
        assert 0<=int(q['common'])<=min(int(q['image']),int(q['archive']))
        assert all(q[n]==v for n,v in phases[key[0]].items())
        if q['status']=='aligned':
            assert int(q['alignment']) in range(-3,4)
            assert float(q['correlation'])>=max(.1,float(q['next_correlation'])+.05)
            p=float(q['period_days'])
            c=float(q['center_btjd'])
            w=.5*(float(q['duration_days'])+float(q['cadence_days']))
            n=math.floor((float(q['last'])+w-c)/p)-math.ceil((float(q['first'])-w-c)/p)+1
            assert int(q['cycles'])==n
        else:
            assert not int(q['common'])
        registered[key]=q
    groups=defaultdict(list)
    same=defaultdict(dict)
    for name in ('overlap','difference'):
        counts=Counter()
        for v in rows(root/('pipeline_'+name+'.csv.gz')):
            key=v['tic_id'],v['sector']
            pair=same[key,v['cycle']]
            q=registered[key]
            assert q['status']=='aligned' and v['method'] not in pair
            close(v['btjd'],float(q['center_btjd'])+int(v['cycle'])*float(q['period_days']))
            if v['status']=='measured':
                close(v['z'],float(v['ppm'])/float(v['error']))
                if name=='difference':
                    a=pair[v['left']]
                    b=pair[v['right']]
                    close(v['scale'],math.hypot(float(a['error']),float(b['error'])))
                    close(v['raw_ppm'],float(a['ppm'])-float(b['ppm']))
                    close(v['ppm'],float(v['raw_ppm'])-float(v['scale'])*float(v['bias']))
                    close(v['error'],float(v['scale'])*float(v['scatter']))
                    assert int(v['comparisons'])>40
                else:
                    assert .78<=float(v['continuous_coverage'])<=1.22
            counts[key]+=1
            pair[v['method']]=v
            groups[key[0],v['method']].append(v)
        assert all(counts[k]==7*int(q['cycles']) for k,q in registered.items())
    assert all(len(v)==14 for v in same.values())
    for q in rows(root/'pipeline_common.csv.gz'):
        g=groups.pop((q['tic_id'],q['method']))
        assert len(g)==int(q['visits'])
        weighted(q,g)
    assert not groups
    stars={t for t,s in registered}
    assert stars==set(REFERENCE)|{'140968070'}
    return dict(stars=len(stars),sectors=len(registered),epochs=len(same),
                aligned=sum(r['status']=='aligned' for r in registered.values()),
                samples=sum(int(q['common']) for q in registered.values()),
                paired=sum(r['image_pc']['status']=='measured' and r['sap']['status']=='measured' for r in same.values()))


def context(preview=False):
    root=OUT/'smoke'/'held_context' if preview else CAT
    tests={(r['test_id'],r['product']):r for r in rows(root/'held_context_tests.csv.gz')}
    clocks=table(CAT/'held_location_clocks.csv.gz','test_id')
    original={(r['test_id'],r['cycle']):r for r in rows(CAT/'held_location_epochs.csv.gz') if r['mode']=='original'}
    products={'projection','separate'}
    assert all((k,p) in tests for k in clocks for p in products) or preview
    inside=defaultdict(int)
    count=Counter()
    used=set()
    bins=0
    for r in rows(root/'held_context_profiles.csv.gz'):
        k=r['test_id'],r['cycle'],r['product']
        prior=original[k[:2]]
        assert prior['sector']==r['sector'] and r['source_id']==prior['source_id']
        j=int(r['index'])
        assert -16<=j<16 and (k,j) not in used and int(r['count'])>0
        used.add((k,j))
        close(r['phase'],.25*(j+.5))
        assert math.isfinite(float(r['ppm']))
        if -2<=j<2:
            inside[k]+=int(r['count'])
        count[k]+=1
        bins+=1
    by_test=defaultdict(list)
    keys=set()
    for v in rows(root/'held_context_visits.csv.gz'):
        k=v['test_id'],v['cycle'],v['product']
        assert k not in keys and k[2] in products
        keys.add(k)
        prior=original[k[:2]]
        q=clocks[k[0]]
        assert all(prior[h]==v[h] for h in ('source_id','tic_id','sign','sector'))
        close(v['center_btjd'],prior['center_btjd'])
        close(v['search_z'],prior['z'])
        n=int(v['core'])
        if v['core_ppm']:
            assert n>=1 and int(v['reference'])>=10 and abs(n-inside[k])<=1 and count[k]>0
            if v['trough']:
                assert float(v['trough'])<=float(v['crest'])
                for h in ('trough_days','crest_days'):
                    assert .6*float(q['duration_days'])<abs(float(v[h]))<=float(v['extent'])+1.e-10
        else:
            assert n==0 or int(v['reference'])<10
            assert not count[k]
        by_test[k[0],k[2]].append(v)
        if v['status']=='sampling':
            continue
        assert .85<=float(v['coverage'])<=1.15
        masked=int(v['high'])+int(v['low'])
        assert bool(masked)==bool(int(v['iterations']))
        assert 0<=int(v['iterations'])<=6 and float(v['white'])>0
        if not masked:
            close(v['plain'],v['clipped'])
        m=int(v['probes'])
        if v['status']=='controls':
            assert m<16
            continue
        assert v['status']=='measured' and 16<=m<=96
        for kind in ('plain','clipped'):
            f=kind+'_'
            norm=float(v[f+'norm'])
            close(v[f+'ppm'],(float(v[kind])-float(v[f+'bias']))/norm)
            close(v[f+'error'],max(float(v[f+'dispersion']),float(v['white']))/norm)
            close(v[f+'z'],float(v[f+'ppm'])*int(q['sign'])/float(v[f+'error']))
            close(v[f+'tail'],(int(v[f+'ge'])+1)/(m+1))
    if not preview:
        assert len(keys)==2*len(original)
    eligible=Counter()
    for (name,product),q in tests.items():
        r=clocks[name]
        assert product in products and all(q[f]==r[f] for f in ('source_id','sign','tic_id','selection'))
        group=by_test[name,product]
        n=int(q['measured'])
        valid=[v for v in group if v['status']=='measured']
        assert int(q['epochs'])==len(group)==int(r['measured']) and n==len(valid)
        assert int(q['clipped'])==sum(int(v['low'])+int(v['high'])>0 for v in valid)
        if not valid:
            continue
        d=int(q['sign'])
        for stem in ('plain_','clipped_'):
            best=max(valid,key=lambda v:float(v[stem+'z']))
            assert q[stem+'peak_sector']==best['sector']
            assert int(q[stem+'positive'])==sum(float(v[stem+'z'])>0 for v in valid)
            for stat,g in [('z',valid),('drop1',[v for v in valid if v is not best]),
                           ('away',[v for v in valid if v['sector']!=best['sector']])]:
                if not g:
                    assert not q[stem+stat]
                    continue
                height=np.array([float(v[stem+'ppm']) for v in g])
                error=np.array([float(v[stem+'error']) for v in g])
                mean=sum(height/error**2)/sum(error**-2)
                se=sum(error**-2)**-.5
                close(q[stem+stat],d*mean/se)
                if stat=='z':
                    close(q[stem+'ppm'],mean)
                    close(q[stem+'error'],se)
                    close(q[stem+'chi2'],sum(((height-mean)/error)**2))
        support=(n>=2 and int(q['clipped_positive'])>=max(2,math.ceil(.6*n)) and
                 float(q['clipped_z'])>=3. and min(float(q[k] or 0) for k in ('clipped_drop1','clipped_away'))>=2.)
        assert yes(q['persistent'])==support
        if support and not q['control_tic']:
            eligible[product+'_'+q['sign']]+=1
    return dict(stars=len({r['source_id'] for r in tests.values()}),tests=len(tests),epochs=len(keys),
                profiles=bins,retained=dict(eligible))


def apertures(preview=False):
    root=OUT/'smoke'/'held_apertures' if preview else CAT
    products={'small','large','difference'}
    clocks=table(CAT/'held_location_clocks.csv.gz','test_id')
    expected={k for k,q in clocks.items() if q['sign']=='1' and
              (q['control_tic'] or 'forecast' in q['selection'].split())}
    for layer in ('opportunity','wd'):
        for t in rows(CAT/(layer+'_review.csv.gz')):
            if t['control_tic'] or t['sign']!='1' or t['available']!='True':
                continue
            if yes(t['double_scale']) or yes(t['scaled']) and float(t['held_z'] or 0.)>=2.:
                expected.add(t['test_id'])
    base={(r['test_id'],r['cycle']):r for r in rows(CAT/'held_location_epochs.csv.gz')
          if r['mode']=='original' and r['test_id'] in expected}
    assert len(expected)==17 and len(base)==158
    frames=defaultdict(dict)
    for r in rows(root/'held_aperture_frames.csv.gz'):
        k=r['test_id'],r['sector']
        p=r['product']
        assert k[0] in expected and p in products and p not in frames[k]
        assert r['source_id']==clocks[k[0]]['source_id'] and float(r['noise_eps'])>0
        assert int(r['removed'])==0 or (r['tic_id']=='63082902' and k[1]=='46')
        close(r['unit'],0. if p=='difference' else 1.)
        if p!='difference':
            assert float(r['throughput'])>.1 and int(r['sky'])>=10 and float(r['planar'])<1.e-8
            close(r['radius'],1.25 if p=='small' else 2.25)
        frames[k][p]=r
    assert set(frames)=={(k[0],r['sector']) for k,r in base.items()}
    for g in frames.values():
        assert set(g)==products
        a,b,d=g['small'],g['large'],g['difference']
        for key in ('file','raw_sha256','x','y','nominal_eps','nearest','exposures','removed'):
            assert a[key]==b[key]==d[key]
        assert float(a['area'])<float(b['area'])
        if d['nearest']:
            close(d['nearest_response'],float(a['nearest_response'])-float(b['nearest_response']))
    profiles=set()
    for r in rows(root/'held_aperture_profiles.csv.gz'):
        k=r['test_id'],r['cycle']
        j=int(r['index'])
        assert r['sector']==base[k]['sector'] and -12<=j<12 and r['product'] in products
        assert int(r['n'])>0 and int(r['reference'])>=10 and math.isfinite(float(r['ppm']))
        close(r['phase'],(j+.5)*.25)
        key=k,r['product'],j
        assert key not in profiles
        profiles.add(key)
    assert all((k,p,j) in profiles for k,_,j in profiles for p in products)
    picked=defaultdict(list)
    visited=defaultdict(dict)
    for r in rows(root/'held_aperture_visits.csv.gz'):
        k=r['test_id'],r['cycle']
        p=r['product']
        ref=base[k]
        assert p in products and p not in visited[k] and r['sign']=='1'
        assert all(r[j]==ref[j] for j in ('source_id','tic_id','sector','center_btjd'))
        visited[k][p]=r
        if r['status']!='measured':
            assert r['status'] in ('sampling','controls')
            continue
        assert int(r['probes'])>=16 and .85<=float(r['coverage'])<=1.15
        for h in ('clipped','plain'):
            f=h+'_'
            norm=float(r[f+'norm'])
            assert norm>0.
            close(r[f+'ppm'],(float(r[h])-float(r[f+'bias']))/norm)
            close(r[f+'error'],max(float(r[f+'dispersion']),float(r['white']))/norm)
            close(r[f+'z'],float(r[f+'ppm'])/float(r[f+'error']))
            close(r[f+'tail'],(1+int(r[f+'ge']))/(1+int(r['probes'])))
        picked[k[0],p].append(r)
    assert visited.keys()==base.keys()
    for group in visited.values():
        assert set(group)==products
        if all(t['status']=='measured' for t in group.values()):
            # The common time grid and original polynomial fit are linear.
            a,b,d=(group[p] for p in ('small','large','difference'))
            close(d['plain_norm'],a['plain_norm'])
            close(d['plain_norm'],b['plain_norm'])
            close(d['plain'],float(a['plain'])-float(b['plain']))
    counts=Counter()
    done=set()
    for r in rows(root/'held_aperture_tests.csv.gz'):
        key=r['test_id'],r['product']
        assert key not in done
        done.add(key)
        q=clocks[key[0]]
        assert int(r['epochs'])==int(q['measured'])
        assert all(r[j]==q[j] for j in ('period_days','center_btjd','expected','tic_id','source_id'))
        group=picked[key]
        assert int(r['measured'])==len(group)
        counts['measured']+=len(group)
        if not group:
            continue
        for name in ('plain_','clipped_'):
            best=max(group,key=lambda x:float(x[name+'z']))
            assert r[name+'peak_sector']==best['sector']
            assert int(r[name+'positive'])==sum(float(v[name+'ppm'])>0 for v in group)
            for label,keep in [('z',group),('drop1',[v for v in group if v!=best]),
                               ('away',[v for v in group if v['sector']!=best['sector']])]:
                if not keep:
                    assert not r[name+label]
                    continue
                weights=[float(t[name+'error'])**-2 for t in keep]
                amp=sum(w*float(t[name+'ppm']) for t,w in zip(keep,weights,strict=True))/sum(weights)
                err=sum(weights)**-.5
                close(r[name+label],amp/err)
                if label=='z':
                    close(r[name+'error'],err)
                    close(r[name+'ppm'],amp)
        if r['product']!='difference' and r['control_tic'] and float(r['clipped_z'])>=3.:
            counts['reference']+=1
    assert done=={(i,p) for i in expected for p in products}
    return dict(stars=len(expected),frames=len(frames),tests=len(done),visits=len(base),profiles=len(profiles),**counts)


def ensemble(preview=False):
    root=OUT/'smoke'/'held_ensemble' if preview else CAT
    types={'small','large','difference','projection'}
    availability={(r['test_id'],r['cycle']):r for r in rows(CAT/'held_aperture_visits.csv.gz') if r['product']=='small'}
    frames=defaultdict(dict)
    for r in rows(root/'held_ensemble_stars.csv.gz'):
        k=r['test_id'],r['sector']
        assert r['other']!=r['source_id'] and r['other'] not in frames[k] and float(r['separation'])>=240.
        assert not r['other_tic'] or r['tic_id']!=r['other_tic']
        frames[k][r['other']]=r
    assert all(1<=len(f)<=16 for f in frames.values())
    if not preview:
        assert set(frames)=={(k[0],v['sector']) for k,v in availability.items()}
    matched=defaultdict(dict)
    for r in rows(root/'held_ensemble_fits.csv.gz'):
        k=r['test_id'],r['cycle']
        a=frames[k[0],r['sector']][r['other']]
        assert a['status']=='paired' and a['separation']==r['separation']
        assert r['other'] not in matched[k]
        matched[k][r['other']]=r
    controls=defaultdict(list)
    for r in rows(root/'held_ensemble_times.csv.gz'):
        k=r['test_id'],r['cycle'],r['product']
        controls[k].append(r)
    def sigma(y):
        return 1.4826*np.median(abs(y-np.median(y)))
    def calc_slope(x,y):
        mask=np.ones(len(x),bool)
        for i in range(3):
            b=sum(x[mask]*y[mask])/(1+sum(x[mask]**2))
            q=y-x*b
            selected=abs(q-np.median(q[mask]))<4.*sigma(q[mask])
            if selected.sum()<12 or np.array_equal(mask,selected):
                break
            mask=selected
        return b
    groups=defaultdict(list)
    pairs=defaultdict(dict)
    n=0
    for v in rows(root/'held_ensemble_visits.csv.gz'):
        k=v['test_id'],v['cycle']
        a=availability[k]
        m=v['product']
        assert v['sector']==a['sector'] and a['tic_id']==v['tic_id']
        assert m in types and m not in pairs[k]
        pairs[k][m]=v
        assert int(v['paired'])==sum(t['status']=='paired' for t in frames[k[0],v['sector']].values())
        groups[k[0],m].append(v)
        if v['status']!='measured':
            assert v['status'] in ('sampling','probes','paired','controls')
            continue
        n+=1
        peers=np.array([float(r[m]) for r in matched[k].values()])
        assert len(peers)==int(v['others'])>=6
        close(v['common'],np.median(peers))
        assert sum(peers>0.)==int(v['positive'])
        cell=controls.pop(k+(m,))
        assert len(cell)==1+int(v['probes']) and len(cell)>21
        assert cell[0]['time']==v['center_btjd']
        x=np.array([float(d['common']) for d in cell])
        y=np.array([float(d['target']) for d in cell])
        close(x[0],v['common'])
        close(sigma(y[1:]),1.)
        close(np.median(y[1:]),0.)
        close(sigma(x[1:]),v['common_sigma'])
        close(v['slope'],calc_slope(x[1:],y[1:]))
        assert sum(x[1:]>=x[0])==int(v['common_ge'])
        assert sum(x[1:]<=x[0])==int(v['common_le'])
        close(v['ppm_scale'],float(v['off_mad'])/float(v['norm']))
        if m=='small' and a['plain']:
            close(v['raw_contrast'],a['plain'])
        for mode,b in [('raw',0.),('trained',float(v['slope'])),('median',1.)]:
            z=y-b*x
            value=z[0]-np.median(z[1:])
            err=sigma(z[1:])
            close(v[mode+'_snr'],value/err)
            close(v[mode+'_ppm'],float(v['ppm_scale'])*value)
            close(v[mode+'_error'],float(v['ppm_scale'])*err)
            assert int(v[mode+'_ge'])==sum(z[1:]>=z[0])
    assert not controls and (preview or pairs.keys()==availability.keys())
    for group in pairs.values():
        assert set(group)==types
        r=group['projection']
        quiet=r['status']=='measured' and abs(float(r['common']))<1.
        assert all(yes(v['quiet'])==quiet for v in group.values())
    tests=0
    for r in rows(root/'held_ensemble_summary.csv.gz'):
        tests+=1
        data=groups.pop((r['test_id'],r['product']))
        used=[v for v in data if v['status']=='measured']
        assert len(data)==int(r['visits']) and len(used)==int(r['measured'])
        if used:
            assert int(r['common_high'])==sum(abs(float(v['common']))>=1. for v in used)
            assert int(r['quiet'])==sum(yes(v['quiet']) for v in used)
        for mode in ('raw','trained','median','quiet'):
            g=[v for v in used if mode!='quiet' or yes(v['quiet'])]
            if not g:
                assert not r[mode+'_z']
                continue
            label='raw' if mode=='quiet' else mode
            y=np.array([float(v[label+'_ppm']) for v in g])
            e=np.array([float(v[label+'_error']) for v in g])
            sector=[v['sector'] for v in g]
            peak=int(np.argmax(y/e))
            assert sector[peak]==r[mode+'_best']
            mean=sum(y/e**2)/sum(e**-2)
            close(r[mode+'_ppm'],mean)
            close(r[mode+'_error'],sum(e**-2)**-.5)
            close(r[mode+'_chi2'],sum(((y-mean)/e)**2))
            assert int(r[mode+'_positive'])==sum(y>0.)
            for suffix,idx in [('z',np.ones(len(g),bool)),('drop1',np.arange(len(g))!=peak),
                               ('away',np.array(sector)!=sector[peak])]:
                if idx.any():
                    close(r[mode+'_'+suffix],sum(y[idx]/e[idx]**2)/math.sqrt(sum(e[idx]**-2)))
                else:
                    assert not r[mode+'_'+suffix]
    assert not groups
    return dict(tests=tests,sectors=len(frames),considered=sum(map(len,frames.values())),
                pairs=sum(map(len,matched.values())),visits=len(pairs),measured=n)


def detector(preview=False,name='held_detector'):
    from statistics import median
    from .check_lead import by_columns,fitted
    base=OUT/'smoke'/name if preview else CAT
    if name=='held_detector':
        wanted={r['test_id'] for r in rows(CAT/'held_aperture_tests.csv.gz')}
        grid={(r['test_id']+'.'+r['cycle'],r['sector']):r for r in rows(CAT/'held_location_epochs.csv.gz')
              if r['mode']=='original' and r['test_id'] in wanted}
        assert len(grid)==158 and len(wanted)==17
    else:
        assert name in ('rise_detector','wide_detector')
        wide=name=='wide_detector'
        links=table(base/(name+'_links.csv.gz'),'trigger')
        origin=OUT/'smoke/wide_review' if preview and not (CAT/'wide_clocks.csv.gz').exists() else CAT
        expected={v['test_id']:v for v in rows(origin/'wide_clocks.csv.gz')
                  if v['sign']=='1' and yes(v['pass_cuts']) and yes(v['no_nss_solution'])!=wide}
        assert expected.keys()==links.keys()
        mapped={}
        if wide:
            for q in rows(CAT/'wide_panel.csv'):
                for k in q['clocks'].split():
                    mapped[k]=q
        else:
            native=table(CAT/'pulse_panel.csv','test_id')
            for q in rows(CAT/'pulse_links.csv'):
                if q['grid']=='dense':
                    mapped[q['original']]=native[q['test_id']]
            mapped.update(table(CAT/'pair_panel.csv','test_id'))
        wanted=set()
        for key,r in links.items():
            original=expected[key]
            q=mapped[key]
            assert q['test_id']==r['clock'] and q['source_id']==r['source_id']==original['source_id']
            assert r['method']==original['statistic']
            assert r['panel']==('wide' if wide else 'pair' if original['statistic']=='pair' else 'pulse')
            for label in ('period_days','center_btjd','duration_days','ppm'):
                close(q[label],original[label])
            wanted.add(r['clock'])
        grid={}
        counts=Counter()
        for stem in (['wide_native'] if wide else ['pair','pulse']):
            for r in rows(CAT/(stem+'_visits.csv.gz')):
                if r['test_id'] in wanted and r['status']=='measured' and yes(r['used']) and r['mode']=='projection':
                    key=r['test_id']+'.'+r['cycle'],r['sector']
                    assert key not in grid
                    grid[key]=r
                    counts[r['test_id']]+=1
        assert all(int(r['epochs'])==counts[r['clock']] for r in links.values())
        if not wide:
            assert len(links)==28 and len(wanted)==19 and len(grid)==83
    tests=by_columns(base/(name+'_visits.csv.gz'),'test_id sector')
    stars=by_columns(base/(name+'_stars.csv.gz'),'source_id sector other')
    sums=by_columns(base/(name+'_summary.csv.gz'),'clock sign regression subset')
    peers=defaultdict(list)
    offsets=defaultdict(list)
    by=defaultdict(list)
    for r in rows(base/(name+'_fits.csv.gz')):
        k=r['source_id'],r['sector'],r['other']
        assert stars[k]['status']=='paired' and float(r['arcsec'])>=300.
        peers[r['test_id'],r['sector']].append(float(r['normalized']))
    for r in rows(base/(name+'_times.csv.gz')):
        key=r['test_id'],r['sector']
        assert len(offsets[key])==int(r['offset'])
        if int(r['offset'])==0:
            close(r['btjd'],grid[key]['center_btjd'])
        offsets[key].append((float(r['formal']),float(r['common'])))
    assert tests.keys()==grid.keys()
    assert {k for k,r in tests.items() if r['status']=='measured'}==offsets.keys()
    if name=='held_detector':
        assert len({(r['source_id'],r['sector']) for r in stars.values()})==140
    for key,r in tests.items():
        expected=grid[key]
        assert expected['test_id']==r['clock'] and all(expected[k]==r[k] for k in ('tic_id','source_id','cycle'))
        close(expected['center_btjd'],r['center'])
        assert len(peers[key])==int(r['paired'])
        close(r['ppm'],expected['ppm'])
        close(r['error'],expected['error'])
        if r['status']!='measured':
            assert ((r['status']=='few' and len(peers[key])<6) or
                    (r['status']=='few offsets' and int(r['controls'])<20 and not peers[key]))
            continue
        assert len(peers[key])>=6 and int(r['controls'])>=20
        n=int(r['sign'])
        close(r['common'],median(peers[key]))
        assert sum(n*z>=n*float(r['raw_snr']) for z in peers[key])==int(r['ge'])
        assert len(offsets[key])==int(r['controls'])+1
        common=[x for y,x in offsets[key][1:]]
        close(r['common_sigma'],1.4826*median(abs(x-median(common)) for x in common))
        for pref,b in [('raw',0.),('median',1.),('trained',float(r['slope']))]:
            top,*rest=[y-b*x for y,x in offsets[key]]
            m=median(rest)
            noise=1.4826*median(abs(z-m) for z in rest)
            close(top-m,r[pref+'_score'])
            close(noise,r[pref+'_noise'])
            close((top-m)/noise,r[pref+'_snr'])
        by[r['clock'],r['sign']].append(r)
    assert set(sums)=={(k,d,reg,sub) for (k,d),g in by.items() for reg in ('raw','trained','original','median')
         for sub in ('quiet','all') if sub=='all' or any(abs(float(x['common']))<3.*float(x['common_sigma']) for x in g)}
    for (clock,d,reg,sub),r in sums.items():
        seq=[v for v in by[clock,d] if sub=='all' or abs(float(v['common']))<3.*float(v['common_sigma'])]
        assert int(r['visits'])==len(seq)
        assert int(r['paired'])==sum(int(x['paired']) for x in seq)
        data=[]
        for v in seq:
            f=float(v['formal'])
            if reg=='original':
                y,e=float(v['ppm']),float(v['error'])
            else:
                y=f*float(v[reg+'_score'])
                e=max(f*float(v[reg+'_noise']),float(v['error']))
            data.append(dict(s=v['sector'],y=y,e=e))
        y,e=fitted(data,'y','e')
        close(r['ppm'],y)
        close(r['error'],e)
        close(r['chi2'],sum(((v['y']-y)/v['e'])**2 for v in data))
        close(r['z'],y/e)
        best=max(data,key=lambda v:int(d)*v['y']/v['e'])
        assert best['s']==r['peak_sector']
        assert int(r['positive'])==sum(v['y']>0 for v in data)
        if len(data)>1:
            a,b=fitted([v for v in data if v is not best],'y','e')
            close(r['drop'],a/b)
        else:
            assert not r['drop']
    quiet=sum(abs(float(v['common']))<3.*float(v['common_sigma']) for vs in by.values() for v in vs)
    return dict(clocks=len(wanted),epochs=len(tests),quiet=quiet,comparisons=len(stars),windows=sum(map(len,offsets.values())),
                peers=sum(map(len,peers.values())),summaries=len(sums))
