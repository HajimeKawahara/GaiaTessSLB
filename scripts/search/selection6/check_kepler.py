"""Verify the catalog, coverage, event and earlier-mission orbital joins."""
from collections import Counter,defaultdict
from contextlib import ExitStack
import math

from astropy.io import fits
import numpy as np
from scipy.spatial import cKDTree

from . import CAT,OUT,FITS,sha,load
from .validate import rows,table,yes,close
from .rechecks import by_columns
from .check_draws import values,review_flag


def checks(preview,stage):
    base=(OUT/'smoke' if preview else OUT)/stage
    return (base if preview else CAT),base


def coordinates(a,b):
    r,d=np.deg2rad(a),np.deg2rad(b)
    return np.column_stack((np.cos(r)*np.cos(d),np.sin(r)*np.cos(d),np.sin(d)))


def targets():
    lookup=table(CAT/'census.csv.gz')
    keys=list(lookup)
    ids=np.array(keys,dtype='i8')
    with fits.open(FITS,memmap=True) as f:
        body=f[1].data.view(np.recarray)
        selected=np.flatnonzero(np.isin(body['source_id'],ids,assume_unique=True))
        assert len(selected)==len(ids)==74620
        index={int(n):j for n,j in zip(body['source_id'][selected],selected)}
        j=np.array([index[n] for n in ids])
        a,b,px,py=[body[k][j].astype(float) for k in ('ra','dec','gaia_pmra','gaia_pmdec')]
        skipped=~np.isfinite(px+py)
        px[skipped]=body['theta_pmra_masyr'][j[skipped]]
        py[skipped]=body['theta_pmdec_masyr'][j[skipped]]
    # Project on the tangent plane without differencing RA across the seam.
    pmx,pmy=-np.deg2rad(px*17.5/3600000.),-np.deg2rad(py*17.5/3600000.)
    rad=np.deg2rad(b)
    x=np.cos(rad)-pmy*np.sin(rad)
    longitude=(a+np.rad2deg(np.arctan2(pmx,x)))%360.
    latitude=np.rad2deg(np.arctan2(np.sin(rad)+pmy*np.cos(rad),np.hypot(x,pmx)))
    data=coordinates(longitude,latitude)
    tree=cKDTree(data)
    available=by_columns(CAT/'kepler_targets.csv','source_id mission number campaign')
    candidates=defaultdict(set)
    identities=defaultdict(set)
    totals={}
    reproduced=set()
    for m,file,name,count in [('Kepler','Kepler.csv','kepid',200038),('K2','K2.csv','epic_number',390205)]:
        f=OUT/'kepler_targets'/file
        assert sha(f)==load(f.with_suffix('.json'))['sha256']
        catalog=list(rows(f))
        assert len(catalog)==count
        pts=[q for q in catalog if q['ra'] and q['dec']]
        catvec=coordinates([float(q['ra']) for q in pts],[float(q['dec']) for q in pts])
        result=cKDTree(catvec).sparse_distance_matrix(tree,2.*np.sin(np.deg2rad(6./3600.)),
                                                     output_type='coo_matrix')
        for i,k,d in zip(result.row,result.col,result.data,strict=True):
            q=pts[i]
            s=keys[k]
            key=s,m,q[name],q.get('k2_campaign_str','all')
            assert key not in reproduced
            reproduced.add(key)
            r=available[key]
            for field in ('tic_id','total_sectors','new_source','no_nss_solution','flag_bits'):
                assert r[field]==lookup[s][field]
            close(r['pmra'],px[k])
            close(r['pmdec'],py[k])
            close(r['ra_2000'],longitude[k])
            close(r['dec_2000'],latitude[k])
            arcsec=math.degrees(2.*math.asin(.5*d))*3600.
            close(r['offset'],arcsec)
            assert yes(r['close'])==(arcsec<=2.)
            assert r['kepmag']==q.get('kepmag',q.get('k2_kepmag'))
            if r['kepmag']:
                close(r['dm'],float(r['kepmag'])-float(lookup[s]['g_mag']))
            if arcsec<=2.:
                candidates[s,m].add(q[name])
                identities[m,q[name]].add(s)
        totals[m]=dict(rows=len(catalog),coordinates=len(pts))
        del pts,catalog
    assert reproduced==available.keys()
    for (s,m,k,c),q in available.items():
        paired=len(candidates[s,m])==len(identities[m,k])==1 and k in candidates[s,m]
        assert yes(q['matched'])==(paired and bool(q['dm']) and abs(float(q['dm']))<=2.)
        assert yes(q['precise'])==(yes(q['matched']) and float(q['offset'])<=1. and abs(float(q['dm']))<=1.)
    stats=by_columns(CAT/'kepler_counts.csv','group mission')
    assert len(stats)==15
    for (g,m),q in stats.items():
        sub=[x for x in available.values() if m in ('all',x['mission'])]
        if g=='previous':
            sub=[x for x in sub if not yes(x['new_source'])]
        elif g=='no_tess':
            sub=[x for x in sub if not int(x['total_sectors'])]
        elif g!='all':
            sub=[x for x in sub if yes(x[g])]
        assert len({x['source_id'] for x in sub})==int(q['positions'])
        for key,flag in [('matched','matched'),('precise','precise'),('within','close')]:
            assert len({x['source_id'] for x in sub if yes(x[flag])})==int(q[key])
        assert sum(yes(x['matched']) for x in sub)==int(q['campaigns'])
    assert int(stats['all','all']['matched'])==1236 and int(stats['no_nss_solution','all']['matched'])==168
    return dict(catalogs=totals,neighbors=len(available),matched=1236,missing_nss=168,
                new=int(stats['new_source','all']['matched']),outside=int(stats['no_tess','all']['matched']))


def coverage(preview=False):
    dest,base=checks(preview,'kepler_light')
    matches=[q for q in rows(CAT/'kepler_targets.csv') if yes(q['matched'])]
    expected={(q['source_id'],q['campaign'],q['number']) for q in matches}
    stars=table(dest/'kepler_coverage.csv')
    if preview:
        expected={k for k in expected if k[0] in stars}
    groups=defaultdict(list)
    for q in rows(dest/'kepler_files.csv.gz'):
        groups[q['source_id']].append(q)
    assert groups.keys()==stars.keys()
    actual={(s,r['campaign'],r['number']) for s,a in groups.items() for r in a}
    assert actual==expected
    files=Counter()
    kept=0
    nfile=0
    missing=0
    for s,q in stars.items():
        a=groups[s]
        m=q['mission']
        section={r['section'] for r in a if r['file']}
        assert len(section)==int(q['files'])==sum(bool(r['file']) for r in a)
        assert len({r['part'] for r in a})==int(q['requests'])
        assert sum(not r['file'] for r in a)==int(q['missing'])
        assert yes(q['reference'])==(m=='Kepler' and q['number'] in ('3835482','12254688'))
        for k in ('samples','finite','clean','retained'):
            assert int(q[k])==sum(int(r[k]) for r in a)
        assert int(q['usable'])==sum(r['status']=='usable' for r in a)
        if '11' in [r['campaign'] for r in a]:
            assert {r['part'] for r in a if r['campaign']=='11'}=={'111','112'}
        with ExitStack() as stack:
            if section:
                data=stack.enter_context(np.load(base/'series'/(s+'.npz')))
                assert {k.split('.')[0] for k in data.files}==section
            for r in a:
                if not r['file']:
                    assert r['status'] in ('unlisted','directory_missing')
                    missing+=1
                    continue
                key=r['section']+'.'
                n=q['number'].zfill(9)
                if m=='Kepler':
                    path='kepler/lightcurves/'+n[:4]+'/'+n+'/'
                else:
                    path=f"k2/lightcurves/c{r['part']}/{int(n)//100000*100000:09d}/{int(n)%100000//1000*1000:05d}/"
                    assert r['section']==r['part']
                f=OUT/'kepler_light/archive'/path/r['file']
                assert sha(f)==load(f.with_suffix('.fits.json'))['sha256']
                with fits.open(f,memmap=False) as h:
                    assert int(h[0].header['KEPLERID'])==int(n)
                    assert int(h[0].header['QUARTER' if m=='Kepler' else 'CAMPAIGN'])==int(r['section'])
                    d=h[1].data
                    assert h[1].header['TIMESYS']=='TDB'
                    times=d['TIME'].astype(float)-2167.
                    np.testing.assert_allclose(times,data[key+'time'],rtol=0.,atol=1.e-10,equal_nan=True)
                    ok=np.isfinite(times)
                    for col,tag in [('PDCSAP_FLUX','pdc'),('SAP_FLUX','sap')]:
                        np.testing.assert_array_equal(d[col],data[key+tag])
                        ok&=np.isfinite(d[col])&np.isfinite(d[col+'_ERR'])&(d[col+'_ERR']>0.)
                    assert sum(ok)==int(r['finite'])
                    np.testing.assert_array_equal(d['SAP_QUALITY'],data[key+'flags'])
                    ok&=(d['SAP_QUALITY']==0)
                    assert len(ok)==int(r['samples']) and sum(ok)==int(r['clean'])
                    if r['status']=='usable':
                        files[m]+=1
                        assert int(r['retained'])==sum(ok)>=80
                        close(r['first'],times[ok][0])
                        close(r['last'],times[ok][-1])
                        assert np.min(np.diff(times[ok]))>0.
                        kept+=int(ok.sum())
                    else:
                        assert int(r['retained'])==0 and r['status'] in ('short','empty','nonpositive','constant')
                    nfile+=1
    used=[q for q in stars.values() if int(q['usable'])]
    return dict(stars=len(stars),usable=len(used),files=nfile,groups=dict(files),retained=kept,
                missing=missing,missing_nss=sum(yes(q['no_nss_solution']) for q in used),
                outside=sum(not int(q['total_sectors']) for q in used))


def local(preview=False):
    dest,_=checks(preview,'kepler_events')
    inputs,_=checks(preview,'kepler_light')
    stars=table(dest/'kepler_local.csv.gz')
    source=table(inputs/'kepler_coverage.csv')
    files=by_columns(dest/'kepler_scales.csv.gz','source_id section width')
    sections={(r['source_id'],r['section']) for r in rows(inputs/'kepler_files.csv.gz')
              if r['status']=='usable' and r['source_id'] in stars}
    assert all((s,i) in sections for s,i,k in files)
    for r in files.values():
        assert 0<=int(r['valid'])<=int(r['grid']) and float(r['scale'])>=1.
    events=table(dest/'kepler_events.csv.gz','event')
    group=defaultdict(list)
    for item in events.values():
        sid=item['source_id']
        group[sid].append(item)
        m=files[sid,item['section'],item['duration_days']]
        close(m['scale'],item['scale'])
        sign=int(item['sign'])
        assert sign in (-1,1) and sign*float(item['z'])>=5.
        assert source[sid]['tic_id']==item['tic_id']
        for prefix in ('','sap_'):
            if not item[prefix+'z']:
                assert prefix
                continue
            close(item[prefix+'amplitude_ppm'],float(item[prefix+'z'])*float(item[prefix+'error_ppm']))
            close(item[prefix+'local_snr'],float(item[prefix+'z'])*float(m[prefix+'scale']))
        assert yes(item['paired'])==(sign*float(item['sap_z'] or 0.)>=2.)
        stable=float(item['drop_sample'])>=.5*abs(float(item['amplitude_ppm'])) and (
                    int(item['same'])>=.7*int(item['samples']))
        crest=float(item['contrast'] or -1)>=.25*abs(float(item['amplitude_ppm'])) and float(item['reduced'])<=4.
        assert yes(item['supported'])==(yes(item['paired']) and stable and crest)
    assert group.keys()<=stars.keys()<=source.keys() and (preview or stars.keys()==source.keys())
    for s,star in stars.items():
        assert int(star['sections'])==int(source[s]['usable'])
        for label,k in [('rise','1'),('dip','-1')]:
            entries=[q for q in group[s] if q['sign']==k]
            assert int(star[label])==len(entries)
            assert int(star[label+'_supported'])==sum(yes(r['supported']) for r in entries)
            if entries:
                best=max(entries,key=lambda x:abs(float(x['z'])))
                close(star[label+'_z'],best['z'])
                assert best['event']==star[label+'_event']
    return dict(stars=len(stars),files=len(sections),tests=len(files),events=len(events),
                supported=sum(yes(r['supported']) for r in events.values()))


def orbits(preview=False):
    dest,base=checks(preview,'kepler_orbits')
    src,_=checks(preview,'kepler_light')
    reference=table(src/'kepler_coverage.csv')
    stars=table(dest/'kepler_stars.csv.gz')
    assert stars.keys()<=reference.keys() and (preview or stars.keys()==reference.keys())
    winners=by_columns(dest/'kepler_winners.csv.gz','source_id rule sign')
    visits=defaultdict(list)
    for q in rows(dest/'kepler_visits.csv.gz'):
        visits[q['test_id']].append(q)
    assert visits.keys()=={r['test_id'] for r in winners.values()}
    census={r['source_id']:r for r in rows(CAT/'census.csv.gz') if r['source_id'] in stars}
    for s,q in stars.items():
        assert q['tic_id']==reference[s]['tic_id'] and q['n_sections']==reference[s]['usable']
        assert q['positive']==census[s]['window_positive_draws']
        assert int(q['positive'])<=int(q['models'])<=2*int(q['positive'])
        assert int(q['wd'])+int(q['point'])==int(q['covered'])
        assert 0<=int(q['repeated'])<=int(q['covered'])<=int(q['width_ok'])<=int(q['models'])
    for (s,rule,sign),r in winners.items():
        assert int(r['draw'])//int(r['draws'])==int(r['branch'])
        values(r,visits[r['test_id']])
        assert yes(r['review'])==review_flag(r)
        assert r['tic_id']==stars[s]['tic_id']
    pops=by_columns(dest/'kepler_extremes.csv.gz','group rule sign')
    assert len(pops)==24
    for rule in ('all','repeat','free'):
        with np.load(base/(rule+'.npz')) as data:
            ids=list(map(str,data['source_id']))
            expected={s for s,r in stars.items() if int(r['covered' if rule=='all' else 'repeated'])}
            assert len(set(ids))==len(ids) and set(ids)==expected
            mat=data['scores']
        assert np.isfinite(mat).all() and mat.shape[::2]==(len(ids),2)
        n=mat.shape[1]-1
        assert n==1023 or preview
        for col,sign in enumerate(('1','-1')):
            for s,scores in zip(ids,mat[:,:,col],strict=True):
                r=winners[s,rule,sign]
                close(r['score'],scores[0])
                hit=sum(scores[1:]>=scores[0]-1.e-10)
                assert hit==int(r['ge'])
                close(r['tail'],(hit+1.)/(n+1.))
            for g in ('all','new_source','no_nss_solution','reference'):
                def include(s):
                    if g=='reference':
                        return yes(stars[s]['reference'])
                    return not yes(stars[s]['reference']) and (g=='all' or yes(stars[s][g]))
                keep=[i for i,s in enumerate(ids) if include(s)]
                q=pops[g,rule,sign]
                assert len(keep)==int(q['stars'])
                section=[winners[ids[i],rule,sign] for i in keep]
                assert sum(yes(r['review']) for r in section)==int(q['review'])
                if not keep:
                    continue
                high=mat[keep,:,col].max(axis=0)
                close(q['score'],high[0])
                for r in section:
                    v=int((high[1:]>=float(r['score'])-1.e-10).sum())
                    assert int(r[g+'_ge'])==v
                    close(r[g+'_tail'],(1.+v)/(1.+n))
    return dict(stars=len(stars),tests=len(winners),visits=sum(map(len,visits.values())),
                trials=n,eligible=sum(int(r['positive'])>0 for r in stars.values()),
                repeated=sum(int(r['repeated'])>0 for r in stars.values()))
