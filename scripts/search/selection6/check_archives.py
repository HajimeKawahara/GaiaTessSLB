"""Verify external photometry, calcium stacks and modulation tests.

Reconstruct the phase, direction convention and statistics directly from
the compact tables. The archive files are also hashed in the trial record.
"""
from collections import defaultdict,Counter
import math
from statistics import median
from . import OUT,CAT
from .rechecks import by_columns
from .validate import table,rows,yes,close


def quantile(x,p):
    values=sorted(x)
    n=p*(len(x)-1)
    left=math.floor(n)
    return values[left]+(values[math.ceil(n)]-values[left])*(n-left)


def timed_velocity(r,t):
    """Independently solve Kepler's equation by bisection."""
    p,e,w,t0=map(float,[r[k] for k in ('period_days','eccentricity','omega_rad','periastron_btjd')])
    m=math.remainder(t-t0,p)*math.tau/p
    lo,hi=-math.pi,math.pi
    for _ in range(55):
        u=(lo+hi)/2.
        if u-e*math.sin(u)<m:
            lo=u
        else:
            hi=u
    return ((math.cos(u)-e)*math.cos(w)-math.sqrt(1.-e*e)*math.sin(u)*math.sin(w))/(1.-e*math.cos(u))+e*math.cos(w)


def spectra(preview=False,arc=False,pulse=False,wd=False):
    arc=arc or pulse or wd
    where=OUT/'smoke'/('wd_spectra' if wd else 'aligned_spectra' if pulse else 'arc_spectra' if arc else 'ca_spectra') if preview else CAT
    prefix='wd_ca_' if wd else 'aligned_ca_' if pulse else 'arc_ca_' if arc else 'ca_'
    epochs=by_columns(where/(prefix+'epochs.csv.gz'),'source_id transit_id')
    orbits=table(where/(prefix+'orbits.csv.gz'),'model')
    stars={r['source_id']:r for r in orbits.values() if r['mode']=='catalog'}
    if arc:
        panel=table(where/(prefix+'panel.csv.gz'))
        if pulse:
            assert len(panel)==43 and sum(int(x['clocks']) for x in panel.values())==197
        if wd:
            assert len(panel)==22 and sum(int(x['clocks']) for x in panel.values())==67
        downloaded={s for s,v in panel.items() if yes(v['downloaded'])}
        assert downloaded==stars.keys()
        if not preview:
            assert downloaded=={s for s,v in panel.items() if int(v['has_epoch_rvs'])>0}
        for name in (('wd_clock','wd') if wd else ('aligned',) if pulse else ('rank','arc','lens')):
            folder=OUT/'smoke'/(name+'_orbits') if preview else CAT
            for r in rows(folder/(name+'_orbits.csv')):
                if r['source_id'] in stars and r['status']=='measured':
                    k=r['test_id']+'.central'
                    assert orbits[k]['source_id']==r['source_id']
                    if r['constraint']=='fixed_clock':
                        assert abs(float(orbits[k]['period_days'])/float(r['period_days'])-1.)<1.e-7
    else:
        assert len(stars)>=17
    if not preview and not arc:
        extended={r['source_id'] for r in rows(CAT/'follow_review.csv.gz')
                  if r['stage']=='direct' and yes(r['joint3'])}
        published={r['source_id'] for r in rows(OUT/'gaia_light/flags.csv')
                   if int(r['has_epoch_rvs'])>0}
        assert extended&published<=stars.keys()
    assert {sid for sid,t in epochs}==stars.keys()
    good=defaultdict(set)
    for (sid,t),v in epochs.items():
        if yes(v['usable']):
            assert not yes(v['contaminated']) and v['normalization']=='3' and int(v['finite'])>850
            good[sid].add(t)
        if yes(v['clean']):
            assert yes(v['usable']) and v['deblended']=='0' and int(v['combined'])>=2
    cases=by_columns(where/(prefix+'comparisons.csv.gz'),'model subset')
    values=defaultdict(list)
    check=by_columns(where/(prefix+'grid.csv.gz'),'model k')
    for (k,x),m in check.items():
        assert k in orbits
        assert float(m['score'])<=float(cases[k,'full']['free_score'])+1.e-7
    seen=set()
    for q in rows(where/(prefix+'contributions.csv.gz')):
        k=q['model']
        sid=q['source_id']
        t=q['transit_id']
        assert (k,t) not in seen and t in good[sid] and orbits[k]['source_id']==sid
        seen.add((k,t))
        close(timed_velocity(orbits[k],float(epochs[sid,t]['btjd'])),q['factor'])
        values[k].append(q)
    simulations=defaultdict(list)
    for q in rows(where/(prefix+'bootstrap.csv.gz')):
        k=q['model']
        assert int(q['trial'])==len(simulations[k])
        z=max(float(q[c]) for c in ('constant','predicted','reversed'))
        assert float(q['score'])>=z-1.e-8
        simulations[k].append(q)
    expected={k for k,r in orbits.items() if r['status']=='measured'}
    assert expected==values.keys()==simulations.keys()=={k for k,f in cases if f=='full'}
    for k in expected:
        r=orbits[k]
        v=cases[k,'full']
        sid=r['source_id']
        ts=values[k]
        n=len(ts)
        assert n==int(v['n'])==len(good[sid])==int(r['used'])
        assert len(simulations[k])==int(r['trials'])
        if not preview:
            assert int(r['trials'])==1023
        for name in ('constant','predicted','reversed','free'):
            g=float(v[name+'_gamma'])
            a=float(v[name+'_k'])
            if name!='free':
                close(a,float(r['expected_k'])*{'constant':0,'predicted':1,'reversed':-1}[name])
            for p in ts:
                close(a*float(p['factor'])+g,p[name+'_velocity'])
            num=math.fsum(float(p[name+'_numerator']) for p in ts)
            weight=math.fsum(float(p[name+'_precision']) for p in ts)
            close(num/weight,v[name+'_depth'])
            close(num/math.sqrt(weight),v[name+'_score'])
        if arc and r['mode']=='probe100':
            close(r['expected_k'],100.)
            assert not r['trial_k'] or float(r['trial_k'])>360.
        elif not r['velocity_k']:
            inc=math.radians(float(r['inclination_deg']))
            axis=float(r['axis_mas'])/(float(r['parallax_mas'])-float(r['bias_mas']))
            scale=math.tau*axis*149597870.7/86400.*math.sin(inc)/float(r['period_days'])
            close(scale/math.sqrt(1.-float(r['eccentricity'])**2),r['expected_k'])
        else:
            close(r['velocity_k'],r['expected_k'])
        sim=simulations[k]
        a=[float(x['k']) for x in sim]
        for p,name in [(.025,'q025'),(.16,'q16'),(.50,'q50'),(.84,'q84'),(.975,'q975')]:
            close(quantile(a,p),r[name])
        assert sum(x>0 for x in a)==int(r['positive_k'])
        assert sum(float(x['predicted'])>float(x['reversed']) for x in sim)==int(r['predicted_above_reversed'])
        for key in ['predicted','reversed','either']:
            def num(x):
                i,j=float(x['predicted']),float(x['reversed'])
                return max(i,j) if key=='either' else float(x[key])
            assert sum(num(x)>float(x['constant']) for x in sim)==int(r[key+'_above_zero'])
    return dict(stars=len(stars),epochs=len(epochs),used=sum(map(len,good.values())),orbits=len(orbits),
                tested=len(expected),coadds=len(cases),trials=sum(map(len,simulations.values())))


def light(preview=False,extra=False,pulse=False):
    extra=extra or pulse
    home='extra_light' if pulse else 'gaia_light'
    location='pulse_light' if pulse else 'gaia_windows'
    where=OUT/'smoke'/home if preview else CAT
    targets=table(where/(home+'_targets.csv.gz'))
    region=OUT/'smoke'/location if preview and extra else where
    prefix='pulse_light_' if pulse else 'gaia_extra_' if extra else 'gaia_light_'
    if pulse and not preview:
        signed={q['source_id'] for q in rows(CAT/'pulse_panel.csv')}
        wd={q['source_id'] for q in rows(CAT/'wd_panel.csv.gz') if yes(q['selected'])}
        assert targets.keys()==signed|wd and len(targets)==309
        old=table(CAT/'gaia_light_targets.csv.gz')
        assert sum(yes(v['earlier']) for v in targets.values())==44
        for sid,r in targets.items():
            assert yes(r['pulse'])==(sid in signed) and yes(r['wd'])==(sid in wd)
            assert yes(r['earlier'])==(sid in old)
            if sid in old:
                assert all(old[sid][k]==r[k] for k in ('bundle','transits','tic_id','has_epoch_rvs'))
    links=by_columns(region/(prefix+'links.csv.gz'),'origin source_id key')
    fits=by_columns(region/(prefix+'tests.csv.gz'),'clock band mask')
    windows=by_columns(region/(prefix+'windows.csv.gz'),'clock band mask transit_id')
    clocks=defaultdict(set)
    for (_,sid,_),r in links.items():
        assert sid in targets and r['tic_id']==targets[sid]['tic_id']
        clocks[sid].add(r['clock'])
    assert {k for sid in clocks for k in clocks[sid]}=={clock for clock,band,m in fits}
    assert len(fits)==6*sum(map(len,clocks.values()))
    if not preview and not extra:
        assert len(targets)==1364 and len(fits)==12000
    original=0
    names={'arc_scan':'arc_clocks.csv','rank_frames':'rank_clocks.csv',
           'predict_epochs':'gaia_predictions.csv.gz','anchor_clocks':'anchor_clocks.csv',
           'stack_red':'stack_red_summary.csv.gz','lens_search':'lens_fits.csv.gz',
           'lead_dynamics':'lead_orbits.csv'} if extra else {k[0]:k[0] for k in links}
    if pulse:
        names={'pulse_panel':'pulse_panel.csv','wd_scan':'wd_scan_winners.csv.gz',
               'wd_epochs':'wd_predictions.csv.gz','wd_native':'wd_native_fits.csv.gz'}
    distinct=set()
    for name,f in sorted(names.items()):
        parent=OUT/'smoke'/name if extra and preview and name!='stack_red' else CAT
        for r in rows(parent/f):
            sid=r['source_id']
            if sid not in targets:
                assert preview
                continue
            if name in ('predict_epochs','wd_epochs'):
                if r['velocity_mask']!='valid' or r['geometry']!='central' or not yes(r['eligible']):
                    continue
                key,width=r['prediction'],r['central_width_days']
            else:
                key=r.get('test_id') or r.get('event_id') or r.get('model_id') or r['subset']
                width=r.get('duration_days') or r.get('fit_duration_days') or r['width']
            link=links[name,sid,key]
            clock=link['clock']
            trial=fits[clock,'g','use']
            close(trial['period_days'],r.get('period_days') or r['period'])
            close(trial['center_btjd'],r.get('center_btjd') or r['center'])
            close(trial['width_days'],width)
            if extra:
                if name=='lead_dynamics':
                    assert link['sign']==('-1' if r['clock']=='dense_dip' else '1')
                else:
                    assert link['sign']==('' if name in ('predict_epochs','wd_epochs') else r['sign'])
                for k in ('period_days','center_btjd','width_days'):
                    close(link[k],trial[k])
                distinct.add((sid,float(r['period_days']),float(r['center_btjd']),float(width)))
            original+=1
    assert len(links)==original
    if extra:
        assert len(distinct)*6==len(fits)
    return flux_checks(where/(home+'_samples.csv.gz'),targets,links,fits,windows,clocks,extra,False)


def resolved(preview=False):
    base=OUT/'smoke/resolved_light' if preview else CAT
    targets=table(base/'resolved_sources.csv.gz')
    links=by_columns(base/'resolved_links.csv.gz','origin parent key')
    windows=by_columns(base/'resolved_epochs.csv.gz','clock band mask transit_id')
    fits=by_columns(base/'resolved_tests.csv.gz','clock band mask')
    near=defaultdict(set)
    for sid,q in targets.items():
        assert sid!=q['parent'] and float(q['separation_deg'])*3600.<=42.
        assert int(q['by_distance'])<=2 or int(q['by_magnitude'])<=3
        near[q['parent']].add(sid)
    assert len(near)==12 and len(targets)==41
    phases={}
    expected={}
    for (_,parent,_),link in links.items():
        p,c,w=map(float,[link[k] for k in ('period_days','center_btjd','width_days')])
        a=(parent,p,c,w)
        phase=link['phase']
        assert phases.setdefault(phase,a)==a and expected.setdefault(a,phase)==phase
    assert {k for k,_,_,_ in expected}==near.keys()
    clocks=defaultdict(set)
    for name,(parent,p,c,w) in phases.items():
        for sid in near[parent]:
            key=sid+'.'+name
            for b in ('g','bp','rp'):
                for mask in ('use','strict'):
                    m=fits[key,b,mask]
                    assert m['parent']==parent and m['source_id']==sid
                    assert m['phase']==name and m['target_tic']==targets[sid]['target_tic']
                    for k,y in zip(('period_days','center_btjd','width_days'),(p,c,w),strict=True):
                        close(m[k],y)
                    if m['nominal_rp_ppm']:
                        ratio=float(targets[sid]['rp_ratio'])
                        close(m['nominal_rp_ppm'],ratio*float(m['ppm']))
                        close(m['nominal_rp_error'],ratio*float(m['error_ppm']))
            clocks[sid].add(key)
    assert len(fits)==6*sum(map(len,clocks.values()))
    return flux_checks(base/'resolved_samples.csv.gz',targets,links,fits,windows,clocks,True,True)


def flux_checks(sample_path,targets,links,fits,windows,clocks,extra,resolved_targets,stream=None):
    groups=defaultdict(list)
    known=set()
    for r in (rows(sample_path) if stream is None else stream):
        sid,b,tid=r['source_id'],r['band'],r['transit_id']
        assert (sid,b,tid) not in known and sid in targets and str(int(tid))==tid
        known.add((sid,b,tid))
        # Approximate TCB minus TDB from the defining linear relation.
        t0=float(r['tcb_time'])-1802.5
        diff=1.550519768e-8*(2443144.5003725-2457000.-t0)-6.55e-5/86400.
        assert abs(float(r['btjd'])-t0-diff)<1.e-8
        if yes(r['strict']):
            assert yes(r['use'])
        if yes(r['use']):
            assert (b!='g' or int(r['n_ccd'])>=5) and int(r['ccd_flags_or'])&(256|8192)==0
            assert float(r['flux_error'])>0.
        for key in ['use','strict']:
            if yes(r[key]):
                groups[sid,b,key].append((float(r['btjd']),float(r['flux']),float(r['flux_error']),tid))
    for sid,q in targets.items():
        if not extra:
            assert len(clocks[sid])==int(q['clocks'])
        for b in ('g','bp','rp'):
            for key in ('use','strict'):
                prefix=b+'_'+key
                if not resolved_targets:
                    assert len(groups[sid,b,key])==int(q[prefix])
                    continue
                use=groups[sid,b,key]
                assert len(use)==int(q[prefix+'_count'])
                if use:
                    m=median(y for t,y,e,k in use)
                    if m>0.:
                        d=[y/m-1. for t,y,e,k in use]
                        close(m,q[prefix+'_median'])
                        close(1.482602218505602*median(map(abs,d)),q[prefix+'_mad'])
                        close(max(d),q[prefix+'_rise'])
                        close(min(d),q[prefix+'_fall'])
                        close(q[prefix+'_bright_btjd'],use[d.index(max(d))][0])
                        if q['rp_ratio']:
                            close(q[prefix+'_rise_rp_ppm'],max(d)*1.e6*float(q['rp_ratio']))
    found=0
    for (clock,b,mode),r in fits.items():
        sid=r['source_id']
        assert clock in clocks[sid] and b in ('g','bp','rp') and mode in ('use','strict')
        p,c,w=[float(r[k]) for k in ('period_days','center_btjd','width_days')]
        off,inside=[],[]
        series=groups[sid,b,mode]
        assert len(series)==int(r['usable'])
        for t,y,e,tid in series:
            n=round((t-c)/p)
            dt=t-(c+n*p)
            if abs(dt)>w:
                off.append((y,e))
                continue
            q=windows[clock,b,mode,tid]
            found+=1
            assert q['source_id']==sid and n==int(q['cycle'])
            close(q['btjd'],t)
            close(q['offset_days'],dt)
            assert yes(q['inside'])==(abs(dt)<w/2)
            if yes(q['inside']):
                inside.append((q,y,e,n))
        assert len(off)==int(r['off'])
        assert len(inside)==int(r['inside']) and len({n for q,y,e,n in inside})==int(r['visits'])
        if len(off)<10 or median(y for y,e in off)<=0.:
            assert not r['snr']
            continue
        ref=median(y for y,e in off)
        scale=1.e6/ref
        mad=median(abs(y-ref) for y,e in off)*1.482602218505602
        base=1.2533141373155*median(max(e,mad) for y,e in off)*scale/math.sqrt(len(off))
        close(ref,r['level'])
        close(mad*scale,r['mad_ppm'])
        close(base,r['base_error_ppm'])
        data=[]
        for v,y,s,n in inside:
            amp=(y-ref)*scale
            err=max(s,mad)*scale
            close(v['ppm'],amp)
            close(v['error_ppm'],err)
            data.append((amp,err,n))
        if not data:
            assert not r['snr']
            continue
        def score(omit=None):
            a=sum(x/e**2 for x,e,n in data if n!=omit)
            b=sum(1./e**2 for x,e,n in data if n!=omit)
            return a/b,math.sqrt(1./b+base**2)
        amp,err=score()
        close(r['ppm'],amp)
        close(r['error_ppm'],err)
        close(r['snr'],amp/err)
        cycles={n for x,e,n in data}
        if len(cycles)>1:
            z=[a/b for a,b in map(score,cycles)]
            close(min(z),r['min_loo_snr'])
            close(max(z),r['max_loo_snr'])
    assert found==len(windows)
    return dict(targets=len(clocks),samples=len(known),links=len(links),tests=len(fits),windows=found)


def beam(preview=False):
    path=OUT/'smoke/beam_fit' if preview else CAT
    ca=OUT/'smoke/ca_spectra' if preview else CAT
    orbits=table(ca/'ca_orbits.csv.gz','model')
    names='model band quality fit'
    tests=by_columns(path/'beam_tests.csv.gz',names)
    sums=defaultdict(list)
    for r in rows(path/'beam_days.csv.gz'):
        key=tuple(r[k] for k in names.split())
        assert key in tests
        sums[key].append(r)
    assert sums.keys()=={k for k,r in tests.items() if r['status']=='measured'}
    for (key,band,quality,fit),r in tests.items():
        assert orbits[key]['source_id']==r['source_id']
        close(orbits[key]['expected_k'],r['expected_k'])
        assert fit in ('all','away','tide','annual','season' if band.startswith('ztf') else 'angle')
        if fit in ('tide','away','annual'):
            assert int(r['retained'])==int(r['total'])-int(r['masked'])
        if r['status']!='measured':
            continue
        days=sums[key,band,quality,fit]
        count=int(r['n'])
        n=int(r['blocks'])
        assert len(days)==len({x['btjd_day'] for x in days})==n
        assert sum(int(x['samples']) for x in days)==count==int(r['retained'])
        b=math.fsum(float(x['precision']) for x in days)
        a=math.fsum(float(x['numerator']) for x in days)
        close(a/b,r['beta'])
        close(1./math.sqrt(b),r['formal'])
        p=int(r['parameters'])
        model=a/b
        influences=[]
        for v in days:
            z=float(v['numerator'])-float(v['precision'])*model
            close(z/b,float(v['residual_moment'])/b)
            influences.append(z/b)
        corr=n/(n-1)*(count-1)/(count-p)
        cluster=math.sqrt(math.fsum(u*u for u in influences)*corr)
        close(cluster,r['cluster'])
        close(max(map(abs,influences)),r['max_day'])
        uncertainty=max(cluster,b**-.5)
        close(model/uncertainty,r['snr'])
        scale=float(r['expected_k'])*1.e6/299792.458
        close(scale*float(r['reference']),r['expected_ppm'])
        close(scale*model,r['ppm'])
        close(scale*uncertainty,r['error_ppm'])
    return dict(stars=len({r['source_id'] for r in tests.values()}),tests=len(tests),measured=len(sums),
                days=sum(map(len,sums.values())))


def wider(preview=False):
    """Rebuild all field associations from the TAP responses and the field CSVs."""
    import csv
    from . import ROOT,load
    dest=OUT/'smoke/wider_periods' if preview else CAT
    meta=load((dest if preview else OUT/'wider_periods')/'checks.json')
    catalog=table(CAT/'census.csv.gz')
    targets={r['source_id'] for r in rows(CAT/'gaia_predictions.csv.gz')}
    fields=table(dest/'wider_summary.csv')
    assert fields.keys()==targets and len(targets)==1080
    locations={}
    old=set()
    added=set()
    periods=defaultdict(set)
    rate=1.-1.550519768e-8
    for path in meta['inputs']:
        file=ROOT/path
        sid=file.parent.name
        if file.name=='field.csv' and sid in targets:
            if sid in locations:
                assert locations[sid]==file
            locations[sid]=file
        if file.suffix!='.csv' or sid!='queries':
            continue
        before=file.parent.parent.name=='period_tables'
        assert before or file.parent.parent.name=='wider_periods'
        members=set()
        with file.open(encoding='utf-8-sig') as f:
            for rec in csv.DictReader(f):
                other=rec['source_id']
                assert other==str(int(other))
                members.add(other)
                if rec['frequency']:
                    periods[other].add(('eb',rate/float(rec['frequency'])))
                for origin in ('rvs','bh','nss','supp'):
                    p=rec[origin+'_period']
                    if p:
                        periods[other].add((origin,float(p)*rate))
        assert members.isdisjoint(old) and members.isdisjoint(added)
        (old if before else added).update(members)
    assert locations.keys()==targets and len(old)==143123 and len(added)==133741
    assert catalog.keys()<=old
    by=defaultdict(dict)
    matches=[]
    totals=Counter()
    for r in rows(dest/'wider_members.csv.gz'):
        sid,member=r['source_id'],r['member']
        assert yes(r['self'])==(sid==member)
        assert yes(r['previous_query'])==(member in old)
        for k in ('tic_id','sample','no_nss_solution','new_source','period_days'):
            assert r[k]==catalog[sid][k]
        close(r['field_radius'],90.)
        p=float(r['field_period_days'])
        key=member,r['catalog'],p
        assert key not in by[sid]
        by[sid][key]=float(r['separation_arcsec'])
        ratio=p/float(catalog[sid]['period_days'])
        factor=min((.5,1.,2.),key=lambda x:abs(ratio/x-1.))
        close(r['multiple'],factor)
        close(r['relative'],ratio/factor-1.)
        assert yes(r['near'])==(abs(ratio/factor-1.)<=.01)
        if yes(r['near']) and member!=sid:
            matches.append(r)
        totals[r['catalog']]+=1
    assert matches==list(rows(dest/'wider_matches.csv'))
    all_ids=set()
    near=defaultdict(set)
    inner=defaultdict(set)
    for v in matches:
        sid=v['source_id']
        near[sid].add(v['member'])
        if float(v['separation_arcsec'])<=42.:
            inner[sid].add(v['member'])
    n=0
    for sid,f in fields.items():
        group={r['source_id']:float(r['separation_deg'])*3600. for r in rows(locations[sid])
               if float(r['separation_deg'])*3600.<=90.}
        assert sid in group and group.keys()<=old|added
        all_ids.update(group)
        n+=len(group)
        count=sum(len(periods[k]) for k in group)
        assert len(by[sid])==int(f['periods'])==count
        assert len(group)==int(f['members'])
        assert sum(k in added for k in group)==int(f['extra'])
        assert int(f['near42'])==sum(d<=42. and k!=sid for k,d in group.items())
        assert int(f['with_period'])==sum(bool(periods[k]) and k!=sid for k in group)
        assert int(f['coincidences'])==len(near.get(sid,()))
        assert int(f['inner_matches'])==len(inner.get(sid,()))
        for k,d in group.items():
            for name,p in periods[k]:
                close(d,by[sid][k,name,p])
    assert len(all_ids)==179706 and all_ids-old==added
    assert n==meta['summary']['members']
    return dict(stars=len(targets),sources=len(all_ids),links=n,periods=totals.total(),
                matches=len(matches),affected=len(near),inner=len(inner),catalogs=dict(totals))

def coverage(preview=False):
    """Check the three disjoint routes from Gaia epoch bundles to coverage clocks."""
    root=OUT/'smoke' if preview else OUT
    where=root/'coverage_light' if preview else CAT
    tests_path=root/'coverage_windows' if preview else CAT
    routes=table(where/'coverage_routes.csv.gz')
    census={r['source_id']:r for r in rows(CAT/'census.csv.gz') if r['control_tic'] or (
            yes(r['no_nss_solution']) and (int(r['window_repeat6_draws'] or 0)>0 or
            (r['primary_scale']=='solar_filter_only' and int(r['total_sectors']))))}
    assert census.keys()==routes.keys() and len(routes)==659
    assert Counter(v['route'] for v in routes.values())=={'gaia_light':157,'extra_light':110,'coverage_light':392}
    loaded={}
    inputs=[]
    for stage in ('gaia_light','extra_light','coverage_light'):
        parent=root/stage if preview and stage!='gaia_light' else CAT
        inventory=table(parent/(stage+'_targets.csv.gz'))
        needed={s for s in routes if routes[s]['route']==stage}
        if not preview:
            assert needed<=inventory.keys()
            if stage=='coverage_light':
                assert needed==inventory.keys()
        group=needed&inventory.keys()
        for sid in group:
            q,r=inventory[sid],routes[sid]
            c=census[sid]
            assert all(q[k]==r[k]==c[k] for k in ('tic_id','new_source','no_nss_solution'))
            assert all(q[k]==r[k] for k in ('has_epoch_photometry','has_epoch_rvs','has_rvs'))
            assert r['cohort']==('control' if c['control_tic'] else
                          'gravity' if c['primary_scale']=='solar_filter_only' else 'opportunity')
            assert sid not in loaded
            loaded[sid]=q
        inputs.append((parent/(stage+'_samples.csv.gz'),group))
    assert preview or loaded.keys()==routes.keys()

    def samples():
        for path,subset in inputs:
            count=Counter()
            for x in rows(path):
                sid=x['source_id']
                if sid in subset:
                    count[sid]+=1
                    assert loaded[sid]['tic_id']==x['tic_id']
                    yield x
            for s in subset:
                if 'samples' in loaded[s]:
                    assert int(loaded[s]['samples'])==count[s]

    links=by_columns(tests_path/'coverage_links.csv.gz','origin source_id key')
    fits=by_columns(tests_path/'coverage_tests.csv.gz','clock band mask')
    windows=by_columns(tests_path/'coverage_windows.csv.gz','clock band mask transit_id')
    clocks=defaultdict(set)
    distinct={}
    found=set()
    for stage,file in [('gravity_grid','gravity_winners'),('opportunity_epochs','opportunity_predictions'),
                       ('opportunity_ranks','opportunity_rank_peaks'),('opportunity_lens','opportunity_lens_fits'),
                       ('opportunity_native','opportunity_native_fits')]:
        parent=root/stage if preview else CAT
        for r in rows(parent/(file+'.csv.gz')):
            sid=r['source_id']
            if sid not in loaded:
                assert preview
                continue
            if stage=='opportunity_epochs':
                if r['velocity_mask']!='valid' or r['geometry']!='central' or not yes(r['eligible']):
                    continue
                name,width,sign=r['prediction'],r['central_width_days'],''
            else:
                name,width,sign=r['test_id'],r['duration_days'],r['sign']
            key=(stage,sid,name)
            assert key not in found
            found.add(key)
            e=links[key]
            assert e['tic_id']==r['tic_id'] and e['sign']==sign
            clocks[sid].add(e['clock'])
            values=(float(r['period_days']),float(r['center_btjd']),float(width))
            assert distinct.setdefault((sid,)+values,e['clock'])==e['clock']
            for b in ('g','bp','rp'):
                for mask in ('use','strict'):
                    f=fits[e['clock'],b,mask]
                    assert f['source_id']==sid and f['route']==routes[sid]['route']
                    for k,x in zip(('period_days','center_btjd','width_days'),values,strict=True):
                        close(f[k],x)
                        close(e[k],x)
    assert links.keys()==found and len(distinct)==len(set(distinct.values()))
    assert len(fits)==len(distinct)*6
    out=flux_checks(None,loaded,links,fits,windows,clocks,True,False,stream=samples())
    out.update(routes=len(routes),loaded=len(loaded),clocks=len(distinct))
    return out
