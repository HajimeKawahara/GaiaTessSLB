"""Recount the external spectroscopy and reconstruct velocity predictions."""
from collections import Counter,defaultdict
from datetime import datetime
import math

from . import CAT,OUT
from .rechecks import by_columns
from .validate import table,rows,yes,close


def by_stars(data):
    result=defaultdict(list)
    for q in data:
        result[q['source_id']].append(q)
    return result


def archive():
    stars=table(CAT/'external_sources.csv')
    all_visits=by_columns(CAT/'external_visits.csv.gz','source_id catalog row')
    cones=table(CAT/'external_coverage.csv')
    assert cones.keys()==stars.keys()
    chosen={r['source_id'] for name in ('pulse_panel','wd_clocks') for r in rows(CAT/(name+'.csv'))
            if yes(r['primary'])}
    assert len(stars)==61 and len(chosen)==54 and chosen<=stars.keys()
    for sid,r in stars.items():
        data=Counter(q.split('/')[-1] for k,q,_ in all_visits if k==sid)
        assert sum(data.values())==int(r['total'])
        for survey in ('dr11sl','dr11l','dr11m','allvis','ravedr6'):
            assert data[survey]==int(r[survey])
    times=by_columns(CAT/'external_times.csv','survey visit')
    dr11=Counter(q['ObsID'] for q in all_visits.values() if q['catalog'].startswith('V/162/'))
    others={q['Visit'] or q['ObsID'] for q in all_visits.values() if not q['catalog'].startswith('V/162/')}
    for (survey,key),r in times.items():
        sep=float(r['separation_arcsec'])
        assert float(r['earliest'])<=float(r['btjd'])<=float(r['latest'])
        assert abs(1440*(float(r['alternate'])-float(r['btjd']))-float(r['alternate_minutes']))<.15
        assert float(r['error'])>0. and math.isfinite(float(r['velocity']))
        if survey.startswith('LAMOST'):
            assert dr11.pop(key,0)==int(r['dr11_rows'])
            match=sep<3. and r['gaia_id']==r['source_id'] and abs(float(r['g_mag'])-float(r['gaia_g']))<.25
            assert ('fiber' in r['flags'].split('|'))==bool(int(r['fiber_mask']))
            if survey.endswith('MRS'):
                assert ('arm_times' in r['flags'])==(float(r['arm_difference_minutes'])>5.)
            else:
                assert ('header_times' in r['flags'])==(abs(float(r['alternate_minutes']))>30.)
        else:
            others.remove(key)
            match=sep<1.2
        assert yes(r['associated'])==match
        assert yes(r['clean'])==(match and not r['flags'])
        assert r['tic_id']==stars[r['source_id']]['tic_id']
    assert not dr11 and not others
    records=by_stars(times.values())
    for sid,q in cones.items():
        assert int(q['matched'])==sum(yes(r['associated']) for r in records[sid])
        assert int(q['cone'])==len(records[sid])
        assert int(q['clean'])==sum(yes(r['clean']) for r in records[sid])
    galah=table(CAT/'external_galah.csv.gz','visit')
    gstars=table(CAT/'external_hermes.csv.gz')
    for q in galah.values():
        sep=float(q['separation_arcsec'])
        assert sep<=8. and bool(q['visit']) and q['survey']=='GALAH'
        assoc=q['source_id']==q['gaia_dr3'] and sep<3.
        assert yes(q['associated'])==assoc and yes(q['panel'])==(q['source_id'] in stars)
        valid=bool(q['velocity'] and q['error'] and 0.<float(q['error'])<math.inf)
        assert valid==yes(q['valid_velocity'])
        good=valid and q['rv_comp_nr']=='1' and q['setup']=='single'
        assert yes(q['clean'])==(assoc and good and all(int(q[k])==0 for k in
                ('flag_sp','flag_sp_fit','flag_red','flag_fe_h')))==(assoc and not q['flags'])
        close(float(q['latest'])-float(q['earliest']),1/12)
    for q in list(times.values())+list(galah.values()):
        utc=datetime.fromisoformat(q['observed_utc'])
        delta=utc-datetime(2014,12,8,12)
        assert -450.<float(q['btjd'])*86400.-delta.total_seconds()<600.
    grouped=by_stars(galah.values())
    assert grouped.keys()==gstars.keys()
    for sid,items in grouped.items():
        q=gstars[sid]
        good=[r for r in items if yes(r['clean'])]
        assert int(q['cone'])==len(items) and int(q['clean'])==len(good)
        assert int(q['multiple'])==sum(yes(r['associated']) and int(r['rv_comp_nr'])>1 for r in items)
        assert int(q['associated'])==sum(yes(r['associated']) for r in items)
        if len(good)>1:
            for name,column in [('span_days','btjd'),('range_kms','velocity')]:
                val=[float(r[column]) for r in good]
                close(q[name],max(val)-min(val))
    clean=[r for r in times.values() if yes(r['clean'])]
    good=[r for r in gstars.values() if int(r['clean'])]
    assert len(times)==25 and len(clean)==13 and len(good)==2147
    return dict(stars=len(stars),rows=len(all_visits),visits=len(times),
                associated=sum(yes(q['associated']) for q in times.values()),
                clean_visits=len(clean),clean_stars=len(by_stars(clean)),galah=len(galah),
                galah_stars=len(gstars),galah_matched=sum(bool(int(q['associated'])) for q in gstars.values()),
                galah_clean=len(good),galah_clean_no_nss=sum(yes(q['no_nss_solution']) for q in good))


def lrs():
    data=by_stars(rows(CAT/'external_ccf.csv.gz'))
    bands=by_stars(rows(CAT/'external_bands.csv'))
    info=table(CAT/'external_lrs.csv')
    times=by_columns(CAT/'external_times.csv','survey visit')
    assert data.keys()==bands.keys()==info.keys() and len(info)==3
    for sid,q in info.items():
        a,b=[times['LAMOST LRS',q[k]] for k in ('first','second')]
        close(float(b['velocity'])-float(a['velocity']),q['pipeline'])
        assert yes(q['clean'])==(yes(a['clean']) and yes(b['clean']))
        assert abs(float(q['inject_m125'])+125.)<.1 and abs(float(q['inject_p125'])-125.)<.1
        assert len(bands[sid])==int(q['bands'])
        assert sum(int(v['pixels']) for v in bands[sid])==int(q['pixels'])
        grid=data[sid]
        assert list(map(lambda v:int(float(v['lag'])),grid))==list(range(-360,361,2))
        for r in grid:
            y=[float(r['band_'+x['band']]) for x in bands[sid]]
            close(sum(y)/len(y),r['correlation'])
            assert all(abs(v)<=1.000001 for v in y)
        for note,column in [(q,'correlation')]+[(v,'band_'+v['band']) for v in bands[sid]]:
            k=max(range(len(grid)),key=lambda i:float(grid[i][column]))
            close(note['peak'],grid[k][column])
            shift=float(grid[k]['lag'])
            if 0<k<len(grid)-1:
                a,b,c=[float(grid[i][column]) for i in [k-1,k,k+1]]
                shift+=(c-a)/(2*b-c-a)
            close(note['shift'],shift)
    return dict(pairs=len(info),bands=sum(map(len,bands.values())),clean=sum(yes(q['clean']) for q in info.values()))


def velocity_at(r,t):
    # Independent bisection including the primary light delay where used.
    p,k,e,w,tp=[float(r[x]) for x in ('period','semi','e','omega','tp')]
    mean=math.remainder(t-tp,p)*math.tau/p
    lo,hi=-4.,4.
    c,s=math.cos(w),math.sin(w)
    q=math.sqrt(1.-e**2)
    light=k*q/299792.458 if r.get('stage')=='lead_dynamics' else 0.
    for _ in range(60):
        u=(lo+hi)*.5
        delay=light*((math.cos(u)-e)*s+q*math.sin(u)*c)
        if u-e*math.sin(u)+delay<mean:
            lo=u
        else:
            hi=u
    return k*q*(q*c*math.cos(u)-s*math.sin(u))/(1.-e*math.cos(u))


def linked():
    data=by_columns(CAT/'external_times.csv','survey visit')
    data.update(by_columns(CAT/'external_galah.csv.gz','survey visit'))
    return {k:v for k,v in data.items() if yes(v['associated']) and v['velocity'] and v['error']}


def pair(q,data):
    a,b=[data[q['survey'],q[x]] for x in ('first','second')]
    assert a['source_id']==q['source_id']==b['source_id']
    assert yes(q['clean'])==(yes(a['clean']) and yes(b['clean']))
    close(q['days'],float(b['btjd'])-float(a['btjd']))
    close(q['error'],math.hypot(float(b['error']),float(a['error'])))
    close(q.get('observed') or q['measured'],float(b['velocity'])-float(a['velocity']))
    return a,b


def nodes():
    data=linked()
    stats=by_columns(CAT/'external_nodes.csv','survey first second subset')
    clocks=table(CAT/'pulse_panel.csv','test_id')
    clocks.update(table(CAT/'wd_clocks.csv','test_id'))
    tests=by_columns(CAT/'external_samples.csv','survey first second test_id')
    pairs=set()
    for (s,a,b,what),q in stats.items():
        pair(q,data)
        pairs.add((s,a,b))
        assert q['control_tic'] or yes(q['no_nss_solution'])
        if int(q['n']):
            assert 0<=int(q['below_observed_abs'])<=int(q['n'])
            assert float(q['abs025'])<=float(q['abs500'])<=float(q['abs975'])
            if what=='all':
                close(q['q500'],0.)
                close(q['q025'],-float(q['q975']))
    for (s,i,j,key),q in tests.items():
        assert (s,i,j) in pairs
        a,b=pair(q,data)
        p=clocks[key]
        assert all(p[k]==q[k] for k in ('source_id','sign','draw','branch','model','grid','primary'))
        for f,g in [('period','period_days'),('mass','m2'),('center','center_btjd')]:
            close(q[f],p[g])
        dv=velocity_at(q,float(b['btjd']))-velocity_at(q,float(a['btjd']))
        close(dv,q['predicted'])
        close(q['residual'],float(q['observed'])-dv)
        assert float(q['minimum'])<=dv+1.e-6 and float(q['maximum'])>=dv-1.e-6
    clean=[q for q in stats.values() if q['subset']=='all' and yes(q['clean'])]
    assert len(pairs)==24 and len(stats)==len(pairs)*4
    return dict(pairs=len(pairs),clean_pairs=len(clean),stars=len(by_stars(stats.values())),
                clocks=len({q['test_id'] for q in tests.values()}),tests=len(tests))


def velocity(preview=False):
    data=linked()
    place=OUT/'smoke/external_velocity' if preview else CAT
    keys='stage test_id condition'
    models=by_columns(place/'external_velocity.csv',keys)
    tests=by_columns(place/'external_predictions.csv',keys+' survey visit')
    pairs=by_columns(place/'external_differences.csv',keys+' survey first second')
    totals=Counter()
    counts=Counter()
    clean=Counter()
    clean_pairs=Counter()
    for (*key,survey,obs),q in tests.items():
        k=tuple(key)
        v=data[survey,obs]
        m=models[k]
        assert q['source_id']==v['source_id']==m['source_id']
        assert all(q[a]==v[a] for a in ('tic_id','clean','flags'))
        totals[k]+=1
        clean[k]+=yes(q['clean'])
        for field in ('btjd','velocity','error'):
            close(q[field],v[field])
        pred=velocity_at(m,float(q['btjd']))
        close(pred,q['relative'])
        close(velocity_at(m,float(v['alternate'])),q['alternate'])
        assert float(q['minimum'])<=pred+1.e-6 and float(q['maximum'])>=pred-1.e-6
        if m['gamma']:
            close(pred+float(m['gamma']),q['absolute'])
            close(float(q['velocity'])-float(q['absolute']),q['residual'])
        else:
            assert not q['absolute'] and not q['residual']
    for (*key,survey,i,j),q in pairs.items():
        a,b=pair(q,data)
        k=tuple(key)
        dv=float(tests[k+(survey,j)]['relative'])-float(tests[k+(survey,i)]['relative'])
        close(q['predicted'],dv)
        close(q['residual'],float(q['measured'])-dv)
        close(q['opposite_residual'],float(q['measured'])+dv)
        if q['ccf_shift']:
            close(q['ccf_residual'],float(q['ccf_shift'])-dv)
        counts[k]+=1
        clean_pairs[k]+=yes(q['clean'])
    for k,m in models.items():
        assert int(m['visits'])==totals[k] and int(m['clean_visits'])==clean[k]
        assert int(m['pairs'])==counts[k] and int(m['clean_pairs'])==clean_pairs[k]
    return dict(models=len(models),predictions=len(tests),pairs=len(pairs),
                stars=len(by_stars(models.values())),observed=len({k[-2:] for k in tests}))


def templates(preview=False):
    base=OUT/'smoke/rvs_templates' if preview else CAT
    keys='tic_id reference band mask model'
    profiles=by_columns(base/'rvs_profiles.csv.gz',keys)
    bank=by_stars(rows(base/'rvs_templates.csv.gz'))
    assert len(bank)==3
    for block in bank.values():
        assert [int(r['bin']) for r in block]==list(range(961))
        for j,r in enumerate(block):
            close(r['wave'],846.+.025*j)
            assert int(r['retained'])>0 and math.isfinite(float(r['smooth']))
    catalog=table(CAT/'ca_orbits.csv.gz','model')
    lead=table(CAT/'lead_orbits.csv','model_id')
    times=by_columns(CAT/'ca_epochs.csv.gz','tic_id transit_id')
    curves=defaultdict(dict)
    for r in rows(base/'rvs_curves.csv.gz'):
        key=tuple(r[k] for k in keys.split())
        k=float(r['k'])
        assert k not in curves[key]
        curves[key][k]=(float(r['score']),float(r['gamma']))
    joined=defaultdict(dict)
    for r in rows(base/'rvs_transits.csv.gz'):
        key=tuple(r[k] for k in keys.split())
        t=r['transit_id']
        orig=times[r['tic_id'],t]
        assert t not in joined[key] and yes(orig['usable'])
        assert r['mask']=='all' or yes(orig['clean'])
        close(r['btjd'],orig['btjd'])
        assert r['reference']!=r['tic_id']
        model=r['model']
        if r['mode']=='physical':
            item=lead[model]
            ref=dict(period=item['period_days'],semi=item['K'],e=item['e'],omega=item['omega'],
                     tp=item['periastron_btjd'],stage='lead_dynamics')
        else:
            item=catalog[model]
            ref=dict(period=item['period_days'],semi=item['expected_k'],e=item['eccentricity'],
                     omega=item['omega_rad'],tp=item['periastron_btjd'])
        close(ref['semi'],r['expected_k'])
        close(r['velocity'],velocity_at(ref,float(r['btjd'])))
        assert r['source_id']==orig['source_id']==item['source_id']
        joined[key][t]=r
    assert profiles.keys()==joined.keys()==curves.keys() and len(profiles)==268
    control=set()
    edge=0
    for key,r in profiles.items():
        tic,ref,band,mask,model=key
        data=joined[key].values()
        assert len(data)==int(r['n'])
        vals=curves[key]
        k=float(r['expected_k'])
        assert set(vals)==set(range(-130,131))|{k,-k}
        peak=max(v[0] for v in vals.values())
        assert 0<=int(r['above_reverse'])<=int(r['trials']) and 0<=int(r['above_zero'])<=int(r['trials'])
        assert 0<=int(r['omit_above'])<=int(r['blocks'])
        close(peak,r['free_z'])
        for tag,amp in [('free',float(r['free_k'])),('predicted',k),('reverse',-k),('constant',0.)]:
            z,g=vals[amp]
            close(z,r[tag+'_z'])
            close(g,r[tag+'_gamma'])
            if tag!='free':
                num=sum(float(v[tag+'_num']) for v in data)
                den=sum(float(v[tag+'_den']) for v in data)
                close(z,num/math.sqrt(den))
                close(r[tag+'_scale'],num/den)
        if band=='full' and mask=='all' and r['mode']=='central':
            if r['control_tic']:
                assert float(r['free_k'])>0. and abs(float(r['free_k'])-k)<3.
                control.add(tic)
            assert not yes(r['boundary']) and not yes(r['predicted_edge'])
        edge+=yes(r['boundary'])
    assert len(control)==4
    return dict(stars=len({k[0] for k in profiles}),templates=len(bank),cases=len(profiles),
                records=sum(map(len,joined.values())),controls=len(control),edge=edge)
