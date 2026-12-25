"""Independently verify selected clocks, signed scores and comparison counts."""
from collections import Counter,defaultdict
import math

import numpy as np
from . import CAT,OUT
from .rechecks import by_columns
from .validate import rows,table,yes,close


def heights(test,visits):
    p,c,w=(float(test[k]) for k in ('period_days','center_btjd','duration_days'))
    n=int(test['separation'])
    sign=int(test['sign'])
    expected=float(test['nominal_days'])
    error=float(test['sigma_days'])
    d=(p-expected)/error
    close(d,test['period_sigma'])
    assert abs(d)<=3.000001 and .5<=p/expected<=1.5000001 and w<.12*p
    a,b=map(float,(test['earlier'],test['later']))
    assert b>a and n>=1 and abs(b-a-n*p)<=.5*w+1.e-8
    joint=test['mission']=='joint'
    if not joint:
        assert abs(n-max(1,math.floor((b-a)/expected+.5)))<=1
    else:
        anchors={int(r['cycle']):int(r['sector']) for r in visits if yes(r['anchor'])}
        assert anchors[0]<0<anchors[n]
        low=max(expected-3*error,expected*.5,w/.12)
        high=min(expected+3*error,1.5*expected)
        close(p,min(high,max(low,(b-a)/n)))
    close(.5*(a+b-n*p),c)
    assert len(visits)==int(test['selected'])==len({int(v['cycle']) for v in visits})
    assert {int(v['cycle']) for v in visits if yes(v['anchor'])}=={0,n}
    raw=[]
    active=[]
    for v in visits:
        assert all(v[k]==test[k] for k in ('sign','test_id','source_id','tic_id'))
        t=c+p*int(v['cycle'])
        close(v['center_btjd'],t)
        assert abs(float(v['grid_btjd'])-t)<=.5*float(v['step'])+2.e-9
        assert .78<=float(v['grid_coverage'])<=1.22
        z=sign*float(v['grid_ppm'])/float(v['grid_error'])
        if yes(v['anchor']):
            assert z>=2.-1.e-8
        raw.append(max(-12.,min(12.,z)))
        if v['status']=='measured':
            close(v['ppm'],float(v['raw_ppm'])-float(v['bias'])*float(v['formal_ppm']))
            close(v['error'],float(v['formal_ppm'])*float(v['scatter']))
            close(v['z'],float(v['ppm'])/float(v['error']))
            active.append(v)
        else:
            assert v['status']=='gap'
    total=math.fsum(raw)
    score=min(total/math.sqrt(len(raw)),(total-max(raw))*math.sqrt(2./(len(raw)-1)))
    if joint:
        close(score-d*d/8.,test['pooled'])
        for name,before in (('archive',True),('tess',False)):
            items=[r for r in visits if (int(r['sector'])<0)==before]
            group=[x for x,r in zip(raw,visits,strict=True) if (int(r['sector'])<0)==before]
            assert int(test[name+'_selected'])==len(items)==len(group)
            score=min(score,math.sqrt(2./len(group))*math.fsum(group))
            measurements=[t for t in items if t['status']=='measured']
            assert len(measurements)==int(test[name+'_measured'])
            if measurements:
                sum_w=math.fsum(float(r['error'])**-2 for r in measurements)
                sum_x=math.fsum(float(r['ppm'])*float(r['error'])**-2 for r in measurements)
                close(sum_x/sum_w,test[name+'_ppm'])
                close(sum_w**-.5,test[name+'_error'])
                close(sign*sum_x/sum_w**.5,test[name+'_z'])
                assert int(test[name+'_positive'])==sum(sign*float(r['ppm'])>0 for r in measurements)
    close(score-d*d/8.,test['score'])
    assert len(active)==int(test['measured'])
    if active:
        strongest=max(active,key=lambda v:sign*float(v['z']))
        assert sum(sign*float(x['ppm'])>0. for x in active)==int(test['positive'])
        for k,a in [('z',active),('drop1',[v for v in active if v is not strongest]),
                    ('away',[v for v in active if v['sector']!=strongest['sector']])]:
            if not a:
                assert not test[k]
                continue
            weight=math.fsum(float(v['error'])**-2 for v in a)
            amp=math.fsum(float(v['ppm'])/float(v['error'])**2 for v in a)
            close(sign*amp/math.sqrt(weight),test[k])
            if k=='z':
                close(amp/weight,test['ppm'])
                close(1./math.sqrt(weight),test['error'])
                close(math.fsum(((float(v['ppm'])-amp/weight)/float(v['error']))**2 for v in a),test['chi2'])
    for label,column in [('','snr'),('far_','remote_snr')]:
        ok=[v for v in visits if v['local_status']=='measured' and v['local_'+label+'ppm']]
        if ok:
            weight=sum(float(v['local_'+label+'error'])**-2 for v in ok)
            amp=sum(float(v['local_'+label+'ppm'])/float(v['local_'+label+'error'])**2 for v in ok)
            close(amp/math.sqrt(weight),test['local_'+column])


def verify(program,preview=False):
    label='pair_'+program
    base=(OUT/'smoke' if preview else OUT)/label
    root=base if preview else CAT
    path=lambda key:root/(label+'_'+key+'.csv.gz')
    stars=table(path('stars'))
    census=table(CAT/'census.csv.gz')
    if program=='tess':
        expected={s for s,q in census.items() if int(q['total_sectors']) and
                  (yes(q['no_nss_solution']) or q['control_tic'] or q['tic_id'] in
                  ('274625582','232617745','425703690'))}
        assert len(expected)==9802
    else:
        src=table((OUT/'smoke/kepler_light' if preview else CAT)/'kepler_coverage.csv')
        expected=set(src) if program=='kepler' else {
            s for s,q in src.items() if int(q['usable']) and int(q['total_sectors'])}
    assert stars.keys()<=expected and (preview or stars.keys()==expected)
    for s,r in stars.items():
        q=census[s]
        assert all(q[k]==r[k] for k in ('new_source','no_nss_solution','tic_id','total_sectors','flag_bits'))
        close(r['nominal_days'],q['period_days'])
        close(r['sigma_days'],q['period_error_days'])
        if program=='tess':
            assert r['sections']==r['total_sectors'] and yes(r['reference'])==bool(q['control_tic'])
        else:
            used=int(src[s]['usable']) if program!='archive' else 0
            used+=int(q['total_sectors']) if program!='kepler' else 0
            assert int(r['sections'])==used and r['reference']==src[s]['reference']
            if program!='kepler':
                assert r['early']==src[s]['mission'] and r['archive_sections']==src[s]['usable']
    noise=list(rows(path('noise')))
    assert Counter(r['source_id'] for r in noise)==Counter({s:int(r['sections']) for s,r in stars.items()})
    assert Counter(r['source_id'] for r in noise if r['status']=='measured')==Counter(
        {s:int(r['used']) for s,r in stars.items()})
    with np.load(base/'scores.npz') as f:
        ids=[str(s) for s in f['source_id']]
        matrix=f['scores']
    assert ids==list(stars)
    trials=matrix.shape[1]-1
    assert (preview or trials==1023) and np.isfinite(matrix).all() and matrix.shape==(len(stars),trials+1,2)
    selected=table(path('tests'),'test_id')
    by_star=defaultdict(list)
    tally=Counter()
    pairs=Counter()
    all_keys=set()
    for q in rows(path('filters')):
        s,k=q['source_id'],q['test_id']
        assert k not in all_keys
        all_keys.add(k)
        if program=='joint':
            old,late=int(q['archive_available']),int(q['tess_available'])
            assert old+late==int(q['available'])<=6*int(q['sections'])
            assert int(q['seeds'])==min(16,old)+min(16,late)
        else:
            assert int(q['seeds'])==min(32,int(q['available']))<=6*int(q['sections'])
        tally[s]+=1
        pairs[s]+=int(q['pairs'])
        assert (k in selected)==yes(q['retained'])==bool(int(q['pairs']))
        if k in selected:
            r=selected[k]
            assert r['sign']==q['sign'] and r['source_id']==s
            close(r['duration_days'],q['width'])
            close(r['score'],q['score'])
            by_star[s,q['sign']].append(r)
    assert selected.keys()<=all_keys
    # Iterate file order once so that every visit belongs to a single test.
    from itertools import groupby
    measured=set()
    total=0
    for k,group in groupby(rows(path('visits')),lambda q:q['test_id']):
        assert k not in measured
        measured.add(k)
        block=list(group)
        total+=len(block)
        heights(selected[k],block)
    assert measured==selected.keys()
    for i,(s,q) in enumerate(stars.items()):
        assert int(q['widths'])*2==tally[s] and int(q['pairs'])==pairs[s]
        assert int(q['tests'])==len(by_star[s,'1'])+len(by_star[s,'-1'])
        for h,(sign,tag) in enumerate((('1','rise'),('-1','dip'))):
            group=by_star[s,sign]
            v=matrix[i,:,h]
            if not group:
                assert v[0]==-10000. and not q[tag+'_test_id']
            else:
                top,=[r for r in group if yes(r['winner'])]
                assert q[tag+'_test_id']==top['test_id']
                close(v[0],top['score'])
                close(v[0],max(float(r['score']) for r in group))
            support=int(np.count_nonzero(v[1:]>-10000.))
            assert int(q[tag+'_support'])==support
            for r in group:
                ge=int(np.count_nonzero(v[1:]>=float(r['score'])-1.e-9))
                assert ge==int(r['ge'])
                close(r['tail'],(ge+1.)/(trials+1.))
                close(r['supported_tail'],(ge+1.)/(support+1.))
    if program=='archive' and not preview:
        shared={s for s,r in stars.items() if yes(r['no_nss_solution'])}
        known=table(CAT/'pair_tess_stars.csv.gz')
        assert shared<=known.keys()
        for s in shared:
            for col in ('widths','pairs','tests','used','rise_test_id','dip_test_id',
                        'rise_score','dip_score','rise_tail','dip_tail','rise_z','dip_z'):
                assert known[s][col]==stars[s][col]
    extremes=by_columns(path('extremes'),'group sign')
    for (g,sign),q in extremes.items():
        j=0 if sign=='1' else 1
        def member(s):
            r=stars[s]
            if g=='reference':
                return yes(r['reference'])
            return not yes(r['reference']) and (g=='all' or yes(r[g]))
        idx=[i for i,s in enumerate(ids) if member(s)]
        sample=[r for i in idx for r in by_star[ids[i],sign]]
        assert len(idx)==int(q['stars']) and len(sample)==int(q['tests'])
        assert sum(yes(r['winner']) for r in sample)==int(q['eligible'])
        high=matrix[idx].max(axis=0)
        if sample:
            close(q['score'],high[0,j])
        cuts=np.array([float(r['score'])-1.e-9 for r in sample])
        for col,values in [('tail',high[1:,j]),('either',high[1:].max(axis=1))]:
            ge=len(values)-np.searchsorted(np.sort(values),cuts,side='left')
            for r,k in zip(sample,ge,strict=True):
                close(r[g+'_'+col],(1.+k)/(1.+trials))
    return dict(stars=len(stars),trials=trials,tests=len(selected),visits=total,sections=len(noise),
                pairs=sum(pairs.values()),references=sum(yes(q['reference']) for q in stars.values()))


def labels(q,r,single):
    if single:
        flags=dict(support=yes(q['supported']))
    else:
        n=int(q['measured'])
        sign=int(q['sign'])
        read=lambda k:float(q[k]) if q[k] else -math.inf
        signed=lambda k:sign*float(q['local_'+k]) if q['local_'+k] else -math.inf
        full=n==int(q['selected'])
        recurrent=full and read('z')>=4 and read('drop1')>=2.5 and read('positive')>=max(2,.6*n)
        flank=(all(signed(k)>=1 for k in ('left','right','far_left','far_right'))
               and all(signed(k)>=2 for k in ('snr','remote_snr')))
        shape=recurrent and flank and read('chi2')<=5*(n-1)
        flags=dict(full=full,recurrent=recurrent,flanks=flank,shape=shape,
                   ranked=shape and read('tail')<=.05 and read('score')>0)
    if single or n:
        assert int(r['total_draws'])>=2
        near=any(float(r['d2_'+k])<=9 and float(r['concentration_'+k])>=.7 for k in '01')
        matches=[]
        for k in ('wd','point'):
            count,aligned,width,height,joint,moment=(int(r[k+'_'+x]) for x in (
                'draws','timing','duration','scale','joint','moment'))
            assert 0<=joint<=aligned<=count<=int(r['total_draws'])
            assert 0<=joint<=height<=width<=count
            assert 0<=moment<=height and (not moment or near)
            if joint:
                matches.append(k)
        assert matches==r['models'].split()
        matched=bool(matches)
        approximate=bool(int(r['wd_moment']) or int(r['point_moment']))
        assert matched==yes(r['matched']) and approximate==yes(r['moment'])
        if r['distance']:
            w=float(r['duration_days'])
            assert matched==(float(r['distance'])<=.5)
            assert int(r['draw']) in range(int(r['total_draws']))
            assert r['nearest'] in ('wd','point') and r['branch'] in ('0','1')
            close(r['distance'],max(abs(float(r[k])) for k in ('dt_a','dt_b'))/w)
            if not single:
                close(float(r['dt_a'])+int(r['separation'])*(float(r['p'])-float(r['period_days'])),
                      r['dt_b'])
            else:
                close(r['dt_a'],r['dt_b'])
            h=abs(float(r['amplitude_ppm'] if single else r['ppm']))
            assert .33<=h/float(r['height'])<=3 and .5<=float(r['width'])/w<=2
        else:
            assert not matched and not approximate
    else:
        assert not r['total_draws'] and not r['matched'] and not r['moment']
        matched=approximate=False
    if single:
        for k,name in (('aligned','timing'),('scaled','scale')):
            flags[k]=any(int(r[x+'_'+name])>0 for x in ('wd','point'))
        flags['possible']=flags['support'] and (matched or approximate)
        flags['direct']=flags['support'] and matched
    else:
        flags['possible']=flags['shape'] and (matched or approximate)
        flags['strict']=flags['ranked'] and (matched or approximate)
        flags['direct']=flags['ranked'] and matched
        flags['elsewhere']=flags['strict'] and read('away')>=2
    for k,v in flags.items():
        assert yes(r[k])==v,(k,q)
    return flags


def review(program,preview=False):
    name='pair_'+program
    stage=name+'_review'
    def path(job,base):
        return (OUT/'smoke'/job if preview else CAT)/base
    results={}
    for single in ([False,True] if program=='kepler' else [False]):
        key='event' if single else 'test_id'
        section='kepler_single' if single else name
        original=path('kepler_events','kepler_events.csv.gz') if single else path(name,name+'_tests.csv.gz')
        data=path(stage,section+'_review.csv.gz')
        counts=by_columns(path(stage,section+'_counts.csv'),'group sign')
        tally=Counter()
        sources=defaultdict(set)
        seen=set()
        for q,r in zip(rows(original),rows(data),strict=True):
            k=r[key]
            assert k not in seen
            seen.add(k)
            assert all(q[col]==r[col] for col in q.keys()&r.keys()),(q[key],r[key])
            flags=labels(q,r,single)
            if yes(r['reference']):
                groups=['reference']
            else:
                groups=['all']+[g for g in ('new_source','no_nss_solution') if yes(q[g])]
            for g in groups:
                for label,passed in dict(tests=True,**flags).items():
                    if label=='full' or not passed:
                        continue
                    cell=g,r['sign'],label
                    tally[cell]+=1
                    sources[cell].add(r['source_id'])
        assert len(counts)==8
        for (g,sgn),row in counts.items():
            for field in row.keys()-{'group','sign'}:
                label=field.removesuffix('_stars') if field!='stars' else 'tests'
                cell=g,sgn,label
                value=len(sources[cell]) if field.endswith('stars') else tally[cell]
                assert int(row[field])==value,(field,g,sgn,value,row[field])
        results[section]=dict(total=len(seen),**{
            field+'_'+sign:len(sources['all',s,field])
            for field in ('possible','direct') for s,sign in (('1','rise'),('-1','dip'))})
    return results


def panel():
    selected=table(CAT/'pair_panel.csv','test_id')
    source=table(CAT/'census.csv.gz')
    data=list(rows(CAT/'pair_tess_review.csv.gz'))
    def primary(q):
        return (yes(q['reference']) and yes(q['winner']) or yes(q['strict']) or
                (yes(q['shape']) and yes(q['matched'])) or
                (yes(q['ranked']) and float(q['z'])>=6 and float(q['tail'])<=.005))
    required={r['source_id'] for r in data if primary(r)}
    assert {q['test_id'] for q in data if q['source_id'] in required and
            (primary(q) or yes(q['winner']))}==selected.keys()
    for q in data:
        if q['test_id'] in selected:
            r=selected[q['test_id']]
            assert yes(r['primary'])==primary(q) and bool(r['selection'])==primary(q)
            assert all(r[k]==q[k] for k in r.keys()&q.keys())
            assert float(r['impact'])==.5
    visits=defaultdict(set)
    for r in rows(CAT/'pair_tess_visits.csv.gz'):
        if r['test_id'] in selected:
            visits[r['test_id']].add(int(r['cycle']))
    pulse={q['source_id'] for q in rows(CAT/'pulse_panel.csv')}
    wd={q['source_id'] for q in rows(CAT/'wd_panel.csv.gz') if yes(q['extra'])}
    for key,q in selected.items():
        s=q['source_id']
        r=source[s]
        assert q['tic_id']==r['tic_id']
        group=('opportunity' if r['control_tic'] or
               (yes(q['no_nss_solution']) and int(r['window_repeat6_draws'])) else
               'pulse' if s in pulse else 'wd' if s in wd else 'pair')
        assert group==q['route'] and len(visits[key])==int(q['n_epochs'])
        assert sorted(visits[key])==[int(i) for i in q['cycles'].split()]
    assert len(required)==73 and len(selected)==219
    return dict(stars=len(required),clocks=len(selected),primary=sum(yes(q['primary']) for q in selected.values()),
                sectors=sum(int(source[s]['total_sectors']) for s in required))


def findings(preview=False,wide=False):
    """Check the combined clock table and recount all overlapping subsets."""
    label='wide' if wide else 'pair'
    path=(OUT/'smoke'/(label+'_findings') if preview else CAT)
    records=table(path/(label+'_findings.csv'),'test_id')
    counts=by_columns(path/(label+'_outcomes.csv'),'group sign')
    panels=table(CAT/(label+'_panel.csv'),'test_id')
    assert records.keys()==panels.keys() and len(counts)==(20 if wide else 10)
    motion=defaultdict(list)
    bias=table(CAT/'wide_bias_tests.csv.gz','test_id') if wide else {}
    images,locations,orbits={},{},{}
    track=path/'wide_motion.csv.gz' if wide else CAT/'track_review.csv.gz'
    if not preview or track.exists():
        for q in rows(track):
            if q['sample_test']==('wide' if wide else 'paired'):
                motion[q['event_id']].append(q)
    native=CAT/('wide_native_profiles.csv.gz' if wide else 'pair_profiles.csv.gz')
    points=CAT/(label+'_location_summary.csv.gz')
    orbit=CAT/(label+'_orbits.csv')
    if not preview or native.exists():
        images=by_columns(native,'test_id mode')
    if not preview or points.exists():
        locations=by_columns(points,'test_id mode')
    if not preview or orbit.exists():
        orbits=table(orbit,'test_id')
    if not preview and wide:
        assert set(orbits)==set(records) and set(motion)<=set(records)
        assert all((k,m) in images for k in records for m in ('projection','deblended'))
        tests={(q['event_id'],q['query_sha256']):q for group in motion.values() for q in group}
        windows=by_columns(CAT/'wide_moving_windows.csv','event_id query_sha256')
        fits=by_columns(CAT/'wide_tracks_pulses.csv','event_id query_sha256')
        assert tests.keys()==windows.keys() and sum(map(len,motion.values()))==len(tests)
        for k,t in tests.items():
            assert all(windows[k][j]==t[j] for j in ('sector','source_id','cycle','center_btjd','profile_snr'))
            assert yes(t['near'])==(k in fits)
            assert yes(t['imaged'])==(k in fits and fits[k]['status']=='measured' and int(fits[k]['tracks'])>0)
            if yes(t['imaged']):
                assert yes(t['directed'])==(float(t['direction_snr'])>=3 and float(t['moving_snr'])>=5)
                for mode in ('raw','variable','derivative'):
                    close(fits[k][mode+'_snr'],t[mode+'_snr'])
                strength=max(abs(float(t[name+'_snr'])) for name in ('variable','derivative'))
                assert yes(t['attenuated'])==(yes(t['directed']) and float(t['raw_snr'])>=3 and strength<3)
    def same(q,r,prefix,fields):
        assert q['source_id']==r['source_id'] and q['tic_id']==r['tic_id']
        for k in fields.split():
            assert r[prefix+k]==q.get(k,''),(k,prefix,r['test_id'])
    for k,r in records.items():
        assert all(r[x]==v for x,v in panels[k].items())
        for m in ('projection','deblended'):
            if (k,m) in images:
                same(images[k,m],r,m+'_','ppm error z positive measured away drop1 local_z local_drop1 local_masked')
        if k in orbits:
            same(orbits[k],r,'orbit_','timing_checked central_delta fixed_delta central_mass central_width central_point_ppm central_wd_ppm')
        for mode,prefix in [('original','loc_'),('sky','sky_')]:
            if (k,mode) in locations:
                same(locations[k,mode],r,prefix,'radius east north z edge fit_r90 search_r90')
        assert len(motion[k])==int(r['moving_tests'])
        if motion[k]:
            assert yes(r['primary']) and yes(r['no_nss_solution'])!=wide and r['sign']=='1'
            if wide:
                assert len(motion[k])<=int(r['projection_measured']) and not yes(r['reference'])
            else:
                assert len(motion[k])==int(r['projection_measured'])
            assert sorted(int(q['sector']) for q in motion[k])
            for name in ['near','directed','attenuated','persists']:
                assert int(r['moving_'+name])==sum(yes(q[name]) for q in motion[k])
        def val(name):
            return float(r.get(name) or '-inf')
        def repeat(p):
            return val(p+'measured')>=2 and val(p+'positive')>=max(2,.6*val(p+'measured')) and (
                val(p+'z')>=3 and min(val(p+'drop1'),val(p+'away'))>=2)
        image,red,deblended=[repeat(x+'_') for x in ('projection','projection_local','deblended')]
        flanks=all(val('projection_local_'+s+'_pc4_lower_snr')>=1 for s in ('near','far'))
        stable=image and red and flanks
        checked=r.get('orbit_timing_checked')=='True' and r.get('orbit_constraint')=='fixed_clock'
        exact=checked and -1.e-4<=val('orbit_fixed_delta')<=9
        central=exact and -1.e-4<=val('orbit_central_delta')<=9
        spatial=val('loc_z')>=3 and r.get('loc_edge')=='False' and val('loc_radius')<=val('loc_fit_r90')
        crossing=any(yes(x['near']) for x in motion[k])
        loss=any(yes(x['attenuated']) for x in motion[k])
        located=stable and exact and spatial and not loss
        height=int(r['sign'])*float(r.get('projection_ppm') or 0)
        ratio=val('orbit_central_width')/val('duration_days')
        mass=val('orbit_central_mass')
        models=[]
        for model,low,high in [('point',1.2,100),('wd',.3,1.4)]:
            expected=val('orbit_central_'+model+'_ppm')
            possible=low<=mass<=high and .5<=ratio<=2 and expected>0 and .33<=height/expected<=3
            if expected>0:
                close(r[model+'_ratio'],height/expected)
            assert yes(r[model])==possible
            models.append(possible)
        scale=any(models)
        combined=stable and central and scale
        values=dict(image=image,red=red,flanks=flanks,deblended=deblended,persistent=stable,checked=checked,
                    timed=exact,central=central,consistent=stable and exact,spatial=spatial,crossing=crossing,
                    lost=loss,localized=located,scale=scale,scaled=combined,both=located and combined and deblended)
        if wide:
            c=bias[k]
            same(c,r,'bias_','measured clipped high low plain_z clipped_z clipped_away clipped_drop1 persistent sensitive')
            survivor=values['both'] and c.get('persistent')=='True'
            single=(r['kind']=='single' and val('projection_measured')>=1 and flanks and spatial and not loss
                    and min(val('projection_z'),val('projection_local_z'),val('deblended_z'),val('bias_clipped_z'))>=3)
            imaged=any(yes(x['imaged']) for x in motion[k])
            values.update(exterior=c.get('persistent')=='True',sensitive=c.get('sensitive')=='True',
                          imaged_motion=imaged,survives=survivor,single_image=single,
                          single_timed=single and r.get('orbit_timing_checked')=='True' and -1.e-4<=val('orbit_fixed_delta')<=9)
        assert all(yes(r[field])==v for field,v in values.items()),k
    for (label,sign),count in counts.items():
        def relevant(r):
            if r['sign']!=sign or not yes(r['primary']):
                return False
            if yes(r['reference']):
                return label=='reference'
            if wide:
                if label in ('previous','new'):
                    return yes(r['new_source'])==(label=='new')
                if label=='no_astrometry':
                    return yes(r['no_astro_two_body'])
                if label in ('pair','physical'):
                    return any((m=='pair')==(label=='pair') for m in r['methods'].split())
            return label=='all' or label in r['selection'].split()
        group=[r for r in records.values() if relevant(r)]
        assert len(group)==int(count['tests']) and len({r['source_id'] for r in group})==int(count['stars'])
        for name in count:
            if not name.endswith('_stars'):
                continue
            field=name[:-6]
            passed=[q for q in group if yes(q[field])]
            assert len(passed)==int(count[field]) and len({q['source_id'] for q in passed})==int(count[name])
    return dict(tests=len(records),primary=sum(yes(q['primary']) for q in records.values()),
                movements=sum(map(len,motion.values())),
                **{label:int(counts['all','1'][label+'_stars']) for label in ('image','persistent','consistent','both')})
