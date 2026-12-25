"""Rebuild the additional single-epoch, timing and moving-source tallies."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import math
from statistics import median

from . import CAT,OUT,ROOT,load,sha
from .crosscheck import statistics
from .validate import REFERENCE,rows,yes,table,close
from .rechecks import by_columns


def anchors(preview=False):
    def part(name):
        return OUT/'smoke'/('anchor_'+name) if preview else CAT
    clocks=table(part('clocks')/'anchor_clocks.csv','test_id')
    keys=by_columns(part('clocks')/'anchor_clocks.csv','seed_id label')
    base=table(CAT/'direct_clocks.csv','test_id')
    expected={k for k,r in base.items() if r['kind'] in ('single','weak') or
              (r['control_tic'] and r['kind']=='coherent')}
    assert expected=={k for k,v in keys if v=='catalog'}
    assert len(keys)==len(clocks)
    unique=set()
    for r in clocks.values():
        k=r['seed_id']
        b=base[k]
        assert b['source_id']==r['source_id'] and b['tic_id']==r['tic_id']
        close(b['duration_days'],r['duration_days'])
        if b['control_tic']:
            assert b['tic_id'] in REFERENCE
            close(keys[k,'reference']['period_days'],b['period_days'])
        else:
            close(r['openorbit_days'],b['period_days'])
            close(r['center_btjd'],b['center_btjd'])
            assert b['cycles']=='0' and r['seed_sector']==b['single_sector']
            if not preview:
                assert (k,'central') in keys
        assert int(r['geometry_contact'])>=int(r['duration_contact'])>=int(r['point_compatible'])
        if r['draw']:
            assert (k,r['draw']) not in unique
            unique.add((k,r['draw']))
            assert float(r['period_low'])<=float(r['period_days'])<=float(r['period_high'])
            assert 0.<=float(r['impact'])<1.
    if not preview:
        assets=by_columns(CAT/'anchor_assets.csv.gz','source_id sector')
        counts=Counter(sid for sid,s in assets)
        assert counts.keys()=={r['source_id'] for r in clocks.values()}
        for q in rows(CAT/'census.csv.gz'):
            if q['source_id'] in counts:
                assert counts[q['source_id']]==int(q['total_sectors'])
        for v in assets.values():
            assert v['raw_sha256']==sha(ROOT/v['file'])
    summary=table(part('results')/'anchor_repeats.csv.gz','test_id')
    checks=by_columns(part('results')/'anchor_contrasts.csv.gz','test_id method')
    assert checks.keys()=={(k,h) for k in summary for h in ['original','mask','ramp','red']}
    if not preview:
        assert summary.keys()==clocks.keys()
    scales={r['source_id']:1.e6/float(r['nominal_eps']) for r in rows(CAT/'detector_series.csv.gz')}
    audits=defaultdict(list)
    for kind,name in [('profiles','shape'),('red','red')]:
        for v in rows(part(kind)/('anchor_'+name+'_visits.csv.gz')):
            k=v['test_id']
            q=clocks[k]
            tag=v.get('mode','red')
            assert (k,tag) in checks
            if v['selected']!='True' or (v['sector']=='46' and q['tic_id']=='63082902'):
                continue
            if tag=='red':
                a,e=float(v['ppm']),float(v['error_ppm'])
            else:
                f=scales[q['source_id']]
                a,e=float(v['pc4_eps'])*f,float(v['pc4_err'])*f
            audits[k,tag].append((v['sector'],v['cycle'],a,e))
    for (k,h),item in checks.items():
        test=summary[k]
        eligible=audits[k,h]
        other=[x for x in eligible if x[1]!='0']
        nonseed=[x for x in other if x[0]!=test['seed_sector']]
        assert len(other)==int(test[h+'_epochs'])==int(item['epochs'])
        initial=[v for v in eligible if v[1]=='0']
        assert len(initial)<=1
        for label,values in [('seed',initial),('other',other),('outside',nonseed)]:
            assert len(values)==int(item[label+'_available'])
            if values:
                q=statistics([t[2] for t in values],[t[3] for t in values])
                for suffix,col in [('amplitude','ppm'),('snr','snr'),('uncertainty','err'),('positive','positive')]:
                    close(item[label+'_'+suffix],q[col])
                close(test[h+'_'+label+'_snr'],q['snr'])
                if label!='seed' and initial:
                    delta=(q['ppm']-initial[0][2])/math.hypot(initial[0][3],q['err'])
                    close(item[label+'_delta'],delta)
            else:
                assert not test[h+'_'+label+'_snr']
    for k,t in summary.items():
        assert t['source_id']==clocks[k]['source_id']
        for flag,col,methods,limit in [('strong_seed','seed_snr',['red','mask'],3.),
                                      ('retest','other_snr',['mask','ramp','red'],2.)]:
            assert yes(t[flag])==all(bool(t[h+'_'+col]) and float(t[h+'_'+col])>=limit for h in methods)
    return dict(seeds=len(expected),clocks=len(clocks),repeats=len(summary),reproducible=sum(
         yes(r['strong_seed']) and yes(r['retest']) and yes(r['both_sides']) for r in summary.values()
         if not r['control_tic']))


def period_search(preview=False):
    path=OUT/'smoke/anchor_scan' if preview else CAT
    coverage=table(path/'anchor_scan_coverage.csv.gz','seed_id')
    top=by_columns(path/'anchor_scan_peaks.csv.gz','seed_id statistic')
    trials=defaultdict(dict)
    for q in rows(path/'anchor_scan_rotations.csv.gz'):
        t=trials[q['source_id']]
        j=int(q['trial'])
        assert j>0 and j not in t
        t[j]=q
    if not preview:
        assert set(coverage)=={v['seed_id'] for v in rows(CAT/'anchor_clocks.csv')}
    for key,q in coverage.items():
        assert 0<=int(q['multiple'])<=int(q['tested'])<=int(q['grid'])
        assert int(q['grid'])%2==1
        close((float(q['start'])+float(q['stop']))/2.,q['openorbit_days'])
        close(float(q['stop'])-float(q['openorbit_days']),min(
            4.*float(q['dp']),.04*float(q['openorbit_days'])))
        for name in ('bright','dim','repeat','eclipse'):
            assert ((key,name) in top)==(int(q['tested' if name in ('bright','dim') else 'multiple'])>0)
    visits=defaultdict(list)
    for v in rows(path/'anchor_scan_visits.csv.gz'):
        k=v['seed_id'],v['statistic']
        ref=top[k]
        assert ref['seed_sector']!=v['sector'] and int(v['cycle'])!=0
        assert ref['tic_id']!='63082902' or v['sector']!='46'
        close(float(ref['center_btjd'])+float(ref['period_days'])*int(v['cycle']),v['center_btjd'])
        assert abs(float(v['sampled_btjd'])-float(v['center_btjd']))<=.051*float(v['duration_days'])
        assert abs(float(v['observed']))<=8.
        visits[k].append(v)
    assert visits.keys()==top.keys()
    for k,q in top.items():
        name=k[1]
        n=int(q['measured'])
        assert n==len(visits[k])==len({v['cycle'] for v in visits[k]})
        assert int(q['sign'])==(1 if name in ('bright','repeat') else -1)
        z=[float(v['observed'])*int(q['sign']) for v in visits[k]]
        score=math.fsum(z)/math.sqrt(n)
        close(q['score'],score)
        close(q['peak'],max(z))
        assert int(q['positive'])==sum(t>0 for t in z)
        if n>1:
            drop=math.fsum(sorted(z)[:-1])/math.sqrt(n-1)
            close(q['drop'],drop)
        if name in ('repeat','eclipse'):
            assert n>1
            score=min(score,math.sqrt(2.)*drop)
        close(q['merit'],score)
        rotations=trials[q['source_id']]
        assert len(rotations)==int(q['trials'])==max(rotations)
        above=sum(float(v[name])>=score-1.e-9 for v in rotations.values())
        assert above==int(q['star_ge'])>=int(q['ge'])
        close(q['star_tail'],(1.+above)/(1.+len(rotations)))
        close(q['tail'],(1.+int(q['ge']))/(1.+len(rotations)))
    found={v['control_tic']:float(v['merit']) for v in top.values() if v['control_tic'] and v['statistic']=='repeat'}
    if not preview:
        assert set(found)==set(REFERENCE)
    return dict(seeds=len(coverage),testable=sum(int(q['tested'])>0 for q in coverage.values()),tests=len(top),
                shifts=sum(map(len,trials.values())),references=found)


def chord(preview=False):
    def path(area):
        return OUT/'smoke'/('chord_'+area) if preview else CAT
    worlds=by_columns(path('test')/'chord_orbits.csv','index side')
    for k,o in worlds.items():
        mu=float(o['mu'])
        close(float(o['central_width_days'])*mu,o['duration_days'])
        close(1.-float(o['b'])**2,mu*mu)
    rv_obs=list(rows(path('test')/'chord_velocities.csv'))
    for q in rows(path('test')/'chord_velocity_fits.csv'):
        subset=[v for v in rv_obs if v['index']!=q['omit']]
        assert len(subset)==int(q['n'])
        for kind,scale,shift in [('free','K_free','gamma'),('dark','K_dark','gamma_dark')]:
            def delta(r):
                return (float(r['rv_kms'])-float(q[scale])*float(r['unit'])-float(q[shift]))/float(r['sigma'])
            close(q['chi_'+kind],math.fsum(delta(r)**2 for r in subset))
        close(float(q['chi_dark'])-float(q['chi_free']),
              ((float(q['K_dark'])-float(q['K_free']))/float(q['K_error']))**2)
    counts={}
    for scope,stem,fields in [('test','chord_','index model method half'),
                              ('field','wide_chord_','index half sky_terms sources member method sample')]:
        summary=by_columns(path(scope)/(stem+'summary.csv'),fields)
        series=defaultdict(list)
        for v in rows(path(scope)/(stem+'visits.csv.gz')):
            close(v['snr'],float(v['ppm'])/float(v['error']))
            keys=tuple(v[h] for h in fields.split() if h!='sample')
            if scope=='test':
                series[keys].append(v)
            else:
                series[(*keys,'all')].append(v)
                if v['sector']!='96':
                    series[(*keys,'without96')].append(v)
        assert series.keys()==summary.keys()
        for k,data in series.items():
            r=summary[k]
            assert len(data)==len({q['sector'] for q in data})==int(r['n'])
            stats=statistics([float(v['ppm']) for v in data],[float(v['error']) for v in data])
            for tag,col in [('ppm','ppm'),('error','err'),('snr','snr'),('other','other_snr')]:
                if col in stats:
                    close(r[tag],stats[col])
        counts[scope]=len(series)
    epochs=defaultdict(list)
    for q in rows(path('activity')/'chord_activity_visits.csv'):
        z=(float(q['nominal_snr'])-float(q['bias']))/max(1.,float(q['scatter']))
        close(q['snr'],z)
        close(q['ppm'],z*float(q['uncertainty']))
        epochs[q['model'],q['index']].append(q)
    trials=by_columns(path('controls')/'chord_control_maxima.csv.gz','model index draw')
    tests=by_columns(path('controls')/'chord_control_summary.csv','model index')
    assert len(epochs)==len(tests)==6
    high=defaultdict(list)
    low=defaultdict(list)
    for (method,i,j),q in trials.items():
        close(q['nominal'],float(q['nominal_ppm'])/float(q['nominal_error']))
        close(q['positive'],float(q['high_ppm'])/float(q['high_error']))
        assert float(q['positive'])+1.e-9>=float(q['nominal'])>=-float(q['negative'])-1.e-9
        if j!='0':
            high[j].append(float(q['positive']))
            low[j].append(float(q['negative']))
    for (method,i),r in tests.items():
        obs=epochs[method,i]
        assert len(obs)==6 and len(high)==int(r['trials'])==len(low)
        v=statistics([float(w['ppm']) for w in obs],[float(w['uncertainty']) for w in obs])
        close(v['snr'],r['nominal'])
        for key in ('nominal','positive','negative'):
            close(trials[method,i,'0'][key],r[key])
        z=float(r['positive'])
        assert int(r['all_ge'])==sum(max(xs)>=z for xs in high.values())
        assert int(r['all_neg'])==sum(max(xs)>=z for xs in low.values())
    ref=next(r for r in rows(CAT/'direct_clocks.csv') if r['test_id']=='direct_4766375351563534336_stack_all')
    labels='model index sample limit held_season'
    fits=by_columns(path('timing')/'chord_timing_fits.csv',labels)
    seen=set()
    for q in rows(path('timing')/'chord_timing_future.csv'):
        n=int(q['cycle'])
        key=tuple(q[x] for x in labels.split())
        assert 19<=n<=22 and (key,n) not in seen
        seen.add((key,n))
        fixed=float(ref['center_btjd'])+n*float(ref['period_days'])
        shift=float(q['from_selection_days'])
        close(shift+fixed,q['btjd'])
        if q['model']=='selection':
            close(shift,0)
        else:
            m=fits[key]
            close(float(m['t0_btjd'])+n*float(m['period_days']),q['btjd'])
        date=datetime.fromisoformat(q['utc_geocenter']).replace(tzinfo=timezone.utc)
        assert date==datetime.fromisoformat(q['jst'])
        assert not yes(q['detector']) and not yes(q['aberrated'])
    assert len(seen)==4*(1+len(fits))
    return dict(**counts,rv=len(rv_obs),timings=len(fits),projections=len(seen),models=len(tests),shifts=len(high))


def asteroid_windows(stage):
    path=CAT/(stage+'_moving_windows.csv')
    index=by_columns(path,'event_id query_sha256')
    if stage=='wide':
        expected=table(CAT/'wide_panel.csv','test_id')
        proj=by_columns(CAT/'wide_native_profiles.csv.gz','test_id mode')
        visits=defaultdict(list)
        for q in rows(CAT/'wide_native_visits.csv.gz'):
            t=expected[q['test_id']]
            if (t['sign']=='1' and not yes(t['reference']) and q['mode']=='projection'
                    and q['status']=='measured' and yes(q['used'])):
                visits[q['test_id']].append(q)
        sids={v['source_id'] for v in expected.values()}
        source_stars={r['source_id']:r for r in rows(CAT/'census.csv.gz') if r['source_id'] in sids}
        from astropy.coordinates import SkyCoord
        used=set()
        lookup={(q['event_id'],q['cycle']):q for q in index.values()}
        for k,group in visits.items():
            p=proj[k,'projection']
            assert len(group)==int(p['measured'])
            star=source_stars[expected[k]['source_id']]
            b=float(SkyCoord(float(star['ra']),float(star['dec']),unit='deg').barycentrictrueecliptic.lat.deg)
            def stable(h):
                def value(k):
                    return float(p.get(h+k) or '-inf')
                return (value('measured')>=2 and value('positive')>=max(2,math.ceil(.6*value('measured')))
                        and value('z')>=3 and min(value('drop1'),value('away'))>=2)
            repeat=stable('') and stable('local_')
            for rank,v in enumerate(sorted(group,key=lambda a:-float(a['z'])),1):
                z=float(v['z'])
                reasons=set()
                if repeat and z>=2 and (abs(b)<=30 or rank<=2):
                    reasons.add('repeat')
                if z>=4 and (abs(b)<=30 or rank==1):
                    reasons.add('strong')
                if len(group)==1 and z>=3:
                    reasons.add('single')
                if reasons:
                    q=lookup[k,v['cycle']]
                    assert q['sector']==v['sector'] and set(q['why'].split())==reasons
                    assert int(q['rank'])==rank and not q['pc4_snr']
                    close(q['profile_snr'],z)
                    close(q['latitude'],b)
                    used.add((k,v['cycle']))
        assert len(used)==len(index) and used==lookup.keys()
    elif stage=='held':
        original=table(CAT/'held_location_clocks.csv.gz','test_id')
        required={q['test_id'] for q in original.values() if q['sign']=='1' and not q['control_tic']
                  and 'forecast' in q['selection'].split()}
        for name in ('opportunity_review','wd_review'):
            for q in rows(CAT/(name+'.csv.gz')):
                if q['sign']!='1' or q['control_tic'] or not yes(q['available']):
                    continue
                if yes(q['double_scale']) or (yes(q['scaled']) and float(q['held_z'] or -100.)>=2.):
                    required.add(q['test_id'])
        expected={key:original[key] for key in required}
        assert len(expected)==13
        values={(q['test_id'],q['cycle']):q for q in rows(CAT/'held_location_epochs.csv.gz')
                if q['test_id'] in expected and q['mode']=='original'}
        assert len(values)==len(index)==75
        for q in index.values():
            v=values.pop((q['event_id'],q['cycle']))
            assert v['sector']==q['sector'] and q['pc4_snr']==''
            close(q['profile_snr'],v['z'])
        assert not values
    elif stage in ('sampled','paired'):
        from . import pulse_motion,pair_motion
        module=pair_motion if stage=='paired' else pulse_motion
        expected=module.clocks({})
        visits={(q['event_id'],q['sector'],a['cycle']):a for q,a in module.windows({})}
        assert len(visits)==len(index)
        for q in index.values():
            a=visits.pop((q['event_id'],q['sector'],q['cycle']))
            close(q['profile_snr'],a['native_snr'])
            assert not q['pc4_snr']
        assert not visits
    else:
        expected=table(CAT/('lia_follow.csv' if stage=='lia' else 'direct_clocks.csv'),'test_id')
    count=Counter()
    center=Counter()
    window=Counter()
    extra=Counter()
    matched=defaultdict(list)
    for r in rows(CAT/(stage+'_moving_objects.csv.gz')):
        k=r['event_id'],r['query_sha256']
        q=index[k]
        assert r['source_id']==q['source_id'] and r['sector']==q['sector'] and r['cycle']==q['cycle']
        x,y,a,b=[float(r[name]) for name in ('east_arcsec','north_arcsec','east_arcsec_h','north_arcsec_h')]
        hours=12.*float(r['duration_days'])
        d=a*a+b*b
        t=min(hours,max(-hours,-(a*x+b*y)/d)) if d else 0.
        sep=math.hypot(x+a*t,y+b*t)
        close(r['minimum_arcsec'],sep)
        close(r['linear_hours'],t)
        close(r['best_btjd'],float(r['center_btjd'])+t/24.)
        close(r['speed'],math.hypot(a,b))
        at_center=float(r['separation'])<=42.
        pass_by=sep<=42.
        assert yes(r['center_hit'])==at_center and yes(r['window_hit'])==pass_by
        assert yes(r['additional'])==(pass_by and not at_center)
        count[k]+=1
        center[k]+=at_center
        window[k]+=pass_by
        extra[k]+=pass_by and not at_center
        if pass_by:
            matched[k].append(r)
    for k,w in index.items():
        assert w['sample_test']==stage and len(w['query_sha256'])==64
        t=expected[k[0]]
        assert t['tic_id']==w['tic_id'] and t['source_id']==w['source_id']
        close(w['center_btjd'],float(t['center_btjd'])+float(t['period_days'])*int(w['cycle']))
        close(w['duration_days'],t['duration_days'])
        assert count[k]==int(w['objects_in_field'])
        assert center[k]==int(w['within_radius'])
        assert window[k]==int(w['window_hits'])
        assert extra[k]==int(w['additional_hits'])
    return matched,dict(windows=len(index),objects=sum(count.values()),close=sum(center.values()),
                        swept=sum(window.values()),hit=len(matched))


def dispersion(target,label,amplitude,control):
    zero=median(control)
    dy=1.4826*median(abs(x-zero) for x in control)
    assert dy>0.
    close(target[label+'_ppm'],amplitude-zero)
    close(target[label+'_error'],dy)
    close(target[label+'_snr'],(amplitude-zero)/dy)
    close(target[label+'_baseline'],zero)
    assert int(target[label+'_ge'])==sum(x>=amplitude for x in control)


def trajectories(stage,preview=False):
    base=(OUT/'smoke' if preview else OUT)/(stage+'_tracks')
    folder=base if preview else CAT
    result=by_columns(folder/(stage+'_tracks_pulses.csv'),'event_id query_sha256')
    files=load(base/'checks.json')['files']
    matched,info=({}, {}) if preview else asteroid_windows(stage)
    if not preview:
        assert result.keys()==matched.keys()
    bodies=defaultdict(list)
    for v in rows(folder/(stage+'_tracks_bodies.csv')):
        bodies[v['event_id'],v['query_sha256']].append(v)
    assert bodies.keys()<=result.keys()
    for k,q in result.items():
        assert q['track_model']==('linear' if preview else 'Horizons')
        if not preview:
            assert len(matched[k])==int(q['tracks'])
        path=base/q['file']
        assert sha(path)==files[q['file']]
        trace=load(path)
        assert all(str(value)==q[col] for col,value in trace['row'].items() if value is not None)
        if q['status']!='measured':
            assert not bodies[k]
            continue
        n=int(q['tracks'])
        assert n==len(bodies[k])==len(trace['tracks'])
        assert int(q['samples'])==len(trace['time'])
        assert int(q['controls'])==len(trace['controls'])
        for a,b,t in zip(trace['corrected'],trace['moving'],trace['observed'],strict=True):
            close(a+b,t)
        z=trace['measurements']
        samples=list(zip(*trace['controls'],strict=True))
        assert len(samples)==len(z)==4+2*n
        for j,label in enumerate(('raw','constant','variable','derivative')):
            dispersion(q,label,z[j],samples[j])
        correction=0.
        for j,item in enumerate(bodies[k]):
            track=trace['tracks'][j]
            assert item['object']==trace['bodies'][j]['object']
            if not preview:
                assert item['object']==matched[k][j]['object']
            distances=[math.dist(p,trace['center']) for p in track['xy']]
            best=min(range(len(distances)),key=distances.__getitem__)
            close(item['closest_btjd'],trace['time'][best])
            close(item['distance_pixels'],distances[best])
            i=4+j
            a,b=samples[i],samples[i+n]
            dispersion(item,'moving',z[i],a)
            dispersion(item,'reversed',z[i+n],b)
            dispersion(item,'direction',z[i]-z[i+n],[x-y for x,y in zip(a,b)])
            close(item['contribution_ppm'],float(item['coupling'])*float(item['moving_ppm']))
            correction+=float(item['coupling'])*z[i]
        assert math.isclose(z[0],z[1]+correction,rel_tol=1.e-7,abs_tol=1.e-6)
    info.update(cases=len(result),tracks=sum(map(len,bodies.values())))
    return info


def ensemble(preview=False):
    path=OUT/'smoke/image_ensemble' if preview else CAT
    group='test_id sector cycle'
    labels=group+' method'
    fits=by_columns(path/'ensemble_epochs.csv.gz',labels)
    paired=by_columns(path/'ensemble_stars.csv.gz','source_id sector other')
    measured=defaultdict(list)
    for r in rows(path/'ensemble_fits.csv.gz'):
        m=paired[r['source_id'],r['sector'],r['other']]
        assert m['status']=='paired'
        assert m['other']!=m['source_id'] and float(m['distance'])>=240.
        close(m['distance'],r['distance'])
        measured[tuple(r[f] for f in group.split())].append(r)
    controls=defaultdict(list)
    for r in rows(path/'ensemble_offsets.csv.gz'):
        k=tuple(r[f] for f in labels.split())
        assert k in fits and int(r['offset'])==len(controls[k])
        controls[k].append((float(r['target_score']),float(r['common_score'])))
    images={('direct_'+r['event_id'],r['sector'],r['cycle']):r for r in rows(CAT/'direct_image_visits.csv.gz')
            if yes(r['selected'])}
    assert {k[:-1] for k in fits}<=images.keys()
    pool=defaultdict(list)
    for k,item in fits.items():
        h=k[-1]
        points=measured[k[:-1]]
        assert len({x['other'] for x in points})==len(points)==int(item['paired'])
        assert len(points)<=int(item['nearby'])<=40
        m=images[k[:-1]]
        close(m[h+'_snr'],item['target'])
        close(m[h+'_err'],item['err'])
        assert int(m['controls'])==int(item['controls'])
        for part in ['all','clean']:
            pool[k[0],h,part].append(item)
        if len(points)<6:
            assert item['status']=='few' and k not in controls
            continue
        assert item['status']=='measured'
        target=float(item['target'])
        members=[float(v[h]) for v in points]
        assert int(item['ge'])==sum(z>=target for z in members)
        assert int(item['positive'])==sum(z>0 for z in members)
        close(median(members),item['common'])
        assert int(item['controls'])+1==len(controls[k])
        close(controls[k][0][0],target)
        close(controls[k][0][1],item['common'])
        x=[w for v,w in controls[k][1:]]
        center=median(x)
        close(item['common_sigma'],1.4826*median(abs(v-center) for v in x))
        for mode,c in [('raw',0.),('median',1.),('trained',float(item['slope']))]:
            response=[y-c*x for y,x in controls[k]]
            zero=median(response[1:])
            scale=1.4826*median(abs(z-zero) for z in response[1:])
            close(item[mode+'_score'],response[0]-zero)
            close(item[mode+'_noise'],scale)
            close(item[mode+'_snr'],(response[0]-zero)/scale)
            assert int(item[mode+'_ge'])==sum(z>=response[0] for z in response[1:])
    summary=by_columns(path/'ensemble_summary.csv.gz','test_id method subset regression')
    for key,entries in pool.items():
        use=[r for r in entries if r['status']=='measured' and (key[-1]=='all' or not yes(r['contaminated']))]
        for mode in ['raw','median','trained']:
            k=(*key,mode)
            if not use:
                assert k not in summary
                continue
            m=summary[k]
            assert int(m['available'])==len(entries)
            assert len(use)==int(m['used'])
            assert sum(float(u['common'])>0 for u in use)==int(m['common_positive'])
            y=[float(u[mode+'_score'])*float(u['err']) for u in use]
            e=[float(u[mode+'_noise'])*float(u['err']) for u in use]
            stats=statistics(y,e)
            for col,stat in [('eps','ppm'),('error','err'),('snr','snr'),('positive','positive')]:
                close(m[col],stats[stat])
            if len(use)>1:
                close(m['drop'],stats['other_snr'])
                close(m['chi2'],stats['chi2dof']*(len(use)-1))
    assert all(k[:3] in pool for k in summary)
    return dict(selections=len(fits)//3,paired=sum(map(len,measured.values())),
                fits=len(fits),offsets=sum(map(len,controls.values())),summaries=len(summary))


def coeval(preview=False):
    from .census import BATCH
    from .roster import BATCHES
    path=OUT/'smoke/coeval' if preview else CAT
    clocks=by_columns(path/'coeval_clocks.csv.gz','stage test_id')
    data=table(path/'coeval_epochs.csv.gz','epoch')
    ledger=table(path/'coeval_inputs.csv.gz','file')
    epochs=defaultdict(list)
    members=defaultdict(list)
    for q in rows(path/'coeval_comparisons.csv.gz'):
        k=q['epoch']
        assert q['other']!=data[k]['source_id'] and float(q['arcsec'])>120.
        assert abs(float(q['shift_s']))<200.
        if data[k]['product']=='TESScut aperture' and yes(q['same']):
            close(q['shift_s'],0.)
        members[k].append(q)
    assert members.keys()<=data.keys()
    if not preview:
        assert {int(k) for k in data}==set(range(len(data)))
        assert len(data)==10734
    keys=set()
    for k,r in data.items():
        ix=r['stage'],r['test_id']
        identity=ix+(r['sector'],r['cycle'])
        assert identity not in keys
        keys.add(identity)
        assert ix in clocks and r['source_id']==clocks[ix]['source_id']
        epochs[ix].append(r)
        comparison=members[k]
        assert len(comparison)==len({q['other'] for q in comparison})<=int(r['selected'])<=96
        up=down=False
        for tag,values in [('all',comparison),('same',[q for q in comparison if yes(q['same'])])]:
            n=len(values)
            assert n==int(r[tag+'_n'])
            if not n:
                continue
            s=[float(x['snr']) for x in values]
            pos=sum(v>3. for v in s)
            neg=sum(v<-3. for v in s)
            assert pos==int(r[tag+'_pos']) and neg==int(r[tag+'_neg'])
            close(median(s),r[tag+'_median'])
            close(max(s),r[tag+'_strongest'])
            close(median(float(x['ppm']) for x in values),r[tag+'_p50_ppm'])
            close(sum(z>0. for z in s)/n,r[tag+'_fraction_gt0'])
            if n>=12:
                up=up or pos/n>=.16 or median(s)>=.65
                down=down or neg/n>=.16 or median(s)<=-.65
        assert up==yes(r['bright']) and down==yes(r['dim'])
    assert clocks.keys()==epochs.keys()
    for k,values in epochs.items():
        q=clocks[k]
        assert len(values)==int(q['epochs'])==int(q['checked'])+int(q['fewer'])
        for col in ['bright','dim']:
            assert int(q[col])==sum(yes(e[col]) for e in values)
        z=[int(q['sign'])*float(e['all_median']) for e in values if int(e['all_n'])>=12]
        assert len(z)==int(q['checked'])
        if z:
            close(math.fsum(z)/len(z),q['ensemble_mean'])
            close(max(z),q['ensemble_peak'])
    sample={q['source_id']:q['sample'] for q in rows(CAT/'census.csv.gz')}
    verified=set()
    for cat,base,_ in BATCH.values():
        for recovered,file in [(True,cat/'field_recovery.csv'),(False,base/'ledger/sectors.csv.gz')]:
            for q in rows(file):
                if not q['series']:
                    continue
                folder=base/'field_search' if recovered else BATCHES.get(sample[q['source_id']],base)
                name=str((folder/'processed'/(q['series']+'.npz')).relative_to(ROOT))
                if name in ledger:
                    assert ledger[name]['sha256']==q['series_sha256']
                    verified.add(name)
    assert verified==ledger.keys()
    return dict(inputs=len(ledger),tests=len(clocks),visited=len(keys),comparisons=sum(map(len,members.values())),
                flagged=sum(yes(r['bright']) for r in data.values()))


def partial(preview=False):
    from .image_ensemble import CASES
    path=OUT/'smoke/partial_frames' if preview else CAT
    fields='test_id sector cycle'
    data=by_columns(path/'partial_epochs.csv.gz',fields)
    offsets=defaultdict(list)
    for q in rows(path/'partial_controls.csv.gz'):
        k=tuple(q[h] for h in fields.split())
        assert k in data
        v=data[k]
        t=float(q['btjd'])-float(v['center_btjd'])
        steps=t/float(v['cadence'])
        assert abs(steps-round(steps))<1.e-6
        p,w=map(float,(v['period_days'],v['duration_days']))
        bound=min(.39*p,max(.75,2.5*w))+w/2
        assert abs(t)>=bound-1.e-8
        assert abs(math.remainder(t,p/2))>=min(.18*p,bound)-1.e-8
        offsets[k].append(q)
    seen=set()
    n=0
    for label,name in [('lia','lia_image_epochs.csv.gz'),('direct','direct_all_epochs.csv.gz'),
                       ('stack','stack_red_visits.csv.gz'),('anchor','anchor_red_visits.csv.gz'),
                       ('rank','rank_red_visits.csv.gz')]:
        if preview and label=='direct':
            continue
        is_red=label in ('stack','anchor','rank')
        loc=OUT/'smoke'/(label+'_red') if preview and is_red else CAT
        for q in rows(loc/name):
            k=q['test_id' if is_red else 'event_id'],q['sector'],q['cycle']
            if q['status']=='measured' and (label in ('anchor','rank') or (
                    not is_red and q['tic_id'] not in (set(CASES)|set(REFERENCE)))):
                continue
            r=data[k]
            assert k not in seen
            seen.add(k)
            assert r['stage']==label and q['status']==r['original']
            assert r['sign']==(q['sign'] if is_red else '1')
            close(q['center_btjd'],r['center_btjd'])
            assert len(offsets[k])==int(r['controls'] or 0)
            if r['status']!='measured':
                continue
            if q['status']!='measured':
                n+=1
            assert .35<=float(r['coverage'])<=1.15 and int(r['ncore'])>=2
            assert int(r['pixels'])<=int(r['total_pixels'])
            assert len(offsets[k])==len({x['btjd'] for x in offsets[k]})>=12
            for h in ['raw','sky','gap']:
                z=[float(x[h]) for x in offsets[k]]
                u=float(r[h+'_rate'])
                norm=float(r[h+'_info'])
                center=median(z)
                scale=1.4826*median(abs(a-center) for a in z)
                close(center,r[h+'_zero'])
                close(scale,r[h+'_noise'])
                close((u-center)/norm,r[h+'_eps'])
                close(scale/norm,r[h+'_err'])
                close((u-center)/scale,r[h+'_snr'])
                assert sum(v>=u for v in z)==int(r[h+'_ge'])
            close(float(r['gap_snr'])*int(r['sign']),r['signed_gap_snr'])
            if not int(r['gaps']):
                close(r['sky_snr'],r['gap_snr'])
    assert seen==data.keys()
    return dict(epochs=len(data),controls=sum(map(len,offsets.values())),sensitivity=n)


def short_periods(preview=False):
    root=OUT/'smoke/bls_partitions' if preview else CAT
    summary=by_columns(root/'bls_partitions.csv.gz','source_id series partition sign')
    folds=defaultdict(list)
    for v in rows(root/'bls_holdout.csv.gz'):
        k=tuple(v[t] for t in ['source_id','series','partition','sign'])
        a=summary[k]
        assert int(v['train_sectors'])+int(v['test_sectors'])==int(a['sectors'])
        assert len(v['held'].split())==int(v['test_sectors'])
        assert 0<int(v['train_points'])<int(a['points'])
        assert abs(float(v['period'])-float(a['gaia_period']))<=float(a['gaia_error'])*3+1.e-8
        if v['status']=='measured':
            close(int(v['sign'])*float(v['ppm'])/float(v['err']),v['formal'])
            close((float(v['formal'])-float(v['bias']))/float(v['scatter']),v['snr'])
            assert 0<=int(v['ge'])<=int(v['shifts']) and int(v['shifts'])>=16
            assert int(v['aligned'])<=int(v['cycles'])<=int(v['sampled'])
        folds[k].append(v)
    names=set()
    for k,m in summary.items():
        allfolds=folds[k]
        assert len(allfolds)==int(m['folds'])
        names.add(k[:2])
        if allfolds:
            sectors=[s for q in allfolds for s in q['held'].split()]
            assert len(sectors)==len(set(sectors))==int(m['sectors'])
        use=[r for r in allfolds if r['status']=='measured']
        assert int(m['tested'])==len(use)
        assert int(m['same'])==sum(r['aligned']==r['cycles'] for r in use)
        assert int(m['train_seen'])==sum(float(r['score'])>=6. for r in use)
        assert int(m['train_pass'])==sum(float(r['score'])>=6. for r in allfolds)
        z=[min(8.,max(-8.,float(q['snr']))) for q in use]
        assert int(m['correct'])==sum(y>0 for y in z)
        if z:
            close(math.fsum(z)/math.sqrt(len(z)),m['combined'])
            if len(z)>1:
                close((math.fsum(z)-max(z))/math.sqrt(len(z)-1),m['drop'])
    assert len(summary)==4*len(names)
    catalog=table(CAT/'census.csv.gz')
    assert {r['source_id'] for r in rows(CAT/'direct_clocks.csv') if r['branch']=='direct' and r['kind']=='periodic'} <= {
        sid for sid,v in names if v=='direct'}
    raw=table(CAT/'detector_search.csv.gz')
    for sid,kind in names:
        r=summary[sid,kind,'sector','1']
        if kind=='survey':
            close(r['score'],catalog[sid]['bls_peak'])
        else:
            close(raw[sid]['bls'],r['score'])
            close(raw[sid]['dip_bls'],summary[sid,kind,'sector','-1']['score'])
    return dict(targets=len({sid for sid,f in names}),series=len(names),partitions=len(summary),
                groups=sum(map(len,folds.values())),held=sum(int(r['tested']) for r in summary.values()))


def short_maxima(preview=False):
    ctrl=OUT/'smoke/bls_controls' if preview else CAT
    part=OUT/'smoke/bls_partitions' if preview else CAT
    data=by_columns(part/'bls_partitions.csv.gz','source_id series partition sign')
    summary=by_columns(ctrl/'bls_controls.csv.gz','source_id series scheme sign')
    grid=defaultdict(list)
    for t in rows(ctrl/'bls_maxima.csv.gz'):
        k=t['source_id'],t['series'],t['scheme'],t['sign']
        assert k in summary and len(grid[k])==int(t['replicate'])
        v=data[k[0],k[1],'sector',k[3]]
        assert abs(float(t['period'])-float(v['gaia_period']))<=float(v['gaia_error'])*3+1.e-8
        grid[k].append(float(t['score']))
    assert grid.keys()==summary.keys()
    names=set()
    for k,r in summary.items():
        old=data[k[0],k[1],'sector',k[3]]
        for f in ['score','period','center','width','depth']:
            close(r[f],old[f])
        names.add(k[:2])
        z=grid[k]
        assert len(z)==int(r['n'])
        if not preview:
            assert len(z)==4095
        close(median(z),r['median'])
        close(max(z),r['maximum'])
        for name,sgn in [('',k[3]),('opposite_',str(-int(k[3])))]:
            values=grid[k[0],k[1],k[2],sgn]
            above=sum(x>=float(old['score']) for x in values)
            assert int(r[name+'ge'])==above
            close(r[name+'tail'],(1.+above)/(len(z)+1.))
    assert len(names)==19 and len(summary)==4*len(names)
    return dict(series=len(names),checks=len(summary),maxima=sum(map(len,grid.values())))


def track_review(preview=False):
    """Verify interval connectivity and the directed-motion diagnostics."""
    folder=OUT/'smoke/track_review' if preview else CAT
    entries=list(rows(folder/'track_review.csv.gz'))
    studies=('initial',) if preview else ('initial','expanded','lia','sampled','paired')
    def key(r):
        return r['sample_test'],r['event_id'],r['query_sha256']
    info={}
    bodies=defaultdict(list)
    saved={}
    for s in studies:
        for q in rows(CAT/(s+'_moving_windows.csv')):
            saved[key(q)]=q
        for q in rows(CAT/(s+'_tracks_pulses.csv')):
            info[key(q)]=q
        for q in rows(CAT/(s+'_tracks_bodies.csv')):
            bodies[key(q)].append(q)
    assert set(saved)==set(map(key,entries)) and len(saved)==len(entries)
    controls=table(CAT/'controls.csv')
    by_id=defaultdict(list)
    by_sector=defaultdict(list)
    for q in entries:
        sid=q['source_id']
        by_id[sid].append(q)
        by_sector[sid,q['sector']].append(q)
        k=key(q)
        assert all(q[x]==y for x,y in saved[k].items())
        w=float(q['duration_days'])
        t=float(q['center_btjd'])
        close(float(q['right'])-float(q['left']),w)
        close(float(q['right'])+float(q['left']),2.*t)
        assert (sid in controls)==bool(q['control_tic'])
        if sid in controls:
            r=controls[sid]
            p,c,b=[float(r[k]) for k in ('period_days','center_btjd','duration_days')]
            x=(t-c+.5*p)%p-.5*p
            close(x,q['control_offset_days'])
            assert yes(q['overlap_control'])==(abs(x)<=.5*(w+b))
        assert yes(q['near'])==(k in info)
        assert yes(q['imaged'])==bool(bodies[k])
        directed=any(float(r['moving_snr'])>=5 and float(r['direction_snr'])>=3 for r in bodies[k])
        assert yes(q['directed'])==directed
        if bodies[k]:
            assert q['status']=='measured'
            close(sum(float(r['contribution_ppm']) for r in bodies[k]),q['affected_ppm'])
            for field in ('raw_snr','constant_snr','variable_snr','derivative_snr'):
                close(q[field],info[k][field])
            a,b,c=[float(q[x+'_snr']) for x in ('raw','variable','derivative')]
            assert yes(q['attenuated'])==(directed and a>=3. and abs(b)<3. and abs(c)<3.)
            assert yes(q['persists'])==(b>=3. and c>=3.)
        else:
            assert not q['moving_name'] and not yes(q['attenuated']) and not yes(q['persists'])
    clusters=set()
    for group in by_sector.values():
        # Recompute connectivity of the unmerged event intervals.
        todo=list(group)
        while todo:
            seed=todo.pop()
            comp=[seed]
            for q in comp:
                connected=[r for r in todo if max(float(q['left']),float(r['left']))<=
                            min(float(q['right']),float(r['right']))]
                comp+=connected
                for r in connected:
                    todo.remove(r)
            assert {r['group'] for r in comp}=={seed['group']}
            assert seed['group'] not in clusters
            clusters.add(seed['group'])
    census=table(folder/'track_stars.csv')
    assert set(census)==set(by_id)
    cols='near imaged directed attenuated persists'.split()
    for sid,q in census.items():
        tests=by_id[sid]
        assert int(q['tests'])==len(tests)
        assert int(q['groups'])==len({x['group'] for x in tests})
        for label in cols:
            assert int(q[label])==len({x['group'] for x in tests if yes(x[label])})
    counts=list(rows(folder/'track_counts.csv'))
    assert len(counts)==4*(1+len(studies))
    for r in counts:
        label,stage=r['sample'],r['stage']
        items=[q for q in entries if (stage=='combined' or q['sample_test']==stage) and
               (label=='all' or label=='reference' and q['control_tic'] or
                label=='new' and yes(q['new_source']) or label=='missing_nss' and yes(q['no_nss_solution']))]
        for col in ['all',*cols]:
            v=[x for x in items if col=='all' or yes(x[col])]
            assert len(v)==int(r[col+'_tests'])
            assert len({q['group'] for q in v})==int(r[col+'_groups'])
            assert len({q['source_id'] for q in v})==int(r[col+'_stars'])
    return dict(windows=len(saved),groups=len(clusters),stars=len(census),crossings=len(info))
