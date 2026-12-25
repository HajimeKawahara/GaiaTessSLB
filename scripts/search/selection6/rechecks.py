"""Check signed remeasurements using the exported rows and Python arithmetic."""
from collections import Counter,defaultdict
import math

from . import CAT,OUT,ROOT,load,sha
from .validate import close,rows,table,yes
from .crosscheck import statistics,SAMPLES


def consistent(result,values,method,prefix=None,physical=False):
    prefix=method+'_' if prefix is None else prefix
    amp=method+('_eps' if physical else '_ppm')
    error=method+('_err' if physical else '_error')
    if not values:
        assert not result.get(prefix+'snr')
        return
    amplitudes=[float(r[amp]) for r in values]
    errors=[float(r[error]) for r in values]
    expected=statistics(amplitudes,errors)
    for k,val in expected.items():
        if physical:
            if k=='chi2dof':
                continue
            k={'ppm':'eps','other_snr':'other'}.get(k,k)
        close(result[prefix+k],val)
    for a,e,v in zip(amplitudes,errors,values,strict=True):
        close(v[method+'_snr'],a/e)


def conditional():
    """Recount every supported single and reduce each independent cycle once."""
    expected={}
    for _,root,_ in SAMPLES.values():
        for q in rows(root/'recurrence/checks.csv'):
            if int(q['supported'])>0:
                assert q['event_id'] not in expected
                expected[q['event_id']]=q
    totals=table(CAT/'conditional.csv','event_id')
    assert expected.keys()==totals.keys()
    groups=defaultdict(list)
    for r in rows(CAT/'conditional_visits.csv'):
        k=r['event_id']
        visit=totals[k]
        assert all(visit[f]==r[f] for f in ['tic_id','source_id','duration_days','epoch_btjd','period_days'])
        close(r['center_btjd'],float(r['epoch_btjd'])+int(r['cycle'])*float(r['period_days']))
        assert yes(r['original_visit'])==bool(r['comparison_btjd'])
        groups[k].append(r)
    assert groups.keys()==expected.keys()
    n=0
    for k,t in totals.items():
        q=expected[k]
        assert all(t[f]==q[f] for f in ('tic_id','source_id','chosen_draw','supported','sample'))
        close(t['period_days'],q['prediction_period'])
        visits=groups[k]
        assert len(visits)==len({(r['sector'],r['cycle']) for r in visits})==int(t['opportunities'])
        assert sum(yes(r['masked']) for r in visits)==int(t['masked'])
        assert any(r['cycle']=='0' and r['sector']==q['sector'] for r in visits)
        for method in ('original_pc4','native','pc4','pc8','wide_pc4'):
            errors=method+'_error'
            best={}
            for v in visits:
                if not v.get(errors):
                    continue
                j=v['cycle']
                if j not in best or float(v[errors])<float(best[j][errors]):
                    best[j]=v
            assert len(best)==int(t[method+'_cycles'])
            consistent(t,list(best.values()),method)
            if method=='pc4':
                n+=len(best)
            if '0' in best:
                close(t[method+'_initial_snr'],best.pop('0')[method+'_snr'])
            assert len(best)==int(t[method+'_elsewhere_cycles'])
            consistent(t,list(best.values()),method,method+'_elsewhere_')
    return dict(events=len(totals),stars=len({r['source_id'] for r in totals.values()}),
                visits=sum(map(len,groups.values())),measured=n)


def six():
    """Weighted PC fits at both durations, including all 30-minute exposures."""
    cat,base,_=SAMPLES['faint']
    info=load(base/'six_visits/checks.json')['summary']
    visits=list(rows(cat/'six_visits.csv'))
    totals=list(rows(cat/'six_contrasts.csv'))
    c,p=float(info['center']),float(info['period'])
    assert len(visits)==12 and len(totals)==30
    for row in visits:
        assert row['tic_id']==info['tic_id']=='101774986'
        close(row['center_btjd'],c+p*int(row['cycle']))
        assert yes(row['contaminated'])==(row['cycle']=='93')
        if row['status']=='measured':
            assert .85<=float(row['coverage'])<=1.15 and int(row['illuminated'])>=2
    found=set()
    for r in totals:
        w,k,subset=r['scale'],r['method'],r['subset']
        found.add((w,k,subset))
        group=[q for q in visits if q['scale']==w and q['status']=='measured']
        picked=[]
        for q in group:
            if subset.startswith('original') and q['sector']=='10':
                continue
            if subset=='early' and q['sector']!='10':
                continue
            if subset.endswith('without_peak') and yes(q['contaminated']):
                continue
            picked.append(q)
        assert len(picked)==int(r['cycles'])==len({v['cycle'] for v in picked})
        consistent(r,picked,k,'')
        if subset=='without_peak':
            peak,=[a for a in group if yes(a['contaminated'])]
            close(r['peak_ppm'],peak[k+'_ppm'])
            close(r['peak_error'],peak[k+'_error'])
            close(r['difference_snr'],(float(r['ppm'])-float(r['peak_ppm']))/
                  math.hypot(float(r['err']),float(r['peak_error'])))
            if w=='periodic' and k=='pc4':
                fixed=float(r['snr'])
    assert len(found)==len(totals)
    grid=info['grid']
    profile=list(rows(cat/'six_periods.csv'))
    chosen,=[r for r in profile if yes(r['selected_period'])]
    close(chosen['period_days'],p)
    close(chosen['combined'],fixed)
    close(grid['fixed'],fixed)
    other=[r for r in profile if not yes(r['selected_period']) and r['combined']]
    assert len(profile)==1202 and len(other)==int(grid['valid'])
    hi=max(other,key=lambda r:float(r['combined']))
    close(grid['max_period'],hi['period_days'])
    close(grid['max_snr'],hi['combined'])
    peaks=[]
    for v in rows(cat/'six_scrambles.csv.gz'):
        assert all(0<=int(v[k])<1201 for k in ('s10','s37'))
        assert 0<int(v['valid'])<=1201
        peaks.append(float(v['best']))
    assert len(peaks)==int(grid['trials'])==4095
    assert sum(q>=fixed for q in peaks)==grid['above_fixed']
    assert sum(q>=float(hi['combined']) for q in peaks)==grid['above_max']
    return dict(visits=len(visits),fixed=fixed,best=grid['max_snr'],rolled_ge=grid['above_max'],
                trials=len(peaks))


def inversion():
    cat,base,_=SAMPLES['faint']
    sid='5853242149032200704'
    stats=load(base/'inverted/checks.json')['summary']
    nominal={q['event_id'] for q in rows(cat/'events.csv.gz')
             if q['source_id']==sid and q['kind']=='single'}
    dates=table(cat/'inverted_timing.csv','event_id')
    assert dates.keys()==nominal and len(dates)==stats['pulses']
    selected=[v for v in dates.values() if yes(v['used'])]
    n=sorted({int(a['cycle']) for a in selected})
    assert len(n)==len(selected)==stats['cycle_times']
    weights=[(float(a['residual_days']),int(a['cycle'])) for a in selected]
    close(math.fsum(q for q,j in weights),0)
    assert abs(math.fsum(q*j for q,j in weights))<1.e-5
    for r in dates.values():
        close(float(r['center_btjd'])-float(r['residual_days']),
              stats['center_btjd']+stats['period_days']*int(r['cycle']))
    images=table(cat/'inverted_images.csv','sector')
    actual=list(rows(cat/'inverted_visits.csv'))
    assert len(images)==stats['sectors']==7
    assert len(actual)==len({a['cycle'] for a in actual})==stats['measured']==34
    assert all(float(a['eps'])<0 and float(a['target_eps'])<0 for a in images.values())
    assert all(float(a['eps'])<0 for a in actual)
    for s,r in images.items():
        assert sum(v['sector']==s for v in actual)==int(r['cycles'])
        close(r['separation'],math.hypot(float(r['east']),float(r['north'])))
    field=table(cat/'inverted_neighbors.csv','member')
    nearest=min(field.values(),key=lambda a:float(a['residual_arcsec']))
    assert nearest['member']==stats['nearest']['member'] and nearest['solution']=='EclipsingBinary'
    assert sid in field and nearest['member']!=sid
    close((float(nearest['orbital_period'])-stats['period_days'])*86400,stats['period_difference_seconds'])
    return dict(signals=len(dates),epochs=len(selected),decreases=len(actual),
                primary_period=stats['period_days'],member=nearest['member'])


def by_columns(path,keys):
    out={}
    for r in rows(path):
        k=tuple(r[col] for col in keys.split())
        assert k not in out,(path,k)
        out[k]=r
    return out


def levels():
    negative=defaultdict(set)
    raw=defaultdict(set)
    expected=Counter()
    other=Counter()
    refs={}
    keys=set()
    methods=Counter()
    for name in ('aperture_levels.csv.gz','field_levels.csv'):
        for q in rows(CAT/name):
            sid=q['source_id']
            s=int(q['sector'])
            pair=sid,s
            assert pair not in keys
            keys.add(pair)
            method=q.get('method','original')
            methods[method]+=1
            n,r=yes(q['negative']),yes(q['raw_negative'])
            for kind in ('flux','sap'):
                assert 0<=float(q[kind+'_err_max'])<1.e-8
                if kind+'_matched' in q:
                    assert yes(q[kind+'_matched'])
            if method=='finite':
                assert not (n or r or q['reference'] or q['raw'])
                continue
            assert (float(q['reference'])<0)==n
            assert (float(q['raw'])<0)==r
            if n:
                negative[sid].add(s)
                expected[sid]+=int(q['negative_peaks'])
                other[sid]+=int(q['positive'])
            if r:
                raw[sid].add(s)
            refs[pair]=(q['reference'],n,r)
    sources=table(CAT/'polarity.csv')
    assert sources.keys()==negative.keys()|raw.keys()
    for sid,q in sources.items():
        assert set(map(int,q['flipped'].split()))==negative[sid]
        assert int(q['sectors'])==len(negative[sid])
        assert int(q['changed_sap'])==len(raw[sid])
        assert int(q['positive'])==expected[sid]
        assert int(q['negative'])==other[sid]
    tests=by_columns(CAT/'pixel_injections.csv','source_id sector sign')
    counts=Counter()
    for (sid,s,sign),test in tests.items():
        assert (sid,s,str(-int(sign))) in tests and abs(int(sign))==1
        level,n,r=refs[sid,int(s)]
        assert n==yes(test['negative']) and r==yes(test['raw_negative'])
        counts[test['status']]+=1
        if test['status']!='measured':
            continue
        close(level,test['reference'])
        height=float(test['height'])
        close(height,int(sign)*6*float(test['pc4_err']))
        for k in ('pc4','flux'):
            close((float(test['new_'+k])-float(test['base_'+k]))/height,test[k+'_ratio'])
            counts[k+'_positive']+=int(float(test[k+'_ratio'])>0)
        if float(level)*float(test['new_reference'])>0:
            close(test['apparent_flux_ratio'],(-1 if n else 1)*float(test['flux_ratio']))
    assert counts['pc4_positive']==counts['measured']
    return dict(methods=dict(methods),stars=len(sources),negatives=sum(map(len,negative.values())),
                negative_sap=sum(map(len,raw.values())),new_singles=sum(expected.values()),pixels=dict(counts))


def signals(prefix):
    suffix='.gz' if prefix=='detector' else ''
    totals=table(CAT/(prefix+('_search.csv.gz' if prefix=='detector' else '.csv')))
    tests={}
    counts=Counter()
    def add(r,kind,clock,key):
        sid=r['source_id']
        assert key and key not in tests and totals[sid]['tic_id']==r['tic_id']
        p,c,w=clock
        assert float(p)>0 and float(w)>0
        tests[key]=(sid,r['tic_id'],kind,float(p),float(c),float(w))
        counts[sid,kind]+=1
    for r in rows(CAT/(prefix+'_events.csv.gz')):
        add(r,r['kind'],[r['period_days'],r['center_btjd'],r['fit_duration_days']],r['event_id'])
    for r in rows(CAT/(prefix+'_weak.csv'+suffix)):
        if r['direction']=='up':
            add(r,'weak',[r['period_days'],r['center_btjd'],r['duration_days']],r['event_id'])
        else:
            assert r['direction']=='down'
            counts[r['source_id'],'down']+=1
    for r in rows(CAT/(prefix+'_coherent.csv'+suffix)):
        add(r,'coherent',[r['up_period'],r['up_center'],r['up_width']],r['source_id']+'_coherent')
    for sid,r in totals.items():
        for col,kind in [('positive','single'),('stack_positive','stack'),('weak_up','weak'),('weak_down','down')]:
            assert int(r.get(col) or 0)==counts[sid,kind],(sid,col,counts[sid,kind])
        assert bool(r.get('coherent_inspect'))==(counts[sid,'coherent']==1)
    return tests


def same_clock(r,test):
    sid,tic,kind,p,c,w=test
    assert sid==r['source_id'] and tic==r['tic_id']
    if 'kind' in r:
        assert r['kind']==kind
    if 'duration_days' in r:
        close(r['duration_days'],w)
    if 'period_days' in r:
        close(r['period_days'],p)
    close(r['center_btjd'],c+p*int(r.get('cycle') or 0))


def weights(entries,error):
    best={}
    seen=set()
    for r in entries:
        pair=r['cycle'],r['sector']
        assert pair not in seen
        seen.add(pair)
        if r['status']=='measured':
            n=r['cycle']
            if n not in best or float(r[error])<float(best[n][error]):
                best[n]=r
    for r in entries:
        assert yes(r['selected'])==(best.get(r['cycle']) is r)
    return list(best.values())


def image_test(prefix,tests):
    masks=prefix=='inverted'
    filenames={'polarity':('polarity_images.csv','polarity_visits.csv.gz'),
               'direct':('direct_images.csv.gz','direct_image_visits.csv.gz'),
               'lia':('lia_images.csv','lia_image_epochs.csv.gz'),
               'expanded':('direct_all_images.csv','direct_all_epochs.csv.gz'),
               'inverted':('inverted_masks.csv','inverted_mask_visits.csv.gz')}
    result,measures=filenames[prefix]
    fields='event_id exclusion both model' if masks else 'event_id'
    summaries=by_columns(CAT/result,fields)
    grouped=defaultdict(list)
    counts=Counter()
    for r in rows(CAT/measures):
        same_clock(r,tests[r['event_id']])
        k=tuple(r[q] for q in fields.split())
        assert k in summaries
        grouped[k].append(r)
        counts[r['status']]+=1
        if r.get('peak_radius'):
            close(r['peak_radius'],math.hypot(float(r['peak_east']),float(r['peak_north'])))
        for side in ('plus','minus'):
            if r.get(side+'_radius'):
                close(r[side+'_radius'],math.hypot(float(r[side+'_east']),float(r[side+'_north'])))
            if r.get(side+'_joint'):
                close(r['apparent_eps'],float(r[side+'_joint'])+
                      float(r[side+'_leak'])*float(r[side+'_neighbor']))
    if masks:
        assert len(summaries)==33 and len({k[0] for k in summaries})==1
    else:
        assert {k[0] for k in summaries}==tests.keys()
    selected=0
    for key,r in summaries.items():
        same_clock(r,tests[r['event_id']])
        group=grouped[key]
        usable=weights(group,'pc4_err')
        assert len(group)==int(r['visits']) and len(usable)==int(r['measured'])
        selected+=len(usable)
        for method in ('pc4','native','pc8'):
            consistent(r,usable,method,physical=True)
            if usable:
                close(r[method+'_best'],max(float(q[method+'_snr']) for q in usable))
        if usable and r['tmag']:
            close(r['pc4_tic_ppm'],1.e6*float(r['pc4_eps'])*10**(.4*(float(r['tmag'])-20.44)))
    return dict(signals=len(summaries),visits=sum(counts.values()),unique=selected,status=dict(counts))


def polarity():
    tests=signals('polarity')
    return dict(images=image_test('polarity',tests),masks=image_test('inverted',tests))


def positions():
    source=table(CAT/'polarity_images.csv','event_id')
    ids={k for k,r in source.items() if r['priority']!='screen' or
         (float(r['pc4_snr'] or -99)>4 and float(r['pc4_other'] or -99)>1.5)}
    loc=by_columns(CAT/'signed_positions.csv','event_id mode')
    cover=defaultdict(list)
    for v in rows(CAT/'signed_epochs.csv.gz'):
        k=v['event_id'],v['mode']
        assert k in loc
        cover[k].append(v)
        item=source[k[0]]
        close(v['center_btjd'],float(item['center_btjd'])+int(v['cycle'])*float(item['period_days']))
    assert {k for k,m in loc}==ids and all((k,m) in loc for k in ids for m in ['near','far'])
    for k,v in loc.items():
        g=cover[k]
        assert len(g)==int(v['visits'])==int(source[k[0]]['visits'])
        selected=[r['cycle'] for r in g if yes(r['selected'])]
        assert len(selected)==len(set(selected))==int(v['measured'])
        assert set(selected)=={r['cycle'] for r in g if r['status']=='measured'}
        for t in [v]+g:
            if t.get('radius'):
                close(t['radius'],math.hypot(float(t['east']),float(t['north'])))
                assert yes(t['edge'])==(max(abs(float(t[j])) for j in ('east','north'))==60)
                assert float(t['eps'])*(-1 if k[1]=='dip' else 1)>0
    dips=[v for k,v in loc.items() if k[1]=='dip']
    assert len(dips)==3 and all(float(v['radius'])<=2 for v in dips)
    return dict(signals=len(ids),stars=len({v['source_id'] for v in loc.values()}),
                positions=len(loc),dips_near_target=len(dips))


def pairs():
    from statistics import median
    eclipses=by_columns(CAT/'paired_eclipses.csv','source_id kind')
    visits=by_columns(CAT/'paired_epochs.csv','source_id kind sector cycle')
    grouped=defaultdict(list)
    def subtract(q):
        if q['status']=='measured':
            close(q['leaked_eps'],float(q['neighbor_eps'])*float(q['leak']))
            close(q['joint_eps'],float(q['single_eps'])-float(q['leaked_eps']))
    for (sid,kind,s,n),r in visits.items():
        rec=eclipses[sid,kind]
        close(float(rec['epoch_btjd'])+int(n)*float(rec['period_days']),r['center_btjd'])
        assert rec['nearby']==r['nearby']!=sid
        grouped[sid,kind].append(r)
        subtract(r)
    for k,q in eclipses.items():
        group=grouped[k]
        use=[r for r in group if r['status']=='measured']
        assert len(group)==int(q['visits']) and len(use)==int(q['measured'])
        assert int(q['negative'])==sum(float(r['neighbor_eps'])<0 for r in use)
        close(q['depth_eps'],-median(float(v['neighbor_eps']) for v in use))
        close(q['median_joint'],median(float(v['joint_eps']) for v in use))
        close(q['delta_arcsec'],math.hypot(float(q['peak_east'])-float(q['east']),
                                         float(q['peak_north'])-float(q['north'])))
        a,b=[eclipses[k[0],kind] for kind in ('primary','secondary')]
        close(q['secondary_phase'],(float(b['epoch_btjd'])-float(a['epoch_btjd']))/float(q['period_days']))
    overlap=by_columns(CAT/'paired_overlaps.csv','event_id sector cycle mode')
    trigger=table(CAT/'polarity_images.csv','event_id')
    hits=0
    for (key,s,n,mode),r in overlap.items():
        sid=r['source_id']
        subtract(r)
        if r['calibration']=='measured':
            for col in ('joint','single'):
                close(r[col+'_snr'],float(r[col+'_corrected'])/float(r[col+'_error']))
        center=float(trigger[key]['center_btjd'])+int(n)*float(trigger[key]['period_days'])
        close(center,r['center_btjd'])
        p=float(r['period_days'])
        deltas={kind:math.remainder(center-float(eclipses[sid,kind]['epoch_btjd']),p)
                for kind in ('primary','secondary')}
        chosen=min(deltas,key=lambda k:abs(deltas[k]))
        assert chosen==r['near_kind']
        close(r['delta_days'],deltas[chosen])
        close(r['eclipse_width'],eclipses[sid,chosen]['duration_days'])
        hit=2*abs(deltas[chosen])<float(r['duration_days'])+float(r['eclipse_width'])
        assert hit==yes(r['intersects'])
        hits+=int(hit and mode=='near')
    bins=0
    for q in rows(CAT/'paired_profiles.csv.gz'):
        v=visits[q['source_id'],q['kind'],q['sector'],q['cycle']]
        assert v['status']=='measured' and int(q['frames'])>0
        assert abs(float(q['hours']))<=36*float(v['duration_days'])+1.e-6
        bins+=1
    return dict(systems=len(eclipses)//2,opportunities=len(visits),measured=sum(int(q['measured']) for q in eclipses.values()),
                negative=sum(int(q['negative']) for q in eclipses.values()),bins=bins,windows=len(overlap)//2,hits=hits)



def contrast_test(prefix,tests):
    """Reduce left and right side measurements without the photometry code."""
    label='checks' if prefix=='direct' else 'profiles'
    summaries=by_columns(CAT/(prefix+'_'+label+'.csv.gz'),'event_id mode')
    grouped=defaultdict(list)
    status=Counter()
    both=Counter()
    for v in rows(CAT/(prefix+'_epochs.csv.gz')):
        k=v['event_id'],v['mode']
        assert k in summaries
        same_clock(v,tests[k[0]])
        grouped[k].append(v)
        status[v['status']]+=1
        if v['status']=='measured':
            assert int(v['controls'])>=16
            for series in ('pc4','native'):
                for sign in ('left','right','mean'):
                    t=series+'_'+sign+'_'
                    close(v[t+'snr'],float(v[t+'ppm'])/float(v[t+'err']))
                    assert 0<=int(v[t+'ge'])<=int(v['controls'])
    assert {k for k,b in summaries}==tests.keys()
    for key in tests:
        a,b=[summaries[key,mode] for mode in ('near','far')]
        assert a['visits']==b['visits']
    counts=Counter()
    for k,rec in summaries.items():
        same_clock(rec,tests[k[0]])
        entries=grouped[k]
        use=weights(entries,'pc4_mean_err')
        assert len(entries)==int(rec['visits']) and len(use)==int(rec['measured'])
        if not use:
            assert not rec.get('pc4_mean_snr')
            continue
        counts[k[1]]+=1
        best=max(use,key=lambda v:float(v['pc4_mean_snr']))
        assert rec['best_cycle']==best['cycle']
        for series in ('pc4','native'):
            for sign in ('left','right','mean'):
                key=series+'_'+sign+'_'
                def weighted(records):
                    return statistics([float(q[key+'ppm']) for q in records],
                                      [float(q[key+'err']) for q in records])
                check=weighted(use)
                for col in ('ppm','err','snr','positive'):
                    close(rec[key+col],check[col])
                if len(use)>1:
                    close(rec[key+'other'],weighted([q for q in use if q is not best])['snr'])
                else:
                    assert not rec[key+'other']
            for arg in ['snr','other'] if len(use)>1 else ['snr']:
                low=min(float(rec[series+'_'+sg+'_'+arg]) for sg in ['left','right'])
                close(rec[series+'_lower_'+arg],low)
        if float(rec['pc4_lower_snr'])>=2 and float(rec['pc4_mean_other'] or -100)>=2:
            both[k[1]]+=1
    return dict(signals=len(tests),rows=len(summaries),status=dict(status),measured=dict(counts),sides=dict(both))


def profile_dips():
    tests=signals('polarity')
    summary=contrast_test('polarity',tests)
    from statistics import median
    profiles=defaultdict(list)
    for b in rows(CAT/'polarity_bins.csv.gz'):
        same_clock(b,tests[b['event_id']])
        assert int(b['exposures'])>0
        profiles[b['event_id'],b['cycle'],b['sector']].append((float(b['relative_time']),float(b['delta_ppm'])))
    dips=by_columns(CAT/'polarity_dips.csv','event_id cycle sector')
    assert dips.keys()==profiles.keys()
    groups=defaultdict(list)
    for k,v in dips.items():
        same_clock(v,tests[k[0]])
        values=profiles[k]
        close(median(h for x,h in values if 2.8<abs(x)<3.6),0.)
        a,b=[float(v[q]) for q in ('mask_lo','mask_hi')]
        candidates=[(x,-y) for x,y in values if a<=x<=b]
        depth=max(y for x,y in candidates)
        use=[(x,y) for x,y in candidates if y>.2*depth]
        phase=math.fsum(x*y for x,y in use)/math.fsum(y for x,y in use)
        dt=float(v['duration_days'])*phase
        close(v['dip_phase'],phase)
        close(v['delta_days'],dt)
        close(v['dip_start'],min(x for x,y in use))
        close(v['dip_end'],max(x for x,y in use))
        close(v['dip_depth_ppm'],depth)
        close(v['dip_center_btjd'],float(v['center_btjd'])+dt)
        groups[k[0]].append(v)
    from statistics import linear_regression
    for key,group in groups.items():
        fit=linear_regression([int(v['cycle']) for v in group],[float(v['dip_center_btjd']) for v in group])
        for r in group:
            close(r['empirical_period'],fit.slope)
            close(r['empirical_epoch'],fit.intercept)
            close(r['residual_min'],1440*(float(r['dip_center_btjd'])-fit.slope*int(r['cycle'])-fit.intercept))
    assert len(groups)==3 and len(dips)==7
    summary.update(dips=len(dips),systems=len(groups))
    return summary



def image_files(search=True):
    """Rehash every native series and every per-source direct fit."""
    import gzip
    import json
    from zipfile import ZipFile
    sector_refs={}
    for name in ('aperture_levels.csv.gz','field_levels.csv'):
        for r in rows(CAT/name):
            if r.get('method')!='finite':
                sector_refs[r['source_id'],r['sector']]=yes(r['negative'])
    catalog=table(CAT/'detector_series.csv.gz')
    sites=defaultdict(set)
    origin=Counter()
    frames=0
    for q in rows(CAT/'detector_sectors.csv.gz'):
        sid,s=q['source_id'],q['sector']
        assert s not in sites[sid] and q['tic_id']==catalog[sid]['tic_id']
        if q['origin']=='control':
            assert catalog[sid]['control_tic'] and not q['inverted']
        else:
            assert yes(q['inverted'])==sector_refs.pop((sid,s))
        sites[sid].add(s)
        origin[q['origin']]+=1
        assert q['status']=='measured' and float(q['last'])>float(q['first'])
        frames+=int(q['frames'])
    assert not sector_refs and sites.keys()==catalog.keys()
    assert len(catalog)==26249 and sum(origin.values())==90598 and frames==635560931
    for sid,entry in catalog.items():
        assert int(entry['measured'])==int(entry['attempted'])==len(sites[sid])
        close(entry['nominal_eps'],10.**(.4*(20.44-float(entry['magnitude']))))
        file=ROOT/entry['file']
        assert file==OUT/'detector_series/series'/(sid+'.npz')
        assert sha(file)==entry['sha256']
        with ZipFile(file) as archive:
            assert set(archive.namelist())=={'s'+s+'.npy' for s in sites[sid]}
    info=dict(stars=len(sites),origin=dict(origin),frames=frames)
    if not search:
        return info
    data=table(CAT/'detector_search.csv.gz')
    assert data.keys()==catalog.keys()
    scope=load(OUT/'detector_search/checks.json')
    direct=0
    count=Counter()
    event_set={r['event_id'] for r in rows(CAT/'detector_events.csv.gz')}
    lower={r['event_id'] for r in rows(CAT/'detector_weak.csv.gz')}
    for sid,r in data.items():
        assert r['tic_id']==catalog[sid]['tic_id']
        path=ROOT/r['fit']
        assert path==OUT/'detector_search/fits'/(sid+'.json.gz') and sha(path)==r['fit_sha256']
        with gzip.open(path,'rt') as stream:
            item=json.load(stream)
        assert item['signature']==scope['signature']
        q=item['coverage']
        for k,v in q.items():
            assert r[k]==('' if v is None else str(v)),(sid,k,r[k],v)
        direct+=q['direct']
        assert q['direct']<=q['all_sectors']
        assert set((q.get('tested') or '').split())<=sites[sid]
        for s in item['events']:
            count[s['kind']]+=1
            event_set.remove(s['event_id'])
            if s['kind']=='single':
                assert str(s['sector']) in sites[sid]
        for w in item['weak']:
            lower.remove(w['event_id'])
    assert not event_set and not lower
    assert scope['summary']['direct']==direct and scope['summary']['events']==count
    info.update(direct=direct,events=dict(count))
    return info


def direct_profiles():
    tests=signals('detector')
    return dict(contrasts=contrast_test('direct',tests),images=image_test('direct',tests))


def sector_null(path=CAT,partial=False):
    res=by_columns(path/'direct_null.csv.gz','source_id subset')
    trials=defaultdict(dict)
    for v in rows(path/'direct_rotations.csv.gz'):
        sid=v['source_id']
        t=int(v['trial'])
        assert t not in trials[sid]
        trials[sid][t]=v
    if not partial:
        stars={r['source_id'] for r in rows(CAT/'census.csv.gz') if float(r['period_days'])>=50.}
        want={q['source_id'] for q in rows(CAT/'detector_search.csv.gz')
              if int(q.get('stack_positive') or 0)>0 and q['source_id'] in stars}
        assert trials.keys()==want
    for (sid,k),q in res.items():
        n=int(q['trials'])
        z=trials[sid]
        assert set(z)==set(range(n+1))
        close(z[0][k],q['strength'])
        v=min(float(q['score'])/6,float(q['other_snr'])/(4.5 if int(q['observed'])==2 else 3.))
        close(v,q['strength'])
        # A blank denotes no eligible trial, even for a negative maximum.
        hits=[float(z[j][k]) if z[j][k] else -math.inf for j in range(1,n+1)]
        ge=sum(a>=float(z[0][k])-1.e-10 for a in hits)
        assert ge==int(q['ge']) and sum(a>=1 for a in hits)==int(q['above_threshold'])
        close(q['tail'],(ge+1)/(1+n))
    return dict(stars=len(trials),tests=len(res),realizations=sum(len(z)-1 for z in trials.values()))


def scenes(path=CAT,partial=False,preliminary=False,rank=False):
    assert not (rank and preliminary)
    stem='rank_scene_' if rank else 'lia_scene_' if preliminary else 'scene_'
    tests=by_columns(path/(stem+'models.csv.gz'),'test_id model')
    visits=by_columns(path/(stem+'visits.csv.gz'),'test_id model sector cycle')
    if not partial:
        q=table(CAT/('rank_clocks.csv' if rank else 'lia_follow.csv' if preliminary else 'direct_clocks.csv'),'test_id')
        assert set(tests)=={(k,model) for k in q for model in ('solo','bright','close')}
    field=defaultdict(list)
    for z in rows(path/(stem+'members.csv.gz')):
        k=tuple(z[q] for q in ['test_id','model','sector','cycle'])
        assert visits[k]['status']=='measured'
        field[k].append(z)
        close(z['radius'],math.hypot(float(z['east']),float(z['north'])))
        close(z['contribution_eps'],float(z['coupling'])*float(z['eps']))
    groups=defaultdict(list)
    for k,v in visits.items():
        test=tests[k[:2]]
        close(v['center_btjd'],float(test['center_btjd'])+float(test['period_days'])*int(v['cycle']))
        groups[k[:2]].append(v)
        if v['status']=='measured':
            assert len(field[k])==int(v['n_stars'])<=9
            assert float(v['identity_error'])<1.e-7 and float(v['leverage'])>=.99999
            members=sorted(field[k],key=lambda s:int(s['ordinal']))
            assert members[0]['member']==v['source_id'] and len({s['member'] for s in members})==len(members)
            close(members[0]['coupling'],1.)
            close(v['native_unshifted'],members[0]['eps'])
            close(v['coupling_eps'],math.fsum(float(r['contribution_eps']) for r in members[1:]))
            close(v['apparent_eps'],float(v['coupling_eps'])+float(v['native_unshifted']))
    for k,r in tests.items():
        use=weights(groups[k],'pc4_err')
        assert len(use)==int(r['measured']) and len(groups[k])==int(r['visits'])
        for method in ('native','pc4','pc8'):
            consistent(r,use,method,physical=True)
        if use:
            close(r['ppm'],1.e6*float(r['pc4_eps'])/float(r['level']))
            close(r['error_ppm'],1.e6*float(r['pc4_err'])/float(r['level']))
    return dict(clocks=len(tests)//3,visits=len(visits),measured=len(field),members=sum(map(len,field.values())))



def periods(path=CAT,targets_only=False):
    summary=table(path/'other_periods.csv.gz')
    occ=Counter()
    total=0
    roles=('eb','rvs','nss','supp','bh')
    for star in rows(CAT/'census.csv.gz'):
        k=star['source_id']
        r=summary[k]
        for name in ('tic_id','sample','nss_two_body','no_nss_solution','period_days'):
            assert star[name]==r[name]
        total+=1
        p=float(r['period_days'])
        assert int(r['rows'])>0
        for name in roles:
            v=int(r[name+'_count'])
            period=r[name+'_period_days']
            delta=r[name+'_relative']
            assert bool(period)==bool(v)==bool(delta)
            if not v:
                continue
            close(delta,float(period)/p-1)
            occ[name]+=1
            if yes(r['no_nss_solution']):
                assert name not in ('nss','supp')
                occ['absent_'+name]+=1
                if abs(float(delta))<=.01:
                    occ['near_'+name]+=1
    assert len(summary)==total==74620
    if targets_only:
        return dict(occ)
    fields=table(path/'period_fields.csv')
    seen=defaultdict(set)
    close_period=defaultdict(set)
    matches=Counter()
    for r in rows(path/'field_periods.csv.gz'):
        sid,member=r['source_id'],r['member']
        assert yes(r['self'])==(sid==member)
        p=float(r['field_period_days'])
        close(r['period_days'],summary[sid]['period_days'])
        assert 0<=float(r['separation_arcsec'])<=float(fields[sid]['field_radius'])
        if sid==member:
            assert int(summary[sid][r['catalog']+'_count'])>0
        else:
            seen[sid].add(member)
        ratio=p/float(r['period_days'])
        x=min((.5,1.,2.),key=lambda q:abs(ratio/q-1.))
        close(r['relative'],ratio/x-1.)
        close(r['multiple'],x)
        assert yes(r['near'])==(abs(float(r['relative']))<=.01)
        if yes(r['near']) and sid!=member:
            close_period[sid].add(member)
            matches[tuple(r.items())]+=1
    assert matches==Counter(tuple(r.items()) for r in rows(path/'period_coincidences.csv'))
    for sid,f in fields.items():
        assert len(seen[sid])==int(f['neighbors_with_period'])
        assert len(close_period[sid])==int(f['coincidences'])
    return dict(occ,fields=len(fields),matches=matches.total())


def lia(search=CAT,archive=CAT,side=CAT,partial=False):
    catalog=table(archive/'lia_catalog.csv.gz')
    stats=table(search/'lia_sources.csv.gz')
    assert catalog.keys()==stats.keys()
    selected={k for k,r in catalog.items() if yes(r['no_nss_solution'])}
    rate=1.-1.550519768e-8
    if not partial:
        assert len(catalog)==23530
        found=set()
        for r in rows(CAT/'other_periods.csv.gz'):
            if int(r['rvs_count']):
                sid=r['source_id']
                close(float(catalog[sid]['period'])*rate,r['rvs_period_days'])
                found.add(sid)
        assert found==catalog.keys()
    assert len(selected)==1828
    for sid,v in stats.items():
        r=catalog[sid]
        assert v['tic_id']==r['tic_id']
        if v['status']=='missing element':
            continue
        close(v['lia_days'],float(r['period'])*rate)
        close(v['relative_to_openorbit'],float(v['lia_days'])/float(r['openorbit_days'])-1)
        jd=2451545.+365.25*(float(r['ref_epoch'])-2000.)+float(r['t_periastron'])
        tdb=jd-2457000.-(jd-2443144.5003725)*1.550519768e-8-6.55e-5/86400.
        close(v['t_peri_btjd'],tdb)
        assert int(v['usable'])<=int(v['sectors'])
    by=defaultdict(list)
    for v in rows(search/'lia_epochs.csv.gz'):
        by[v['test_id']].append(v)
    tests=table(search/'lia_triggers.csv.gz','test_id')
    rises={}
    labels=Counter()
    count=0
    for r in rows(search/'lia_measurements.csv.gz'):
        sid=r['source_id']
        assert stats[sid]['status']=='ok'
        group=sid,r['branch'],r['clock']
        labels[group]+=1
        assert 0<=int(r['repeated'])<=int(r['examined'])<=int(r['trials'])
        n=int(r['number'])
        if not n:
            assert not r['test_id'] and not yes(r['triggered']) and not int(r['examined'])
            continue
        key=r['test_id']
        items=by.pop(key)
        cycles=[v['cycle'] for v in items]
        assert cycles==r['cycles'].split() and len(set(cycles))==n
        count+=n
        if r['clock']=='nominal':
            close(r['delta_days'],0)
            close(r['delta_btjd'],0)
            assert int(r['trials'])==1
        else:
            assert abs(float(r['delta_days']))<=min(.04*float(r['lia_days']),3*float(r['period_sigma_days']))+1.e-7
        a,b=[],[]
        for v in items:
            close(v['center_btjd'],float(r['center_btjd'])+int(v['cycle'])*float(r['period_days']))
            a.append(float(v['ppm']))
            b.append(float(v['error_ppm']))
            close(v['snr'],a[-1]/b[-1])
        weighted=statistics(a,b)
        for u,w in [('ppm','ppm'),('error_ppm','err'),('snr','snr')]:
            close(r[u],weighted[w])
        sign=1 if r['sign']=='rise' else -1
        z=[max(-8.,min(8.,sign*t/h)) for t,h in zip(a,b)]
        positive=sum(q>0 for q in z)
        assert positive==int(r['positive'])
        score=math.fsum(z)/math.sqrt(n)
        close(r['score'],score)
        other=(math.fsum(z)-max(z))/math.sqrt(max(1,n-1))
        if n>1:
            close(r['other'],other)
        chosen=n>=2 and positive>=.6*n and score>=6 and other>=(4.5 if n==2 else 3.)
        assert yes(r['triggered'])==chosen
        if chosen:
            assert tests.pop(key)==r
        if sign==1 and (chosen or r['control_tic']):
            rises[key]=r
    assert not by and not tests
    assert len(labels)==4*sum(s['status']=='ok' for s in stats.values())
    assert set(labels.values())<={1,2}
    follow=table(side/'lia_follow.csv','test_id')
    names=set(follow)
    sides=table(side/'lia_sides.csv.gz','test_id')
    assert sides.keys()==rises.keys()
    frequencies=Counter()
    for v in rows(side/'lia_contrasts.csv.gz'):
        r=sides[v['test_id']]
        close(v['center_btjd'],float(r['center_btjd'])+int(v['cycle'])*float(r['period_days']))
        frequencies[v['test_id'],v['mode']]+=1
        if yes(v['selected']):
            assert v['status']=='measured'
    for k,r in sides.items():
        assert all(r[i]==v for i,v in rises[k].items())
        assert int(r['n_epochs'])==int(r['number'])
        checked=[]
        for mode in ('near','far'):
            assert frequencies[k,mode]==int(r[mode+'_visits'])
            if (float(r[mode+'_flux_mean_other'] or -100)>=2 and
                float(r[mode+'_flux_lower_snr'] or -100)>=2 and
                float(r[mode+'_flux_mean_snr'] or -100)>=3):
                checked.append(mode)
        assert r['shoulders'].split()==checked
        assert bool(r['selection'])==yes(r['follow'])==(k in names)
        if r['control_tic'] or r['source_id'] in selected:
            assert k in names
        if k in names:
            assert r==follow[k]
    controls=by_columns(side/'lia_controls.csv','source_id branch')
    assert len(controls)==8
    for (sid,branch),z in controls.items():
        close(z['phase'],float(z['delta_days'])/float(z['period_days']))
        if branch=='catalog':
            assert float(z['correlation'])>.9
            close(z['correlation'],-float(controls[sid,'opposite']['correlation']))
    return dict(stars=len(catalog),visits=count,positive=len(rises),chosen=len(names),
                no_nss=len({r['source_id'] for r in rises.values()}&selected))


def assigned_clock(r,preliminary):
    return (r['source_id'],r['tic_id'],'lia' if preliminary else r['kind'],
            float(r['period_days']),float(r['center_btjd']),float(r['duration_days']))


def coverage():
    raw=table(CAT/'direct_targets.csv','test_id')
    expanded=table(CAT/'direct_clocks.csv','test_id')
    assert raw.keys()==expanded.keys()
    census=table(CAT/'census.csv.gz')
    signals={k:assigned_clock(q,False) for k,q in raw.items()}
    observed=defaultdict(set)
    added=Counter()
    originals=set()
    for k,r in raw.items():
        assert k==r['branch']+'_'+r['event_id']
        assert r['selection']
        item=expanded[k]
        for name,v in r.items():
            test='initial_'+name if name in ('visits','measured','cycles','n_epochs') else name
            assert v==item[test]
        star=census[r['source_id']]
        for name in ('control_tic','sample','nss_class','no_nss_solution','new_source','tic_id','g_mag'):
            assert star[name]==r[name]
        assert r['selection']=='reference' if r['control_tic'] else 'reference' not in r['selection']
    for branch,path in [('direct','direct_image_visits.csv.gz'),('signed','polarity_visits.csv.gz')]:
        for v in rows(CAT/path):
            key=branch+'_'+v['event_id']
            if key in raw:
                same_clock(v,signals[key])
                originals.add((key,v['sector'],v['cycle'],v['status']))
    limits={}
    wanted={q['source_id'] for q in raw.values()}
    for cat,b,_ in SAMPLES.values():
        for path in [b/'ledger/sectors.csv.gz',cat/'field_recovery.csv']:
            for r in rows(path):
                if r['source_id'] in wanted and (yes(r['usable']) if 'usable' in r else r['status']=='measured'):
                    k=r['source_id'],r['sector']
                    assert k not in limits
                    limits[k]=(float(r['first_btjd']),float(r['last_btjd']))
    by_sid=defaultdict(dict)
    for (sid,s),x in limits.items():
        by_sid[sid][s]=x
    for v in rows(CAT/'direct_opportunities.csv.gz'):
        key=v['test_id']
        same_clock(v,signals[key])
        pair=v['sector'],int(v['cycle'])
        assert pair not in observed[key]
        observed[key].add(pair)
        if v['origin']=='initial':
            originals.remove((key,v['sector'],v['cycle'],v['prior_status']))
        else:
            assert raw[key]['kind'] not in ('single','weak')
            assert v['origin'] in ('supplied','further stamp')
            a,b=limits[v['source_id'],v['sector']]
            assert a<=float(v['center_btjd'])<=b
            added[key]+=1
    assert not originals and observed.keys()==raw.keys()
    for k,r in expanded.items():
        sid,tic,kind,p,c,w=signals[k]
        visits=observed[k]
        assert len(visits)==int(r['visits']) and int(r['more_visits'])==added[k]
        indices=sorted({i for s,i in visits})
        assert indices==list(map(int,r['cycles'].split())) and len(indices)==int(r['n_epochs'])
        assert set(map(int,r['initial_cycles'].split()))<=set(indices)
        assert len(indices)-int(r['initial_n_epochs'])==int(r['more_epochs'])
        if kind in ('single','weak'):
            assert visits=={(r['single_sector'],0)}
        else:
            for s,(a,b) in by_sid[sid].items():
                for n in range(math.floor((a-c)/p),math.ceil((b-c)/p)+1):
                    if a<c+n*p<b:
                        assert (s,n) in visits
    return dict(stars=len(wanted),clocks=len(expanded),epochs=sum(map(len,observed.values())),
                additional=sum(added.values()),multi=sum(int(v['n_epochs'])>=2 for v in expanded.values()))


def extended_images(preliminary=False):
    clock=table(CAT/('lia_follow.csv' if preliminary else 'direct_clocks.csv'),'test_id')
    tests={k:assigned_clock(q,preliminary) for k,q in clock.items()}
    expected={}
    for v in rows(CAT/('lia_epochs.csv.gz' if preliminary else 'direct_opportunities.csv.gz')):
        key=v['test_id']
        if key in tests:
            k=key,v['sector'],v['cycle']
            assert k not in expected
            expected[k]=v['center_btjd']
    matched=0
    unchanged={}
    if not preliminary:
        for label,path in [('direct','direct_image_visits.csv.gz'),('signed','polarity_visits.csv.gz')]:
            for v in rows(CAT/path):
                key=label+'_'+v['event_id']
                if key in tests:
                    unchanged[key,v['sector'],v['cycle']]=v
    for r in rows(CAT/('lia_image_epochs.csv.gz' if preliminary else 'direct_all_epochs.csv.gz')):
        key=r['event_id'],r['sector'],r['cycle']
        close(expected.pop(key),r['center_btjd'])
        if key in unchanged:
            original=unchanged.pop(key)
            if key[0].startswith('direct_'):
                assert r['status']==original['status']
                if r['status']=='measured':
                    for name in ('native','pc4','pc8'):
                        for suffix in ('_eps','_err','_snr'):
                            close(r[name+suffix],original[name+suffix])
                    matched+=1
    assert not unchanged and not expected
    report=image_test('lia' if preliminary else 'expanded',tests)
    report['remeasured']=matched
    return report


def orbit_tests(preliminary=False,preview=False,partial=False,rank=False,arc=False,lens=False,
                opportunity=False,pulse=False,wd=False,adaptive=False,pair=False,earlier=False,wide=False):
    import gzip
    import json
    assert sum([arc,rank,preliminary,lens,opportunity,pulse,wd,adaptive,pair,earlier,wide])<=1
    label='lens_orbits' if lens else 'arc_orbits' if arc else 'rank_orbits' if rank else 'lia_orbits' if preliminary else 'direct_orbits'
    if opportunity or wd:
        prefix='wd_' if wd else 'opportunity_'
        label=prefix+'orbits'
    if adaptive:
        label='wd_clock_orbits'
    if pulse:
        label='aligned_orbits'
    if earlier:
        label='earlier_orbits'
    if wide:
        label='wide_orbits'
    if pair:
        label='pair_orbits'
    dest=(OUT/'smoke' if preview else OUT)/label
    if wide:
        parent=table(CAT/'wide_panel.csv','test_id')
    elif earlier:
        parent=table(CAT/'earlier_panel.csv','test_id')
    elif pair:
        parent=table(CAT/'pair_panel.csv','test_id')
    elif adaptive:
        parent=table((OUT/'smoke/wd_clocks' if preview else CAT)/'wd_clocks.csv','test_id')
    elif pulse:
        parent=table((OUT/'smoke/pulse_panel' if preview else CAT)/'pulse_panel.csv','test_id')
    elif opportunity or wd:
        keys=table((OUT/'smoke'/(prefix+'forecast') if preview else CAT)/(prefix+'forecasts.csv.gz'),'test_id')
        parent={q['test_id']:dict(q,n_epochs=q['visits'],kind='native')
                for q in rows((OUT/'smoke'/(prefix+'native') if preview else CAT)/(prefix+'native_fits.csv.gz'))
                if q['test_id'] in keys}
        assert parent.keys()==keys.keys()
    elif lens:
        keys=table((OUT/'smoke/lens_forecast' if preview else CAT)/'lens_forecasts.csv.gz','test_id')
        parent={q['test_id']:dict(q,n_epochs=q['visits'],kind='lens')
                for q in rows((OUT/'smoke/lens_search' if preview else CAT)/'lens_fits.csv.gz')
                if q['test_id'] in keys}
        assert parent.keys()==keys.keys()
    elif arc:
        parent=table((OUT/'smoke/arc_scan' if preview else CAT)/'arc_clocks.csv','test_id')
    elif rank:
        parent=table((OUT/'smoke/rank_frames' if preview else CAT)/'rank_clocks.csv','test_id')
    else:
        parent=table(CAT/('lia_follow.csv' if preliminary else 'direct_clocks.csv'),'test_id')
    combined=table((dest if preview else CAT)/(label+'.csv'),'test_id')
    if pulse:
        changes=table((dest if preview else CAT)/'alignment_changes.csv','test_id')
        previous=table(CAT/'pulse_orbits.csv','test_id')
        single={k for k,q in parent.items() if int(q['n_epochs'])==1 and int(q['cycles'])}
        assert len(changes)==7 and set(changes)==single
        assert len(previous)==197 and previous.keys()==parent.keys()
        assert not any(parent[k]['control_tic'] for k in single)
    status=Counter()
    checked=consistent_times=0
    if not partial:
        assert parent.keys()==combined.keys()
    def order(fits):
        a=[fits[k]['chi2'] for k in ('free','within','exact','central','edge_on') if k in fits]
        return all(x<=y+1.e-4 for x,y in zip(a,a[1:]))
    for k,q in combined.items():
        r=parent[k]
        same_clock(q,assigned_clock(r,preliminary))
        assert q['cycles']==r['cycles'] and q['n_epochs']==r['n_epochs']
        status[q['status']]+=1
        if q['status']!='measured':
            assert q['status'] in ('no primary model','no astrometric product')
            continue
        with gzip.open(dest/'fits'/(k+'.json.gz'),'rt') as f:
            result=json.load(f)
        assert result['source_id']==r['source_id'] and result['test_id']==k
        record=result['record']
        p,c=float(r['period_days']),float(r['center_btjd'])
        close(p,record['period'])
        times=sorted(c+n*p for n in map(int,r['cycles'].split()))
        assert len(times)==int(r['n_epochs'])>0
        for a,b in zip(record['centers'],times,strict=True):
            close(a,b)
        close(q['first_btjd'],times[0])
        close(q['last_btjd'],times[-1])
        if pulse:
            old=previous[k]
            if k in changes:
                item=changes[k]
                assert item['source_id']==r['source_id'] and q['constraint']=='fixed_epoch'
                with gzip.open(OUT/'pulse_orbits/fits'/(k+'.json.gz'),'rt') as f:
                    prior=json.load(f)
                assert len(prior['record']['centers'])==1
                close(prior['record']['centers'][0],item['previous_btjd'])
                close(item['previous_btjd'],c)
                close(item['observation_btjd'],times[0])
                for metric in ('fixed_delta','central_delta','timing_checked','rv_delta'):
                    assert old.get(metric,'')==item['prior_'+metric] and q.get(metric,'')==item[metric]
            else:
                for metric in ('first_btjd','last_btjd','free_period','free_chi2','fixed_delta','central_delta'):
                    close(q[metric],old[metric])
                assert yes(old['timing_checked'])==yes(q['timing_checked'])
        if preliminary:
            assert all(a['kind'].startswith('RVS.') for a in record['starts'])
            close(record['starts'][0]['p'],r['lia_days'])
            close(record['starts'][1]['omega']-record['starts'][0]['omega'],math.pi)
        joint='joint' in result
        n=int(q['valid_rv'])
        assert n==record['valid']['n'] and int(q['clean_rv'])<=n
        assert joint==(n>=9 and len(times)>1)
        solution=result['joint']['valid'] if joint else result['gaia']
        assert int(q['transits'])==solution['transits']
        assert q['constraint']==('fixed_epoch' if len(times)==1 else 'fixed_clock')
        f=solution['fits']
        g=result.get('fixed_clock',f)
        assert yes(q['nested'])==solution['ordered']==order(f)
        assert yes(q['fixed_ordered'])==(order(dict(free=f['free'],**g)) if 'fixed_clock' in result else order(f))
        close(q['free_chi2'],f['free']['chi2'])
        close(q['within_delta'],f['within']['chi2']-f['free']['chi2'])
        for label,model in [('free',f['free']),('fixed',g['exact']),('central',g.get('edge_on') or g['central'])]:
            assert yes(q[label+'_converged'])==model['converged']
            if label!='free':
                close(q[label+'_delta'],model['chi2']-f['free']['chi2'])
        valid=all(yes(q[z]) for z in ('nested','fixed_ordered','free_converged','fixed_converged','central_converged'))
        assert valid==yes(q['timing_checked'])
        checked+=valid
        consistent_times+=valid and -1.e-4<=float(q['fixed_delta'])<=9
    return dict(tests=len(combined),status=dict(status),checked=checked,times=consistent_times)
