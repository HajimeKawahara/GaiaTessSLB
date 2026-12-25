"""Reconstruct archival selections and clock tests from the stored measurements."""
from collections import Counter,defaultdict
import math

from . import CAT,OUT
from .validate import rows,table,yes,close
from .rechecks import by_columns
from .check_pulse import amplitude


def base(stage,preview):
    return OUT/'smoke'/stage if preview else CAT


def read_panel(preview):
    return table(base('earlier_panel',preview)/'earlier_panel.csv','test_id')


def panel(preview=False):
    panel=read_panel(preview)
    subjects={q['source_id'] for q in panel.values()}
    stars={r['source_id']:r for r in rows(CAT/'census.csv.gz') if r['source_id'] in subjects}
    coverage=table(base('kepler_light',preview)/'kepler_coverage.csv')
    prior=defaultdict(set)
    for r in rows(base('mission_transfer',preview)/'mission_clocks.csv.gz'):
        if yes(r['repeat']):
            prior[r['test_id']].add(r['band'])
    assert prior.keys()<=panel.keys()
    path={r['source_id']:r['route'] for r in rows(CAT/'pair_panel.csv')}
    path.update((r['source_id'],'wd') for r in rows(CAT/'wd_panel.csv.gz') if yes(r['extra']))
    path.update((r['source_id'],'opportunity' if yes(r['opportunity']) else 'pulse')
                for r in rows(CAT/'pulse_panel.csv'))
    expected=set()
    visits=defaultdict(list)
    for kind,label,file in [('single','pair_kepler_review','kepler_single_review'),
                            ('orbit','kepler_orbits','kepler_winners')]+[
            (k,'pair_'+k+'_review','pair_'+k+'_review') for k in ('kepler','archive','joint')]:
        for r in rows(base(label,preview)/(file+'.csv.gz')):
            k=r['event'] if kind=='single' else r['test_id']
            z=float(r['z'] or '-inf')
            if kind=='single':
                selected=yes(r['direct'])
            elif kind=='orbit':
                selected=(yes(r['shape_review']) or yes(r['review']) or
                          r['rule']=='repeat' and (yes(r['reference']) or z>=6 and int(r['measured'])>=2))
            else:
                selected=kind!='archive' and (
                    yes(r['strict']) or yes(r['shape']) and yes(r['matched']) or
                    yes(r['winner']) and (yes(r['reference']) or z>=8 and float(r['tail'])<=.05))
            if not selected and k not in prior:
                continue
            assert k not in expected
            expected.add(k)
            q=panel[k]
            assert q['kind']==kind and set(q['transferred'].split())==prior[k]
            assert all(q[a]==r[a] for a in ('source_id','tic_id','number','sign','center_btjd','duration_days'))
            assert q['period_days']==r['p' if kind=='single' else 'period_days']
            sid=q['source_id']
            g=stars[sid]
            source=coverage[sid]
            assert q['number']==source['number'] and int(q['sections'])==int(source['usable'])>0
            assert all(q[a]==g[a] for a in ('tic_id','new_source','sample','flag_bits','total_sectors','no_nss_solution'))
            route=path.get(sid,'earlier')
            if g['control_tic'] or yes(g['no_nss_solution']) and int(g['window_repeat6_draws']):
                route='opportunity'
            assert q['route']==route
            if kind=='single':
                visits[k].append(0)
                assert r['section']==q['seed_section'] and r['dt_a']==q['grid_epoch_offset']
        if kind!='single':
            job,name=('kepler_orbits','kepler') if kind=='orbit' else ('pair_'+kind,'pair_'+kind)
            for v in rows(base(job,preview)/(name+'_visits.csv.gz')):
                k=v['test_id']
                if k in panel:
                    assert panel[k]['kind']==kind
                    visits[k].append(int(v['cycle']))
    assert panel.keys()==visits.keys()==expected
    for k,entry in panel.items():
        assert len(set(visits[k]))==int(entry['n_epochs'])
        assert sorted(visits[k])==list(map(int,entry['cycles'].split()))
    return dict(stars=len(subjects),tests=len(panel),visits=sum(map(len,visits.values())),
                transfers=len([k for k in prior if prior[k]]))


def inputs(preview=False):
    entries=table(base('earlier_input',preview)/'earlier_input.csv')
    parent={q['source_id']:q for q in read_panel(False).values()}
    assert entries.keys()==parent.keys()
    hist=Counter()
    for r in rows(CAT/'census.csv.gz'):
        sid=r['source_id']
        if sid not in entries:
            continue
        q=entries[sid]
        assert yes(q['ready']) and q['route']==parent[sid]['route'] and q['tic_id']==r['tic_id']
        for k in ('epoch_rv','epoch_astrometry'):
            assert bool(q.get(k))==(r[k+'_flag'].lower()=='true')
            if q.get(k):
                hist['products']+=1
                assert int(q[k])>0
                if yes(q[k+'_added']):
                    assert q['route']=='earlier'
                    hist['new']+=1
    return dict(stars=len(parent),**hist)


def totals(r,visits,sides,prefix=''):
    assert int(r[prefix+'attempts'])==len(visits)
    clean=[q for q in visits if q['status']=='measured']
    assert int(r[prefix+'measured'])==len(clean)
    assert int(r[prefix+'masked'])==sum(yes(v['masked']) for v in clean)
    if clean:
        a,e,z=amplitude(clean,'eps','uncertainty')
        for key,x in [('amplitude',a),('error',e),('z',z),
                      ('chi2',sum(((float(v['eps'])-a)/float(v['uncertainty']))**2 for v in clean))]:
            close(r[prefix+key],x)
        assert int(r[prefix+'positive'])==sum(float(q['snr'])>0 for q in clean)
        top=sorted(clean,key=lambda q:-float(q['snr']))
        assert r[prefix+'dominant_sector']==top[0]['sector']
        for name,part in [('drop1',top[1:]),('drop2',top[2:]),
                          ('away',[q for q in clean if q['sector']!=top[0]['sector']])]:
            if part:
                close(r[prefix+name],amplitude(part,'eps','uncertainty')[-1])
            else:
                assert not r.get(prefix+name)
    else:
        assert not r.get(prefix+'amplitude')
    for direction in ('near','far'):
        use=[v for v in sides if v['flank']==direction and v['status']=='measured']
        tag=prefix+direction+'_'
        assert len(use)==int(r[tag+'measured'])
        if use:
            for mode in ('adjusted','native'):
                def level(s):
                    key=mode+'_'+s
                    return amplitude(use,key+'_ppm',key+'_err')[-1]
                close(min(level('left'),level('right')),r[tag+mode+'_lower_snr'])


def native(preview=False):
    stem=base('earlier_native',preview)
    tests=read_panel(preview)
    epochs=by_columns(stem/'earlier_epochs.csv.gz','test_id cycle')
    records=by_columns(stem/'earlier_local.csv.gz','test_id cycle mode')
    sides=by_columns(stem/'earlier_sides.csv.gz','test_id cycle mode flank')
    profiles=by_columns(stem/'earlier_profiles.csv.gz','test_id mode')
    assert set(profiles)=={(k,m) for k in tests for m in ('pdc','sap')}
    assert len(sides)==2*len(records)==4*len(epochs)
    measurements=defaultdict(list)
    brackets=defaultdict(list)
    for (k,n),r in epochs.items():
        q=tests[k]
        assert all(r[a]==q[a] for a in ('source_id','tic_id','number','sign','mission','kind'))
        close(r['center_btjd'],float(q['center_btjd'])+int(n)*float(q['period_days']))
        assert yes(r['original'])==(n in q['cycles'].split())
        if r['centroid_status']=='measured':
            x,y,ex,ey=[float(r['centroid_'+a]) for a in ('x','y','ex','ey')]
            close(r['centroid_distance'],math.hypot(x,y))
            close(r['centroid_scaled'],math.hypot(x/ex,y/ey))
            close(r['centroid_tail'],(1.+int(r['centroid_ge']))/(1.+int(r['centroid_trials'])))
        for mode in ('pdc','sap'):
            v=records[k,n,mode]
            assert all(r[a]==v[a] for a in ('source_id','tic_id','sign','sector','center_btjd','original'))
            if v['status']=='measured':
                close(v['eps'],float(v['rate'])-float(v['bias'])*float(v['err']))
                close(v['snr'],float(v['eps'])/float(v['uncertainty']))
            measurements[k,mode].append(v)
            for f in ('near','far'):
                u=sides[k,n,mode,f]
                assert u['center_btjd']==v['center_btjd'] and u['sector']==v['sector']
                brackets[k,mode].append(u)
    for key,r in profiles.items():
        assert r['sign']==tests[key[0]]['sign']
        v,b=measurements[key],brackets[key]
        totals(r,v,b)
        extra=[q for q in v if not yes(q['original'])]
        cycles={q['cycle'] for q in extra}
        totals(r,extra,[u for u in b if u['cycle'] in cycles],'extra_')
    return dict(clocks=len(tests),epochs=len(epochs),measured=sum(v['status']=='measured' for v in records.values()))


def findings(preview=False):
    panel=read_panel(preview)
    parent=base('earlier_native',preview)
    local=by_columns(parent/'earlier_local.csv.gz','test_id mode cycle')
    profiles=by_columns(parent/'earlier_profiles.csv.gz','test_id mode')
    epochs=defaultdict(list)
    for v in rows(parent/'earlier_epochs.csv.gz'):
        if v['centroid_status']=='measured':
            epochs[v['test_id']].append(float(v['centroid_tail']))
    transfer=by_columns(base('mission_transfer',preview)/'mission_clocks.csv.gz','test_id band')
    fits=table(CAT/'earlier_orbits.csv','test_id') if not preview else {}
    path=base('earlier_findings',preview)
    values=table(path/'earlier_findings.csv','test_id')
    assert panel.keys()==values.keys()
    for k,q in values.items():
        assert all(q[n]==v for n,v in panel[k].items())
        assert len(epochs[k])==int(q['centroids'])
        assert sum(t<=.01 for t in epochs[k])==int(q['large_shift'])
        assert any(t<=.01 for t in epochs[k])==yes(q['centroid_flag'])
        def num(r,key):
            return float(r.get(key) or '-inf')
        one={}
        repeated={}
        shaped={}
        for m in ('pdc','sap'):
            p=profiles[k,m]
            for name in ('amplitude','z','drop1','extra_z','measured','positive','extra_measured','status'):
                assert (q.get(m+'_'+name) or '')==(p.get(name) or '')
            one[m]=q['kind']=='single' and num(local.get((k,m,'0'),{}),'snr')>=3
            repeated[m]=(num(p,'measured')>=2 and num(p,'positive')>=2 and
                         num(p,'positive')>=.6*num(p,'measured') and num(p,'z')>=3 and num(p,'drop1')>=2)
            shaped[m]=repeated[m] and all(num(p,f+'_adjusted_lower_snr')>=1 for f in ('near','far'))
        assert yes(q['one'])==one['pdc'] and yes(q['single_both'])==all(one.values())
        assert yes(q['recurrent'])==repeated['pdc'] and yes(q['shape'])==shaped['pdc']
        assert yes(q['sap'])==shaped['sap'] and yes(q['both'])==all(shaped.values())
        held=set()
        for m in ('pdc','sap','tess'):
            t=transfer.get((k,m))
            if t:
                assert t['source_id']==q['source_id'] and t['period_days']==q['period_days']
                close(float(t['center_btjd'])-float(q['center_btjd']),q['grid_epoch_offset'] or 0)
                if yes(t['repeat']):
                    held.add(m)
                for n in ('measured','repeat','z','tail','status'):
                    assert (t.get(n) or '')==(q.get('test_'+m+'_'+n) or '')
        assert yes(q['transferred_clock'])==('tess' in held or {'pdc','sap'}<=held)
        f=fits.get(k,{})
        checked=f.get('timing_checked')=='True'
        valid=checked and -.0001<=num(f,'fixed_delta')<=9
        central=valid and -.0001<=num(f,'central_delta')<=9
        steady=all(shaped.values()) and valid and f.get('constraint')=='fixed_clock'
        assert yes(q['tested'])==checked and yes(q['time'])==valid and yes(q['central'])==central
        assert yes(q['consistent'])==steady and yes(q['weak_single'])==(valid and all(one.values()))
        for mode,lo,hi in [('wd',.3,1.4),('point',1.2,100.)]:
            expected=num(f,'central_'+mode+'_ppm')
            observed=num(q,'pdc_seed_eps' if q['kind']=='single' else 'pdc_amplitude')
            plausible=(lo<=num(f,'central_mass')<=hi and expected>0 and
                       .33<=observed/expected<=3 and .5<=num(f,'central_width')/num(q,'duration_days')<=2)
            assert yes(q[mode])==plausible
        assert yes(q['proportional'])==(central and steady and (yes(q['wd']) or yes(q['point'])))
    counts=by_columns(path/'earlier_counts.csv','group kind sign')
    assert len(counts)==48
    for (group,kind,sgn),a in counts.items():
        selected=[q for q in values.values() if q['sign']==sgn and kind in ('all',q['kind'])
                  and yes(q['reference'])==(group=='reference') and (group=='all' or yes(q[group]))]
        assert len(selected)==int(a['clocks']) and len({q['source_id'] for q in selected})==int(a['stars'])
        for field in a:
            if field.endswith('_stars'):
                key=field[:-6]
                part=[x for x in selected if yes(x[key])]
                assert len(part)==int(a[key]) and len({q['source_id'] for q in part})==int(a[field])
    return dict(tests=len(values),stars=len({q['source_id'] for q in values.values()}),
                groups=len(counts),checked=sum(yes(q['tested']) for q in values.values()))
