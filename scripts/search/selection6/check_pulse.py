"""Independent recount of the sampled timing checks on Gaia and TESS."""
from collections import Counter,defaultdict
import math
import numpy as np

from . import CAT,ROOT,OUT,load
from .check_review import archive
from .rechecks import by_columns
from .validate import rows,table,yes,close


def clocks(preview,wd,pair=False,wide=False):
    if wide:
        assert not wd and not pair
        return table(archive(preview,'wide_panel')/'wide_panel.csv','test_id')
    if pair:
        assert not wd
        return table(CAT/'pair_panel.csv','test_id')
    if wd:
        return table(archive(preview,'wd_clocks')/'wd_clocks.csv','test_id')
    return table(archive(preview,'pulse_panel')/'pulse_panel.csv','test_id')


def panel(preview=False,wd=False):
    path=archive(preview,'wd_clocks' if wd else 'pulse_panel')
    links=by_columns(path/('wd_clock_links.csv' if wd else 'pulse_links.csv'),'grid original')
    selected=clocks(preview,wd)
    if wd:
        grids=['adaptive']
    else:
        grids=['draw'] if preview else ['draw','dense']
    if not preview:
        if wd:
            assert len(links)==1128
        else:
            assert len(selected)==197 and len(links)==226
    members=defaultdict(list)
    seen=set()
    required=set()
    reasons={}
    winners={}
    cycles=defaultdict(list)
    for grid in grids:
        stem=archive(preview,'wd_scan') if wd else CAT
        parent='wd_scan_winners' if wd else grid+'_review'
        for q in rows(stem/(parent+'.csv.gz')):
            key=(grid,q['test_id'])
            atom=(grid,q['source_id'],q['rule'])
            reason=''
            if q['control_tic']:
                if q['rule']=='repeat':
                    reason='reference'
            elif yes(q['review']):
                reason='review'
            elif (q['rule']=='free' and yes(q['shape_review']) and q['flag_bits']=='0'
                  and int(q['ge'])<=2 and float(q['z'])>=4.5):
                reason='shape only'
            if reason:
                seen.add(q['source_id'])
                required.add(atom)
            winners[key]=q
            reasons[key]=reason
        for v in rows(stem/(('wd_scan' if wd else grid)+'_visits.csv.gz')):
            k=grid,v['test_id']
            if k in links:
                cycles[k].append(int(v['cycle']))
    assert links.keys()=={k for k,r in winners.items() if wd or (k[0],r['source_id'],r['rule']) in required
                          or (r['source_id'] in seen and r['rule']=='repeat')}
    assert links.keys()==cycles.keys()
    for k,v in links.items():
        r=winners[k]
        key=v['test_id']
        q=selected[key]
        members[key].append(v)
        assert r['sign']==q['sign']==v['sign'] and v['reason']==reasons[k]
        for name in ('source_id','tic_id','rule','trials','score','ge','tail'):
            assert v[name]==r[name]
        for name in ('source_id','tic_id','draw','model','period_days','center_btjd','duration_days',
                     'impact','expected','ppm','error','ratio','near_min','far_min','away','drop1'):
            assert q[name]==r[name]
        if wd:
            assert r['batch']==q['batch']
        assert sorted(cycles[k])==list(map(int,q['cycles'].split()))
        assert len(set(cycles[k]))==len(cycles[k])==int(q['n_epochs'])
    assert members.keys()==selected.keys()
    for k,group in members.items():
        assert sorted(selected[k]['methods'].split())==sorted(v['rule'] for v in group)
        assert yes(selected[k]['primary'])==any(v['reason'] for v in group)
    return dict(stars=len({r['source_id'] for r in selected.values()}),links=len(links),clocks=len(selected),
                primary=sum(yes(r['primary']) and not r['control_tic'] for r in selected.values()))


def inputs(preview=False,wd=False,pair=False,wide=False):
    kind='wide_' if wide else 'pair_' if pair else 'wd_' if wd else 'pulse_'
    raw=table(archive(preview,kind+'input')/(kind+'input.csv'))
    sample=table(CAT/'census.csv.gz')
    if wide:
        selected={r['source_id'] for r in clocks(preview,wd,wide=True).values() if r['epoch_route']=='wide'}
    elif pair:
        selected={r['source_id'] for r in clocks(preview,wd,pair).values() if r['route']=='pair'}
    elif wd:
        selected={s for s,q in table(CAT/'wd_panel.csv.gz').items() if yes(q['extra'])}
    else:
        selected={q['source_id'] for q in clocks(preview,False).values()}
    assert raw.keys()==selected
    seen=Counter()
    for sid,q in raw.items():
        g=sample[sid]
        assert q['tic_id']==g['tic_id']
        earlier=bool(g['control_tic'] or int(g['window_repeat6_draws'])) and not wide
        if pair or wide:
            assert not earlier
        else:
            assert yes(q['opportunity'])==earlier
        assert yes(q['ready']) or preview
        if yes(q['ready']):
            for product in ('epoch_rv','epoch_astrometry'):
                present=g[product+'_flag'].lower()=='true'
                assert bool(q.get(product))==present
                if present:
                    assert int(q[product])>0
                    seen[product]+=1
                    if yes(q[product+'_added']):
                        assert not earlier
                        seen['added']+=1
    return dict(stars=len(selected),**seen)


def images(preview=False,wd=False,pair=False,wide=False):
    stem='wide_' if wide else 'pair_' if pair else 'wd_' if wd else 'pulse_'
    base=archive(preview,stem+'images')
    root=(OUT/'smoke' if preview else OUT)/(stem+'images')
    rates=by_columns(base/(stem+'rates.csv.gz'),'source_id sector')
    stamps=by_columns(base/(stem+'images.csv.gz'),'source_id sector')
    assert rates.keys()==stamps.keys()
    census=table(CAT/'census.csv.gz')
    if wide:
        desired={r['source_id'] for r in clocks(preview,wd,wide=True).values() if r['route']=='wide'}
    elif pair:
        desired={r['source_id'] for r in clocks(preview,wd,pair).values() if r['route']=='pair'}
    elif wd:
        desired={s for s,q in table(CAT/'wd_panel.csv.gz').items() if yes(q['extra'])}
    else:
        desired={q['source_id'] for q in clocks(preview,False).values()}
    counts=Counter()
    bystar=defaultdict(dict)
    for k,x in rates.items():
        s,sector=k
        y=stamps[k]
        assert y['source_id']==s and y['tic_id']==census[s]['tic_id']
        assert x['original']==y['original']
        close(x['nominal_eps'],y['nominal_eps'])
        assert (ROOT/y['file']).is_file() and len(y['raw_sha256'])==64
        counts[x['status']]+=1
        bystar[s][sector]=x
    assert bystar.keys()<=desired and (preview or bystar.keys()==desired)
    samples=0
    for s,series in bystar.items():
        assert len(series)==int(census[s]['total_sectors'])
        with np.load(root/'series'/(s+'.npz')) as data:
            assert set(data.files)=={a for a,r in series.items() if r['status']=='measured'}
            for a in data.files:
                z=data[a]
                r=series[a]
                assert z.shape==(int(r['n']),7) and np.isfinite(z).all() and np.all(np.diff(z[:,0])>0)
                close(z[0,0],r['first_btjd'])
                close(z[-1,0],r['last_btjd'])
                samples+=len(z)
    return dict(stars=len(bystar),sectors=len(stamps),samples=samples,status=dict(counts))


def amplitude(values,amp='ppm',error='error'):
    inv=sum(1./float(q[error])**2 for q in values)
    a=sum(float(q[amp])/float(q[error])**2 for q in values)
    return a/inv,1./math.sqrt(inv),a/math.sqrt(inv)


def profiles(preview=False,wd=False,pair=False,wide=False):
    step='wide_profiles' if wide else 'pair_profiles' if pair else 'wd_profiles' if wd else 'pulse_profiles'
    stem='wide_native_' if wide else 'pair_' if pair else 'wd_clock_' if wd else 'pulse_'
    base=archive(preview,step)
    full=clocks(preview,wd,pair,wide)
    stats=by_columns(base/(stem+'profiles.csv.gz'),'test_id mode')
    visits=by_columns(base/(stem+'visits.csv.gz'),'test_id mode cycle sector')
    local=by_columns(base/(stem+'local.csv.gz'),'test_id mode cycle')
    sides=by_columns(base/(stem+'sides.csv.gz'),'test_id mode cycle flank')
    tests={k for k,m in stats}
    assert tests<=full.keys() and (preview or tests==full.keys())
    assert len(stats)==2*len(tests)
    cycles=defaultdict(list)
    for (k,m,c,s),v in visits.items():
        r=full[k]
        assert r['sign']==v['sign'] and r['source_id']==v['source_id']
        assert yes(v['original'])==(c in r['cycles'].split())
        close(r['duration_days'],v['duration_days'])
        close(float(r['center_btjd'])+int(c)*float(r['period_days']),v['center_btjd'])
        if v['status']=='measured':
            close(v['ppm'],float(v['raw_ppm'])-float(v['shift'])*float(v['formal_ppm']))
            close(v['error'],float(v['formal_ppm'])*float(v['scale']))
            close(v['z'],float(v['ppm'])/float(v['error']))
        cycles[k,m,c].append(v)
    assert cycles.keys()==local.keys() and len(sides)==2*len(local)
    picked=defaultdict(list)
    for (k,m,c),group in cycles.items():
        best=min(group,key=lambda v:(v['status']!='measured',float(v['cadence']),int(v['sector'])))
        assert yes(best['used']) and sum(yes(v['used']) for v in group)==1
        picked[k,m].append(best)
        row=local[k,m,c]
        assert row['sector']==best['sector'] and row['sign']==best['sign']
        close(row['center_btjd'],best['center_btjd'])
        if row['status']=='measured':
            close(row['score'],float(row['rate'])/float(row['err']))
            close(row['snr'],float(row['eps'])/float(row['uncertainty']))
            close(row['eps'],(float(row['score'])-float(row['bias']))*float(row['err']))
        for f in ('near','far'):
            flank=sides[k,m,c,f]
            assert flank['sector']==best['sector']
            if flank['status']=='measured':
                for a in ['left','right','mean']:
                    p='pc4_'+a
                    close(flank[p+'_snr'],float(flank[p+'_ppm'])/float(flank[p+'_err']))
    null=(OUT/'smoke' if preview else OUT)/step/'rotations.npz'
    expected=set()
    with np.load(null) as f:
        for (k,m),q in stats.items():
            assert m in ('projection','deblended')
            sign=int(q['sign'])
            assert sign==int(full[k]['sign'])
            v=picked[k,m]
            assert len(v)==int(q['attempts'])==int(q['local_attempts'])
            vals=[x for x in v if x['status']=='measured']
            assert len(vals)==int(q['measured'])
            new=sum(not yes(r['original']) for r in vals)
            assert new==int(q['new_epochs'])
            clean=[local[k,m,x['cycle']] for x in v if local[k,m,x['cycle']]['status']=='measured']
            assert len(clean)==int(q['local_measured'])
            if clean:
                for field,val in zip(('amplitude','error','z'),amplitude(clean,'eps','uncertainty'),strict=True):
                    close(val,q['local_'+field])
            if not vals:
                assert not q['ppm']
                continue
            y,dy,z=amplitude(vals)
            close(y,q['ppm'])
            close(dy,q['error'])
            close(sign*z,q['z'])
            if pair or wide:
                close(q['search_absolute_ppm'],abs(float(full[k]['ppm'])))
                close(sign*y/float(q['search_absolute_ppm']),q['recovered_ratio'])
            else:
                close(sign*y/float(q['expected']),q['ratio'])
            assert int(q['positive'])==sum(sign*float(x['ppm'])>0 for x in vals)
            best=sorted(vals,key=lambda x:-sign*float(x['z']))
            assert best[0]['sector']==q['peak_sector']
            for label,part in [('drop1',best[1:]),('drop2',best[2:]),
                               ('away',[x for x in vals if x['sector']!=q['peak_sector']]),
                               ('original',[x for x in vals if yes(x['original'])]),
                               ('extra',[x for x in vals if not yes(x['original'])])]:
                if part:
                    close(sign*amplitude(part)[2],q[label])
                else:
                    assert not q.get(label)
            key=k+'.'+m
            expected.add(key)
            off=f[key]
            assert len(off)==int(q['trials']) and (preview or len(off)==4095)
            assert int(q['ge'])==sum(off>=float(q['z'])-1.e-10)
            close(q['tail'],(int(q['ge'])+1)/(len(off)+1))
        assert set(f.files)==expected
    return dict(clocks=len(tests),summaries=len(stats),visits=len(visits),selected=len(local),
                controls=len(expected),flanks=len(sides))


def held_data(preview=False,partial=False):
    root=archive(preview,'held_location')
    full=table(root/'held_location_clocks.csv.gz','test_id')
    layers=('wd',) if partial else ('opportunity','wd')
    picked=set()
    chosen={}
    links=defaultdict(set)
    source_rows={}
    for src in layers:
        rows_by_id=table(CAT/(src+'_forecasts.csv.gz'),'test_id')
        for t in rows(CAT/(src+'_native_fits.csv.gz')):
            if t['rule']!='repeat':
                continue
            k=t['test_id']
            q=rows_by_id.pop(k)
            assert t['source_id']==q['source_id'] and t['sign']==q['sign']
            ix=q['source_id'],q['sign']
            def num(field):
                return float(q.get(field) or '-inf')
            held=(yes(q['eligible']) and num('held_measured')>=2 and num('held_positive')>=2
                  and num('held_z')>=2.5 and min(num('held_away'),num('held_drop1'))>=1.5)
            many=int(t['measured'] or 0)>=3 and float(t['z'] or '-inf')>=4.
            size=(int(t['measured'] or 0)>=2 and float(t['z'] or '-inf')>=3.5
                  and .33*float(t['expected'])<=abs(float(t['ppm']))<=3*float(t['expected']))
            omit=min(float(t[v] or '-inf') for v in ['away','drop1'])>=2
            flags=dict(reference=bool(t['control_tic']),forecast=held,full=omit and many,scale=omit and size)
            selection={a for a,b in flags.items() if b}
            if selection:
                picked.add(t['source_id'])
            chosen.setdefault(ix,k)
            links[ix].add(k)
            source_rows[k]=src,t,selection
        assert not rows_by_id
    required={k for ix,k in chosen.items() if ix[0] in picked}
    assert full.keys()<=required if partial else full.keys()==required
    for k,q in full.items():
        ix=q['source_id'],q['sign']
        layer,t,selection=source_rows[k]
        assert q['layer']==layer and set(q['selection'].split())==selection
        assert set(q['links'].split())==links[ix]
        assert all(q[a]==v for a,v in t.items())
        for other in links[ix]:
            assert selection==source_rows[other][2]
            for a in ('period_days','center_btjd','duration_days','ppm','z'):
                assert q[a]==source_rows[other][1][a]
    visits={}
    for layer in layers:
        for v in rows(CAT/(layer+'_native_visits.csv.gz')):
            k=v['test_id']
            if k not in full or v['status']!='measured':
                continue
            assert (k,v['cycle']) not in visits
            visits[k,v['cycle']]=dict(v,sign=full[k]['sign'])
    return full,visits


def location(preview=False,wd=False,pair=False,wide=False,held=False,partial=False):
    prefix='held_location' if held else 'wide_location' if wide else 'pair_location' if pair else 'wd_location' if wd else 'pulse_location'
    base=archive(preview,prefix)
    if held:
        assert not (wd or pair or wide) and (not partial or preview)
        full,visits=held_data(preview,partial)
    else:
        full=clocks(preview,wd,pair,wide)
        step='wide_profiles' if wide else 'pair_profiles' if pair else 'wd_profiles' if wd else 'pulse_profiles'
        data=archive(preview,step)/('wide_native_visits.csv.gz' if wide else 'pair_visits.csv.gz' if pair else 'wd_clock_visits.csv.gz' if wd else 'pulse_visits.csv.gz')
        visits={(v['test_id'],v['cycle']):v for v in rows(data)
                if v['mode']=='projection' and yes(v['used']) and v['status']=='measured'
                and yes(full[v['test_id']]['primary'])}
    def read(label):
        return base/(prefix+'_'+label+'.csv.gz')
    epochs=by_columns(read('epochs'),'test_id cycle mode')
    marks=by_columns(read('summary'),'test_id mode')
    points=by_columns(read('points'),'test_id mode member')
    pairs=by_columns(read('pairs'),'test_id mode neighbor_id source')
    assert (preview and not held) or {k[:2] for k in epochs}==visits.keys()
    counts=Counter()
    for (key,n,m),r in epochs.items():
        v=visits[key,n]
        assert r['sector']==v['sector'] and r['sign']==v['sign']
        close(r['center_btjd'],v['center_btjd'])
        if r['status']=='measured':
            assert m in ('original','sky')
            close(r['z'],float(r['ppm'])/float(r['error']))
            counts[key,m]+=1
    assert counts.keys()==marks.keys()
    maps=defaultdict(dict)
    for r in rows(read('grid')):
        key=r['test_id'],r['mode']
        spot=float(r['east']),float(r['north'])
        assert spot not in maps[key] and key in marks
        maps[key][spot]=float(r['z'])
    for (key,m),q in marks.items():
        assert counts[key,m]==int(q['n'])
        assert int(q['trials'])==2047 or preview
        p=points[key,m,'0']
        assert p['source_id']==p['neighbor_id']==full[key]['source_id']
        for k in ['ppm','error','z','ge']:
            close(q[k],p[k])
        grid=maps[key,m]
        assert len(grid)==841
        close(grid[0.,0.],q['z'])
        close(max(grid.values()),q['best_z'])
        if pair or wide:
            close(q['search_height'],abs(float(full[key]['ppm'])))
        else:
            close(q['nominal_height'],full[key]['expected'])
        close(q['fit_height'],max(0.,float(q['ppm'])))
        x,y=float(q['east']),float(q['north'])
        close(math.hypot(x,y),q['radius'])
        close(grid[x,y],q['best_z'])
        assert yes(q['edge'])==(max(abs(x),abs(y))==42.)
        for field in ('ge','grid_ge','search_ge' if pair or wide else 'nominal_ge','fit_ge'):
            assert 0<=int(q[field])<=int(q['trials'])
    expected=set()
    for (key,m,j),r in points.items():
        close(r['z'],float(r['ppm'])/float(r['error']))
        close(r['delta'],float(marks[key,m]['z'])-float(r['z']))
        if j!='0' and yes(r['separable']):
            assert float(r['separation'])<=50.
            for a in ('0',j):
                expected.add((key,m,r['neighbor_id'],a))
    assert pairs.keys()==expected
    for q in pairs.values():
        close(q['z'],float(q['ppm'])/float(q['error']))
    return dict(tests=len(marks),epochs=len(epochs),stars=len({x['source_id'] for x in marks.values()}),
                neighbors=len(points)-len(marks),pairs=len(pairs))


def review(preview=False):
    """Verify one-to-one timing identities across all follow-up products."""
    root=archive(preview,'pulse_review')
    records=table(root/'pulse_review.csv.gz','test_id')
    sections=by_columns(root/'pulse_counts.csv','sample grid sign subset criterion')
    assert len(records)==1059 and len(sections)==1056
    panels=table(CAT/'pulse_panel.csv','test_id')|table(CAT/'wd_clocks.csv','test_id')
    assert panels.keys()==records.keys()
    assert len({r['source_id'] for r in records.values()})==309
    assert sum(yes(r['primary']) for r in records.values())==84
    flux=by_columns(archive(preview,'pulse_light')/'pulse_light_tests.csv.gz','clock band mask')
    links=by_columns(archive(preview,'pulse_light')/'pulse_light_links.csv.gz','origin source_id key')
    keys=defaultdict(list)
    for path in ['pulse_links','wd_clock_links']:
        for v in rows(CAT/(path+'.csv')):
            keys[v['test_id']].append(v)
    assert set(keys)==set(records) and sum(map(len,keys.values()))==1354
    moving=defaultdict(list)
    if not preview:
        for v in rows(CAT/'track_review.csv.gz'):
            if v['sample_test']=='sampled':
                moving[v['event_id']].append(v)
    def match(q,r,prefix,names):
        assert r['source_id']==q['source_id'] and r['tic_id']==q['tic_id']
        for k in names.split():
            assert q.get(prefix+k,'')==r.get(k,''),(q['test_id'],prefix,k)
    def score(r,col):
        return float(r.get(col) or '-inf')
    def repeated(r,name):
        return (score(r,name+'measured')>=3 and score(r,name+'z')>=3. and
                min(score(r,name+'away'),score(r,name+'drop1'))>=2.)
    for wd in (True,False):
        p='wd_' if wd else 'pulse_'
        a='wd_clock_' if wd else 'pulse_'
        images=by_columns(archive(preview,p+'profiles')/(a+'profiles.csv.gz'),'test_id mode')
        orb=a if wd else 'aligned_'
        fits=table(archive(preview,orb+'orbits')/(orb+'orbits.csv'),'test_id')
        positions=by_columns(archive(preview,p+'location')/(p+'location_summary.csv.gz'),'test_id mode')
        ztf=table(CAT/('ztf_'+p+'tests.csv.gz'),'clock')
        obj=table(CAT/('ztf_'+p+'links.csv.gz'),'key')
        prefix=p if wd else 'aligned_'
        spectra=by_columns(archive(preview,prefix+'spectra')/(prefix+'ca_orbits.csv.gz'),'source_id origin mode')
        for k,r in records.items():
            if (r['grid']=='adaptive')!=wd:
                continue
            sid=r['source_id']
            assert all(r[c]==v for c,v in panels[k].items())
            for q in keys[k]:
                name=q['rule']+'_'
                match(r,q,name,'original reason tail ge trials')
                if q['family_ge']:
                    close(r[name+'family_tail'],(1+int(q['family_ge']))/(1+int(q['trials'])))
                h=('wd_scan',sid,q['original']) if wd else ('pulse_panel',sid,k)
                if not preview or h in links:
                    assert links[h]['clock']==r['gaia_clock']
            if r.get('gaia_clock'):
                for band in ('g','bp','rp'):
                    for m in ('strict','use'):
                        q=flux[r['gaia_clock'],band,m]
                        close(q['center_btjd'],r['center_btjd'])
                        close(q['period_days'],r['period_days'])
                        close(q['width_days'],r['duration_days'])
                        match(r,q,'gaia_'+('strict_' if m=='strict' else '')+band+'_','inside visits ppm error_ppm snr')
            if k in obj:
                assert yes(r['on_panel']) and obj[k]['clock']==r['ztf_clock']
                match(r,ztf[r['ztf_clock']],'ztf_','usable inside visits raw_scaled_ppm peers_scaled_ppm')
            else:
                assert not yes(r['on_panel']) and not r['ztf_clock']
            v=spectra.get((sid,k,'central'))
            if v:
                match(r,v,'ca_','status expected_k predicted_above_reversed predicted_above_zero used')
            assert yes(r['spectrum'])==bool(v and v['status']=='measured')
            for mode in ('projection','deblended'):
                if not preview or (k,mode) in images:
                    match(r,images[k,mode],mode+'_','ppm error z measured drop1 away local_z local_drop1 local_away')
            if not preview or k in fits:
                match(r,fits[k],'orbit_','constraint status timing_checked fixed_delta central_delta valid_rv')
            for m,pref in [('original','loc_'),('sky','sky_')]:
                if (k,m) in positions:
                    assert yes(r['primary'])
                    match(r,positions[k,m],pref,'n z best_z east north radius fit_r90')
            if not preview and yes(r['primary']) and r['sign']=='1' and not r['control_tic']:
                seq=moving.pop(k,[])
                assert int(r['motion_visits'])==len(seq)==int(r['projection_measured'])
                for x in ('near','imaged','directed','attenuated','persists'):
                    assert int(r['motion_'+x])==sum(yes(v[x]) for v in seq)
            image=repeated(r,'projection_')
            red=repeated(r,'projection_local_')
            separated=repeated(r,'deblended_')
            assert yes(r['image_repeat'])==image and yes(r['red_repeat'])==red
            assert yes(r['separated_repeat'])==separated
            valid=(r['orbit_timing_checked']=='True' and r['orbit_constraint']=='fixed_clock' and
                   -.0001<=score(r,'orbit_fixed_delta')<=9.)
            assert yes(r['clock9'])==valid
            sides=min(score(r,'projection_local_'+f+'_pc4_lower_snr') for f in ('near','far'))
            assert yes(r['shape1'])==(sides>=1.) and yes(r['shape2'])==(sides>=2.)
            consistent=image and red and valid and sides>=1.
            assert yes(r['stable'])==consistent
            physical=consistent and .33<=score(r,'projection_ratio')<=3.
            assert yes(r['scaled'])==physical
            assert yes(r['stable_separated'])==(physical and separated)
            inside=(score(r,'loc_z')>=3. and score(r,'loc_radius')<=score(r,'loc_fit_r90'))
            assert yes(r['stable_location'])==(physical and inside)
    assert preview or len(moving)==1 and next(iter(moving)).endswith('.lead.dense')
    for (sample,grid,sign,subset,criterion),q in sections.items():
        data=[r for r in records.values() if (grid=='all' or grid==r['grid']) and
              (sample=='control')==bool(r['control_tic']) and
              (sample!='no_nss_clean' or r['flag_bits']=='0') and sign==r['sign'] and
              (subset=='all' or yes(r['primary'])) and (criterion=='total' or yes(r[criterion]))]
        assert len(data)==int(q['tests'])
        assert len({r['source_id'] for r in data})==int(q['stars'])
        assert len({(r['source_id'],r['center_btjd'],r['period_days'],r['duration_days']) for r in data})==int(q['clocks'])
    return dict(stars=len({r['source_id'] for r in records.values()}),tests=len(records),criteria=len(sections))


def calendar(preview=False):
    """Check the calendar against the positive timing keys and contact geometry."""
    from datetime import datetime
    from astropy.constants import c
    from astropy import units as u
    from astropy.coordinates import get_body_barycentric,SkyCoord
    from astropy.time import Time
    root=archive(preview,'pulse_calendar')
    catalog=table(root/'pulse_calendar_sources.csv','clock')
    links=by_columns(root/'pulse_calendar_links.csv','origin test_id')
    events=by_columns(root/'pulse_calendar_windows.csv','clock cycle')
    sectors=load(OUT/'pointing/checks.json')['layout']
    assert {v['clock'] for v in links.values()}==catalog.keys()
    assert len({(q['source_id'],q['period_days'],q['center_btjd'],q['duration_days'])
                for q in catalog.values()})==len(catalog)
    required=set()
    candidates={v['test_id'] for v in rows(CAT/'held_location_clocks.csv.gz')
                if 'forecast' in v['selection'].split() and v['sign']=='1'}
    for phase in ('pulse_review','opportunity_review','wd_review'):
        for v in rows(archive(preview,phase)/(phase+'.csv.gz')):
            if v['sign']!='1' or v['control_tic']:
                continue
            if phase!='pulse_review' and not yes(v['available']):
                assert not v['forecast'] and not v['double_clean']
                continue
            if not (yes(v['primary']) if phase=='pulse_review' else
                    yes(v['forecast']) or yes(v['double_clean']) or yes(v['scaled']) or
                    yes(v['double_scale']) or v['test_id'] in candidates):
                continue
            key=phase,v['test_id']
            required.add(key)
            q=links[key]
            if phase!='pulse_review':
                assert all(v[f]==q[f] for f in ('clock9','scaled','forecast','double_clean','double_scale'))
                assert yes(q['season_trigger'])==(v['test_id'] in candidates)
            clock=catalog[q['clock']]
            assert q['source_id']==v['source_id']==clock['source_id']
            assert v['tic_id']==q['tic_id']==clock['tic_id'] and yes(clock['no_nss_solution'])
            for name in ('period_days','center_btjd','duration_days'):
                close(q[name],clock[name])
                close(v[name],q[name])
    assert required==links.keys()
    visits=defaultdict(list)
    by_id=defaultdict(list)
    # Compute the Earth-to-SSB projection directly from each printed UTC.
    times=[]
    points=[]
    targets=[]
    for (key,n),r in events.items():
        q=catalog[key]
        assert q['source_id']==r['source_id'] and q['tic_id']==r['tic_id']
        t=float(q['center_btjd'])+int(n)*float(q['period_days'])
        w=float(q['duration_days'])
        close(r['btjd'],t)
        close(r['duration_days'],w)
        visits[key].append(r)
        by_id[r['source_id']].append((t-.5*w,t+.5*w,r['window_group']))
        sector=sectors[r['sector']]
        assert sector['start']==r['sector_start']<=r['utc_geocenter'][:10]<r['sector_stop']==sector['stop']
        center=datetime.fromisoformat(r['utc_geocenter']).replace(tzinfo=None)
        distance=min(abs((center-datetime.fromisoformat(sector[k])).total_seconds())/86400. for k in ('start','stop'))
        close(r['days_to_boundary'],distance)
        for label,time in [('start_',t-w*.5),('',t),('end_',t+w*.5)]:
            suffix='' if label else '_geocenter'
            a=datetime.fromisoformat(r[label+'utc'+suffix])
            b=datetime.fromisoformat(r[label+'jst'+suffix])
            assert a==b and a.utcoffset().total_seconds()==0. and b.utcoffset().total_seconds()==32400.
            times.append(a)
            points.append((float(q['ra']),float(q['dec'])))
            targets.append(time)
        consistent=yes(r['planned_detector']) and (r['camera'],r['ccd'])==(r['aberrated_camera'],r['aberrated_ccd'])
        assert bool(r['edge_pixels'])==consistent
        margins=[]
        if consistent:
            for prefix in ('','aberrated_'):
                x,y=[float(r[prefix+k]) for k in ('column','row')]
                margins.extend([x-44.5,2092.5-x,y-.5,2048.5-y])
            close(r['edge_pixels'],min(margins))
        assert yes(r['interior'])==(consistent and min(margins)>=4.5 and distance>=2.+w/2.)
    stamps=Time(times,scale='utc')
    coords=SkyCoord(*np.asarray(points).T,unit='deg')
    delta=(get_body_barycentric('earth',stamps).dot(coords.cartesian)/c).to_value(u.day)
    assert np.max(abs(stamps.tdb.jd-2457000.+delta-np.asarray(targets)))*86400.<.51
    for k,q in catalog.items():
        group=sorted(visits[k],key=lambda v:int(v['cycle']))
        assert len(group)==int(q['cycles'])
        assert all(int(b['cycle'])==int(a['cycle'])+1 for a,b in zip(group,group[1:]))
        for name in ('planned_detector','interior'):
            keep=[r for r in group if yes(r[name])]
            assert len(keep)==int(q[name])
            if keep:
                assert q[name+'_first_jst']==keep[0]['jst_geocenter'] and q[name+'_sector']==keep[0]['sector']
    groups=set()
    for tests in by_id.values():
        limit=-np.inf
        for a,b,label in sorted(tests):
            if a>limit:
                assert label not in groups
                groups.add(label)
                name=label
            assert name==label
            limit=max(limit,b)
    return dict(stars=len({q['source_id'] for q in catalog.values()}),links=len(links),clocks=len(catalog),
                centers=len(events),groups=len(groups),
                planned=len({q['window_group'] for q in events.values() if yes(q['planned_detector'])}),
                interior=len({q['window_group'] for q in events.values() if yes(q['interior'])}))
