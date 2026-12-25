"""Generate the complete offline source index from the archived survey tables.

All source identifiers remain strings. Use the original measurements with
full precision in the scientific tables. Rounding here is for display.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

from . import CAT,OUT,sha,load,dump,CONTROL
from .catalog import write
from .census import source
from .epoch_checks import pin
from .highlights import FEATURED

FIELDS=('source_id tic_id sample channel g_mag ra dec period_days period_error_days '
        'eccentricity inclination_deg inclination_error_deg flag_bits '
        'no_astro_two_body no_nss_solution nss_two_body previous_selection prior_photometry '
        'prior_period_days total_sectors usable_sectors added_sectors '
        'blind_single bls positive_single additional_single positive_bls positive_stack positive_window '
        'n_review n_caution window_repeat_draws requested unavailable tic_match').split()

PRECISION=dict(g_mag=3,ra=7,dec=7,period_days=8,period_error_days=8,eccentricity=6,
               inclination_deg=4,inclination_error_deg=4,prior_period_days=8)
BOOL='no_astro_two_body no_nss_solution prior_photometry blind_single bls'.split()
INTS=('flag_bits previous_selection total_sectors positive_single additional_single positive_bls '
      'positive_stack positive_window n_review n_caution window_repeat_draws requested unavailable').split()
NUMBERS=('sign period_days center_btjd duration_days available positive snr amplitude uncertainty '
         'drop1 drop2 mask_pc4_snr mask_pc4_other near_pc4_lower_snr far_pc4_lower_snr '
         'fixed_delta central_delta detector_bright detector_checked').split()
STAGES=('direct','lia','stack')


def compact(r):
    values=[]
    for k in FIELDS:
        v=r[k]
        if k in PRECISION:
            v=rounded(v,PRECISION[k])
        elif k in INTS:
            v=int(v)
        elif k in BOOL:
            assert v in ('True','False')
            v=int(v=='True')
        elif k=='tic_match':
            v=0 if not r['tic_id'] else 1 if v=='same Gaia ID' else 2
        values.append(v)
    return values


def rounded(v,d=4):
    return round(float(v),d) if v!='' else None


def compact_test(q):
    rec={k:q[k] for k in ('test_id','stage','kind','branch','selection','constraint','clock')}
    for k in NUMBERS:
        prec=9 if k in ('period_days','center_btjd','duration_days') else 4
        rec[k]=rounded(q[k],prec)
    for k in ('joint3','repeat2','sides2','comparable','clock9'):
        assert q[k] in ('True','False')
        rec[k]=q[k]=='True'
    # The three local indicators are independent conditions in the UI.
    # The published sensitivity table applies them in sequence.
    def both(k1,k2):
        return all(q[k] and float(q[k])>=2. for k in [k1,k2])
    rec['other2']=both('drop1','mask_pc4_other')
    rec['both2']=both('near_pc4_lower_snr','far_pc4_lower_snr')
    assert rec['repeat2']==(rec['joint3'] and rec['other2'])
    assert rec['sides2']==(rec['repeat2'] and rec['both2'])
    rec['epochs']=[]
    return rec


def add_panel(detail,stats,read,opportunity=False,wd=False):
    # Index by the original ID string. Timing rows for the additional
    # dense check stay separate from the population predictions.
    label='wd' if wd else 'opportunity' if opportunity else 'physics'
    tag=label+'_' if opportunity or wd else ''
    prefix=tag or 'lens_'
    visits=([('full','opportunity_native','opportunity_native_visits.csv.gz'),
             ('held','opportunity_forecast','opportunity_held.csv.gz')] if opportunity else
            [('full','lens_search','lens_visits.csv.gz'),('held','lens_forecast','lens_predictions.csv.gz')])
    if wd:
        visits=[('full','wd_native','wd_native_visits.csv.gz'),('held','wd_forecast','wd_held.csv.gz')]
    tests={}
    for q in read(prefix+'review.csv.gz',prefix+'review'):
        sid=q['source_id']
        s=int(q['sign'])
        views=detail[sid].setdefault(label,[])
        if s==1:
            stats[label]+=1
            if opportunity:
                added=q['prior_epoch_search']=='False'
                detail[sid]['additional_epoch']=added
                stats['additional_epoch']+=int(added)
                stats['opp_nss']+=int(q['no_nss_solution']=='True')
        if q['available']!='True':
            continue
        num=('period_days center_btjd duration_days impact expected measured positive ppm error z drop1 '
             'held_measured held_positive held_ppm held_error held_z held_drop1 gain_tail tail '
             'fixed_delta central_delta fixed_mass projected_z separated_z forecast_group_tail '
             'forecast_rank forecast_members').split()
        if opportunity:
            num+=('binned_matching rank_family_tail binned_tail fixed_snr').split()
        elif wd:
            num+=('sampled_matching free_matching sampled_z free_z').split()
        else:
            num+=('image_period_days image_projected_z image_tail').split()
        flags=('baseline','scaled','forecast','clock9')
        a={k:rounded(q[k],9 if k.endswith(('_days','_btjd','tail')) else 5) for k in num}
        a.update(key=q['test_id'],model=q['model'],sign=s,full=[],held=[],node=q['node'],opportunity=opportunity,wd=wd)
        if opportunity or wd:
            a['double_clean']=q['double_clean']=='True'
            a['number']=int(q['visits'])
            stats['wd_double' if wd else 'double_clean']+=int(s==1 and a['double_clean'])
        a.update({k:q[k]=='True' for k in flags})
        assert a['key'] not in tests
        if s==1:
            stats[tag+'measured']+=1
            for flag in flags[:3]:
                stats[tag+flag]+=int(a[flag])
        tests[a['key']]=a
        views.append(a)
    for part,stage,name in visits:
        for r in read(name,stage):
            k=r['test_id']
            if part=='held':
                k=k.rsplit('.',1)[0]
                assert k in tests
            if k not in tests or r['status']!='measured':
                continue
            tests[k][part].append([int(r['sector']),int(r['cycle']),rounded(r['center_btjd'],6),
                                    rounded(r['ppm'],2),rounded(r['error'],2),rounded(r['z'],3)])
            stats[prefix+part]+=1
    for a in tests.values():
        for table,pref in [('full',''),('held','held_')]:
            a[table].sort(key=lambda z:z[2])
            assert a[pref+'measured']==len(a[table]),(a['key'],table,a[pref+'measured'],len(a[table]))
    assert len(tests)==stats[tag+'measured']*2
    for sid,d in detail.items():
        if label in d:
            assert [a['sign'] for a in d[label]] in ([],[1,-1])
    return tests


def sampled(detail,stats,read):
    # Include the screened stars even if there are no eligible times.
    original={q['source_id']:q for q in read('draw_sources.csv.gz')}
    for q in read('dense_grid.csv.gz'):
        sid=q['source_id']
        d=detail[sid]
        old=original.pop(sid,None)
        d['draws']=[int(old[k]) if old else 0 for k in ('covered_models','repeat_models')]
        d['draws']+=[int(q[k]) for k in ('selected','repeat_selected')]
        if not q['control_tic']:
            assert q['no_nss_solution']=='True'
            stats['grid']+=1
            stats['repeat_grid']+=int(q['repeat_selected'])>0
    assert not original and stats['grid']==9772
    for q in read('wd_predictions.csv.gz','wd_epochs'):
        d=detail[q['source_id']]
        if 'wd' in d:
            v=[int(q[k]) for k in ('al_epochs','valid_rv','clean_rv')]
            assert v==d.get('gaia_epoch',d.get('added_gaia',d.setdefault('wd_gaia',v)))
    stats['epoch_union']=sum(any(k in d for k in ('gaia_epoch','added_gaia','wd_gaia')) for d in detail.values())
    for q in read('extra_light_targets.csv.gz','extra_light'):
        d=detail[q['source_id']]
        v=[int(q[k]) for k in ('g_use','bp_use','rp_use')]
        if 'gaia' in d:
            assert v==d['gaia'][:3]
        else:
            d['extra_light']=v
            stats['phot_extra']+=1
    for label in ('aligned','wd'):
        for q in read(label+'_ca_orbits.csv.gz',label+'_spectra'):
            if q['mode']=='catalog':
                d=detail[q['source_id']]
                assert int(q['used'])==d.setdefault('spectra',int(q['used']))
    stats['spectra']=sum('spectra' in d for d in detail.values())
    links=defaultdict(list)
    for q in read('pulse_calendar_windows.csv','pulse_calendar'):
        if q['planned_detector']=='True':
            links[q['clock']].append([int(q['sector']),q['jst_geocenter'],q['interior']=='True'])
    clock={}
    for q in read('pulse_calendar_links.csv','pulse_calendar'):
        sid=q['source_id']
        item=links[q['clock']]
        assert (q['origin'],q['test_id']) not in clock
        clock[q['origin'],q['test_id']]=item
        if q['origin']!='pulse_review':
            label=q['origin'].split('_')[0]
            a,=[x for x in detail[sid][label] if x['key']==q['test_id']]
            a['windows']=item
    data={}
    num=('period_days center_btjd duration_days expected impact measured ppm error z drop1 '
         'orbit_fixed_delta orbit_central_delta loc_east loc_north loc_fit_r90 nearest_separation '
         'gaia_g_inside gaia_g_snr ztf_inside ca_used').split()
    for mode in ('projection','deblended'):
        num+=[mode+'_'+k for k in ('measured','ppm','error','z','drop1','away','local_z','local_drop1')]
    flags=('primary','image_repeat','red_repeat','clock9','stable','scaled','stable_separated',
           'stable_location','motion_hit','motion_loss')
    for q in read('pulse_review.csv.gz','pulse_review'):
        sid=q['source_id']
        key=q['test_id']
        assert key not in data and 'draws' in detail[sid]
        v={k:rounded(q[k],9 if k.endswith(('_days','_btjd')) else 5) for k in num}
        v.update({k:q[k]=='True' for k in flags})
        v.update(key=key,grid=q['grid'],sign=int(q['sign']),model=q['model'],projection=[],deblended=[],rules=[])
        for rule in ('repeat','free','all'):
            if q[rule+'_tail']:
                v['rules'].append([rule,bool(q[rule+'_reason']),rounded(q[rule+'_tail'],9),
                                   rounded(q[rule+'_family_tail'],9)])
        v['windows']=clock.get(('pulse_review',key))
        assert (v['windows'] is not None)==(not q['control_tic'] and v['primary'] and v['sign']==1)
        data[key]=v
        detail[sid].setdefault('sampled',[]).append(v)
        stats['sampled_tests']+=1
    for name,stage in [('pulse_visits.csv.gz','pulse_profiles'),('wd_clock_visits.csv.gz','wd_profiles')]:
        for r in read(name,stage):
            if r['status']!='measured' or r['used']!='True':
                continue
            v=data[r['test_id']]
            v[r['mode']].append([int(r['sector']),int(r['cycle']),rounded(r['center_btjd'],6),
                                 rounded(r['ppm'],2),rounded(r['error'],2),rounded(r['z'],3)])
            stats['sampled_'+r['mode']]+=1
    for v in data.values():
        for name in ('projection','deblended'):
            v[name].sort(key=lambda x:x[2])
            assert (v[name+'_measured'] or 0)==len(v[name])
    for d in detail.values():
        if 'sampled' not in d:
            continue
        stats['sampled']+=1
        d['sampled'].sort(key=lambda q:(not q['primary'],-q['sign'],not q['scaled'],q['grid'],q['key']))
        if 'control' not in d:
            positive=[v for v in d['sampled'] if v['primary'] and v['sign']==1]
            stats['sample_positive']+=bool(positive)
            stats['sample_scaled']+=any(q['scaled'] for q in positive)
            stats['sample_field']+=any(q['windows'] for q in positive)
    assert (stats['sampled'],stats['sampled_tests'],stats['sample_positive'])==(309,1059,23)


def add_diagnostics(detail,stats,read):
    tests=add_panel(detail,stats,read)
    add_panel(detail,stats,read,True)
    add_panel(detail,stats,read,wd=True)
    high=next(q for q in read('lead_orbits.csv','lead_dynamics') if q['model_id']=='valid.dense.chord')
    forecast=next(q for q in read('lead_orbit_held.csv','lead_dynamics')
                  if q['velocity']=='valid' and q['prescription']=='chord')
    a=dict(key=high['model_id'],sign=1,model='finite',duration_days=rounded(high['width'],9),
           impact=rounded(high['b']),period_days=rounded(high['period_days'],9),
           center_btjd=rounded(high['center_btjd'],9),expected=rounded(high['expected']),
           fixed_delta=rounded(high['delta']),fixed_mass=rounded(high['companion_mass']),full=[],held=[])
    for label,data in [('',high),('held_',forecast)]:
        for name in ('measured','positive','ppm','error','z'):
            a[label+name]=rounded(data[name],5)
        a[label+'drop1']=rounded(data['drop'],5)
    for e in read('lead_orbit_visits.csv','lead_dynamics'):
        key=e['model_id']
        if key==high['model_id'] or (key.startswith('valid.omit_') and key.endswith('.chord')):
            assert e['status']=='measured'
            a['full' if key==high['model_id'] else 'held'].append(
                [int(e['sector']),int(e['cycle']),rounded(e['btjd'],6),rounded(e['ppm'],2),
                 rounded(e['error'],2),rounded(e['z'],3)])
    d=detail[high['source_id']]
    assert len(d['physics'])==2 and len(a['held'])==len(a['full'])==12
    for key in ('full','held'):
        a[key].sort(key=lambda v:v[2])
    d['physics'].insert(0,a)
    for r in read('arc_ca_orbits.csv.gz','arc_spectra'):
        if r['mode']=='catalog':
            d=detail[r['source_id']]
            if 'spectra' in d:
                assert d['spectra']==int(r['used'])
            else:
                d['spectra']=int(r['used'])
                stats['spectra']+=1
    for r in read('gaia_predictions.csv.gz'):
        d=detail[r['source_id']]
        if 'gaia_epoch' not in d:
            d['gaia_epoch']=[int(r[k]) for k in ('al_epochs','valid_rv','clean_rv')]
            stats['prediction']+=1
    assert stats['prediction']==1080
    for r in read('opportunity_predictions.csv.gz','opportunity_epochs'):
        sid=r['source_id']
        d=detail[sid]
        if 'opportunity' not in d:
            continue
        v=[int(r[k]) for k in ('al_epochs','valid_rv','clean_rv')]
        if d['additional_epoch']:
            assert 'gaia_epoch' not in d
            assert d.setdefault('added_gaia',v)==v
        else:
            assert d['gaia_epoch']==v
    assert stats['additional_epoch']==sum('added_gaia' in d for d in detail.values())
    sampled(detail,stats,read)
    return tests


def read_data(preview,pins):
    rows=[]
    by_tic={}
    index={}
    notes=[]
    detail=defaultdict(dict)
    stats=Counter()
    def read(name,stage=None):
        at=OUT/'smoke'/stage if stage and preview and stage in ('viewer','gaia_light',
                'track_review','opportunity_epochs',
                'opportunity_native','opportunity_forecast','opportunity_review','wd_native','wd_forecast',
                'wd_review','wd_epochs','wd_profiles','pulse_profiles','wd_spectra','aligned_spectra',
                'pulse_review','pulse_calendar','extra_light') else CAT
        return source(at/name,pins)
    for q in read('census.csv.gz'):
        sid,tic=q['source_id'],q['tic_id']
        assert sid==str(int(sid)) and sid not in index
        assert (q['new_source']=='True')==(q['previous_selection']=='0')
        rec=compact(q)
        index[sid]=len(rows)
        rows.append(rec)
        if tic:
            assert tic==str(int(tic)) and tic not in by_tic
            by_tic[tic]=q
        stats['total']+=1
        stats['photometry']+=int(int(q['total_sectors'])>0)
        stats['new']+=int(q['new_source']=='True')
        stats['no_nss']+=int(q['no_nss_solution']=='True')
        stats['no_astro']+=int(q['no_astro_two_body']=='True')
        stats['sectors']+=int(q['total_sectors'])
    meta=CAT/'census.json'
    pin(pins,meta)
    groups=load(meta)['groups']
    for name,key in [('total','targets'),('photometry','with_data'),('new','new_source'),
                     ('no_nss','no_nss'),('sectors','total_sectors')]:
        assert stats[name]==groups['all'][key]
    assert len(index)==74620 and stats['no_astro']==groups['no_astro_two_body']['targets']
    del q
    for tic,label,note,files in FEATURED:
        q=by_tic[tic]
        sid=q['source_id']
        assert sid in index and 'focus' not in detail[sid]
        rec={k:q[k] for k in ('tic_id','source_id','sample','no_nss_solution','new_source')}
        info=dict(label=label,note=note,files=files.split())
        detail[sid]['focus']=dict(info,rank=len(notes))
        notes.append(dict(rec,label=label,note_ja=note,files=files))
        if not preview:
            for path in info['files']:
                dest=CAT/path.split('#')[0]
                assert dest.suffix=='.pdf' and dest.resolve().is_relative_to(CAT)
                pin(pins,dest)
    del by_tic
    for q in read('controls.csv'):
        sid=q['source_id']
        assert CONTROL[int(sid)]==q['tic_id']
        detail[sid]['control']=[rounded(q[k],7) for k in ('period_days','cycles','positive','raw_ppm','err')]
    for q in read('inspection.csv','viewer'):
        sid=q['source_id']
        detail[sid].setdefault('survey',[]).append([q['method'],q['label'],q['atlas_file'],q['page']])
        stats['survey']+=1
    for q in read('detector_search.csv.gz'):
        d=detail[q['source_id']]
        d['raw']=[int(q['direct']),int(q['all_sectors'])]
        stats['raw']+=1
    for q in read('lia_sources.csv.gz'):
        detail[q['source_id']]['lia']=[rounded(q['lia_days'],7),q['status']=='ok']
        stats['lia']+=1
    for q in read('gaia_light_targets.csv.gz','gaia_light'):
        detail[q['source_id']]['gaia']=[int(q[k]) for k in ('g_use','bp_use','rp_use','clocks')]
        stats['light']+=1
    for q in read('ca_orbits.csv.gz','ca_spectra'):
        if q['mode']=='catalog':
            detail[q['source_id']]['spectra']=int(q['used'])
            stats['spectra']+=1
    add_diagnostics(detail,stats,read)
    for r in read('track_review.csv.gz','track_review'):
        sid=r['source_id']
        q=dict(stage=r['sample_test'],event=r['event_id'],group=r['group'],
               obj=r['moving_name'],number=r['number'],sector=int(r['sector']),
               near=r['near']=='True',imaged=r['imaged']=='True',directed=r['directed']=='True',
               attenuated=r['attenuated']=='True',persists=r['persists']=='True')
        for field in ['center_btjd','duration_days','moving_snr','direction_snr','raw_snr',
                      'variable_snr','derivative_snr','control_offset_days']:
            q[field]=rounded(r[field],6)
        detail[sid].setdefault('tracks',[]).append(q)
        stats['track_windows']+=1
    for d in detail.values():
        if 'tracks' in d:
            d['tracks'].sort(key=lambda t:(t['center_btjd'],t['stage'],t['event']))
            stats['tracks']+=1
            for flag in ('directed','attenuated','persists'):
                stats['track_'+flag]+=any(v[flag] for v in d['tracks'])
    tests={}
    for q in read('follow_review.csv.gz','follow_review'):
        sid=q['source_id']
        stage,key=q['stage'],q['test_id']
        assert stage in STAGES and (stage,key) not in tests
        trial=compact_test(q)
        tests[stage,key]=trial
        detail[sid].setdefault('tests',[]).append(trial)
        stats['trials']+=1
    for stage in STAGES:
        for v in read(stage+'_red_visits.csv.gz',None if stage=='lia' else stage+'_red'):
            if v['selected']!='True':
                continue
            k=stage,v['test_id']
            if preview and k not in tests:
                continue
            trial=tests[k]
            assert v['status']=='measured' and trial['sign']==int(v['sign'])
            trial['epochs'].append([int(v['sector']),int(v['cycle']),rounded(v['center_btjd'],6),
                 rounded(v['ppm'],2),rounded(v['error_ppm'],2),rounded(v['snr'],3),int(v['masked']=='True')])
            stats['visits']+=1
    for t in tests.values():
        t['epochs'].sort(key=lambda v:v[1])
        assert len(t['epochs'])==len({v[1] for v in t['epochs']})==t['available']
    for sid,x in detail.items():
        assert sid in index
        if 'tests' in x:
            stats['follow']+=1
            x['tests'].sort(key=lambda r:(-r['sign'],not r['joint3'],not r['repeat2'],
                                          -r['snr'] if r['snr'] is not None else 1.e9,r['stage']))
    assert stats['raw']==26249 and stats['lia']==23530 and stats['survey']==328
    if not preview:
        assert stats['light']==1364 and stats['trials']==1278 and stats['physics']==938
        assert stats['opp_nss']==632 and stats['opportunity']==636 and stats['additional_epoch']==499
        assert stats['wd']==282 and stats['sample_field']==10 and stats['phot_extra']==265
        for name in ['selection6.pdf','gaia_spectra.pdf','inspect.html','final_candidates.csv','without_nss.csv','opportunity_counts.csv',
                     'follow_sensitivity.csv','follow_review.csv.gz','lens_counts.csv','lead_windows.csv','wd_counts.csv',
                     'dense_counts.csv','pulse_counts.csv','pulse_calendar_sources.csv']:
            pin(pins,CAT/name)
    return dict(fields=FIELDS,rows=rows,detail=detail,stats=stats,preview=preview),notes


def html(data,pins):
    template=Path(__file__).with_name('index.html')
    pin(pins,template)
    page=template.read_text()
    key='@@SOURCES@@'
    content=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    assert page.count(key)==1 and '</script' not in content.lower()
    return page.replace(key,content)


def run(smoke,preview):
    assert smoke or not preview
    dest=OUT/('smoke/dashboard' if smoke else 'dashboard')
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    data,notes=read_data(preview,pins)
    path=dest if smoke else CAT
    htmlfile=path/'index.html'
    htmlfile.write_text(html(data,pins))
    tab=path/'highlights.csv'
    write(tab,notes)
    summary=dict(data['stats'],highlighted=len(notes),bytes=htmlfile.stat().st_size)
    dump(dest/'checks.json',dict(inputs=pins,summary=summary,files={p.name:sha(p) for p in (tab,htmlfile)}))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
