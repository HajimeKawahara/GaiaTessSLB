"""Review the two signs at each exact sampled pulse clock.

Include the maxima of the original and dense searches and both WD-only
maxima. A physical draw can win under several rules. Retain all rule
links and both signs without counting a repeated measurement as another
star. Positive profile and flank scores favor the sign under test. The
native and direct photometric amplitudes retain their measured signs.
Cuts organize reading of dependent data and do not select discoveries.
"""
import argparse
from collections import Counter,defaultdict

from . import OUT,CAT,dump,sha
from .catalog import write
from .census import source
from .arc_review import number

PROFILE=('attempts measured new_epochs ppm error z ratio positive chi2 peak_sector peak drop1 drop2 away '
         'original extra tail local_measured local_z local_drop1 local_away local_positive '
         'local_amplitude local_error local_near_pc4_lower_snr local_far_pc4_lower_snr').split()
ORBIT=('status constraint timing_checked fixed_delta central_delta central_mass central_wd_ppm central_point_ppm '
       'strict_delta strict_central strict_converged free_b free_i free_e free_period free_chi2dof valid_rv '
       'transits central_width').split()
LOCATION='trials n ppm error z best_z east north radius edge fit_r90 fit_ge nominal_r90'.split()
GROUND='objects usable inside visits nearest_days raw_scaled_ppm raw_scaled_error peers_scaled_ppm peers_scaled_error'.split()
CA=('status used n_clean expected_k trials q025 q50 q975 predicted_above_reversed '
    'predicted_above_zero reversed_above_zero').split()
LABELS=('primary good_flags image_repeat t_only red_repeat separated_repeat shape1 shape2 clock9 central9 '
        'timed_repeat stable scaled resolved_test stable_separated stable_location gaia_seen ztf_seen '
        'spectrum motion_hit motion_loss').split()


def transfer(row,other,prefix,columns):
    if other:
        assert row['source_id']==other['source_id'] and row['tic_id']==other['tic_id']
        for k in columns:
            row[prefix+k]=other.get(k,'')


def indexed(rows,keys):
    result={}
    for r in rows:
        key=tuple(r[k] for k in keys.split())
        assert key not in result,key
        result[key]=r
    return result


def check_time(q,v):
    assert v['source_id']==q['source_id'] and v['tic_id']==q['tic_id']
    for a,b in [('period_days','period_days'),('center_btjd','center_btjd'),('width_days','duration_days')]:
        assert float(v[a])==float(q[b])


def describe(r):
    def check(key,value):
        return number(r,key)>=value
    def repeat(mode):
        return (check(mode+'measured',3) and check(mode+'z',3.) and
                check(mode+'away',2.) and check(mode+'drop1',2.))
    def agree(k):
        return -1.e-4<=number(r,k)<=9.
    r['good_flags']=r['flag_bits']=='0'
    r['image_repeat']=repeat('projection_')
    r['red_repeat']=repeat('projection_local_')
    r['separated_repeat']=repeat('deblended_')
    r['t_only']=r['image_repeat'] and r['red_repeat']
    for limit in (1,2):
        r['shape'+str(limit)]=all(check('projection_local_'+d+'_pc4_lower_snr',limit) for d in ('near','far'))
    checked=r.get('orbit_constraint')=='fixed_clock' and r.get('orbit_timing_checked')=='True'
    r['clock9']=checked and agree('orbit_fixed_delta')
    r['central9']=r['clock9'] and agree('orbit_central_delta')
    r['timed_repeat']=r['image_repeat'] and r['clock9']
    r['stable']=r['timed_repeat'] and r['red_repeat'] and r['shape1']
    r['scaled']=r['stable'] and .33<=number(r,'projection_ratio')<=3.
    r['resolved_test']=check('loc_n',1)
    r['stable_separated']=r['scaled'] and r['separated_repeat']
    r['stable_location']=(r['scaled'] and r['resolved_test'] and
                          check('loc_z',3.) and number(r,'loc_radius')<=number(r,'loc_fit_r90'))
    r['gaia_seen']=any(check('gaia_'+b+'_inside',1) for b in ('g','bp','rp'))
    r['ztf_seen']=check('ztf_inside',1)
    r['spectrum']=r.get('ca_status')=='measured'
    r['motion_hit']=check('motion_near',1)
    r['motion_loss']=check('motion_attenuated',1)


def collect(pins,preview=False):
    def read(stage,file):
        return source((OUT/'smoke'/stage if preview else CAT)/file,pins)
    def group(stage,file,cols):
        return indexed(read(stage,file+'.csv.gz'),cols)
    light=group('pulse_light','pulse_light_links','origin source_id key')
    flux=group('pulse_light','pulse_light_tests','clock band mask')
    motion=defaultdict(list)
    if not preview:
        for r in source(CAT/'track_review.csv.gz',pins):
            if r['sample_test']=='sampled':
                motion[r['event_id']].append(r)
    for wd in (False,True):
        a='wd_' if wd else 'pulse_'
        base='wd_clock_' if wd else a
        panel='wd_clocks' if wd else 'pulse_panel'
        clocks=list(source(CAT/(panel+'.csv'),pins))
        chosen={r['source_id'] for r in clocks if r['primary']=='True'}
        links=defaultdict(list)
        for v in source(CAT/(base+'links.csv'),pins):
            links[v['test_id']].append(v)
        native=group(a+'profiles',base+'profiles','test_id mode')
        timing=base if wd else 'aligned_'
        orbit=indexed(read(timing+'orbits',timing+'orbits.csv'),'test_id')
        loc=group(a+'location',a+'location_summary','test_id mode')
        field=defaultdict(list)
        for r in read(a+'location',a+'location_points.csv.gz'):
            if r['mode']=='original' and r['member']!='0':
                field[r['test_id']].append(r)
        pairs=group(a+'location',a+'location_pairs','test_id mode neighbor_id source')
        # The ground checks are final for both panels, including in preview.
        ground=indexed(source(CAT/('ztf_'+a+'links.csv.gz'),pins),'key')
        ztf=indexed(source(CAT/('ztf_'+a+'tests.csv.gz'),pins),'clock')
        spectra=a if wd else 'aligned_'
        calcium=group(spectra+'spectra',spectra+'ca_orbits','source_id origin mode')
        if not preview:
            assert orbit.keys()=={(q['test_id'],) for q in clocks}
            assert len(native)==2*len(orbit)
        for q in clocks:
            key=q['test_id']
            sid=q['source_id']
            r=dict(q,primary=q['primary']=='True',on_panel=sid in chosen)
            # Preserve the input amplitudes, draws and sign, including
            # distinct rule maxima on either side of zero.
            rules=links.pop(key)
            assert r['primary']==any(v['reason'] for v in rules)
            lookup=[]
            for v in rules:
                name=v['rule']+'_'
                transfer(r,v,name,['reason','score','ge','tail','trials','original'])
                if v['family_ge']:
                    r[name+'family_tail']=(1.+int(v['family_ge']))/(1.+int(v['trials']))
                u=('wd_scan' if wd else 'pulse_panel',sid,v['original'] if wd else key)
                if preview and u not in light:
                    continue
                l=light[u]
                check_time(r,l)
                assert r['sign']==l['sign']
                lookup.append(l['clock'])
            for mode in ('projection','deblended'):
                v=native.get((key,mode))
                if v:
                    assert r['sign']==v['sign']
                transfer(r,v,mode+'_',PROFILE)
            transfer(r,orbit.get((key,)),'orbit_',ORBIT)
            for mode,prefix in (('original','loc_'),('sky','sky_')):
                v=loc.get((key,mode))
                if v:
                    assert r['primary']
                    transfer(r,v,prefix,LOCATION)
            if field[key]:
                r['neighbors']=len(field[key])
                for label,v in [('nearest',min(field[key],key=lambda v:float(v['separation']))),
                                ('strongest',max(field[key],key=lambda v:float(v['z'])))]:
                    other=v['neighbor_id']
                    transfer(r,v,label+'_',['neighbor_id','separation','rp','z','target_le','neighbor_ge','corr'])
                    pair=(key,'original',other)
                    transfer(r,pairs.get(pair+('0',)),label+'_kept_',['ppm','error','z','drop_z'])
                    transfer(r,pairs.get(pair+(v['member'],)),label+'_other_',['ppm','error','z','drop_z'])
            if lookup:
                clock,=set(lookup)
                r['gaia_clock']=clock
                for band in ('g','bp','rp'):
                    for mask in ('use','strict'):
                        v=flux[clock,band,mask]
                        check_time(r,v)
                        prefix='gaia_'+('strict_' if mask=='strict' else '')+band+'_'
                        transfer(r,v,prefix,['inside','visits','ppm','error_ppm','snr'])
            else:
                assert preview
            if sid in chosen:
                v=ground[key,]
                assert v['sign']==q['sign']
                check_time(q,v)
                r['ztf_clock']=v['clock']
                info=ztf[v['clock'],]
                check_time(q,info)
                transfer(r,info,'ztf_',GROUND)
                for mode,prefix in [('central','ca_'),('probe100','probe_')]:
                    transfer(r,calcium.get((sid,key,mode)),prefix,CA)
            else:
                assert (key,) not in ground
            if not preview and r['primary'] and r['sign']=='1' and not r['control_tic']:
                events=motion.pop(key,[])
                assert len(events)==int(r['projection_measured'])
                r['motion_visits']=len(events)
                for name in ('near','imaged','directed','attenuated','persists'):
                    r['motion_'+name]=sum(v[name]=='True' for v in events)
            describe(r)
            yield r
        assert not links
    if not preview:
        assert len(motion)==1 and next(iter(motion)).endswith('.lead.dense')


def counts(rows):
    for label,x in (('control',[q for q in rows if q['control_tic']]),
                    ('no_nss',[q for q in rows if not q['control_tic']]),
                    ('no_nss_clean',[q for q in rows if not q['control_tic'] and q['good_flags']])):
        for grid in ('all','draw','dense','adaptive'):
            for sign in ('1','-1'):
                data=[q for q in x if q['sign']==sign and grid in ('all',q['grid'])]
                for subset in ('all','primary'):
                    sample=data if subset=='all' else [r for r in data if r['primary']]
                    for col in ['total',*LABELS]:
                        group=[q for q in sample if col=='total' or q[col]]
                        yield dict(sample=label,grid=grid,sign=sign,subset=subset,criterion=col,
                                   tests=len(group),stars=len({q['source_id'] for q in group}),
                                   clocks=len({(r['source_id'],r['period_days'],r['center_btjd'],r['duration_days'])
                                               for r in group}))


def run(smoke,preview):
    assert smoke or not preview
    folder=(OUT/'smoke' if smoke else OUT)/'pulse_review'
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    data=list(collect(pins,preview))
    assert len(data)==len({q['test_id'] for q in data})==1059
    assert all(r['control_tic'] or r['no_nss_solution']=='True' for r in data)
    guide=list(counts(data))
    files={}
    # Put IDs and the descriptive flags at the left edge of a wide table.
    columns='test_id source_id tic_id grid sign model sample flag_bits g_mag period_days control_tic'.split()+LABELS
    table=[{**{k:q[k] for k in columns},**q} for q in data]
    for name,items in [('pulse_review.csv.gz',table),('pulse_counts.csv',guide)]:
        path=(folder if smoke else CAT)/name
        write(path,items)
        files[name]=sha(path)
    stats=dict(stars=len({r['source_id'] for r in data}),tests=len(data),counts=len(guide),
               selected=sum(r['primary'] for r in data),
               scaled=Counter(q['sign'] for q in data if not q['control_tic'] and q['scaled']),
               separated=Counter(q['sign'] for q in data if not q['control_tic'] and q['stable_separated']))
    dump(folder/'checks.json',dict(summary=stats,inputs=pins,files=files))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
