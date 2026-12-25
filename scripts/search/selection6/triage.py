"""Join the independent checks without promoting any trigger to a discovery.

The priority is a reading order for the atlas. Keep every underlying signed
score and the exact evidence identifiers, including for low priority objects.
"""
from collections import Counter,defaultdict
import argparse
import csv
import gzip

from . import OUT,ROOT,CAT,CONTROL,load,sha,dump
from .roster import BATCHES,records
from .follow import selected
from .window_rv import eligible
from scripts.search.selection3_review import write_table

REF={str(k):v for k,v in CONTROL.items()}
WINDOW=OUT/'windows'
IMAGES=OUT/'image_checks/results'
LEVELS=('reference','review','caution','screen')
HISTORY=('source_id','sample','prior','prior_photometry','new_source','nss_class',
         'no_astro_two_body','no_nss_solution','no_nss_solution_or_multiplicity',
         'nss_two_body','bh_table_name','g_mag','flag_bits','primary_scale','variability_class',
         'channel','primary_mass_msun','primary_radius_rsun','m2_dark','mass_function_msun',
         'inclination_deg','inclination_error_deg','duration_fallback','period_error_days')
PHOT=('cycles','positive','snr','other_snr','ppm','err','sap_snr','chi2dof','diagnostic',
      'timing_joint','geometry_joint','point_joint_scale','compact_joint','point_q995_ppm')
SHAPE=('short_snr','short_other_snr','side_n','side_positive','side_ge','side_relative')


def num(x,default=0.):
    return float(x) if x is not None and x!='' else default


def rv_summary(data):
    if not data:
        return dict(rv_outcome='not_selected',rv_tension=False)
    info=dict(rv_outcome=data['outcome'],rv_tension=False)
    if not data.get('fit'):
        return info
    strict=[]
    for k,prefix in [('valid','rv_'),('status_zero','rv_clean_')]:
        r=data['fit'][k]
        info[prefix+'n']=r['n']
        if r['n']<9:
            continue
        info.update({prefix+label:v for label,v in dict(
              delta_chi2=r['delta_chi2'],chi2dof=r['free_chi2dof'],k=r['free']['theta'][1],
              offset=r['free']['max_offset'],period=r['free']['theta'][0],
              f_mass=r['free']['mass_function_msun'],converged=r['success'],
              outside=r['outside_period_window']).items()})
        strict.append(r['success'] and not r['outside_period_window'] and
                      r['delta_chi2']>25*max(1.,r['free_chi2dof']))
    info['rv_tension']=bool(strict and all(strict))
    return info


def camera_summary(rows):
    info=dict(comparison_epochs=len(rows),common_events=sum(r['common_positive'] for r in rows),
              few_controls=sum(r['camera_n']<12 for r in rows))
    if rows and all('s6_ccd_n' in r for r in rows):
        info.update(historical_common=sum(v['historical_common'] for v in rows),
                    s6_common=sum(v['s6_bright'] for v in rows),
                    s6_few=sum(v['s6_ccd_n']<12 for v in rows))
        if len(rows)==1:
            for k in ('s6_ccd_n','s6_ccd_pos','s6_ccd_median','s6_product_n','s6_product_pos','s6_product_median'):
                info[k]=rows[0][k]
    if len(rows)==1:
        info.update({k:rows[0].get(k) for k in ('camera_n','camera_pos','camera_median',
                     'ccd_n','ccd_pos','ccd_median','product_n','product_pos','product_median')})
    return info


def image_summary(img):
    labels=('aperture_ppm','fixed_sky_ppm','offset_pix','positive_fraction','max_dist_pix',
            'half_motion_pix','early_dist_pix','late_dist_pix','track_speed','track_scatter',
            'quality_bits','camera','ccd')
    r={k:(img or {}).get(k) for k in labels}
    r['image_status']=img['image_status'] if img else 'not_selected'
    obs=bool(img and r['aperture_ppm'] is not None and r['fixed_sky_ppm'] is not None
             and r['offset_pix'] is not None)
    r['has_image_fit']=obs
    r['aperture_disagrees']=obs and min(r['aperture_ppm'],r['fixed_sky_ppm'])<=0
    r['displaced']=obs and r['offset_pix']>1.2
    r['moving']=obs and num(r['half_motion_pix'])>1.1
    r['image_support']=bool(obs and not (r['aperture_disagrees'] or r['displaced'] or r['moving']))
    return r


def single(e,x,r,img,comparisons):
    info=dict(sector=e['sector'],product=e['provenance'],raw_snr=e['raw_snr'],raw_ppm=e['raw_ppm'],
              point_q995_ppm=e['point_q995_ppm'],shape=e['raw_shape'],
              sap_snr=x.get('sap_snr'),cycles=e['cycles'],positive=e['positive'],
              other_snr=e['other_snr'],repeat_snr=e['repeat_snr'])
    for k in ('looks','close_native','native_ppm','formal_snr','peak_share','dip_ppm','edge_days',
              'alt_gain','best_alt','background_snr','cx_snr','cy_snr','instrumental_flag'):
        info[k]=x.get(k)
    info.update({k:v for k,v in r.items() if k not in ('sample','source_id','sector','tic_id','event_id')})
    info.update(image_summary(img))
    info['common_flag']=bool(comparisons['common_events'])
    physical=num(r.get('point_compatible'))>0
    supportive=num(r.get('supported'))>0
    absent=(num(r.get('with_other'))>0 and r['weak_other']==r['with_other'])
    signal=(num(e['raw_snr'])>=5 and num(e['raw_shape'],10)<2.
            and num(x.get('peak_share'),1)<.45 and (x['native_shape'] or x['looks'] or supportive))
    clean=not (info['common_flag'] or x['negative_flag'] or x['instrumental_flag'] or absent)
    info.update(same_draw_scale=physical,photometry_pass=signal,unseen_repeats=absent)
    info.update(fit_duration_days=e['duration_days'],fit_snr=e['raw_snr'],fit_ppm=e['raw_ppm'],
                fit_err=r.get('raw_error'),preferred_width='detected')
    primary=physical and signal and clean and info['image_support']
    check=(physical and (signal or supportive) and not x['negative_flag']
           and not (info['moving'] or info['displaced'] or info['aperture_disagrees']))
    wider=(x['focus'] and clean and info['image_support'] and (x['native_shape'] or x['looks']))
    return info,primary,bool(check or wider)


def repeat(e,x,comparisons):
    info=dict(shared=e['shared'],strong_repeat=e['strong_repeat'],
              folded_dip_ppm=x['folded_dip_ppm'],nearby_dip_ppm=x['nearby_dip_ppm'],
              deepest_ppm=x['deepest_ppm'],two_or_more=x['two_or_more'],
              alternate_repeat=x['alternate_repeat'],side_pass=x['side_pass'])
    common=bool(comparisons['comparison_epochs'] and
                comparisons['common_events']*2>=comparisons['comparison_epochs'])
    measures=[]
    for suffix in ('','pred_'):
        a={k:e.get(suffix+k) for k in PHOT}
        b={k:x.get(suffix+k) for k in SHAPE}
        info.update({suffix+k:v for k,v in {**a,**b}.items()})
        n=num(a['cycles'])
        robust=(n>=3 and num(a['snr'])>=4 and num(a['other_snr'])>=3
                and num(a['positive'])>=.7*n and num(a['chi2dof'],1)<=5)
        corroboration=(num(b['short_snr'])>=3.5 and num(b['short_other_snr'])>=2.5
                       or num(b['side_relative'])>=3 and num(b['side_n'])>=3 and
                       num(b['side_positive'])>=.7*num(b['side_n']) and num(b['side_ge'],100)<=2
                       or num(a['sap_snr'])>=3)
        physical=num(a['point_joint_scale'])>0
        measures.append((robust and corroboration and physical,robust and corroboration,
                         physical,robust,num(a['other_snr']),suffix))
    preferred=max(measures,key=lambda x:x[:-1])
    fit,passes,physical,_,_,suffix=preferred
    # Unprefixed values always refer to the search duration. Keep the
    # preferred fit together so no amplitude uses the other fit's error.
    for label in ('snr','ppm','err','cycles','positive','other_snr','sap_snr','chi2dof'):
        info['fit_'+label]=info[suffix+label]
    info.update(common_flag=common,photometry_pass=passes,same_draw_scale=physical,
                raw_snr=info['snr'],raw_ppm=info['ppm'],raw_error=info['err'],
                fit_duration_days=e['expected_duration_days'] if suffix else e['duration_days'],
                preferred_width=suffix.rstrip('_') or 'detected')
    primary=fit and not (x['negative_flag'] or common)
    # A hot compact companion can disappear at the other conjunction.
    # Keep otherwise supported repeats with dips in the reading queue.
    secondary=bool(fit or (e['shared'] and not x['negative_flag']) or x['focus']
                   or (x['two_or_more'] and x['alternate_repeat'] and not x['negative_flag']))
    return info,primary,secondary


def classify(t,e,x,rv,rec,image,cam):
    key=e['event_id']
    assert key==x.get('event_id',key)
    sid=e['source_id']
    k=e['kind']
    single_event=k=='single'
    velocity=rv_summary(rv)
    comparisons=camera_summary(cam)
    args=(e,x,rec,image,comparisons) if single_event else (e,x,comparisons)
    checks,strong,watch=(single if single_event else repeat)(*args)
    if t['primary_scale']!='FLAME':
        # The placeholder solar scale only selected a search duration.
        checks['same_draw_scale']=False
        watch=watch or strong
        strong=False
    if sid in REF:
        tier='reference'
    elif strong and not velocity['rv_tension']:
        tier='review'
    elif watch or strong:
        tier='caution'
    else:
        tier='screen'
    concerns=[k for k,d in [('dip',x['negative_flag']),('motion_or_background',x.get('instrumental_flag')),
            ('comparison_stars',checks['common_flag']),('image_sign',checks.get('aperture_disagrees')),
            ('image_offset',checks.get('displaced')),('image_motion',checks.get('moving')),
            ('motion_unmeasured',checks.get('has_image_fit') and checks.get('half_motion_pix') is None),
            ('missing_repeats',checks.get('unseen_repeats')),('rv_phase',velocity['rv_tension']),
            ('no_common_scale',not checks['same_draw_scale']),('orbit_flags',int(t['flag_bits'])!=0),
            ('filter_only',t['primary_scale']!='FLAME')] if d]
    row=dict(event_id=key,source_id=sid,tic_id=e['tic_id'],kind=k,priority=tier,
             warnings='|'.join(concerns),**{k:t[k] for k in HISTORY if k!='source_id'})
    row.update(period_days=e.get('period_days',e['gaia_period_days']),gaia_period_days=e['gaia_period_days'],
               center_btjd=e['center_btjd'],duration_days=e['duration_days'],score=e['score'],
               expected_duration_days=e['expected_duration_days'],expected_ppm=e['expected_amplitude_ppm'],
               inspect=e['inspect'],follow=x['follow'],focus=x['focus'],negative_flag=x['negative_flag'],
               **checks,**comparisons,**velocity)
    return row


def additional_checks():
    path=CAT/'ccd.csv.gz'
    stats=load(OUT/'ccd/summary.json')
    assert not stats['preliminary'] and sha(path)==stats['sha256']
    with gzip.open(path,'rt',newline='') as f:
        values={r['key']:r for r in csv.DictReader(f) if not r['kind'].startswith('weak_')}
    assert len(values)==stats['legacy']
    return values


def union_flags(event,comparison):
    for k in ('source_id','event_id','kind'):
        assert event[k]==comparison[k]
    assert event['sector']==int(comparison['sector']) and event['btjd']==float(comparison['btjd'])
    assert event['width']==float(comparison['width']) and str(event['common_positive'])==comparison['previous']
    event['historical_common']=event['common_positive']
    event['s6_bright']=comparison['bright']=='True'
    event['common_positive']=event['historical_common'] or event['s6_bright']
    for label in ('ccd','product'):
        for suffix,cast in [('n',int),('pos',int),('median',float)]:
            k=label+'_'+suffix
            event['s6_'+k]=cast(comparison[k]) if comparison.get(k) else None


def comparisons(final):
    data=defaultdict(list)
    extra=additional_checks() if final else {}
    path=OUT/'comparison'
    for f in sorted((path/'epochs').glob('*.json')):
        record=load(f)['summary']
        if final:
            union_flags(record,extra.pop(f.stem))
        data[record['event_id']].append(record)
    if final:
        assert not extra
        result=load(path/'summary.json')
        assert len(data)==result['events']
        assert sum(map(len,data.values()))==result['epochs']
    return data


def assemble(final=False,subset=None):
    available=set()
    for base in BATCHES.values():
        available.update(f.stem for f in (base/'review/targets').glob('*.json'))
    checks=comparisons(final)
    rv_files={f.stem:f for d in (*BATCHES.values(),WINDOW) for f in (d/'velocity/events').glob('*.json')}
    images={p.stem:p for p in IMAGES.glob('*.json') if not p.stem.startswith('table_')}
    seen=set()
    for target in records(CAT/'targets.csv'):
        sid=target['source_id']
        if subset is not None and sid not in subset:
            continue
        if not final and sid not in available:
            continue
        base=BATCHES[target['sample']]
        fn=sid+'.json'
        path=base/'screen/targets'/fn
        review=load(base/'review/targets'/fn)
        if final:
            assert review['input']==sha(path)
        source=load(path)
        pairs=list(zip(source['events'],review['measurements'],strict=True))
        details={v['key']:v for v in source['detail']}
        pred=WINDOW/'targets'/fn
        if final or pred.exists():
            a=load(pred)
            if 'event' in a:
                assert a['signature']==source['signature']
                pairs.append((a['event'],a['review']))
                details[a['event']['event_id']]=a['detail']
        rec={}
        if source['coverage']['singles']:
            out=OUT/'recurrence/targets'/fn
            if final or out.exists():
                tests=load(out)
                assert tests['signature']==sha(path)
                rec={r['stats']['event_id']:r['stats'] for r in tests['checks']}
        items=[]
        for e,x in pairs:
            key=e['event_id']
            assert key not in seen and e['source_id']==sid
            seen.add(key)
            rv=load(rv_files.pop(key)) if key in rv_files else None
            image=load(images.pop(key)) if key in images else None
            check=checks.pop(key,[])
            if final:
                wants=eligible(a) if e['kind']=='window' else selected(e,x)
                assert bool(rv)==wants,(key,wants)
                if rv:
                    assert rv['event_id']==key and rv['source_id']==sid
                if e['kind']=='single':
                    need=e['inspect'] or x['follow'] or (x['native_shape'] and x['plausible'])
                    assert bool(image)==bool(need)==(len(check)==1),(key,need)
                    assert key in rec
                    if image:
                        assert image['event_id']==key and image['source_id']==sid
                else:
                    measured=(eligible(a) if e['kind']=='window' else
                              e['shared'] or x['two_or_more'] or x['focus'] or sid in REF)
                    pred=e['diagnostic']!='compatible' and e['pred_diagnostic']=='compatible'
                    cycles=details[key]['expected' if pred else 'measured']['fits']
                    assert len(check)==(len(cycles) if measured else 0),(key,len(check),len(cycles))
            items.append(classify(target,e,x,rv,rec.get(key,{}),image,check))
        yield target,items
    if final:
        assert not images and not rv_files
        assert len(checks)==5 and all(key.startswith('table_') for key in checks)


def order(r):
    return (LEVELS.index(r['priority']),r['kind']=='single',r['no_nss_solution']!='True',
            r['prior']!='0',not r['same_draw_scale'],not r['photometry_pass'],len(r['warnings']),
            -num(r['fit_snr']),r['event_id'])


def preview(subset):
    # A partial ranking changes as more data arrive. Keep it out of the catalog.
    sample=sorted([r for t,data in assemble(subset=subset) for r in data],key=order)
    stats=Counter((r['priority'],r['kind']) for r in sample)
    if subset is None:
        dump(OUT/'preview/counts.json',{a+'_'+b:v for (a,b),v in stats.items()})
        write_table(OUT/'preview/priority.csv',[r for r in sample if r['priority']!='screen'])
    print(stats,flush=True)
    for r in sample:
        if subset is not None or r['priority']=='review':
            print(r['priority'],r['tic_id'],r['source_id'],r['kind'],r.get('sector',''),
                  round(r['score'],1),round(num(r['raw_snr']),1),r['rv_outcome'],
                  round(num(r.get('rv_delta_chi2'),-1),1),r['warnings'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--sources',nargs='+')
    args=cli.parse_args()
    preview(set(args.sources) if args.sources else None)
