"""One source per row across the four disjoint OpenOrbit searches.

Join exact DR4 IDs to the archived Selection 1–5 membership. Preserve the
original trial counts alongside the separate recovery of missing sectors.
Do not count epochs from different clocks as independent new discoveries.
"""
import argparse
from collections import Counter,defaultdict
import csv
import gzip
import math

from . import CAT,ROOT,OUT,dump,load,sha
from .catalog import write

BATCH = {'main':(CAT,OUT,70219), 'faint':(CAT/'faint',ROOT/'results/selection6_faint_20261223',4021),
         'edge':(CAT/'edge',ROOT/'results/selection6_edge_20261223',380)}
LABELS = {'main':('primary','supplement'),'faint':('faint',),'edge':('edge',)}
TARGET = ('source_id sample channel ra dec g_mag period_days period_error_days eccentricity inclination_deg '
          'inclination_error_deg flag_bits primary_mass_msun primary_radius_rsun m2_dark primary_scale '
          'duration_days pulse_ppm duration_fallback transit_positive_fraction nss_class nss_two_body '
          'no_astro_two_body no_astro_multiple_or_acceleration no_nss_solution '
          'no_nss_solution_or_multiplicity non_single_star other_resolved_pair '
          'other_multiplicity_pairs other_vim other_spectroscopic_trend epoch_astrometry_flag '
          'epoch_rv_flag prior_tic prior_searched prior_period_days relative_period_change '
          'new_source prior_photometry control_tic bh_table_name').split()
COVER = ('tic_id tic_match offset_arcsec previous_selection requested searched unavailable no_data '
         'usable_sectors blind_single bls bls_peak bls_grid_refined positive_single negative_single '
         'positive_bls negative_bls positive_stack positive_window window_positive_draws '
         'window_observable_draws window_repeat_draws window_strength6_draws window_repeat6_draws '
         's5_compatible n_images n_rv_checks n_review n_caution').split()
NSS = ('no_astro_two_body','no_astro_multiple_or_acceleration','no_nss_solution',
       'no_nss_solution_or_multiplicity')


def source(path,pins):
    key = str(path.relative_to(ROOT))
    digest = sha(path)
    assert pins.setdefault(key,digest)==digest
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',newline='') as f:
        for r in csv.DictReader(f):
            assert None not in r and None not in r.values()
            yield r


def keyed(path,pins):
    data = {}
    for r in source(path,pins):
        sid = r['source_id']
        assert str(int(sid))==sid and sid not in data
        data[sid] = r
    return data


def sector_set(label):
    values = list(map(int,label.split()))
    assert all(0<s<=111 or s==1751 for s in values)
    assert len(values)==len(set(values))
    return set(values)


def yes(t):
    assert t in ('True','False')
    return t=='True'


def merge(label,pins,old,prior_tic):
    cat,_,n = BATCH[label]
    targets = keyed(cat/'targets.csv',pins)
    predicted = keyed(cat/'footprint.csv.gz',pins)
    assert targets.keys()==predicted.keys() and len(targets)==n
    used,totals = defaultdict(set),Counter()
    extra = defaultdict(set)
    for r in source(cat/'field_recovery.csv',pins):
        sid = r['source_id']
        assert sid in targets
        s = int(r['sector'])
        assert s not in used[sid]
        used[sid].add(s)
        if r['status']=='measured':
            extra[sid].add(s)
    combined = keyed(cat/'field_combined.csv',pins)
    assert extra.keys()==combined.keys()
    for r in source(cat/'coverage.csv',pins):
        sid = r['source_id']
        t = targets.pop(sid)
        u = predicted[sid]
        assert t['sample']==u['sample']==r['sample'] and r['sample'] in LABELS[label]
        for key in ('new_source','prior_photometry','prior','no_astro_two_body',
                    'no_nss_solution','no_nss_solution_or_multiplicity','period_days','flag_bits'):
            assert str(r[key])==str(t[key]),(sid,key,r[key],t[key])
        assert yes(t['no_astro_two_body'])==(t['nss_astro']=='False')
        assert yes(t['no_astro_multiple_or_acceleration'])==(
            yes(t['no_astro_two_body']) and t['nss_multiple']==t['nss_acceleration']=='False')
        absent = t['nss_class']=='none' and not any(t[k] for k in (
            'other_vim','other_spectroscopic_trend')) and t['other_resolved_pair']=='False'
        assert absent==yes(t['no_nss_solution'])
        quiet = absent and not t['other_multiplicity_pairs'] and t['non_single_star']=='0'
        assert quiet==yes(t['no_nss_solution_or_multiplicity'])
        history = old.get(sid,{})
        assert yes(t['new_source'])==(not history)
        assert r['previous_selection']==history.get('previous_selection','0')
        assert yes(t['prior_photometry'])==(int(history.get('prior_searched','0'))>0)
        assert int(t['prior_searched'])==int(history.get('prior_searched','0'))
        if history:
            assert t['prior_tic']==history['prior_tic']
            assert math.isclose(float(t['relative_period_change']),
                                float(r['period_days'])/float(history['prior_period_days'])-1,abs_tol=1.e-12)
        tic = r['tic_id']
        assert u['tic_id']==tic
        earlier = prior_tic.get(tic,'') if tic else ''
        sectors = sector_set(r['usable_sectors'])
        added = extra.get(sid,set())
        assert int(r['requested'])==int(r['unavailable'])+len(sectors)
        assert int(r['searched'])==len(sectors)==int(u['searched'])
        assert not sectors.intersection(added)
        assert sector_set(u['grid_missing'])==used.get(sid,set())
        hit = combined.get(sid,{})
        if added:
            assert sector_set(hit['added'])==added and int(hit['additional'])==len(added)
            assert int(hit['searched'])==len(sectors|added) and hit['tic_id']==tic
        if label=='faint':
            # Disjoint extension. No older period exists for a difference.
            assert not history and not t['prior_period_days'] and not t.get('relative_period_change')
            t['relative_period_change'] = ''
        a = {k:t[k] for k in TARGET}
        a.update({k:r[k] for k in COVER})
        totals['targets'] += 1
        yield dict(a,prior_tic_different_gaia=bool(earlier and earlier!=sid),
                   added=len(added),added_sectors=hit.get('added',''),total_sectors=len(sectors|added),
                   recovered_source=bool(added and not sectors),additional_single=int(hit.get('singles',0)),
                   new_photometry=bool((sectors or added) and not yes(t['prior_photometry'])),
                   future_projections=u['planned'])
    assert not targets and totals['targets']==n


def categories(r):
    yield 'all'
    yield r['sample']
    for k in NSS:
        if yes(r[k]):
            yield k
    if r['non_single_star']=='0':
        yield 'zero_nss_flag'
    if r['control_tic']:
        yield 'reference'
    if r['flag_bits']=='0':
        yield 'openorbit_clean'
    if r['bh_table_name']:
        yield 'bh_table'
    if r['new_source']=='True':
        yield 'new'
    else:
        yield 'previously_listed'
        yield 'selection_'+r['previous_selection']
        yield 'with_previous_data' if yes(r['prior_photometry']) else 'previously_unmeasured'
    if not yes(r['prior_photometry']):
        yield 'without_previous_data'


def counts(r):
    return Counter(targets=1,new_source=int(yes(r['new_source'])),prior_photometry=int(yes(r['prior_photometry'])),
        original_data=int(int(r['searched'])>0),searched_sectors=int(r['searched']),
        recovered_sources=int(r['recovered_source']),added_sectors=r['added'],
        with_data=int(r['total_sectors']>0),total_sectors=r['total_sectors'],
        new_photometry=int(r['new_photometry']),unmeasured=int(not r['total_sectors']),
        no_nss=int(yes(r['no_nss_solution'])),positive_single=int(r['positive_single']),
        additional_single=r['additional_single'],positive_bls=int(r['positive_bls']),
        positive_stack=int(r['positive_stack']),positive_window=int(r['positive_window']),
        periodic_search=int(yes(r['bls'])),blind_single=int(yes(r['blind_single'])),
        geometric=int(int(r['window_positive_draws'])>0),
        at_least_one_window=int(int(r['window_observable_draws'])>0),
        at_least_two_windows=int(int(r['window_repeat_draws'])>0),
        nominal_snr6=int(int(r['window_strength6_draws'])>0),
        repeated_snr6=int(int(r['window_repeat6_draws'])>0),
        prior_period_diff=int(abs(float(r['relative_period_change'] or 0))>.01),
        missing_tic=int(not r['tic_id']),different_prior_id=int(r['prior_tic_different_gaia']),
        n_review=int(r['n_review']),n_caution=int(r['n_caution']),n_images=int(r['n_images']),
        n_rv_checks=int(r['n_rv_checks']),s5_compatible=int(r['s5_compatible']))


def run(smoke,parts):
    assert not parts or smoke
    batches = parts if parts else list(BATCH)
    assert 'main' in batches and len(set(batches))==len(batches)
    dest = OUT/('smoke/census' if smoke else 'census')
    dest.mkdir(parents=True,exist_ok=True)
    cat = dest if smoke else CAT
    pins = {}
    history = keyed(CAT/'history.csv',pins)
    prior_tic = {r['prior_tic']:k for k,r in history.items() if r['prior_tic']}
    assert len(history)==96513 and len(prior_tic)==96484
    rows = [r for label in batches for r in merge(label,pins,history,prior_tic)]
    rows.sort(key=lambda x:int(x['source_id']))
    assert len(rows)==len({r['source_id'] for r in rows})==sum(BATCH[k][2] for k in batches)
    frequency = Counter(r['tic_id'] for r in rows if r['tic_id'])
    groups = defaultdict(Counter)
    for r in rows:
        r['shared_tic'] = bool(frequency[r['tic_id']]>1)
        data = counts(r)
        for k in categories(r):
            groups[k].update(data)
    q = groups['all']
    for label,c in groups.items():
        assert c['with_data']+c['unmeasured']==c['targets']
        assert c['with_data']==c['original_data']+c['recovered_sources']
        assert c['total_sectors']==c['searched_sectors']+c['added_sectors']
        assert c['repeated_snr6']<=c['at_least_two_windows']<=c['at_least_one_window']<=c['geometric']
    previous = groups['previously_listed']
    assert previous['targets']+groups['new']['targets']==q['targets']
    assert previous['targets']==sum(groups['selection_'+str(i)]['targets'] for i in range(1,6))
    if len(batches)==3:
        assert q['targets']==74620 and q['new_source']==46034 and q['prior_photometry']==28138
        assert groups['no_astro_two_body']['targets']==31219 and q['no_nss']==9920
        assert groups['no_nss_solution']['new_source']==q['no_nss']
    subset = [r for r in rows if yes(r['no_nss_solution'])]
    summary = [dict(group=k,**v) for k,v in groups.items()]
    files = {}
    for name,table in [('census.csv.gz',rows),('without_nss.csv',subset),('census_groups.csv',summary)]:
        write(cat/name,table)
        files[name] = sha(cat/name)
    result = dict(preliminary=smoke,batches=batches,groups=groups,distinct_tic=len(frequency),
                  shared_tic=sum(r['shared_tic'] for r in rows),
                  previous=len(history),unique_across_selections=len(history)+q['new_source'])
    dump(cat/'census.json',result)
    files['census.json'] = sha(cat/'census.json')
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=q))
    for name in ['all','new','previously_listed',*NSS]:
        print(name,*(groups[name][i] for i in ['targets','original_data','with_data','searched_sectors',
                       'added_sectors','total_sectors','at_least_one_window','at_least_two_windows']),flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--parts',nargs='+',choices=tuple(BATCH))
    run(**vars(cli.parse_args()))
