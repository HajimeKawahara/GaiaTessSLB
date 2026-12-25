"""Numerical cross-checks on the extensions and the common visit measurements.

Use independent tallies, residuals and archived data through validate.py. Calling
this module alone checks the requested parts without emitting final evidence.
"""
import argparse
from collections import Counter, defaultdict
import math
from unittest.mock import patch

from . import CAT, OUT, ROOT, load, sha
from . import validate as v
from .validate import rows, table, yes, close

SAMPLES = {
    'main': (CAT, OUT, 70219),
    'edge': (CAT/'edge', ROOT/'results/selection6_edge_20261223', 380),
    'faint': (CAT/'faint', ROOT/'results/selection6_faint_20261223', 4021)
}


def by_visit(file):
    result = defaultdict(dict)
    for r in rows(file):
        visits = result[r['event_id']]
        label = int(r['cycle'])
        assert label not in visits, (file, label, r['event_id'])
        visits[label] = r
    return result


def statistics(amps, errors):
    assert len(amps) == len(errors) > 0
    assert all(e > 0 for e in errors)
    assert all(math.isfinite(n) for n in (*amps, *errors))
    ivar = [1./x**2 for x in errors]
    mean = math.fsum(a*w for a,w in zip(amps,ivar)) / math.fsum(ivar)
    err = 1./math.sqrt(math.fsum(ivar))
    values = dict(ppm=mean, err=err, snr=mean/err, positive=sum(a > 0 for a in amps))
    if len(amps)>1:
        values['chi2dof'] = math.fsum(((a-mean)/e)**2 for a,e in zip(amps,errors))/(len(amps)-1)
        skip = max(range(len(amps)), key=lambda i:amps[i]/errors[i])
        values['other_snr'] = math.fsum(a*w for i,(a,w) in enumerate(zip(amps,ivar)) if i!=skip) / (
            math.sqrt(math.fsum(w for i,w in enumerate(ivar) if i!=skip)))
    return values


def weighted(summary, entries, label, amp=None, error=None):
    amp = amp or label+'_ppm'
    error = error or label+'_error'
    pairs = [(float(q[amp]), float(q[error])) for q in entries if q.get(amp)]
    if label+'_cycles' in summary:
        assert len(pairs)==int(summary[label+'_cycles'])
    if not pairs:
        assert not summary.get(label+'_snr')
        return 0
    values = statistics(*map(list,zip(*pairs)))
    for k,num in values.items():
        name = label+'_'+k
        if name in summary:
            close(summary[name],num)
    if len(pairs)==1:
        assert not summary.get(label+'_other_snr')
    return len(pairs)


def waves(root):
    repeat, images, masks, sides, fits, singles, single_fits, scaled = (
        table(root/(name+'.csv'),'event_id') for name in
        ('repeated','repeat_images','dip_masks','continuum','repeat_epochs',
         'single_images','single_epochs','flux_scale'))
    light, masked, continuum, flux = (
        by_visit(root/(name+'.csv.gz')) for name in
        ('image_visits','masked_visits','continuum_visits','flux_visits'))
    assert repeat.keys()==images.keys()==light.keys()==masked.keys()==continuum.keys()
    assert repeat.keys()==masks.keys()==sides.keys()==fits.keys()
    assert singles.keys()==single_fits.keys()
    assert singles.keys().isdisjoint(repeat)
    assert scaled.keys()==flux.keys()==repeat.keys()|singles.keys()
    observations = Counter()
    for k,r in repeat.items():
        im,mask,c = images[k],masks[k],sides[k]
        values = light[k]
        n = len(values)
        assert values.keys()==masked[k].keys()==continuum[k].keys()==flux[k].keys()
        assert n==int(im['wanted'])==int(c['visits'])==int(mask['visits'])
        assert all(x['source_id']==r['source_id'] and x['tic_id']==r['tic_id']
                   for x in (im,mask,c,fits[k],scaled[k]))
        for cycle,q in values.items():
            t = float(r['center_btjd'])+cycle*float(r['period_days'])
            assert q['width']==r['preferred_width'] and q['omitted_asteroid']=='False'
            observations[q['status']] += 1
            for other in [q, masked[k][cycle], continuum[k][cycle], flux[k][cycle]]:
                assert other['sector']==q['sector'] and other['source_id']==r['source_id']
                assert other['tic_id']==r['tic_id'] and abs(float(other['center_btjd'])-t)<1.e-6
            assert q['status']==masked[k][cycle]['original']==continuum[k][cycle]['image_status']
            if q['status']=='measured':
                close(q['pc4_ppm'],masked[k][cycle]['original_ppm'])
                close(q['pc4_error'],masked[k][cycle]['original_error'])
                for name in ('native','pc4','pc8'):
                    close(q[name+'_snr'],float(q[name+'_ppm'])/float(q[name+'_error']))
        good = [q for q in values.values() if q['status']=='measured']
        assert len(good)==int(im['measured'])==int(mask['original_cycles'])==int(c['images'])
        assert len(good)==weighted(im,good,'survey','amplitude_ppm','error_ppm')
        for name in ('native','pc4','pc8'):
            assert len(good)==weighted(im,good,name)
            weighted(mask,masked[k].values(),name)
        for name in ('prf','sap'):
            for side in ('left','right','mid'):
                label = name+'_'+side
                count = weighted(c,continuum[k].values(),label,error=label+'_err')
                assert count==int(c[name+'_cycles'])
            if count:
                close(c[name+'_lower_snr'],min(float(c[name+'_'+x+'_snr']) for x in ('left','right')))
            if count>1:
                close(c[name+'_lower_other_snr'],
                      min(float(c[name+'_'+x+'_other_snr']) for x in ('left','right')))
    high, usable = 0, 0
    for k,r in scaled.items():
        a = flux[k]
        assert len(a)==int(r['visits'])
        if k in singles:
            s = singles[k]
            assert s['source_id']==r['source_id']==single_fits[k]['source_id']
            assert len(a)==1 and next(iter(a.values()))['sector']==s['sector']
        good = [q for q in a.values() if q['reason']=='measured']
        assert len(good)==int(r['measured'])
        usable += len(good)
        if not r['tmag'] or not good:
            assert not r.get('both_high')
            continue
        rate = 10**(.4*(20.44-float(r['tmag'])))
        close(rate,r['expected_eps'])
        for sky in ('median','fixed'):
            for q in good:
                level = float(q[sky+'_baseline_eps'])
                expected = level*float(q[sky+'_ppm'])
                close(expected/1.e6,q[sky+'_delta_eps'])
                close(expected/rate,q[sky+'_target_ppm'])
                close(level*float(q[sky+'_error'])/rate,q[sky+'_target_error'])
            assert len(good)==weighted(r,good,sky,sky+'_target_ppm',sky+'_target_error')
            if r['point_q995_ppm']:
                scale = float(r['point_q995_ppm'])
                close(float(r[sky+'_ppm'])/scale,r[sky+'_relative'])
                close((float(r[sky+'_ppm'])-2*float(r[sky+'_err']))/(scale*10**.2),r[sky+'_stress'])
        if r['point_q995_ppm']:
            strong = all(float(r[x+'_stress'])>1 for x in ('fixed','median'))
            assert yes(r['both_high'])==strong
            high += strong
    return dict(repeated=len(repeat),singles=len(singles),visits=observations.total(),
                status=observations,apertures=usable,stress=high)


def fields(root, coverage):
    projection = table(root/'footprint.csv.gz')
    assert projection.keys()==coverage.keys()
    gaps = {(r['source_id'],q) for r in projection.values() for q in r['grid_missing'].split()}
    tested = set()
    added, positive, negative = defaultdict(set),Counter(),Counter()
    for q in rows(root/'field_recovery.csv'):
        sid,s = q['source_id'],q['sector']
        assert (sid,s) in gaps and (sid,s) not in tested
        tested.add((sid,s))
        assert s not in coverage[sid]['usable_sectors'].split()
        if q['status']=='measured':
            added[sid].add(s)
            positive[sid] += int(q['positive'])
            negative[sid] += int(q['negative'])
            assert int(q['frames'])>=50 and int(q['aperture'])>=3
    assert tested==gaps
    merged = table(root/'field_combined.csv')
    assert added.keys()==merged.keys()
    hits, seen = Counter(), set()
    for r in rows(root/'field_events.csv.gz'):
        key,sid = r['event_id'],r['source_id']
        assert key not in seen and sid in merged
        seen.add(key)
        if r['kind']=='single':
            assert r['sector'] in added[sid]
            hits[sid] += 1
    for sid,r in merged.items():
        assert set(r['added'].split())==added[sid]
        assert int(r['searched'])==int(coverage[sid]['searched'])+len(added[sid])
        assert int(r['singles'])==hits[sid]==positive[sid]
    return dict(gaps=len(gaps),sources=len(added),sectors=sum(map(len,added.values())),
                positives=positive.total(),negatives=negative.total(),events=len(seen))


def extension(label):
    root,base,n = SAMPLES[label]
    report = {}
    if label=='main':
        coverage = table(root/'coverage.csv')
    else:
        targets = table(root/'targets.csv')
        coverage,review,repeated,info = v.triggers(root,targets,False)
        report['triggers'] = info
        with patch.object(v,'OUT',base):
            report['ledger'] = v.sectors(coverage)
        report['injected'] = v.injected(base/'injections',root,targets,True)
        weak = {q['event_id'] for q in rows(root/'weak_singles.csv')
                if q['direction']=='up' and float(q['rank'])>=10.}
        wanted = weak | {r['event_id'] for r in review.values() if r['kind']=='single'}
        assert wanted==table(root/'single_images.csv','event_id').keys()
    assert len(coverage)==n
    report['fields'] = fields(root,coverage)
    report['images'] = waves(root)
    print(label,report['images'],report['fields'],flush=True)
    return report

def by_keys(path, labels):
    result = defaultdict(list)
    for r in rows(path):
        result[tuple(r[k] for k in labels)].append(r)
    return result


def unique(groups):
    assert all(len(items)==1 for items in groups.values())
    return {k:t[0] for k,t in groups.items()}


def eclipses(root, trials, estimates):
    labels = ('event_id','mask','half','estimator')
    data = by_keys(root/trials,labels)
    summaries = unique(by_keys(root/estimates,labels))
    assert data.keys()==summaries.keys()
    keys,cycles,nominal = set(),set(),{}
    for key, group in data.items():
        r = summaries[key]
        keys.add(r['event_id'])
        assert len({v['cycle'] for v in group})==len(group)==int(r['attempted'])
        cycles.update((r['event_id'],q['cycle']) for q in group)
        values = [q for q in group if yes(q['usable'])]
        assert int(r['n'])==len(values)
        if values:
            m = statistics([float(q['amplitude_ppm']) for q in values],
                           [float(q['error_ppm']) for q in values])
            for k,result in m.items():
                close(r[k], result)
            if r.get('nominal')=='True' and r['estimator']=='pc4':
                assert r['event_id'] not in nominal
                nominal[r['event_id']] = float(r['snr'])
    return dict(clocks=len(keys),observed=len(cycles),tests=len(summaries),nominal=nominal)


def long_period():
    labels = ('event_id','mode')
    ref = unique(by_keys(CAT/'long_profiles.csv', labels))
    samples = by_keys(OUT/'long_profiles/scans.csv.gz', labels)
    points = by_keys(CAT/'long_visits.csv', labels)
    assert samples.keys()==points.keys()==ref.keys() and len(ref)==6
    for k,q in ref.items():
        data = points[k]
        assert len(set(t['cycle'] for t in data))==len(data)==int(q['cycles'])
        for t in data:
            close(t['visit_btjd'],float(q['center_btjd'])+float(t['cycle'])*float(q['period_days']))
        values = statistics([float(t['ppm']) for t in data],[float(t['error']) for t in data])
        for name,x in values.items():
            close(q[name],x)
        tests = samples[k]
        assert len(set(t['step'] for t in tests))==len(tests)==int(q['observed'])
        zero, = [s for s in tests if int(s['step'])==0]
        for name in ('ppm','err','snr','other_snr'):
            close(q[name],zero[name])
        good = [s for s in tests if int(s['cycles'])>=len(data)
                and abs(float(s['shift_days']))>float(q['exclusion_days'])]
        assert len(good)==int(q['controls'])
        ge = [s for s in good if float(s['snr'])>=float(q['snr'])]
        assert len(ge)==int(q['ge'])
        assert sum(float(s['other_snr'])>=float(q['other_snr']) for s in ge)==int(q['both_ge'])
    projections = list(rows(CAT/'long_extrapolation.csv'))
    for r in projections:
        assert int(r['trials'])==4000 and float(r['error_05_days'])<=float(r['error_50_days'])<=float(r['error_95_days'])
        assert float(r['absolute_90_days'])>=0.
    return dict(clocks=len(ref),visits=sum(map(len,points.values())),projections=len(projections),
                steps=sum(map(len,samples.values())))


def integrated(offset, width, exposure):
    # Antiderivative of the compact profile inside the stellar disk, with
    # time measured relative to the center in half-widths.
    def limb(arg):
        z = min(1.,max(-1.,arg))
        return .4*z + .3*(math.asin(z)+z*math.sqrt(1-z*z))
    return (limb((2*offset+exposure)/width)-limb((2*offset-exposure)/width))*width/(2*exposure)


def ground(root=CAT,more=False,arc=False,pulse=False,wd=False,held=False):
    arc=arc or pulse or wd or held
    assert not (more and arc)
    prefix='ztf_held_' if held else 'ztf_wd_' if wd else 'ztf_pulse_' if pulse else 'ztf_arc_' if arc else 'ztf_more_'
    labels = ('source_id','clock')
    coverage = unique(by_keys(root/(prefix+'tests.csv.gz' if more or arc else 'ztf_coverage.csv'),labels))
    phases = by_keys(root/(prefix+'epochs.csv.gz' if more or arc else 'ztf_windows.csv'),labels)
    assert phases.keys()<=coverage.keys()
    if not arc:
        assert len(coverage)==(16 if more else 5)
    if more or arc:
        if more:
            assert len({sid for sid,k in coverage})==7
        else:
            ids=set()
            seen=set()
            for v in rows(root/(prefix+'links.csv.gz')):
                k=v['source_id'],v['clock']
                assert (v['source_id'],v['origin'],v['key']) not in seen
                seen.add((v['source_id'],v['origin'],v['key']))
                ids.add(k)
                for name in ('period_days','width_days','center_btjd'):
                    close(v[name],coverage[k][name])
            assert ids==coverage.keys()
            assert len(ids)==len({(s,v['period_days'],v['center_btjd'],v['width_days'])
                                  for (s,k),v in coverage.items()})
        targets=Counter()
        for q in rows(root/(prefix+'curves.csv.gz')):
            targets[q['source_id']]+=1
            assert float(q['sep_arcsec'])<2.
            if q['corrected_mmag']:
                close(float(q['bright_mmag'])-float(q['zero_mmag']),q['corrected_mmag'])
                assert int(q['peers'])>=8
        for (sid,k),r in coverage.items():
            assert targets[sid]==int(r['usable'])
        for r in rows(root/(prefix+'neighbors.csv.gz')):
            c=coverage[r['source_id'],r['clock']]
            assert 2.<=float(r['sep_arcsec'])<=36.
            d=math.remainder(float(r['approx_btjd'])-float(c['center_btjd']),float(c['period_days']))
            close(d,r['offset_days'])
            assert abs(d)<float(c['width_days'])/2+.002
    for key,c in coverage.items():
        width = float(c['width_days'])
        visits = []
        for r in phases[key]:
            offset = float(r['approx_btjd'])-float(c['center_btjd'])-int(r['cycle'])*float(c['period_days'])
            close(offset,r['offset_days'])
            assert abs(offset)<width/2+.002
            assert (abs(offset)<width/2)==yes(r['inside'])
            if yes(r['inside']):
                visits.append(r)
        assert len(visits)==int(c['inside'])
        assert len({r['cycle'] for r in visits})==int(c['visits'])
        for col,band in [('bright_mmag','raw'),('corrected_mmag','peers')]:
            use = [r for r in visits if r[col]]
            assert len(use)==int(c[band+'_n'])
            if not use:
                continue
            scale = .4*math.log(10)
            for flag in (False, True):
                a,b = 0.,0.
                for r in use:
                    coeff = integrated(float(r['offset_days']),width,30./86400)
                    flux = 1.e6*math.expm1(.001*scale*float(r[col]))
                    sd = 1.e6*float(r['error_mag'])*scale
                    if flag:
                        sd *= float(r[band+'_error_scale'])
                    a += coeff*flux/sd**2
                    b += (coeff/sd)**2
                close(a/b,c[band+('_scaled_ppm' if flag else '_ppm')])
                close(1./math.sqrt(b),c[band+('_scaled_error' if flag else '_formal_error')])
    return dict(clocks=len(coverage),clock_measurements=sum(map(len,phases.values())),
                objects=len({r['objectid'] for a in phases.values() for r in a}))


def fixed_epochs():
    base = CAT/'faint'
    summary = table(base/'short_single.csv','cycle')
    assert set(summary)=={'0','-1','55','56'}
    assert float(summary['0']['distance_arcsec'])<1.14
    for k,q in summary.items():
        if k!='0':
            assert 0.<=float(q['recovered_lower'])<=float(q['recovered_at_peak'])<=1.
        close(float(q['center_btjd']),float(summary['0']['center_btjd'])+int(k)*float(q['period_days']))
    other = statistics(*[[float(q['pc4_'+k]) for i,q in summary.items() if i!='0'] for k in ('ppm','error')])
    grid = unique(by_keys(base/'short_clocks.csv.gz',('period_days','epoch_btjd')))
    assert len(grid)==4329
    for r in grid.values():
        values = statistics(*[[float(r['cycle_'+j+'_'+k]) for j in ['-1','55','56']] for k in ['ppm','error']])
        for col,stat in [('other_ppm','ppm'),('other_error','err'),('other_snr','snr')]:
            close(r[col],values[stat])
    row = grid[summary['0']['period_days'],summary['0']['center_btjd']]
    close(row['other_snr'],other['snr'])
    return dict(points=len(grid), fixed_snr=other['snr'],best=max(float(q['other_snr']) for q in grid.values()))


def extra_tests():
    wing = {}
    for tag in ('main','edge'):
        root = SAMPLES[tag][0]
        wing[tag] = eclipses(root,'eclipse_trials.csv.gz','eclipse_wings.csv')
    wing['followup'] = eclipses(CAT,'eclipse_contrasts_visits.csv.gz','eclipse_contrasts.csv')
    assert len(wing['followup']['nominal'])==4
    return dict(eclipses=wing,ground=ground(),long=long_period())

def combined(root, parts):
    totals = table(root/'census_groups.csv','group')
    survey = load(root/'census.json')
    assert set(survey['batches'])==set(parts)
    assert set(survey['groups'])==totals.keys()
    old = table(CAT/'history.csv')
    ids = set()
    short = table(root/'without_nss.csv')
    tickers = Counter()
    covered, summed, absence, visits, newly = (Counter() for _ in range(5))
    recovered = {}
    for label in parts:
        base = SAMPLES[label][0]
        for r in rows(base/'field_recovery.csv'):
            if r['status']=='measured':
                recovered.setdefault(r['source_id'],set()).add(r['sector'])
    last = 0
    for r in rows(root/'census.csv.gz'):
        sid = r['source_id']
        assert last<int(sid)<2**63 and str(int(sid))==sid
        last = int(sid)
        ids.add(sid)
        if r['tic_id']:
            tickers[r['tic_id']]+=1
        found = sid in old
        assert yes(r['new_source'])!=found
        assert (r['previous_selection']!='0')==found
        assert yes(r['prior_photometry'])==(found and int(old[sid]['prior_searched'])>0)
        if found:
            assert r['previous_selection']==old[sid]['previous_selection']
            assert r['prior_tic']==old[sid]['prior_tic']
        missing = yes(r['no_nss_solution'])
        assert missing==(sid in short)
        if missing:
            assert short[sid]==r and not found
            assert r['nss_class']=='none' and not (r['nss_two_body'] or r['other_vim'] or r['other_spectroscopic_trend'])
            assert not yes(r['other_resolved_pair'])
        more = recovered.get(sid,set())
        regular = set(r['usable_sectors'].split())
        assert len(regular)==int(r['searched']) and regular.isdisjoint(more)
        assert more==set(r['added_sectors'].split()) and len(more)==int(r['added'])
        n = len(more|regular)
        assert n==int(r['total_sectors'])
        assert yes(r['new_photometry'])==(n>0 and not yes(r['prior_photometry']))
        groups = ['all',r['sample']]
        if found:
            groups.extend(('previously_listed','selection_'+r['previous_selection']))
        else:
            groups.append('new')
        for name in ('no_nss_solution','no_astro_two_body','no_nss_solution_or_multiplicity'):
            if yes(r[name]):
                groups.append(name)
        for name in groups:
            summed[name]+=1
            visits[name]+=n
            covered[name]+=n>0
            newly[name]+=yes(r['new_photometry'])
            absence[name]+=missing
    for k in summed:
        q = totals[k]
        assert (int(q['targets']),int(q['with_data']),int(q['total_sectors']),int(q['new_photometry']),int(q['no_nss'])) == (
            summed[k], covered[k], visits[k], newly[k], absence[k])
        assert all(int(value)==survey['groups'][k][key] for key,value in q.items() if key!='group')
    assert len(ids)==sum(SAMPLES[t][2] for t in parts)
    assert survey['unique_across_selections']==len(ids|old.keys())
    assert len(tickers)==survey['distinct_tic']
    assert sum(a for a in tickers.values() if a>1)==survey['shared_tic']
    if len(parts)==3:
        assert (len(ids), len(short),len(ids-old.keys()))==(74620,9920,46034)
    return dict(stars=len(ids),no_nss=len(short),previous=len(ids&old.keys()),
                usable=covered['all'],pairs=visits['all'],new_photometry=newly['all'],
                nss_missing_data=covered['no_nss_solution'])


def support(root, parts):
    clocks = table(root/'repeat_support.csv','event_id')
    joined = set()
    for part in parts:
        base = SAMPLES[part][0]
        trials, masked, continuum, fits = (table(base/(file+'.csv'),'event_id')
               for file in ('repeated','dip_masks','continuum','repeat_epochs'))
        if part=='main':
            fits.update(table(base/'repeat_refined.csv','event_id'))
        assert joined.isdisjoint(trials)
        joined.update(trials)
        for k,event in trials.items():
            a = clocks[k]
            assert all(event[n]==a[n] for n in ('source_id','tic_id','period_days','new_source','no_nss_solution'))
            for value,expected in [(a['masked_other_snr'],masked[k].get('pc4_other_snr')),
                        (a['both_sides_snr'],continuum[k].get('prf_lower_snr')),
                        (a['fixed_delta'],fits[k].get('fixed_delta'))]:
                if expected:
                    close(value,expected)
                else:
                    assert not value
            assert yes(a['orbit_converged'])==all(fits[k].get(x)=='True' for x in
                ('nested','fixed_ordered','free_converged','fixed_converged','central_converged'))
    assert joined==clocks.keys()
    grid = unique(by_keys(root/'repeat_sensitivity.csv',('local_snr','delta_chi2')))
    result = recount(grid,clocks,joined)
    assert set(v.REFERENCE)<=set(result['nominal'])
    return result


def recount(grid,clocks,joined):
    assert len(grid)==20
    reference = None
    for (snr,delta),r in grid.items():
        threshold,cost = map(float,(snr,delta))
        repeat = {k for k,t in clocks.items() if float(t['masked_other_snr'] or -math.inf)>=threshold}
        sides = {k for k in repeat if float(clocks[k]['both_sides_snr'] or -math.inf)>=threshold}
        timing = {k for k,t in clocks.items() if yes(t['orbit_converged'])
                  and -.0001<=float(t['fixed_delta'] or math.inf)<=cost}
        hits = sides & timing
        extra = {k for k in hits if float(clocks[k]['both_other_snr'] or -math.inf)>=1.}
        new = {k for k in hits if yes(clocks[k]['new_source'])}
        absent = {k for k in hits if yes(clocks[k]['no_nss_solution'])}
        for key,group in [('repeat',repeat),('sides',sides),('timing',timing),('combined',hits),
                          ('extra',extra),('new',new),('listed',hits-new),('no_nss',absent),('all',joined)]:
            assert len(group)==int(r[key+'_clocks'])
            assert len({clocks[k]['source_id'] for k in group})==int(r[key+'_sources'])
        if threshold==2. and cost==9.:
            assert hits=={k for k,t in clocks.items() if yes(t['combined_check'])}
            reference = {clocks[k]['tic_id'] for k in hits}
    return dict(grid=len(grid),clocks=len(joined),stars=len({t['source_id'] for t in clocks.values()}),
                nominal=sorted(reference))


def variability(root,parts,preview=False):
    index = table(root/'repeat_variability.csv','event_id')
    data = by_visit(root/'variability_visits.csv.gz')
    assert index.keys()==data.keys()
    seen=set()
    for sample in parts:
        cat,base,_=SAMPLES[sample]
        if sample=='faint' and preview:
            cat=base/'smoke/catalog'
        baseline=by_visit(cat/'image_visits.csv.gz')
        assert seen.isdisjoint(baseline)
        seen.update(baseline)
        for key,visits in baseline.items():
            trial=index[key]
            results=data[key]
            assert data[key].keys()==visits.keys() and int(trial['total'])==len(visits)
            sorted_rows=[r for _,r in sorted(results.items()) if r['status']=='measured']
            assert len(sorted_rows)==int(trial['measured'])
            assert len({r['sector'] for r in sorted_rows})==int(trial['sectors'])
            for i,original in visits.items():
                new=results[i]
                assert original['source_id']==new['source_id']==trial['source_id']
                assert original['sector']==new['sector']
                close(original['center_btjd'],new['center_btjd'])
                close(original['amplitude_ppm'],new['raw'])
                close(original['error_ppm'],new['error'])
                if new['status']=='measured':
                    assert int(new['training'])>=120 and int(new['withheld'])>0
                    assert .12<=float(new['first_frequency'])<=8.
                    close(new['per_orbit'],float(new['first_frequency'])*float(trial['period_days']))
                    assert int(new['excluded'])==0 or (trial['tic_id']=='63082902' and new['sector']=='46')
            for k in ('raw','0','2','4','8'):
                col=k if k=='raw' else k+'_ppm'
                assert weighted(trial,sorted_rows,k,col,'error')==len(sorted_rows)
    assert seen==data.keys()
    return dict(clocks=len(index),visits=sum(map(len,data.values())),
                measured=sum(int(v['measured']) for v in index.values()),
                full=sum(v['measured']==v['total'] for v in index.values()))


def sweeps(windows,tracking,main,preview=False):
    labels=('sample_test','event_id','query_sha256')
    times=unique(by_keys(windows/'moving_windows.csv',labels))
    objects=by_keys(windows/'moving_objects.csv.gz',labels)
    assert set(objects)<=set(times)
    counts=Counter()
    expected=set()
    passages={}
    for key,check in times.items():
        stars=objects.get(key,())
        assert int(check['objects' if main else 'objects_in_field'])==len(stars)
        center=window=extra=0
        assert len({b['object'] for b in stars})==len(stars)
        group=[]
        for b in stars:
            vx,vy,x,y=map(float,(b[k] for k in ('east_arcsec_h','north_arcsec_h','east_arcsec','north_arcsec')))
            half=float(b['duration_days'])*12.
            closest=float(b['linear_hours'])
            assert abs(closest)<=half+1.e-6
            a,best,c=[math.hypot(x+dt*vx,y+dt*vy) for dt in (-half,closest,half)]
            assert best<=min(a,c)+1.e-6
            if abs(closest)<half-1.e-7:
                assert abs((x+closest*vx)*vx+(y+closest*vy)*vy)<1.e-4
            close(best,b['minimum_arcsec'])
            old=float(b['separation'])<=42.
            found=best<=42.
            assert old==yes(b['center_hit']) and found==yes(b['window_hit'])
            assert (found and not old)==yes(b['additional'])
            if found or (old and not main):
                group.append(b['object'])
            center+=int(old)
            window+=int(found)
            extra+=int(found and not old)
        assert center==int(check['center_hits' if main else 'within_radius'])
        assert window==int(check['window_hits']) and extra==int(check['additional_hits'])
        counts.update(visits=1,center=center,window=window,extra=extra,objects=len(stars))
        if group and (not main or key[0]=='repeat' or extra):
            expected.add(key[1:])
            passages[key[1:]]=set(group)
    pulses=table(tracking/'swept_pulses.csv','file')
    trails=by_keys(tracking/'swept_bodies.csv',('file',))
    assert set(k[0] for k in trails)<=pulses.keys()
    confirmed=set()
    for f,r in pulses.items():
        ref=r['association'],r['query_sha256']
        allowed=passages[ref]
        assert r['track_model']==('linear' if preview else 'Horizons')
        counts['checks']+=1
        if r['association']==r['event_id']:
            confirmed.add(ref)
        if r['status']!='measured':
            assert (f,) not in trails
            continue
        entries=trails[f,]
        assert {x['object'] for x in entries}==allowed
        assert len(entries)==int(r['tracks'])
        counts['measured']+=1
        for lab in ['raw','constant','variable','derivative']:
            close(r[lab+'_snr'],float(r[lab+'_ppm'])/float(r[lab+'_error']))
        contribution=0.
        for b in entries:
            assert r['event_id']==b['event_id'] and r['query_sha256']==b['query_sha256']
            for lab in ['moving','reversed','direction']:
                close(b[lab+'_snr'],float(b[lab+'_ppm'])/float(b[lab+'_error']))
            if not preview:
                assert 0<=float(b['id_separation_arcsec'])<3.
            counts['trajectories']+=1
            close(b['contribution_ppm'],float(b['coupling'])*float(b['moving_ppm']))
            contribution+=float(b['coupling'])*(float(b['moving_ppm'])+float(b['moving_baseline']))
        uncorrected=float(r['raw_ppm'])+float(r['raw_baseline'])
        corrected=float(r['constant_ppm'])+float(r['constant_baseline'])
        close(uncorrected,corrected+contribution)
    assert confirmed==expected
    return dict(counts,matched_visits=len(expected))


def recovery_summary(root,parts):
    grand=unique(by_keys(root/'recovery_combined.csv',('method','subset','ppm')))
    assert len(grand)==12
    for (method,category,level),result in grand.items():
        assert int(level) in v.AMPLITUDES[method] and category in ('no_nss','all')
        total=Counter()
        for part in parts:
            base=SAMPLES[part][1]
            for row in rows(base/'injections/injections.csv'):
                if row['method']!=method or (category=='no_nss' and row['subset']!='no_nss'):
                    continue
                total['selected']+=1
                if yes(row['usable']):
                    total['usable']+=1
                    if yes(row['preexisting']):
                        total['preexisting']+=1
                    else:
                        total['tested']+=1
                        total['recovered']+=int(yes(row['recovered_'+level]))
        for k in ['selected','usable','tested','preexisting','recovered']:
            assert total[k]==int(result[k]),(k,total,result)
    return list(grand.values())



def alternative(parts,preview=False):
    directory=OUT/'smoke/alternative_summary' if preview else CAT
    lower=table(directory/'alternative_summary.csv')
    n=measured=absent=distinct=0
    seen=set()
    for sample in parts:
        cat,base,_=SAMPLES[sample]
        def stored(stage,file=''):
            folder=base/'smoke'/('alternative_'+stage) if preview else cat
            return folder/('alternative_'+stage+(file or '.csv'))
        review=table(cat/'coherent_review.csv')
        expected={k for k,t in review.items() if t['control_tic'] or yes(t['inspect']) or yes(t['no_astro_two_body'])}
        photo,masked,fit=[table(stored(stage)) for stage in ('images','filters','orbits')]
        original=by_keys(cat/'coherent_visits.csv.gz',('source_id','sign'))
        blind=Counter(r['source_id'] for r in rows(cat/'repeated.csv'))
        image=by_visit(stored('images','_visits.csv.gz'))
        cut=by_visit(stored('filters','_visits.csv.gz'))
        common=photo.keys()&masked.keys()&fit.keys()
        if not preview:
            assert common==expected==photo.keys()==masked.keys()==fit.keys()
        assert common<=expected
        for key in common:
            assert key not in seen
            seen.add(key)
            q,m,a=review[key],lower[key],fit[key]
            x=photo[key]
            y=masked[key]
            ident=key+'_coherent'
            assert q['tic_id']==x['tic_id']==a['tic_id']==m['tic_id']
            assert x['event_id']==y['event_id']==a['event_id']==m['event_id']==ident
            assert int(m['blind_clocks'])==blind[key]
            assert yes(m['orbit_converged'])==all(a.get(k)=='True' for k in
                ('free_converged','fixed_converged','central_converged','nested','fixed_ordered'))
            source=sorted(original[key,'up'],key=lambda z:float(z['tc']))
            entries=sorted(image[ident].values(),key=lambda z:float(z['center_btjd']))
            assert len(source)==len(entries)==int(q['up_cycles'])==int(m['up_cycles'])
            assert image[ident].keys()==cut[ident].keys()
            assert sum(yes(r['trimmed']) for r in entries)==1
            for p,w in zip(source,entries):
                assert p['cycle']==w['original_cycle'] and p['sector']==w['sector']
                assert yes(p['removed'])==yes(w['trimmed'])
                close(w['grid_btjd'],p['grid'])
                close(w['center_btjd'],p['tc'])
                close(w['amplitude_ppm'],p['ppm'])
                close(w['duration_days'],q['up_width'])
                close(w['center_btjd'],float(q['up_center'])+int(w['cycle'])*float(q['up_period']))
            check=list(cut[ident].values())
            for method in ('native','pc4','pc8'):
                weighted(x,entries,method)
                weighted(y,check,method)
            assert sum(yes(r['masked']) for r in check)==int(m['masked'])
            assert sum(r['status']=='measured' for r in entries)==int(m['measured'])
            for name,field,parent in [('fixed_delta','fixed_delta',a),('masked_other_snr','pc4_other_snr',y),
                                       ('both_sides_snr','prf_lower_snr',y),('pc4_snr','pc4_snr',x)]:
                if parent.get(field):
                    close(m[name],parent[field])
                else:
                    assert not m[name]
            n+=len(entries)
            measured+=int(x['measured'])
            absent+=int(yes(q['no_nss_solution']))
            distinct+=int(not blind[key])
    assert seen==lower.keys()
    grid=unique(by_keys(directory/'alternative_sensitivity.csv',('local_snr','delta_chi2')))
    result=recount(grid,lower,seen)
    result.update(visits=n,measured=measured,no_nss=absent,additional=distinct)
    return result


def inspection():
    import json
    import re
    import subprocess
    import os
    counts={}
    def verify_link(link):
        if not link:
            return
        path,anchor,number=link.partition('#page=')
        target=CAT/path
        assert target.is_file() and target.resolve().is_relative_to(CAT),link
        if anchor:
            assert number.isdecimal() and target.suffix=='.pdf'
            if path not in counts:
                out=subprocess.check_output(['pdfinfo',str(target)],text=True,env={**os.environ,'LC_ALL':'C'})
                counts[path]=int(re.search(r'^Pages:\s+(\d+)',out,re.M)[1])
            assert 1<=int(number)<=counts[path],link
    f=CAT/'inspect.html'
    data=json.loads(f.read_text().split('<script type="application/json" id="data">',1)[1].split('</script>',1)[0])
    assert data['preview'] is False
    lookup=table(CAT/'inspection.csv','event_id')
    assert len(lookup)==len(data['rows'])
    needed=set()
    mapped=0
    for cat,_,_ in SAMPLES.values():
        decisions=table(cat/'dispositions.csv','event_id')
        atlas=table(cat/'atlas.csv','event_id')
        assert needed.isdisjoint(decisions)
        needed.update(decisions)
        assert atlas.keys()=={k for k,q in decisions.items() if q['atlas']=='1'}
        for key,r in decisions.items():
            item=lookup[key]
            for k in ['tic_id','source_id','decision','rationale_ja','origin','kind','new_source','no_nss_solution']:
                assert item[k]==r[k]
            if key in atlas:
                assert atlas[key]['page']==item['page'] and atlas[key]['position']==item['position']
                assert CAT/item['atlas_file']==cat/'atlas.pdf' and (CAT/item['atlas_file']).is_file()
                mapped+=1
            else:
                assert not item['page']
    assert needed==lookup.keys()
    for t in data['rows']:
        key=t['event_id']
        needed.remove(key)
        assert {k:str(t[k]) if t[k] is not None else '' for k in lookup[key]}==lookup[key]
        assert t['source_id']==str(int(t['source_id']))
        assert all(q[2] is None or math.isfinite(q[2]) for q in t['visits'])
        verify_link(t['guide'])
        verify_link(t['update_file'])
        if t['page']:
            verify_link(t['atlas_file']+'#page='+str(t['page']))
    for row in rows(CAT/'highlights.csv'):
        for item in row['files'].split():
            verify_link(item)
    assert counts['selection6.pdf']==18
    assert not needed
    return dict(entries=len(lookup),mapped=mapped,stars=len({x['source_id'] for x in lookup.values()}))


def additional_checks():
    """Return named checks in acquisition order, leaving no untested signs."""
    from . import rechecks as q, verify_followup as v, diagnostic_checks as d
    from . import check_archives as c, check_review as w, check_ranks as k
    from . import check_arc as a, check_lens as z, check_lead as t
    # These checks include the native detector measurements even for
    # light curves whose calibrated aperture had a negative median.
    for method in (q.conditional,q.six,q.inversion,q.levels,q.polarity,q.positions,
                   q.pairs,q.profile_dips,q.image_files,q.sector_null,
                   q.periods,q.lia,q.coverage):
        yield method.__name__,method
    yield 'detector_profiles',q.direct_profiles
    yield 'more_ground',lambda:ground(more=True)
    for label,initial in [('direct',False),('lia',True)]:
        yield label+'_images',lambda p=initial:q.extended_images(preliminary=p)
        yield label+'_orbits',lambda p=initial:q.orbit_tests(preliminary=p)
        yield label+'_scene',lambda p=initial:q.scenes(preliminary=p)
    for method in (v.holdouts,v.tidal,v.sky_models,v.amplitudes,d.anchors,d.period_search,
                   d.chord,d.short_periods,d.short_maxima,d.coeval,d.ensemble,w.follow,
                   w.predictions,w.flux,k.signed_checks,k.transfer,c.spectra):
        yield method.__name__,method
    for label in ('direct','lia','stack','anchor','rank'):
        yield label+'_profiles',lambda s=label:v.profiles(s)
    yield 'partial_images',d.partial
    yield 'wider_periods',c.wider
    yield 'rank_scene',lambda:q.scenes(rank=True)
    yield 'rank_orbits',lambda:q.orbit_tests(rank=True)
    yield 'rank_images',k.remeasurement
    yield 'rank_review',k.reviewed
    yield 'arc_orbits',lambda:q.orbit_tests(arc=True)
    for method in (a.frames,a.scan,a.pairs,a.shapes,a.review):
        yield 'arc_'+method.__name__,method
    yield 'lens_orbits',lambda:q.orbit_tests(lens=True)
    yield 'lens_pairs',lambda:a.pairs(lens=True)
    yield 'lens_shapes',lambda:a.shapes(lens=True)
    for method in (z.search,z.forecast,z.grids,z.locations,z.products,z.flips,
                   z.rotations,z.physical,z.population,z.review):
        yield 'lens_'+method.__name__,method
    for method in (t.maps,t.folds,t.dual,t.calendar,t.detector,t.profile,t.rear,t.blend,t.lines,t.neighbor,t.resolve,t.recovery):
        yield 'lead_'+method.__name__,method
    yield 'arc_ground',lambda:ground(arc=True)
    yield 'arc_spectra',lambda:c.spectra(arc=True)
    yield 'gaia_light',c.light
    yield 'beam_fit',c.beam
    yield 'gaia_windows',lambda:c.light(extra=True)
    yield 'coverage_windows',c.coverage
    from . import check_phase
    yield 'gaia_phase',check_phase.review
    yield 'resolved_light',c.resolved
    for label in ('initial','lia','expanded','sampled','paired'):
        yield label+'_objects',lambda s=label:d.trajectories(s)
    yield 'track_review',d.track_review
    from . import check_opportunity as o
    yield 'opportunity_sample',o.sample
    yield 'opportunity_overlap',o.overlap
    yield 'opportunity_predictions',lambda:w.predictions(opportunity=True)
    yield 'opportunity_flux',lambda:w.flux(opportunity=True)
    yield 'opportunity_ranks',lambda:k.signed_checks(opportunity=True)
    yield 'opportunity_frames',lambda:a.frames(opportunity=True)
    yield 'opportunity_binned',lambda:z.search(opportunity='binned')
    yield 'opportunity_native',lambda:z.search(opportunity='native')
    yield 'opportunity_forecast',lambda:z.forecast(opportunity=True)
    yield 'opportunity_orbits',lambda:q.orbit_tests(opportunity=True)
    yield 'opportunity_pairs',lambda:a.pairs(opportunity=True)
    yield 'opportunity_shapes',lambda:a.shapes(opportunity=True)
    yield 'opportunity_population',o.population
    yield 'opportunity_physical',lambda:z.review(opportunity=True)
    yield 'opportunity_review',o.review
    from . import check_draws as draw,check_dense as dense
    for method in (draw.search,draw.review,draw.injections,draw.efficiency):
        yield 'draw_'+method.__name__,method
    for method in (dense.grid,dense.search,dense.injections):
        yield 'dense_'+method.__name__,method
    yield 'dense_review',lambda:draw.review(dense=True)
    yield 'gravity_grid',dense.gravity
    yield 'pulse_orbits',lambda:q.orbit_tests(pulse=True)
    yield 'pulse_ground',lambda:ground(pulse=True)
    yield 'pulse_light',lambda:c.light(pulse=True)
    yield 'pulse_spectra',lambda:c.spectra(pulse=True)
    from . import check_pulse as p,check_wd as wd
    for method in (p.panel,p.inputs,p.images,p.profiles,p.location,p.review,p.calendar):
        yield 'pulse_'+method.__name__,method
    for method in (wd.panel,wd.grid,wd.injections,wd.recovery,wd.scan,wd.overlap,wd.review):
        yield 'wd_'+method.__name__,method
    yield 'wd_clocks',lambda:p.panel(wd=True)
    for method in (p.inputs,p.images,p.profiles,p.location):
        yield 'wd_'+method.__name__,lambda f=method:f(wd=True)
    yield 'wd_spectra',lambda:c.spectra(wd=True)
    yield 'wd_ground',lambda:ground(wd=True)
    yield 'held_ground',lambda:ground(held=True)
    yield 'wd_predictions',lambda:w.predictions(wd=True)
    yield 'wd_native',lambda:z.search(wd=True)
    yield 'wd_forecast',lambda:z.forecast(wd=True)
    yield 'wd_orbits',lambda:q.orbit_tests(wd=True)
    yield 'wd_clock_orbits',lambda:q.orbit_tests(adaptive=True)
    yield 'wd_pairs',lambda:a.pairs(wd=True)
    yield 'wd_shapes',lambda:a.shapes(wd=True)
    yield 'wd_population',lambda:o.population(wd=True)
    yield 'wd_physical',lambda:z.review(wd=True)
    yield 'held_location',lambda:p.location(held=True)
    from . import check_external as ext
    for method in (ext.archive,ext.lrs,ext.nodes,ext.velocity,ext.templates):
        yield 'external_'+method.__name__,method
    from . import check_kepler as ke,check_pairs as pe
    for method in (ke.targets,ke.coverage,ke.local,ke.orbits):
        yield 'kepler_'+method.__name__,method
    for program in ('kepler','tess','archive','joint'):
        yield 'pair_'+program,lambda label=program:pe.verify(label)
        yield 'pair_'+program+'_review',lambda label=program:pe.review(label)
    yield 'pair_panel',pe.panel
    yield 'pair_findings',pe.findings
    for method in (p.inputs,p.images,p.profiles,p.location):
        yield 'pair_'+method.__name__,lambda f=method:f(pair=True)
    yield 'pair_orbits',lambda:q.orbit_tests(pair=True)
    from . import check_transfer as kt
    yield 'mission_transfer',kt.transfer
    from . import check_earlier as early
    for method in (early.panel,early.native):
        yield 'earlier_'+method.__name__,method
    from . import check_pixels as pix,check_wide as wide,check_dense as dens
    yield 'earlier_frames',pix.frames
    yield 'earlier_difference',pix.difference
    yield 'gravity_extra',lambda:dens.gravity(extra=True)
    yield 'wide_blocks',wide.scans
    yield 'wide_summary',wide.assembled
    yield 'wide_panel',wide.panel
    yield 'wide_bias',wide.bias
    from . import check_pipeline as red
    yield 'pipeline_products',red.products
    yield 'pipeline_photometry',red.results
    yield 'pipeline_common',red.common
    yield 'held_context',red.context
    yield 'held_apertures',red.apertures
    yield 'held_ensemble',red.ensemble
    yield 'held_detector',red.detector
    yield 'rise_detector',lambda:red.detector(name='rise_detector')
    from . import check_follow as fr
    yield 'sky_stability',fr.stability
    yield 'final_review',fr.final
    yield 'dashboard',w.offline


def independent():
    import json
    result={}
    for name,method in additional_checks():
        assert name not in result
        print('Rechecking',name,flush=True)
        result[name]=method()
        json.dumps(result[name],allow_nan=False)
    return result


def complete():
    report = {label:extension(label) for label in SAMPLES}
    report.update(extra_tests(),census=combined(CAT,SAMPLES),repeat_support=support(CAT,SAMPLES),
                  short_single=fixed_epochs(),variability=variability(CAT,SAMPLES),
                  moving={k:sweeps(r,r,k=='main') for k,(r,_,_) in SAMPLES.items()},
                  recovery_all=recovery_summary(CAT,SAMPLES),
                  alternative=alternative(SAMPLES),inspection=inspection(),rechecks=independent())
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--preliminary',action='store_true')
    args = cli.parse_args()
    if args.preliminary:
        parts = ['main','edge']
        for component in parts:
            extension(component)
        print(extra_tests())
        print(combined(OUT/'smoke/census',parts))
        print(support(OUT/'smoke/repeat_support',parts))
    else:
        result = complete()
        print(result['census'],result['repeat_support'])
