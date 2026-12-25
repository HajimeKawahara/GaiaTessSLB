"""Inspect Gaia-only local fits and TESS visits at fixed ephemerides.

The TESS search determines which stars, starting points and bounds are
examined. Free fits use no flux in the objective. When no radial velocities
are fitted, measure both possible foreground times. A central-width probe at
b >= 1 tests the phase only. All scores are conditional, including the images.
"""
import argparse
import csv
import gzip
import math
from collections import Counter

import numpy as np
from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT, CONTROL, OUT, ROOT, dump, load, sha
from .catalog import write
from .diagnose import refit, sectors
from .opposition import ASTEROID, summaries
from .roster import index, records, BATCHES
from .rv import fore, wrap

NO_RV = 'dark_photocentre'
PATTERNS = ('gaia_checks/*.json','extra_check/*.json','draw_checks/orbits/*.json','solo/*/result.json')


def pin(store, path, digest=None):
    name = str(path.relative_to(ROOT))
    h = sha(path)
    if digest is not None:
        assert h == digest, name
    if name in store:
        assert h == store[name], name
    store[name] = h


def lightcurves(sid, part, tic, store):
    base = BATCHES[part]
    ledger = OUT/'ledger/targets'/(sid+'.json')
    pin(store, ledger)
    rec = load(ledger)
    assert rec['coverage']['tic_id'] == tic and rec['coverage']['sample'] == part
    source = base/'targets'/(sid+'.json')
    pin(store, source, rec['source_sha256'])
    usable = {}
    for row in rec['sectors']:
        s = row['sector']
        pin(store, base/'sectors'/f'{sid}_s{s:04d}.json', row['sector_sha256'])
        if row['usable']:
            pin(store, base/'processed'/(row['series']+'.npz'), row['series_sha256'])
            usable[s] = row['series']
    pairs = [(m['sector'], z) for m,z in sectors(load(source), base)]
    assert {r['sector']:r['label'] for r,z in pairs} == usable
    return pairs


def scale(f):
    """RV mass if available. Else use an explicitly dark-companion estimate."""
    if 'theta' in f:
        return f
    if 'rv_scales' in f:
        return f['rv_scales']
    if 'scales' in f:
        return f['scales']
    return dict(b=f.get('b'), companion_mass_msun=f.get('dark_mass'),
                uniform_point_ppm=f.get('point_ppm'), central_width_days=f.get('central_width'),
                duration_days=f.get('duration'))


def orbit_check(x, row):
    if 'valid' in x or 'joint' in x:
        solutions = x.get('joint', x)
        g = solutions['valid']
        f = g['fits']['free']
        fixed = g['fits']['exact']
        edge = g['fits']['edge_on']
        p, amp, e, omega, tp, _ = f['theta']
        tc = f['t0_btjd']
        dof = g['dof_free']
        n = g['spectra']
        al = g['transits']
        mass = 'rv'
        strict = solutions.get('status_zero')
        mode = 'fixed_clock'
        row.update(strict_delta=strict['fits']['exact']['delta'] if strict else None,
                   first_offset=f['first_offset_days'], last_offset=f['last_offset_days'])
    else:
        g = x.get('gaia', {})
        f = g['fits']['free'] if g else x['free']
        al = g.get('transits', x.get('al_transits'))
        n = g.get('valid_rv', x.get('valid_rv'))
        dof = g.get('free_dof', al-12)
        mass = 'rv' if g.get('used_rv') else NO_RV
        fixes = x['fixed_clock'] if 'fixed_clock' in x else g['fits']
        mode = 'fixed_clock' if 'fixed_clock' in x else 'fixed_epoch'
        fixed, edge = fixes['exact'], fixes['central']
        p, tc, amp = f['period'], f['tc'], f['K']
        e, omega, tp = f['eccentricity'], f['omega'], f['tp']
        row.update(strict_delta=None, first_offset=f.get('shift'), last_offset=None)
    ratio = f['chi2']/dof if dof>0 else None
    row.update(transits=al, valid_rv=n, mass_scale=mass, constraint=mode, free_dof=dof,
               free_chi2=f['chi2'], free_chi2dof=ratio, free_converged=f['converged'],
               fixed_converged=fixed['converged'], central_converged=edge['converged'],
               free_period=p, free_tc=tc, free_tc_error=f.get('t0_error',f.get('tc_error')),
               free_p_error=f.get('period_error',f.get('p_error')), free_e=e,
               free_i=f['i_deg'], free_k=amp, fixed_delta=fixed['delta'], central_delta=edge['delta'])
    for label, fit in [('free_',f), ('fixed_',fixed), ('central_',edge)]:
        ss = scale(fit)
        for name, k in [('b','b'), ('mass','companion_mass_msun'), ('point_ppm','uniform_point_ppm'),
                        ('wd_ppm','uniform_wd_ppm'), ('width','central_width_days'), ('duration','duration_days')]:
            row[label+name] = ss.get(k)
    # Inclination and the periastron epoch are invariant under the ambiguity.
    if mass == NO_RV and row['free_width'] is not None:
        assert abs(wrap(tc-tp-fore(p,e,omega),p)) < 1.e-6
        factor = (1+e*np.sin(omega))/(1-e*np.sin(omega))
        row.update(other_tc=tc+wrap(tp+fore(p,e,omega+np.pi)-tc,p),
                   other_width=row['free_width']*factor,
                   other_b=row['free_b']*factor, other_point_ppm=row['free_point_ppm']*factor)


def measure_visits(rows, row, label, epoch, output):
    """Drop sector overlaps by precision. Preserve the pre-mask values."""
    for x in rows:
        assert math.isfinite(x['amplitude_ppm']) and x['error_ppm'] > 0
    visits, good, stats = summaries(rows, row['tic_id'], epoch)
    for k in ['cycles','positive','ppm','err','snr','other_snr','chi2dof','removed','all_snr','all_cycles']:
        row[label+'_'+k] = stats[k]
    for a in visits:
        r = {k:row[k] for k in ['event_id','source_id','tic_id']}
        r.update(measurement=label, retained=a in good)
        r.update({k:a[k] for k in ['sector','cycle','center_btjd','duration_days','amplitude_ppm','error_ppm']})
        output.append(r)


def image_check(x, row, store, epoch, visits):
    key = x['event_id']
    if 'images' in x:
        im = x['images']
        s = int(key.split('_s')[1][:4])
        tests = [a for a in im['fits'] if a['sector']==s and a['cycle']==0 and a['used']]
        assert len(tests)==1
        row.update(prf_reduction='native_selected', prf_center=tests[0]['center_btjd'],
                   prf_period=None, prf_width=row['duration_days'])
    else:
        base = OUT/'draw_checks'/key if 'prf_sha256' in x else OUT
        path = base/'prf'/key
        pin(store, path/'result.json', x.get('prf_sha256'))
        pin(store, path/'cycles.csv')
        im = load(path/'result.json')
        assert im['event_id']==key and im['source_id']==x['source_id']
        tests = [a for a in records(path/'cycles.csv') if a['used']=='True']
        row.update(prf_reduction=im.get('reduction','stable'), prf_center=im['center'],
                   prf_period=im['period'], prf_width=im['width'])
    rows = [dict(sector=int(a['sector']), cycle=int(a['cycle']), center_btjd=float(a['center_btjd']),
                 duration_days=row['prf_width'], amplitude_ppm=float(a['prf']), error_ppm=float(a['prf_error']))
            for a in tests]
    measure_visits(rows, row, 'prf', epoch, visits)
    if 'stack' in im:
        r = im['stack']['prf']
        assert row['prf_all_cycles']==r['n']
        if r['n']:
            assert np.isclose(row['prf_all_snr'], r['snr'])
    pos = im['position']
    row.update(unmasked_arcsec=pos['radial_offset'], unmasked_as_far=pos['as_far'],
               unmasked_injections=pos['injections'])


def raw_checks(pairs, row, epoch, visits):
    tests = [('gaia',row['free_tc'],row['free_width']), ('other_node',row.get('other_tc'),row.get('other_width')),
             ('chord',row['free_tc'],row['free_duration'])]
    for name, center, width in tests:
        rows = []
        if width is not None and width>0:
            rows, _ = refit(pairs, center, width, row['free_period'])
            for r in rows:
                r['duration_days'] = width
                assert abs(r['center_btjd']-center-r['cycle']*row['free_period']) < 1.e-6
        measure_visits(rows, row, name, epoch, visits)

def run(smoke):
    root = OUT/'smoke/epoch_checks' if smoke else CAT
    root.mkdir(parents=True,exist_ok=True)
    inputs = {}
    for path in [ASTEROID, CAT/'targets.csv', CAT/'history.csv']:
        pin(inputs,path)
    stars = index(CAT/'targets.csv')
    history = index(CAT/'history.csv')
    epoch = load(ASTEROID)['center_btjd']
    cases = {}
    for pattern in PATTERNS:
        for path in sorted(OUT.glob(pattern)):
            pin(inputs,path)
            x = load(path)
            assert x['event_id'] not in cases
            cases[x['event_id']] = (x, path)
    events = {}
    if not smoke or (CAT/'events.csv.gz').exists():
        path = CAT/'events.csv.gz'
        pin(inputs,path)
        with gzip.open(path,'rt') as stream:
            for e in csv.DictReader(stream):
                k = e['event_id']
                if k in cases:
                    assert k not in events
                    events[k] = e
        assert events.keys()==cases.keys()
    results, visits = [], []
    for key,(x,path) in cases.items():
        sid, tic = x['source_id'], x['tic_id']
        s, e = stars[sid], events.get(key)
        if e:
            assert e['tic_id']==tic and e['source_id']==sid
        row = dict(event_id=key, source_id=sid, tic_id=tic, reference=int(sid) in CONTROL,
                   sample=s['sample'], previous_selection=history[sid]['previous_selection'] if sid in history else 0,
                   new_source=s['new_source']=='True', no_astro_two_body=s['no_astro_two_body']=='True',
                   no_nss_solution=s['no_nss_solution']=='True', single='images' in x,
                   duration_days=float(e['duration_days']) if e else (float(key.split('_d')[-1]) if 'images' in x else None),
                   fit_path=str(path.relative_to(ROOT)))
        assert row['new_source']==(sid not in history)
        pairs = lightcurves(sid, s['sample'], tic, inputs)
        orbit_check(x, row)
        image_check(x, row, inputs, epoch, visits)
        raw_checks(pairs, row, epoch, visits)
        results.append(row)
    results = sorted(results,key=lambda r:(not r['reference'],r['single'],r['event_id']))
    if not smoke:
        assert {int(r['source_id']) for r in results if r['reference']}==set(CONTROL)
    a = root/'epoch_checks.csv'
    b = root/'epoch_visits.csv'
    write(a,clean(results))
    write(b,clean(visits))
    report = dict(events=len(results), targets=len({r['source_id'] for r in results}),
                  controls=sum(r['reference'] for r in results), singles=sum(r['single'] for r in results),
                  mass_estimates=Counter(r['mass_scale'] for r in results),
                  reductions=Counter(r['prf_reduction'] for r in results), visits=Counter(v['measurement'] for v in visits),
                  nonconverged=[r['event_id'] for r in results if not r['free_converged']],
                  masked=sum(not v['retained'] for v in visits), table=sha(a), visit_table=sha(b))
    print(report)
    dump((root if smoke else OUT)/'epoch_checks.json',dict(report,inputs=inputs))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(cli.parse_args().smoke)
