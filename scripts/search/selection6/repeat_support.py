"""Collect repeat checks on the same clock across the four OpenOrbit batches.

The diagnostic grid was chosen after inspecting the measurements. It is a
description of which signals survive checks, not a new detection procedure,
false-alarm calculation, or veto. Multiple tests of the same light curve
are dependent. A source counts only if a single clock meets every criterion.
"""
import argparse
from collections import Counter
import math

from . import CAT, OUT, dump, sha
from .catalog import write
from .epoch_checks import pin
from .roster import index

SMALL = 1.e-4
PHOTOMETRIC = (1., 1.5, 2., 2.5, 3.)
ORBITAL = (4., 9., 16., 25.)
FAMILIES = ('main', 'faint', 'edge')


def value(r, k):
    t = r.get(k)
    if t in (None, ''):
        return None
    y = float(t)
    assert math.isfinite(y)
    return y


def flags(row, threshold, cost):
    a, b, c = (row[k] for k in ('masked_other_snr', 'both_sides_snr', 'fixed_delta'))
    return (a is not None and a >= threshold,
            b is not None and b >= threshold,
            c is not None and -SMALL <= c <= cost and row['orbit_converged'])


def check(sample, pins):
    root = CAT if sample=='main' else CAT/sample

    def table(name):
        file = root/(name+'.csv')
        pin(pins,file)
        return index(file,'event_id')

    trials = table('repeated')
    fit = table('repeat_epochs')
    repeat = table('repeat_images')
    mask = table('dip_masks')
    cont = table('continuum')
    scale = {k:r for k,r in table('flux_scale').items() if r['group']=='repeat'}
    later = table('repeat_refined') if sample=='main' else {}
    assert later.keys()<=fit.keys()
    for d in (fit,repeat,mask,cont,scale):
        assert d.keys()==trials.keys()
    for key, event in trials.items():
        e = fit[key]
        i, m, c, f = (d[key] for d in (repeat,mask,cont,scale))
        adopted = later.get(key,e)
        assert all(q['source_id']==event['source_id'] and q['tic_id']==event['tic_id']
                   for q in (e,adopted,i,m,c,f))
        assert int(i['wanted'])==int(m['visits'])==int(c['visits'])==int(f['visits'])
        assert int(i['measured'])==int(m['original_cycles'])==int(c['images'])
        if e.get('constraint'):
            assert abs(float(event['period_days'])-float(e['period_days']))<1.e-8
        assert abs(float(event['fit_duration_days'])-float(m['width']))<1.e-8
        columns = ('source_id tic_id event_id priority kind sample previous_selection prior_photometry '
                   'new_source no_astro_two_body no_nss_solution nss_two_body flag_bits period_days '
                   'center_btjd fit_duration_days preferred_width score fit_snr fit_cycles warnings').split()
        row = {k:event[k] for k in columns}
        assert row['sample'] in (('primary','supplement') if sample=='main' else (sample,))
        converged = all(adopted.get(k)=='True' for k in
                        ('nested','fixed_ordered','free_converged','fixed_converged','central_converged'))
        row.update(visits=i['wanted'],measured=i['measured'],pc4_snr=value(i,'pc4_snr'),
                   pc4_other_snr=value(i,'pc4_other_snr'), masked=m['masked'],
                   masked_cycles=m['pc4_cycles'],masked_ppm=value(m,'pc4_ppm'),masked_error=value(m,'pc4_err'),
                   masked_snr=value(m,'pc4_snr'), masked_other_snr=value(m,'pc4_other_snr'),
                   pc8_masked_other_snr=value(m,'pc8_other_snr'),
                   side_cycles=c['prf_cycles'], above_both=c['prf_above'],
                   left_snr=value(c,'prf_left_snr'),right_snr=value(c,'prf_right_snr'),
                   both_sides_snr=value(c,'prf_lower_snr'), both_other_snr=value(c,'prf_lower_other_snr'),
                   sap_both_snr=value(c,'sap_lower_snr'),aperture_high=f.get('both_high',''),
                   fixed_sky_snr=value(f,'fixed_snr'),median_sky_snr=value(f,'median_snr'),
                   constraint=adopted.get('constraint',''), valid_rv=adopted.get('valid_rv',''),
                   mass_scale=adopted.get('mass_scale',''),refined=key in later, orbit_converged=converged,
                   fixed_delta=value(adopted,'fixed_delta'),central_delta=value(adopted,'central_delta'),
                   free_b=value(adopted,'free_b'),fixed_b=value(adopted,'fixed_b'),
                   fixed_point_ppm=value(adopted,'fixed_point_ppm'))
        row['repeat_check'],row['continuum_check'],row['timing_check'] = ok = flags(row,2.,9.)
        row['combined_check'] = all(ok)
        yield row


def tally(rows, threshold, delta):
    counts = Counter()
    stars = {k:set() for k in ('all','repeat','sides','timing','combined','extra','no_nss','listed','new')}
    for q in rows:
        a,b,c = flags(q,threshold,delta)
        labels = dict(all=True,repeat=a,sides=a and b,timing=c,combined=a and b and c,
                      extra=a and b and c and (q['both_other_snr'] or 0.)>=1.,
                      no_nss=a and b and c and q['no_nss_solution']=='True',
                      new=a and b and c and q['new_source']=='True',
                      listed=a and b and c and q['new_source']=='False')
        for k,v in labels.items():
            if v:
                counts[k] += 1
                stars[k].add(q['source_id'])
    assert stars['new'].isdisjoint(stars['listed'])
    assert stars['new'] | stars['listed'] == stars['combined']
    return dict(local_snr=threshold,delta_chi2=delta,
                **{k+'_clocks':counts[k] for k in stars},
                **{k+'_sources':len(s) for k,s in stars.items()})


def run(smoke, parts):
    if not parts:
        parts = FAMILIES
    assert len(set(parts)) == len(parts)
    assert smoke or tuple(parts)==FAMILIES
    dest = OUT/('smoke/repeat_support' if smoke else 'repeat_support')
    dest.mkdir(exist_ok=True,parents=True)
    root = dest if smoke else CAT
    pins, files, rows = {}, {}, []
    for sample in parts:
        block = list(check(sample,pins))
        assert {r['source_id'] for r in block}.isdisjoint(r['source_id'] for r in rows)
        rows.extend(block)
    assert len(rows)==len({q['event_id'] for q in rows})
    grid = [tally(rows,z,d) for z in PHOTOMETRIC for d in ORBITAL]
    nominal, = [r for r in grid if r['local_snr']==2. and r['delta_chi2']==9.]
    rows.sort(key=lambda r:(not r['combined_check'], not r['repeat_check'], not r['continuum_check'],
                            -float(r['masked_other_snr'] or -999.), r['event_id']))
    assert sum(q['combined_check'] for q in rows)==nominal['combined_clocks']
    for name, values in [('repeat_support.csv',rows),('repeat_sensitivity.csv',grid)]:
        write(root/name,values)
        files[name]=sha(root/name)
    stats = dict(samples=list(parts),diagnostic=nominal,
                 missing_other=sum(q['masked_other_snr'] is None for q in rows),
                 missing_continuum=sum(q['both_sides_snr'] is None for q in rows),
                 missing_timing=sum(q['fixed_delta'] is None for q in rows),
                 unconverged=sum(q['fixed_delta'] is not None and not q['orbit_converged'] for q in rows))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)
    print('Matching TICs',sorted({q['tic_id'] for q in rows if q['combined_check']}),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--parts',choices=FAMILIES,nargs='+')
    run(**vars(parser.parse_args()))
