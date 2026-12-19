"""Export local Selection 4 evidence without changing the live search or its decisions."""
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.search.selection4_review import BASE, CAT, INPUT, FRAMES, extended, inputs, read, write_table


PER_PAGE = 6
VISUAL = Path(__file__).with_name('selection4_visual.csv')
FOLD_NOTES = {
    'DIP': 'Eclipse-like minimum in the folded flux',
    'OSC': 'Multiple peaks or sharp changes across the folded cycle',
    'MOD': 'Broad modulation extending outside the fitted peak',
    'WEAK': 'No clean isolated pulse in the folded flux',
    'PEAK': 'Localized maximum in the folded flux',
    'PEAK_TROUGH': 'Localized peak with a nearby trough',
}


def indexed(rows):
    table = {r['event_id']: r for r in rows}
    assert len(table) == len(rows)
    return table


def periodic(manual, visual):
    rows = []
    for i, r in enumerate(read(BASE/'repeat_metrics.csv')):
        key = r['event_id']
        if key in manual:
            m = manual[key]
            pattern, status, evidence = m['pattern'], m['decision'], m['comment']
        else:
            pattern = visual[key]['pattern']
            status = 'unresolved' if pattern in ('WEAK','PEAK','PEAK_TROUGH') else 'variable'
            evidence = (f"{FOLD_NOTES[pattern]}. Minimum {float(r['fold_min_ppm']):.0f} ppm "
                        f"at phase {float(r['min_phase']):+.3f}. "
                        f"{r['n_snr3']}/{r['n_fits']} local fits have S/N >= 3.")
        rows.append(dict(fold_index=i+1, page=1+i//40, disposition=status, pattern=pattern,
                         evidence=evidence, origin='prior' if key in manual else 'fold inspection', **r))
    return rows


def track(key, v):
    # Endpoints of a visually traced compact residual. Never classify from a slope alone.
    a,b = int(v['frame_a']), int(v['frame_b'])
    if v['pattern']=='MOVE_EXT':
        images,_,_ = extended(key)
        source = ' in extended.pdf'
    else:
        with np.load(FRAMES/(key+'.npz')) as z:
            images = z['frames']
        source = ''
    frames = images[[a-1,b-1]]
    assert 1 <= a < b <= len(images) and np.nanmin(np.nanmax(frames,axis=(1,2))) > 0
    y,x = np.unravel_index(np.nanargmax(frames.reshape(2,-1),axis=1),(9,9))
    delta = np.hypot(x[1]-x[0], y[1]-y[0])
    assert delta >= 4
    return (f"A compact bright residual crosses the stamp. Peak pixel moves from "
            f"({x[0]},{y[0]}) to ({x[1]},{y[1]}) in frames {a} to {b}{source} ({delta:.1f} px).")


def classify(r, old, v, periods, manual):
    key = r['event_id']
    pat = v.get('pattern')
    def n(col):
        return float(r.get(col) or 'nan')

    pos, total = int(r['controls_pos']), int(r['controls_n'])
    common = f"{pos}/{total} same-camera controls have local S/N > 3 at this time and width."
    ap, sky, amp = n('aperture_ppm'), n('fixed_sky_ppm'), n('prepared_ppm')
    valid = r['image_status'] == 'strict'
    aperture = (f"Aperture fits give {ap:.0f} and {sky:.0f} ppm versus {amp:.0f} ppm prepared."
                if valid else "No reliable aperture normalization.")
    offset = (f"The brightest fitted pixel is {n('max_dist_pix'):.2f} px from the target. "
              f"The aperture contains {100*n('positive_fraction'):.1f}% of positive difference flux.")
    if pat in ('MOVE','MOVE_EXT'):
        assert not old or old['pattern']=='MOVE' or (pat=='MOVE_EXT' and old['decision']=='low')
        evidence = track(key, v)
        if max(ap, sky) < .25*amp:
            evidence += ' ' + aperture
        source = 'image sequence' if not old else 'prior + image sequence'
        return 'FP', 'MOVE', evidence, 'extended sequence' if pat=='MOVE_EXT' else source
    if old and old['decision']=='FP':
        p = old['pattern']
        if p == 'COMMON':
            note = common + f" Median fit {n('median_ppm'):.0f} ppm."
        elif p == 'OFF':
            note = old['comment']+' '+offset
        elif p in ('SKY','SHIFT'):
            note = old['comment'].split('. ')[0].rstrip('.')+'. '+aperture
        else:
            raise ValueError(key)
        return 'FP', p, note, 'prior + diagnostics'
    if pat == 'REPEAT':
        pk = r['source_id']+'_periodic'
        p = periods[pk]
        dt = (n('discovery_btjd')-float(p['discovery_btjd']))*24
        period = float(p['detected_days'])
        hours = (dt+12*period)%(24*period)-12*period
        assert abs(hours) <= float(p['hours'])/2
        note = (f"Peak occurs {hours:+.2f} h from the {period:.5f} d template center "
                f"(width {float(p['hours']):.2f} h).")
        if manual.get(pk,{}).get('pattern') == 'heartbeat candidate':
            note += ' Possible heartbeat variability.'
        if abs(n('background_snr')) > 7:
            note += f" Background S/N {n('background_snr'):+.1f}."
        return 'variable', 'VAR', note, 'overlapping periodic peak'
    if old:
        return old['decision'], old['pattern'], old['comment'], 'prior'
    if r['image_status']=='unavailable':
        return 'unresolved', 'OPEN', r['pixel_error']+'. No image classification.', 'unavailable'
    if pat in ('OPEN','SKY_CHECK'):
        note = ('A negative residual at the upper edge complicates sky estimation.' if pat=='SKY_CHECK'
                else 'Positive residual near the target without a clear track.')
        return ('unresolved','OPEN',f"{note} {aperture} Other cycles S/N {n('other_cycles_snr'):.1f}.",
                'extended sequence')

    # Ancillary tests for the broader trigger list. Uncorroborated flags stay provisional.
    suppressed = valid and amp > 0 and max(ap,sky) < .25*amp
    opposite = valid and n('core_high')>5 and n('core_low')< -5
    displaced = (valid and n('max_dist_pix')>2 and n('positive_fraction')<.20
                 and n('stamp_high')>6)
    aux = [('background','background_snr'),('x centroid','cx_snr'),('y centroid','cy_snr')]
    aux = [f"{name} S/N {n(k):+.1f}" for name,k in aux if abs(n(k))>7]
    pair = f"Opposite aperture pixel residuals have S/N {n('core_high'):+.1f} and {n('core_low'):+.1f}."
    extra = aperture if suppressed else ', '.join(aux)+'.' if aux else pair if opposite else ''
    if total>=12 and pos>=.5*total and extra:
        return 'FP','COMMON',common+' '+extra,'controls + diagnostics'
    if pat == 'SKY':
        note = 'Extended structure changes across the image. '
        if suppressed or (aux and displaced):
            return 'FP',pat,note+extra,'image sequence + diagnostics'
        return 'likely_FP',pat,note+aperture,'image sequence'
    if pat == 'OFF' and displaced:
        return ('FP' if suppressed or aux else 'likely_FP', pat, (offset+' '+extra).strip(),
                'image sequence + diagnostics')
    if pat == 'SHIFT' and opposite:
        return ('FP' if suppressed or aux else 'likely_FP', pat, pair+' '+(extra if suppressed or aux else aperture),
                'image sequence + diagnostics')
    if total>=10 and pos>=.35*total:
        return 'likely_FP','COMMON',common,'diagnostic flag'
    if opposite and (suppressed or aux):
        return 'likely_FP','SHIFT',pair+' '+extra,'diagnostic flag'
    if displaced:
        return 'likely_FP','OFF',(offset+' '+extra).strip(),'diagnostic flag'
    if suppressed:
        return 'likely_FP','REDUCTION',aperture,'diagnostic flag'
    if pat == 'SHIFT':
        return 'likely_FP',pat,'Adjacent bright and dark residuals change with time. '+aperture,'image sequence'
    if pat == 'OFF' and n('max_dist_pix')>2:
        return 'likely_FP',pat,offset,'image sequence'
    if n('dip_ppm')>max(3000,2*abs(amp)):
        return 'unresolved','DIP',f"A nearby {n('dip_ppm'):.0f} ppm dip may bias the local baseline.",'diagnostic flag'
    if not valid:
        return 'unresolved','OPEN',aperture,'unavailable'
    gate = 'Pulse shape screen failed.' if r['shape_pass']!='True' else 'Native pulse fit failed.'
    assert r['native_pass']!='True'
    return 'unresolved','OPEN',gate+' No specific cause established.','screen'

def singles(events,manual,visual):
    stamps = indexed(read(BASE/'stamps.csv'))
    controls = indexed(read(BASE/'controls.csv'))
    assert stamps.keys()==controls.keys()=={k for k,r in events.items() if r['kind']=='single'}
    rows=[]
    keep = ('native_pass shape_pass rv_priority repeat image_status camera ccd product flux_column '
            'native_min fitted_btjd fitted_hours samples native_ppm native_sap_ppm formal_snr '
            'side_rms core_rms_ratio alt_gain prepared_ppm sap_ppm aperture_ppm fixed_sky_ppm '
            'offset_pix positive_fraction max_dist_pix core_high core_low stamp_high stamp_low '
            'cx_snr cy_snr background_snr controls_pos controls_n median_ppm lc_uri cutout_url').split()
    for i,key in enumerate(sorted(stamps),1):
        r = {**events[key],**stamps[key],**controls[key]}
        assert (events[key]['tic_id'], events[key]['sector'])==(r['tic_id'],r['sector'])
        v = visual.get(key,{})
        status, pattern, evidence, origin = classify(r,manual.get(key),v,events,manual)
        rows.append(dict(review_id=f'S4-{i:04}',selection=4,tic_id=r['tic_id'],
                         gaia_dr4_source_id=r['source_id'],sector=r['sector'],
                         center_btjd=round(float(r['discovery_btjd']),8),
                         duration_days=round(float(r['hours'])/24,8),
                         disposition=status,pattern=pattern,evidence=evidence,origin=origin,
                         atlas='',page='',slot='',event_id=key,
                         prior_disposition=manual.get(key,{}).get('decision',''),
                         **{f:r.get(f,'') for f in keep}))
    return sorted(rows,key=lambda r:(r['native_pass']!='True',r['pattern'],float(r['center_btjd']),r['tic_id']))


def main():
    CAT.mkdir(exist_ok=True)
    records = indexed(inputs())
    manual = indexed(read(INPUT/'followup/manual.csv'))
    visual = indexed(read(VISUAL))
    assert manual.keys() <= records.keys() and visual.keys() <= records.keys()
    periodic_rows = periodic(manual, visual)
    assert {r['event_id'] for r in periodic_rows} == {
        k for k,r in records.items() if r['kind']=='periodic' and r['repeat']==r['rv_priority']=='True'}
    rows = singles(records,manual,visual)
    fps = [r for r in rows if r['disposition']=='FP']
    rest = [r for r in rows if r['native_pass']=='True' and r['disposition']!='FP']
    for doc, group in [('false_positives.pdf',fps),('remaining.pdf',rest)]:
        for i,r in enumerate(group):
            assert r['evidence'] and (r['disposition']!='FP' or
                                      (r['pattern']!='OPEN' and r['image_status']!='unavailable'))
            r.update(atlas=doc,page=1+i//PER_PAGE,slot=1+i%PER_PAGE)
    write_table(CAT/'singles.csv',rows)
    write_table(CAT/'false_positives.csv',fps)
    write_table(CAT/'periodic.csv',periodic_rows)
    for group in (rows,[r for r in rows if r['native_pass']=='True'],periodic_rows):
        print(len(group), Counter(r['disposition'] for r in group),
              Counter(r['pattern'] for r in group if r['disposition']=='FP'))
    print('Evidence',Counter(r['origin'] for r in fps))


if __name__=='__main__':
    main()
