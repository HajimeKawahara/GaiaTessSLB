"""Check a ranked Selection 4 event at every measured epoch and at control times."""
import argparse
import csv
import json
import numpy as np

from scripts.search.selection4_parent import ROOT, OUT, read, dump
from scripts.search.selection3_review import clean
from scripts.search.selection12_single_metrics import camera, series
from scripts.common.pulse_search import fit_pulse
from scripts.search.selection4_orbits import sample


def per_cycle(row, fit, comparison):
    sid = row['source_id']
    sector, t, w = fit['sector'], fit['center_btjd'], fit['duration_days']
    m = json.loads((OUT/'sectors'/f'{sid}_s{sector:04d}.json').read_text())['sector']
    data = series(m['label'])
    cam, ccd = camera(ROOT/m['path'])
    info = dict(sector=sector, camera=cam, ccd=ccd, center_btjd=t, width_days=w, product=m['provenance'])
    for name in ['flux', 'sap', 'background', 'cx', 'cy']:
        if name not in data:
            continue
        # Compare to sliding windows with the same width and sampling on the same star.
        def evaluate(center):
            return fit_pulse(data['time'], data[name], center, w, bin_days=m['search_bin_days'])
        f = evaluate(t)
        if not f:
            continue
        info[name+'_snr'] = f['local_snr']
        if name in ('flux', 'sap'):
            info[name+'_ppm'] = f['amplitude_ppm']
            grid = np.arange(data['time'].min(), data['time'].max(), max(w/4, m['search_bin_days']))
            others = [g['local_snr'] for x in grid if abs(x-t)>w and (g:=evaluate(x))]
            info[name+'_control_windows'] = len(others)
            info[name+'_greater_windows'] = int(np.sum(np.array(others) >= f['local_snr']))
    controls = []
    for r in comparison.get((sector, cam), []):
        if r['tic_id'] == row['tic_id']:
            continue
        z = series(r['label'])
        f = fit_pulse(z['time'], z['flux'], t, w, bin_days=float(r['search_bin_days']))
        if f:
            controls.append((int(r['ccd']), f['local_snr'], f['amplitude_ppm']))
    if controls:
        a = np.array(controls)
        for label, g in [('same_camera', a), ('same_ccd', a[a[:,0]==ccd])]:
            if len(g):
                info[label] = dict(total=len(g), median_snr=np.median(g[:,1]),
                    above_three=int(sum(g[:,1]>=3)), above_five=int(sum(g[:,1]>=5)), median_ppm=np.median(g[:,2]))
    key = f"tic{row['tic_id']}_s{sector:04d}_gaia{sid}_compact_t{t:.6f}_d{w:.6f}"
    path = OUT/'pixels'/(key+'.json')
    if path.exists():
        pix = json.loads(path.read_text())
        info['pixel_record'] = path.name
        info['aperture_ppm'] = pix['independent_aperture_amplitude_ppm']
        info['offset_pixels'] = pix['difference_offset_pixels']
    return info


def follow(row, source, comparison):
    data = json.loads((OUT/'screen/targets'/(row['source_id']+'.json')).read_text())
    fits = next(x['fits'] for x in data['repeated_local_fits'] if x['event_id']==row['event_id'])
    f = [r for r in fits if r['series']=='raw']
    cycles = [per_cycle(row, r, comparison) for r in f]
    _, z = sample(source, n=262144)
    p = z['period']
    delta = np.zeros(len(p))
    for r in f:
        delta = np.maximum(delta, abs((r['center_btjd']-z['t0']+p/2)%p-p/2))
    w = float(row['duration_days'])
    usable = z['usable']
    overlap = usable & (delta < .5*(w+z['duration']))
    centered = usable & (delta < .25*w)
    assert len(f)
    return clean(dict(tic_id=row['tic_id'], event_id=row['event_id'], cycles=cycles,
        orbit_draws=len(p), positive_transits=int(usable.sum()), joint_contact=int(overlap.sum()),
        joint_centers_within_quarter_width=int(centered.sum()),
        scope='Control windows overlap. Report their ranks only. Tested epochs are extrapolated from the trigger. Joint contact counts one draw only if it covers every tested epoch.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tic', nargs='+')
    args = parser.parse_args()
    events = read(OUT/'screen/priority.csv')
    supplement = OUT/'screen/supplement.csv'
    if supplement.exists():
        events.extend(read(supplement))
    selections = [r for r in events if r['tic_id'] in args.tic]
    assert selections
    wanted = {r['source_id'] for r in selections}
    with (OUT/'new_sources.csv').open() as f:
        sources = {r['source_id']:r for r in csv.DictReader(f) if r['source_id'] in wanted}
    comparison = {}
    for r in read(ROOT/'results/selection12_single_review_20261212/sectors.csv'):
        comparison.setdefault((int(r['sector']), int(r['camera'])), []).append(r)
    for row in selections:
        record = follow(row, sources[row['source_id']], comparison)
        dump(OUT/'followup'/(row['event_id']+'.json'), record)
        print(row['event_id'], record['positive_transits'], record['joint_contact'], flush=True)


if __name__=='__main__':
    main()
