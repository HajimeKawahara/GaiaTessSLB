"""Compare repeated triggers to a single SB1 ephemeris spanning the observed cycles."""
import json
import numpy as np

from scripts.search.selection4_parent import OUT, SAMPLES, read
from scripts.search.selection3_review import write_table, clean


def joint(event):
    sid = event['source_id']
    summary = json.loads((OUT/'screen/targets'/(sid+'.json')).read_text())
    rows = next(r['fits'] for r in summary['repeated_local_fits'] if r['event_id']==event['event_id'])
    raw = [r for r in rows if r['series']=='raw']
    t = np.array([r['center_btjd'] for r in raw])
    width = float(event['hours'])/24
    amp = float(event['local_ppm'])
    a = np.array([r['amplitude_ppm'] for r in raw])
    iv = np.array([r['error_ppm'] for r in raw])**-2
    if len(raw) < 2:
        return
    fitted = np.average(a, weights=iv)
    err = float(iv.sum()**-.5)
    with np.load(SAMPLES/(sid+'.npz')) as z:
        p = z['period']
        t0 = z['t0']
        # Each draw must cover both ends and the intermediate observed epochs.
        delta = np.zeros(len(p))
        for time in t:
            delta = np.maximum(delta, abs((time-t0+p/2)%p-p/2))
        d = np.maximum(.02, z['duration'])
        all_rv = delta < .5*(max(.02,width)+np.maximum(.02,z['duration_central']))
        overlap = delta < .5*(max(.02,width)+d)
        geom = (z['impact'] < 1) & z['detached']
        compact = z['usable']
        point = z['amplitude_point']*1e6
        hi = float(np.quantile(point[geom],.995)) if geom.any() else None
        # A permissive diagnostic for a dark point source. The height can be
        # diluted. Do not require a positive WD draw or reject a sparse sample.
        plausible = geom & overlap & (d>width/2.2) & (d<width/.4) & (1.5*point>fitted-2*err)
        return clean(dict(tic_id=event['tic_id'], source_id=sid, event_id=event['event_id'],
            period_days=float(event['period_days']), kind=event['kind'], cycles=len(raw),
            sectors=len({r['sector'] for r in raw}), span_days=np.ptp(t),
            width_hours=width*24, local_ppm=amp, mean_ppm=fitted, error_ppm=err, formal_snr=fitted/err,
            other_snr=float(event['other_cycles_snr']), point_ppm_995=hi, rv_total=len(p),
            rv_joint=int(all_rv.sum()), geometry=int(geom.sum()), geometry_joint=int((geom & overlap).sum()),
            point_joint_scale=int(plausible.sum()), compact=int(compact.sum()),
            compact_joint=int((compact & overlap).sum()), repeat=event['repeat']=='True'))


def main():
    events = read(OUT/'checks/priority_checks.csv')
    supplement = OUT/'checks/supplement.csv'
    if supplement.exists():
        events.extend(read(supplement))
    rows = []
    for e in events:
        if e['rv_priority']!='True' or not e.get('other_cycles_snr'):
            continue
        if e['repeat']=='True' or float(e['other_cycles_snr'])>=3:
            v = joint(e)
            if v:
                rows.append(v)
    rows.sort(key=lambda r:(not r['repeat'], -r['point_joint_scale'], -r['other_snr']))
    write_table(OUT/'checks/coherence.csv', rows)
    print(len(rows), 'joint tests,', sum(r['point_joint_scale']>0 for r in rows), 'with a matched draw')


if __name__ == '__main__':
    main()
