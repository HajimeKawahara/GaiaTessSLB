"""Check fixed positive clocks on the shoulders of deep eclipses.

Three targeted follow-ups to the individual dip masks. Derive linear
eclipse times from the negative light curve. Keep all positive-clock
centers and widths unchanged. Report unsuccessful visits separately.
"""
import argparse
from collections import defaultdict, Counter
import gzip
import json
from unittest.mock import patch

import numpy as np

from scripts.search.selection3_review import clean
from scripts.search.selection5_periodic import summary
from . import CAT, OUT, dump, sha
from . import deep_eclipses as dips, dip_masks, repeat_images
from .catalog import write
from .epoch_checks import pin
from .extension_eclipses import light_curves
from .roster import BATCHES, records

# Epoch, period, depth threshold, half-span and outer baseline from
# inspecting the dimmings. Mask radii and baseline half-lengths are days.
CASES = {
    '198382838': ([(980.105, 94.145, .08, .345, .93), (1027.57, 94.145, .06, .285, .90)],
                  (.26, .30, .34), (.90, 1.25, 1.55)),
    '55451543': ([(1330.249, 12.783615, .09, .13, .55), (1334.68, 12.78413, .021, .115, .55)],
                 (.105, .130, .155), (.45, .65, .85)),
    '417641980': ([(1030.494, 141.5728, .11, .445, 1.8)], (.31, .365, .41), (1.20, 1.6, 2.0)),
}


def test(r, flux, has_sap, clocks, radii, halves, pins):
    key, sid = r['event_id'], r['source_id']
    path = OUT/'repeat_images/fits'/(key+'.json.gz')
    pin(pins, path)
    archive = json.loads(gzip.decompress(path.read_bytes()))
    assert archive['summary']['event_id'] == key
    c, p, w = (float(r[k]) for k in ['center_btjd','period_days','fit_duration_days'])
    sectors = defaultdict(list)
    for v in archive['visits']:
        assert v['event_id']==key and v['source_id']==sid
        assert abs(c+int(v['cycle'])*p-float(v['center_btjd'])) < 1.e-6
        sectors[int(v['sector'])].append(v)
    rows, visit_status = [], []
    for s, visits in sectors.items():
        a = None
        for v in visits:
            visit_status.append(dict(event_id=key,source_id=sid,tic_id=r['tic_id'],sector=s,
                                    cycle=v['cycle'],prf_status=v['status'],aperture=has_sap[s]))
            if v['status']!='measured':
                continue
            if a is None:
                a = dip_masks.image(sid,s,r,c,p,w,archive,pins)
                saved = archive['details'][str(s)]['controls']
                ctrl = {k:np.array(z) for k,z in saved.items()}
            before, _ = repeat_images.one(a,v,ctrl,w,min(.39*p,max(.75,2.5*w)))
            assert np.isclose(before['pc4_ppm'],v['pc4_ppm'],atol=.001,rtol=1.e-6)
            for half in halves:
                for radius in radii:
                    nominal = (half==halves[1] and radius==radii[1])
                    args = (v,flux[s],a,clocks,ctrl['time'],radius,half)
                    if has_sap[s]:
                        data = dips.measure(*args,False)
                    else:
                        with patch.object(dips,'CHANNELS',('survey',)):
                            data = dips.measure(*args,False)
                    data += dips.measure(*args,True)
                    for q in data:
                        rows.append(dict(q,nominal=nominal))
    assert len(visit_status)==archive['summary']['wanted']
    return rows, visit_status


def run(smoke):
    dest = OUT/('smoke/dip_ephemeris' if smoke else 'dip_ephemeris')
    dest.mkdir(exist_ok=True,parents=True)
    root = dest if smoke else CAT
    pins, files = {}, {}
    pin(pins, CAT/'repeated.csv')
    events = list(records(CAT/'repeated.csv'))
    times, rows, visits, results = [], [], [], []
    for tic,(starts,radii,halves) in CASES.items():
        selected = [r for r in events if r['tic_id']==tic]
        assert selected and all(r['negative_flag']=='True' for r in selected)
        assert len(set(r['source_id'] for r in selected))==1
        star = selected[0]
        data, has_sap = light_curves(star,BATCHES[star['sample']],pins)
        timing = data if all(has_sap.values()) else {s:dict(v,sap=v['flux']) for s,v in data.items()}
        clocks = []
        for label, ephemeris in zip(['primary','secondary'],starts):
            meta = dict(tic_id=tic,source_id=star['source_id'],series='sap' if timing is data else 'survey')
            points = dips.clock(meta,timing,label,ephemeris)
            period = points[0]['period_days']
            clocks.append((points[0]['t0_btjd'],period))
            times.extend(points)
            print(tic,label,len(points),sum(q['full'] for q in points),period,flush=True)
        for r in selected:
            trials, status = test(r,data,has_sap,clocks,radii,halves,pins)
            visits.extend(status)
            rows.extend(trials)
            by_model = defaultdict(list)
            for q in trials:
                by_model[q['mask'],q['half'],q['estimator']].append(q)
            for (_,_,name), group in by_model.items():
                report = summary([q for q in group if q['usable']])
                meta = {k:group[0][k] for k in ['tic_id','source_id','event_id','mask','half','estimator','nominal']}
                results.append(dict(meta,attempted=len(group),**report))
                if meta['nominal']:
                    print(r['event_id'],name,report['n'],report.get('snr'),report.get('other_snr'),flush=True)
    assert len({(q['event_id'],q['cycle']) for q in visits})==len(visits)
    assert len({(q['event_id'],q['cycle'],q['mask'],q['half'],q['estimator']) for q in rows})==len(rows)
    for name, data in [('eclipse_times.csv',times), ('eclipse_contrasts.csv',results),
                       ('eclipse_visits.csv',visits), ('eclipse_contrasts_visits.csv.gz',rows)]:
        write(root/name, clean(data))
        files[name] = sha(root/name)
    stats = dict(stars=len(CASES), eclipses=len(times), full=sum(q['full'] for q in times),
                 clocks=len(set(q['event_id'] for q in visits)),visits=len(visits),
                 status=Counter(q['prf_status'] for q in visits),tests=len(results),trials=len(rows))
    dump(dest/'checks.json',dict(inputs=pins,files=files,summary=stats))
    print(stats,flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
