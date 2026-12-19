"""Image checks and repeatability tests for the Selection 4 review queue."""
from datetime import datetime,timezone
import argparse
import fcntl
import json
import os
import time

import numpy as np
from scripts.search.selection4_parent import OUT, BATCH, ROOT, dump, read
os.environ['GAIA_TESS_BATCH']=BATCH
from scripts.pixels import pixel_vet
from scripts.search.selection12_single_metrics import local
from scripts.search.selection3_review import clean, write_table
from scripts.search.lc_lookalikes import metrics, passes, native, compare, close_fit

SCREEN=OUT/'screen'
CHECK=OUT/'checks'
PIX=OUT/'pixels'
pixel_vet.PIX=PIX
assert pixel_vet.OUT==OUT


def check(event):
    sid=event['source_id']
    target=pixel_vet.TARGETS[sid]
    details=json.loads((SCREEN/'targets'/(sid+'.json')).read_text())
    key=event['event_id']
    periodic=event['kind']=='periodic'
    c=details['periodic'] if periodic else next(x for x in details['singles'] if x['event_id']==key)
    fits=next(x['fits'] for x in details['repeated_local_fits'] if x['event_id']==key)
    raw=[r for r in fits if r['series']=='raw']
    rv='compact' if c['compact_draws']>=30 else 'all_orbit'
    marker=c.get('geometry_amplitude_ppm_q005_q50_q995')
    high=marker[2] if marker else None
    row=dict(event_id=key,tic_id=event['tic_id'],source_id=sid,kind=event['kind'],period_days=c['gaia_period_days'],
        detected_days=c.get('period_days'),discovery_btjd=c['center_btjd'],hours=c['duration_days']*24,
        local_ppm=(c['raw_local_fit'] or {}).get('amplitude_ppm'),predicted_ppm=c['expected_amplitude_ppm'],
        point_ppm_995=high,contact_fraction=c[rv+'_contact_fraction'],rv_basis=rv,
        nearest_days=c[rv+'_nearest_offset_days'],cycles=len(raw),known_eb=bool(target['other_types']),
        rv_priority=c['rv_timing_priority'],repeat=c['repeat_priority'])
    if raw:
        x=sorted(raw,key=lambda t:t['local_snr'],reverse=True)
        row['best_snr']=x[0]['local_snr']
        other=[v for v in x if v['cycle']!=x[0]['cycle']]
        if other:
            w=np.array([v['error_ppm']**-2 for v in other])
            a=np.array([v['amplitude_ppm'] for v in other])
            row.update(second_snr=other[0]['local_snr'],other_cycles_snr=np.sum(a*w)/np.sqrt(w.sum()),
                       other_cycles_ppm=np.average(a,weights=w))
    if not periodic:
        row.update(sector=c['sector'],**local(c))
        m=metrics(c['label'],c['center_btjd'],c['duration_days'],c['search_bin_days'])
        row['shape_pass']=passes(m)
        if row['shape_pass']:
            sec=json.loads((OUT/'sectors'/f"{sid}_s{int(c['sector']):04d}.json").read_text())['sector']
            source=dict(product=sec['provenance'],ra_deg=target['ra'],dec_deg=target['dec'])
            fit=compare(native(source,ROOT/sec['path']),c['center_btjd'],c['duration_days'])
            if fit:
                row.update(native_pass=close_fit(fit),**fit)
        try:
            rec=pixel_vet.inspect(c)
            for k in ['difference_offset_pixels','positive_difference_in_target_aperture',
                      'independent_aperture_amplitude_ppm','in_event_image_cadences']:
                row[k]=rec[k]
            with np.load(PIX/(key+'.npz')) as z:
                early=pixel_vet.centroid(z['early'],z['sigma'])
                late=pixel_vet.centroid(z['late'],z['sigma'])
                if early and late:
                    row['early_late_motion_pix']=np.linalg.norm(np.subtract(early,late))
        except Exception as exc:
            row['pixel_error']=str(exc)[:240]
    return clean(row)


def run(watch):
    CHECK.mkdir(parents=True,exist_ok=True)
    lock=(CHECK/'check.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache={}
    while True:
        status=json.loads((SCREEN/'summary.json').read_text())
        final=status['automated_diagnostics_complete']
        selected=read(SCREEN/'priority.csv')
        if len(selected)!=status['high_singles']+status['high_periodic']:
            if not watch:raise RuntimeError('Inconsistent diagnostic snapshot')
            time.sleep(20)
            continue
        results=[];errors=[]
        for event in selected:
            key=event['event_id']
            path=CHECK/(key+'.json')
            try:
                if key not in cache and path.exists():cache[key]=json.loads(path.read_text())
                if key not in cache or (final and cache[key].get('pixel_error')):
                    cache[key]=check(event)
                    dump(path,cache[key])
                results.append(cache[key])
            except Exception as exc:errors.append(dict(event_id=key,error=repr(exc)))
        write_table(CHECK/'priority_checks.csv',results)
        counts=dict(updated_utc=datetime.now(timezone.utc).isoformat(),priority_events=len(selected),
            diagnostics=len(results),pixel_errors=sum(bool(x.get('pixel_error')) for x in results),
            both_rv_repeat=sum(x['rv_priority'] and x['repeat'] for x in results),
            isolated_shape_matches=sum(bool(x.get('shape_pass')) for x in results),
            isolated_native_matches=sum(bool(x.get('native_pass')) for x in results),
            errors=errors,screen_complete=final,scope='Ranking evidence only. Review of individual cases is required.')
        dump(CHECK/'summary.json',counts)
        print(counts['updated_utc'],len(selected),len(results),len(errors),flush=True)
        if final or not watch:break
        time.sleep(900)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    run(parser.parse_args().watch)
