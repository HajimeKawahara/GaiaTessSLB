"""Refine sampled Gaia compatibility for selected single-event diagnostics.

This is a conditional feasibility check, not an absolute physical exclusion or
an injection-calibrated search completeness measurement. The point-lens mode
omits occultation and imposes no companion-mass cut for this conservative check.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path
import numpy as np
from scripts.common.archive import ROOT
from scripts.common.pulse_search import write_csv
from scripts.search.expand_compact import read, dump, sample_orbit

BATCH = ROOT/'results/compact_remaining_20261210'
OUT = BATCH/'followup007'
PARAMS = {}
EVENTS = {}


def check(sid):
    z, valid = sample_orbit(PARAMS[sid], 'NS_BH', n=65536)
    good = z['detached'] & (z['impact'] < 1) & (z['amplitude'] > 0)
    rows = []
    for e in EVENTS[sid]:
        center, width = float(e['center_btjd']), float(e['duration_days'])
        delta = abs((center-z['t0']+z['period']/2) % z['period']-z['period']/2)
        contact = good & (delta < (width+z['duration'])/2+.02)
        joint = contact & (float(e['amplitude_ppm'])-3*float(e['error_ppm']) < 2e6*z['amplitude'])
        joint &= (width > .25*z['duration']) & (width < 4*z['duration'])
        rows.append(dict(event_id=e['event_id'], source_id=sid, tic_id=e['tic_id'],
            sector=e['sector'], valid_draw_fraction=valid, geometric_draws=int(good.sum()),
            timing_draws=int(contact.sum()), joint_draws=int(joint.sum()),
            minimum_offset_days=float(delta[good].min()) if good.any() else None,
            timing_amplitude_ppm_q50_q995_max=json.dumps((1e6*np.quantile(z['amplitude'][contact],[.5,.995,1])).tolist()) if contact.any() else '[]',
            joint_mass_msun_q025_q50_q975=json.dumps(np.quantile(z['m2'][joint],[.025,.5,.975]).tolist()) if joint.any() else '[]'))
    return rows


def main():
    parent = {r['source_id']:r for r in read(BATCH/'targets.csv')}
    events = {r['event_id']:r for r in read(OUT/'single_sensitivity_input.csv')}
    for r in read(OUT/'extended/pixel_events.csv'):
        if 'periodic007' not in r['event_id']:events.setdefault(r['event_id'],r)
    for r in events.values():EVENTS.setdefault(r['source_id'],[]).append(r)
    path = ROOT/'results/compact_extension_20261207/gaia_parameters.csv'
    for r in read(path):
        p = parent.get(r['source_id'])
        if p and r['source_id'] in EVENTS and (r['catalogue'],r['solution_type']) == (p['catalogue'],p['solution_type']):
            PARAMS[r['source_id']] = r
    assert set(PARAMS) == set(EVENTS)
    dump(OUT/'event_gaia_parameters.json',PARAMS)
    rows=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(check,sid):sid for sid in EVENTS}
        for future in as_completed(futures):rows.extend(future.result())
    rows.sort(key=lambda r:r['event_id'])
    write_csv(OUT/'single_gaia_refined.csv',rows)
    paths=[Path(__file__),ROOT/'scripts/search/expand_compact.py',path,BATCH/'targets.csv',
           OUT/'single_sensitivity_input.csv',OUT/'extended/pixel_events.csv',OUT/'event_gaia_parameters.json',OUT/'single_gaia_refined.csv']
    dump(OUT/'single_gaia_manifest.json',dict(draws_per_source=65536,targets=len(EVENTS),events=len(rows),
        compatibility='Detached, transiting, positive point-lens amplitude at any sampled mass; conjunction overlap within half the summed durations plus 0.02 day; A-3 formal sigma below twice the uniform-source amplitude; observed duration between 0.25 and 4 times the sampled duration.',
        limitations='Finite Gaussian catalogue sampling is not a hard physical veto. Amplitude and duration approximations are diagnostic; formal event errors omit search trials. No injection-calibrated completeness is claimed.',
        sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
    print('REFINED ORBITS',len(EVENTS),'targets',len(rows),'events',sum(r['joint_draws']>0 for r in rows),'with sampled joint compatibility',flush=True)


if __name__=='__main__':main()
