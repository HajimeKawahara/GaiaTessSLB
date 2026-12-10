"""Uniform triage of all frozen parent triggers, without automatic candidate rejection.

Reuse the detector's local fit and retain both original-hypothesis and
mass-unrestricted geometric timing diagnostics. Small Monte Carlo counts,
formal errors and priority cuts cannot establish physical exclusion.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
from scripts.common.archive import ROOT
from scripts.common.pulse_search import PROCESSED, fit_pulse, write_csv
from scripts.search.expand_compact import SAMPLES, read, dump

BATCH = ROOT/'results/compact_remaining_20261210'
OUT = BATCH/'screen007'
PARENTS = {}
SECTORS = {}
RESULTS = {}


def timing(z, center, width):
    delta = np.abs((center-z['t0']+z['period']/2) % z['period']-z['period']/2)
    masks = {'original': z['usable'],
             'any_mass': z['detached'] & (z['impact'] < 1) & (z['amplitude'] > 0)}
    result = {}
    for label, good in masks.items():
        result[label+'_draws'] = int(good.sum())
        if not good.any():
            result[label+'_overlap'] = None
            continue
        result[label+'_overlap'] = float(np.mean(delta[good] < max(.02, width)))
        # Generous timing contact window using each sampled transit duration.
        contact = max(.02, width)/2 + np.maximum(.02, z['duration'][good])/2
        result[label+'_contact_fraction'] = float(np.mean(delta[good] < contact))
        result[label+'_nearest_offset_days'] = float(delta[good].min())
        result[label+'_amplitude_ppm_q005_q50_q995'] = (1e6*np.quantile(z['amplitude'][good],[.005,.5,.995])).tolist()
        result[label+'_duration_days_q005_q50_q995'] = np.quantile(z['duration'][good],[.005,.5,.995]).tolist()
    return result


def summarize(events):
    if not events:
        return dict(local_fits=0, local_unique_cycles=0, positive_local_fits=0,
                    local_mean_ppm=None, local_error_ppm=None, local_formal_snr=None,
                    constant_amplitude_chi2_per_dof=None)
    a=np.array([e['amplitude_ppm'] for e in events]);e=np.array([x['error_ppm'] for x in events]);w=e**-2
    mean=float(np.sum(w*a)/np.sum(w));error=float(np.sum(w)**-.5)
    return dict(local_fits=len(events),local_unique_cycles=len({e['cycle'] for e in events}),
        positive_local_fits=int(np.sum(a>0)),local_mean_ppm=mean,local_error_ppm=error,
        local_formal_snr=mean/error,
        constant_amplitude_chi2_per_dof=float(np.sum(((a-mean)/e)**2)/max(1,len(a)-1)))


def target(sid):
    p=PARENTS[sid];r=RESULTS[sid]
    with np.load(SAMPLES/(p['orbit_key']+'.npz')) as f: z=dict(f)
    common=dict(source_id=sid,tic_id=r['match']['tic_id'],hypothesis=p['lens_hypothesis'],
        expected_amplitude_ppm=float(p['pulse_ppm']),expected_duration_days=float(p['duration_days']),
        gaia_period_days=float(p['period_days']),target_search_complete=r['complete'])
    periodic=r.get('periodic_result')
    periodic=periodic if periodic and periodic['formal_depth_snr']>=6 else None
    events=[];fits=[]
    for path in SECTORS[sid]:
        sector=json.loads(path.read_text())
        if not sector.get('complete'): continue
        meta=sector['sector']
        for event in sector['events']:
            if event['score']<6: continue
            c,d=event['center_btjd'],event['duration_days']
            item={**event,**common,**timing(z,c,d),'provenance':meta['provenance'],
                'search_bin_days':meta['search_bin_days'],'event_id':f"{event['label']}_t{c:.6f}_d{d:.6f}"}
            item['previous_priority']=(item['original_overlap']>.01 and
                .4<d/common['expected_duration_days']<2.2 and
                item['amplitude_ppm']/common['expected_amplitude_ppm']<8)
            events.append(item)
        if periodic:
            c,d,period=[periodic[k] for k in ['center_btjd','duration_days','period_days']]
            with np.load(PROCESSED/(meta['label']+'.npz')) as f: t,y=f['time'],f['flux']
            for cycle in range(int(np.floor((t.min()-c)/period)),int(np.ceil((t.max()-c)/period))+1):
                fit=fit_pulse(t,y,c+cycle*period,d,bin_days=meta['search_bin_days'])
                if fit is not None:
                    fits.append(dict(sector=meta['sector'],cycle=cycle,**{k:v for k,v in fit.items() if k not in ['baseline','half_window']}))
    if periodic:
        periodic={**periodic,**common,**timing(z,periodic['center_btjd'],periodic['duration_days']),**summarize(fits)}
        periodic['repeat_priority']=(periodic['local_unique_cycles']>=3 and periodic['local_formal_snr']>=4 and
            periodic['positive_local_fits']>=.8*periodic['local_fits'] and
            periodic['constant_amplitude_chi2_per_dof']<3 and
            periodic['local_mean_ppm']<5*common['expected_amplitude_ppm'])
    result=dict(source_id=sid,periodic=periodic,singles=events,local_cycle_fits=fits)
    dump(OUT/'targets'/f'{sid}.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=8);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);(OUT/'targets').mkdir(exist_ok=True)
    PARENTS.update({r['source_id']:r for r in read(BATCH/'targets.csv')})
    RESULTS.update({r['source_id']:r for r in json.loads((BATCH/'run_results.json').read_text())})
    sectors=defaultdict(list)
    for path in (BATCH/'sectors').glob('*.json'): sectors[path.name.split('_')[0]].append(path)
    SECTORS.update(sectors)
    wanted=[sid for sid,r in RESULTS.items() if r['positive_single_triggers'] or
        (r.get('periodic_result') and r['periodic_result']['formal_depth_snr']>=6)]
    source_paths=[Path(__file__),ROOT/'scripts/common/pulse_search.py',ROOT/'scripts/search/expand_compact.py',BATCH/'targets.csv',BATCH/'run_results.json']
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    manifest=OUT/'manifest.json'
    if manifest.exists(): assert json.loads(manifest.read_text())['input_sha256']==hashes
    else: dump(manifest,dict(started_utc=datetime.now(timezone.utc).isoformat(),input_sha256=hashes,
        scope='Uniform diagnostic triage only. Priority cuts are not validated physical rejection rules or a completeness estimate.'))
    done=[];todo=[]
    for sid in wanted:
        path=OUT/'targets'/f'{sid}.json'
        if path.exists(): done.append(json.loads(path.read_text()))
        else: todo.append(sid)
    print('TARGETS',len(wanted),'CACHED',len(done),'TO COMPUTE',len(todo),flush=True)
    errors=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        futures={pool.submit(target,sid):sid for sid in todo}
        for future in as_completed(futures):
            try: done.append(future.result())
            except Exception as exc: errors.append(dict(source_id=futures[future],error=repr(exc)))
            if len(done)%100==0: print('PROGRESS',len(done),'/',len(wanted),flush=True)
    periodic=sorted([r['periodic'] for r in done if r['periodic']],key=lambda r:int(r['source_id']))
    singles=sorted([e for r in done for e in r['singles']],key=lambda r:(int(r['source_id']),int(r['sector']),r['center_btjd']))
    for rows in [periodic,singles]:
        for row in rows:
            for key,value in list(row.items()):
                if isinstance(value,list): row[key]=json.dumps(value)
    write_csv(OUT/'periodic_metrics.csv',periodic);write_csv(OUT/'single_metrics.csv',singles)
    summary=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),targets=len(wanted),processed=len(done),errors=errors,
        periodic_triggers=len(periodic),single_triggers=len(singles),single_previous_priority=sum(r['previous_priority'] for r in singles),
        periodic_repeat_priority=sum(r['repeat_priority'] for r in periodic),
        prior_manual_periodic_targets=len(read(BATCH/'periodic_vetting.csv')),prior_manual_single_events=len(read(BATCH/'vetting_decisions.csv')),
        scientific_vetting_complete=False)
    dump(OUT/'summary.json',summary);print(json.dumps(summary),flush=True)
    if not errors:
        assert len(periodic)==1711 and len(singles)==11600
        assert len({r['event_id'] for r in singles})==len(singles)


if __name__=='__main__':main()
