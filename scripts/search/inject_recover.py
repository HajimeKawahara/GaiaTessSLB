"""Sparse injection/recovery checks in existing, binned archive light curves.

Three random covered times per target, at the estimated WD pulse amplitude and
at 1000 ppm. This tests the detector after archive detrending, not end-to-end
recovery, completeness, WD probability, or occurrence rate.
"""
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import numpy as np
from scripts.common.pulse_search import RESULTS, PROCESSED, BIN, fit_pulse, template, search, write_csv


def run_target(args):
    sector,target,original=args
    sid=sector['source_id'];tic=sector['tic_id'];sec=int(sector['sector'])
    label=f'tic{tic}_s{sec:04d}'
    with np.load(PROCESSED/f'{label}.npz') as z:t=z['time'];y=z['flux']
    duration=float(np.clip(float(target['duration_days']),.12,1.2))
    rng=np.random.default_rng((int(sid)+20261206)%(2**32))
    centers=[]
    for _ in range(1000):
        c=float(rng.uniform(t.min()+2.,t.max()-2.))
        if all(abs(c-x)>2*duration for x in centers) and fit_pulse(t,y,c,duration):centers.append(c)
        if len(centers)==3:break
    rows=[]
    for j,c in enumerate(centers):
        tolerance=max(2*BIN,duration/2)
        old_score=max([float(e['score']) for e in original if e['label']==label and abs(float(e['center_btjd'])-c)<tolerance],default=0.)
        for name,amplitude in [('wd_estimate',float(target['pulse_ppm'])),('1000ppm',1000.)]:
            injected=y+amplitude*1e-6*template(t,c,duration)
            events,_=search(t,injected)
            close=[e for e in events if e['sign']==1 and abs(e['center_btjd']-c)<tolerance]
            match=max(close,key=lambda e:e['score']) if close else None
            score=match['score'] if match else 0.
            rows.append({'source_id':sid,'tic_id':tic,'sector':sec,'trial':j,
                         'injection_kind':name,'injection_time_btjd':c,'duration_days':duration,
                         'injected_ppm':amplitude,'recovered_score':score,'baseline_score':old_score,
                         'recovered':int(score>=6),'preexisting_trigger':int(old_score>=6),
                         'recovered_center_btjd':match['center_btjd'] if match else '',
                         'recovered_amplitude_ppm':match['amplitude_ppm'] if match else ''})
    return rows


def main():
    sectors=list(csv.DictReader((RESULTS/'searched_sectors.csv').open()))
    targets={r['source_id']:r for r in csv.DictReader((RESULTS/'tess_matches.csv').open())}
    original=list(csv.DictReader((RESULTS/'pulse_events.csv').open()))
    best={}
    for s in sectors:
        if s['source_id'] not in best or float(s['actual_window_fraction'])>float(best[s['source_id']]['actual_window_fraction']):best[s['source_id']]=s
    rows=[];errors=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(run_target,(sector,targets[sid],original)):sid for sid,sector in best.items()}
        for future in as_completed(jobs):
            try:
                result=future.result();rows.extend(result)
                print('Injection check',jobs[future],sum(r['recovered'] for r in result),'/',len(result),flush=True)
            except Exception as exc:errors.append({'source_id':jobs[future],'error':str(exc)})
            write_csv(RESULTS/'injection_recovery.csv',rows)
    (RESULTS/'injection_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    print('Finished',len(rows),'injections;',len(errors),'errors',flush=True)

if __name__=='__main__':main()
