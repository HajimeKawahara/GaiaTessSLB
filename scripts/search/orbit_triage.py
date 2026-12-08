"""Conservative timing veto conditional on the sampled Gaia orbit model.

This does not classify the physical origin of a transient or exclude a separate
binary component. Finite Gaussian covariance draws do not cover every tail.
"""
import argparse, csv, json
import numpy as np
from scripts.common.archive import ROOT
from scripts.search.finish_sample import OUT
from scripts.common.pulse_search import write_csv


def main():
    parser=argparse.ArgumentParser();parser.add_argument('round',type=int);args=parser.parse_args()
    path=OUT/'vetting_decisions.csv';ledger={r['event_id']:r for r in csv.DictReader(path.open())} if path.exists() else {}
    events=list(csv.DictReader((OUT/f'review_round{args.round}.csv').open()));samples={};diagnostics=[]
    for e in events:
        if e['event_id'] in ledger:continue
        sid=e['source_id']
        if sid not in samples:
            with np.load(ROOT/'data/orbit_samples'/(sid+'.npz')) as z:samples[sid]=dict(z)
        z=samples[sid];valid=np.isfinite(z['period'])&np.isfinite(z['t0'])&(z['period']>0)
        if valid.sum()<1000 or z['usable'].sum()<1000:continue
        p=z['period'][valid];distance=abs((float(e['center_btjd'])-z['t0'][valid]+p/2)%p-p/2)
        duration=np.nan_to_num(z['duration'][valid],nan=float(e['expected_duration_days']),posinf=1e6)
        margin=np.maximum(3.,5*(float(e['duration_days'])+np.maximum(0,duration)))
        excess=float(np.min(distance-margin))
        diagnostic=dict(event_id=e['event_id'],source_id=sid,draws_checked=int(valid.sum()),usable_geometry_draws=int(z['usable'].sum()),minimum_phase_distance_days=float(distance.min()),minimum_distance_beyond_safety_margin_days=excess,rule='Every finite phase draw exceeds max(3 days, 5*(event duration + draw duration)); at least 1000 usable geometry draws.',conditional_timing_rejection=excess>0)
        diagnostics.append(diagnostic)
        if excess<=0:continue
        e.update(review_round=args.round,vetting='rejected',vetting_category='orbital timing outside sampled support',
            reason=f"No finite Gaia orbit draw places conjunction within the conservative timing margin; minimum distance {distance.min():.3f} d. Conditional rejection for the selected Gaia orbit; transient origin unclassified. Light curve not manually reviewed by this timing-only decision.",
            vetting_scope='Selected Gaia orbit under its sampled Gaussian covariance model; no claim about other components or unsampled tails.',
            timing_diagnostic=f'orbit_triage_round{args.round}.csv',lightcurve_diagnostic=f'plots/review_round{args.round}_{int(e["review_index"])//5+1:03d}.png',manual_lightcurve_review=False)
        ledger[e['event_id']]=e
    write_csv(OUT/f'orbit_triage_round{args.round}.csv',diagnostics);write_csv(path,list(ledger.values()))
    print('Timing vetoes:',sum(d['conditional_timing_rejection'] for d in diagnostics),'Remaining review events:',sum(e['event_id'] not in ledger for e in events))

if __name__=='__main__':main()
