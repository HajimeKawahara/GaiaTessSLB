from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json,hashlib,shutil
from scripts.search.expand_compact import read,dump
from scripts.common.pulse_search import write_csv
B=Path('results/compact_remaining_20261210');F=B/'followup007';R=B/'review007';S=B/'screen007';O=B/'status007';O.mkdir(exist_ok=True)
periodic=read(S/'periodic_metrics.csv');singles=read(S/'single_metrics.csv')
pdec={r['source_id']:r for r in read(B/'periodic_vetting.csv')};sdec={r['event_id']:r for r in read(B/'vetting_decisions.csv')}
assert len(periodic)==1711 and len(singles)==11600
assert len(pdec)==109 and len(sdec)==170
assert all(r['vetting'] in ['rejected','not retained'] for r in [*pdec.values(),*sdec.values()])
def val(r,k):return float(r[k]) if r.get(k) else 0
required_periodic=set()
for r in periodic:
 n=val(r,'local_unique_cycles')
 stable=n>=3 and val(r,'local_formal_snr')>=4 and val(r,'positive_local_fits')>=.8*val(r,'local_fits') and val(r,'constant_amplitude_chi2_per_dof')<3
 few=1<=n<=2 and val(r,'local_formal_snr')>=6
 if r['repeat_priority']=='True' or (val(r,'any_mass_contact_fraction')>0 and (stable or few)):required_periodic.add(r['source_id'])
required_single={r['event_id'] for r in singles if r['previous_priority']=='True'}
sensitivity={r['event_id']:r for r in read(F/'single_sensitivity.csv') if r['column']=='flux' and r['baseline_order']=='4'}
strong_extended={key for key,r in sensitivity.items() if float(r['conditional_snr'])>=4}
assert required_periodic<=pdec.keys() and required_single<=sdec.keys() and strong_extended<=sdec.keys()
triggers=[]
for kind,rows,decisions,key in [('periodic',periodic,pdec,'source_id'),('single',singles,sdec,'event_id')]:
 for r in rows:
  decision=decisions.get(r[key]);eid=r.get('event_id',r['source_id'])
  reason=(decision['reason'] if decision else
          'Does not pass the recorded priority criteria; automated triage only, not physical rejection.')
  status='reviewed_not_retained' if decision else 'below_recorded_followup_priority'
  if not decision and kind=='single' and eid in sensitivity:
   status='below_baseline_sensitivity_threshold';reason='Selected-width quartic fit has conditional SNR below 4 with max(formal, six-hour HAC) error; no calibrated FAP or upper limit inferred.'
  triggers.append(dict(kind=kind,event_id=eid,source_id=r['source_id'],tic_id=r['tic_id'],sector=r.get('sector',''),
    disposition=status,manual_review=bool(decision),retained_candidate=False,reason=reason))
assert len(triggers)==13311
write_csv(O/'trigger_disposition.csv',triggers)
manual_p=Counter(r['source_id'] for r in pdec.values());manual_s=Counter(r['source_id'] for r in sdec.values())
results=json.loads((B/'run_results.json').read_text());targets=[]
for r in results:
 sid=r['source_id'];has_data=r['searched_sectors']>0
 targets.append(dict(source_id=sid,tic_id=r['match'].get('tic_id',''),search_resolved=r['complete'],
   coverage='partial' if not r['complete'] else 'searched' if has_data else 'no_usable_photometry',
   searched_sectors=r['searched_sectors'],failed_sectors=len(r['failures']),manual_single_events=manual_s[sid],
   manual_periodic_signals=manual_p[sid],retained_candidate=False,
   interpretation='No candidate retained under the recorded screen; not an intrinsic absence claim.' if has_data else 'Not a photometric nondetection.'))
assert len(targets)==10568 and sum(t['searched_sectors'] for t in targets)==65416
assert sum(t['coverage']=='partial' for t in targets)==16
assert sum(t['coverage']=='no_usable_photometry' for t in targets)==136
write_csv(O/'target_vetting_status.csv',targets)
for name in ['periodic_vetting.csv','vetting_decisions.csv','progress.json','unresolved_targets.json','diagnostics_status.json']:shutil.copy2(B/name,O/name)
summary=dict(recorded_utc=datetime.now(timezone.utc).isoformat(),batch='compact_remaining_20261210',
  conclusion='No new robust SLB candidate is retained after the recorded automatic triage and selected follow-up.',
  search_targets=10568,targets_with_any_analyzed_photometry=10432,analyzed_target_sector_pairs=65416,
  single_triggers=11600,periodic_triggers=1711,all_triggers_automatically_screened=True,
  all_triggers_manually_reviewed=False,manual_single_events=170,manual_periodic_targets=109,
  original_single_priority_events=len(required_single),periodic_followup_priority_targets=len(required_periodic),
  extended_single_sensitivity_events=len(sensitivity),extended_single_conditional_snr_ge4=len(strong_extended),
  retained_new_candidates=0,remaining_selected_followups=0,selected_followup_complete=True,
  full_data_search_complete=False,full_parent_physical_exclusion=False,
  unresolved_target_sector_pairs=16,targets_without_usable_photometry=136,
  disposition_counts=dict(Counter(t['disposition'] for t in triggers)),
  interpretation='Non-retention means insufficient support for a detected Gaia-associated SLB signal. It does not assert that every automatic trigger was individually disproved or that an SLB cannot be present below the detection limit.',
  limitations=['Priority thresholds are heuristic, not calibrated completeness or hard physical-veto boundaries.',
    'The 188-event extended sensitivity list is a frozen exploratory follow-up set, not an exhaustive new search with relaxed thresholds.',
    'No injection/recovery-calibrated efficiency or occurrence-rate limit is inferred; the earlier positive-control limitation remains.',
    'Finite Gaussian Gaia covariance sampling and the dark-companion/point-lens approximations do not prove physical absence.',
    'Formal/HAC errors and fixed-period phase controls omit the full search trials and do not establish discovery FAP.',
    'There are 16 unresolved sectors across partly analyzed targets; 136 sources have no usable queried photometry.',
    'TIC 427604606 S85 image retrieval failed; its non-retention uses SAP/correction sensitivity and sampled Gaia incompatibility, not a pixel-based veto.',
    'Weak residuals in TIC 439002789 and TIC 364539931 remain physically unclassified; neither meets robust candidate-retention criteria.'],
  binary_processes_paused=False,push_performed=False)
dump(O/'summary.json',summary)
print(json.dumps(summary,indent=2))
