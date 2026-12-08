"""Validate and merge the dated coverage extension and fixed compact pilot.

The preserved 3829-row ledger is the immutable starting point. Historical
candidate decisions and window/injection diagnostics are not recomputed.
"""
from collections import Counter,defaultdict
import hashlib
import json
import numpy as np
from scripts.common.archive import ROOT
from scripts.search.expand_compact import read,dump
from scripts.common.pulse_search import write_csv,PROCESSED
from scripts.search.report_current_extensions import COVERAGE,PILOT,event_id

PARENT=ROOT/'results/compact_extension_20261207'
BASE=COVERAGE/'prior_assessed_status.csv'
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
number=lambda row,key:int(row.get(key) or 0)
truth=lambda value:str(value)=='True'


def check_batch(out):
    summary=json.loads((out/'summary.json').read_text())
    assert summary['assessment_complete'],f'Incomplete assessment: {out}'
    sectors=read(out/'searched_sectors.csv')
    assert len(sectors)==len({(r['source_id'],r['sector']) for r in sectors})
    validation=json.loads((out/'file_validation.json').read_text())
    assert not validation['failures'] and validation['checked']==len(sectors)
    verified=read(out/'validated_raw_files.csv')
    identity=lambda r:(r['source_id'],r['sector'],r['path'],r['sha256'])
    assert {identity(r) for r in sectors}=={identity(r) for r in verified}
    events={event_id(r) for r in read(out/'pulse_events.csv') if float(r['score'])>=6}
    decisions={r['event_id']:r for r in read(out/'vetting_decisions.csv')}
    assert events==set(decisions)
    assert all(truth(r['manual_lightcurve_review']) and r['vetting'] in ['rejected','retained'] for r in decisions.values())
    for r in decisions.values():
        assert (out/r['lightcurve_diagnostic']).exists()
        if truth(r.get('manual_pixel_review')):assert (out/r['pixel_diagnostic']).exists()
    return summary,sectors,list(decisions.values())


def main():
    cov,coverage_sectors,coverage_decisions=check_batch(COVERAGE)
    pilot,pilot_sectors,pilot_decisions=check_batch(PILOT)
    previous=read(BASE);prior_ids={r['source_id'] for r in previous}
    assert len(previous)==len(prior_ids)==3829
    parent_selection=json.loads((PARENT/'selection.json').read_text())
    assert sha(BASE)==parent_selection['prior_ledger_sha256']==cov['prior_ledger_sha256']
    selection=json.loads((PILOT/'selection.json').read_text())
    assert sha(PARENT/'ranked_sources.csv')==selection['ranking_sha256']
    assert sha(PARENT/'gaia_parameters.csv')==parent_selection['gaia_parameters_sha256']
    parent=read(PARENT/'ranked_ms_sources.csv');selected=read(PILOT/'targets.csv')
    expected=[];counts=Counter()
    for r in parent:
        if r['source_id'] in prior_ids:continue
        label=r['lens_hypothesis']
        if counts[label]>=selection['per_class_limit']:continue
        counts[label]+=1;expected.append(r)
    assert selected==expected and len(selected)==150
    assert not (prior_ids&{r['source_id'] for r in selected})
    scientific=json.loads((PARENT/'validation.json').read_text())
    assert all(sha(ROOT/name)==digest for name,digest in scientific['code_sha256'].items())
    audit=json.loads((COVERAGE/'coverage_audit.json').read_text())
    outcomes=read(COVERAGE/'sector_outcomes.csv')
    expected_pairs={(r['source_id'],str(s)) for r in audit for s in r.get('missing_sectors',[])}
    assert {(r['source_id'],r['sector']) for r in outcomes}==expected_pairs
    assert all(r['outcome'] in ['searched','unusable footprint'] for r in outcomes)
    periodic=read(PILOT/'periodic_vetting.csv')
    assert {r['source_id'] for r in periodic}=={r['source_id'] for r in read(PILOT/'periodic_triggers.csv')}
    assert all(truth(r['manual_lightcurve_review']) and r['vetting'] in ['rejected','retained'] for r in periodic)
    for r in periodic:assert (PILOT/r['plot']).exists()
    by_cov=defaultdict(list);by_pilot=defaultdict(list);by_dec=defaultdict(list);by_outcome=defaultdict(list)
    for r in coverage_sectors:by_cov[r['source_id']].append(r)
    for r in pilot_sectors:by_pilot[r['source_id']].append(r)
    for r in coverage_decisions+pilot_decisions:by_dec[r['source_id']].append(r)
    for r in outcomes:by_outcome[r['source_id']].append(r)
    coverage_rows=[];merged=[]
    for original in previous:
        r=original.copy();sid=r['source_id'];extra=by_cov[sid]
        old={int(s) for s in r['searched_sector_numbers'].split()}
        new={int(s['sector']) for s in extra}
        assert len(old)==number(r,'searched_sectors') and not old&new
        all_sectors=old|new;decisions=by_dec[sid]
        r.update(searched_sectors=len(all_sectors),searched_sector_numbers=' '.join(map(str,sorted(all_sectors))),
            coverage_extension_sectors=len(new),coverage_extension_unusable_sectors=sum(s['outcome']=='unusable footprint' for s in by_outcome[sid]),
            positive_triggers_ge6=number(r,'positive_triggers_ge6')+len(decisions),
            image_vetted_triggers=number(r,'image_vetted_triggers')+sum(truth(s.get('manual_pixel_review')) for s in decisions),
            usable_binned_points=number(r,'usable_binned_points')+sum(number(s,'usable_30min_bins') for s in extra),
            window_diagnostic_scope='Historical pre-extension sectors; geometry/window/injection values were not recomputed for the added sectors.',
            coverage_extension_complete=True,assessment_complete=True)
        if new:
            r['search_scope']=r['search_scope']+' Additional usable TESScut footprint sectors audited on 2026-12-07; no conjunction-window cut.'
            if any(truth(s.get('expected_duration_resolved')) for s in extra):r['expected_duration_resolved_in_some_sector']=True
            if not old:r.update(status='searched in coverage extension; no retained Gaia-associated pulse',no_data_reason='')
        if r.get('tic_id')=='272090787':r['novelty_note']='Previously published according to the user; recovered known target.'
        assert r['surviving_slb_candidates']==original['surviving_slb_candidates']
        assert r.get('unclassified_single_events','')==original.get('unclassified_single_events','')
        coverage_rows.append({'source_id':sid,'tic_id':r['tic_id'],'prior_sectors':len(old),'added_sectors':len(new),
            'unusable_new_footprints':r['coverage_extension_unusable_sectors'],'total_sectors':len(all_sectors),
            'additional_positive_triggers':len(decisions),'retained_additional_events':sum(s['vetting']=='retained' for s in decisions)})
        merged.append(r)
    pilot_rows=[];p_decisions={r['source_id']:r for r in periodic}
    for target in selected:
        sid=target['source_id'];checkpoint=json.loads((PILOT/'targets'/(sid+'.json')).read_text())
        assert checkpoint['complete'] and not checkpoint['failures']
        sectors=by_pilot[sid];decisions=by_dec[sid]
        assert checkpoint['searched_sectors']==len(sectors)
        assert checkpoint['requested_sectors']==len(sectors)+len(checkpoint['unusable_sectors'])
        retained=int(p_decisions.get(sid,{}).get('vetting')=='retained')
        singles=sum(r['vetting_category']=='unclassified single event' for r in decisions)
        status='retained periodic self-lensing candidate' if retained else 'unclassified single event; no Gaia-associated candidate' if singles else 'searched; no retained self-lensing candidate'
        r={**target,**checkpoint['match'],'batch':PILOT.name,'searched_sectors':len(sectors),
           'searched_sector_numbers':' '.join(str(s) for s in sorted(int(r['sector']) for r in sectors)),
           'positive_triggers_ge6':len(decisions),'periodic_triggers_ge6':int(sid in p_decisions),
           'surviving_slb_candidates':retained,'unclassified_single_events':singles,'assessment_complete':True,
           'status':status,'search_scope':'All available supplied sectors plus TESScut footprint fallback. P<50 d: harmonic-filtered periodic positive search; P>=10 d: also single-pulse search.',
           'unusable_footprint_sectors':len(checkpoint['unusable_sectors']),
           'image_vetted_triggers':sum(truth(d.get('manual_pixel_review')) for d in decisions),
           'expected_duration_resolved_in_some_sector':any(truth(s['expected_duration_resolved']) for s in sectors),
           'usable_binned_points':sum(number(s,'usable_30min_bins') for s in sectors),
           'median_point_to_point_ppm':float(np.median([float(s['point_to_point_ppm']) for s in sectors])),
           'window_diagnostic_scope':'No all-sector conjunction-window union computed for this pilot; ranking/best-window quantities are not completeness estimates.'}
        pilot_rows.append(r)
    merged.extend(pilot_rows)
    assert len(merged)==len({r['source_id'] for r in merged})==3979
    assert sum(number(r,'searched_sectors') for r in merged)==sum(number(r,'searched_sectors') for r in previous)+len(coverage_sectors)+len(pilot_sectors)
    assessed_ids={r['source_id'] for r in merged}
    remaining=[r for r in parent if r['source_id'] not in assessed_ids]
    write_csv(COVERAGE/'target_summary.csv',coverage_rows)
    write_csv(PILOT/'target_summary.csv',pilot_rows)
    write_csv(PILOT/'retained_periodic_candidates.csv',[r for r in periodic if r['vetting']=='retained'])
    write_csv(PARENT/'remaining_ms_sources.csv',remaining)
    write_csv(ROOT/'results/all_assessed_status.csv',merged)
    summary={'date':'2026-12-07','targets_assessed':len(merged),
        'targets_with_searched_photometry':sum(number(r,'searched_sectors')>0 for r in merged),
        'targets_without_usable_photometry':sum(number(r,'searched_sectors')==0 for r in merged),
        'target_sector_pairs_searched':sum(number(r,'searched_sectors') for r in merged),
        'retained_periodic_targets':sum(number(r,'surviving_slb_candidates') for r in merged),
        'known_recovered_target':'TIC 272090787; prior publication identified by user',
        'newly_retained_periodic_target':'TIC 382044802; novelty and physical classification unverified',
        'unclassified_single_events':sum(number(r,'unclassified_single_events') for r in merged),
        'coverage_extension':{k:v for k,v in cov.items() if k not in ['unresolved_event_ids']},
        'compact_pilot':{k:v for k,v in pilot.items() if k not in ['unresolved_event_ids']},
        'remaining_gravity_filtered_sources':len(remaining),
        'remaining_classes':dict(Counter(r['lens_hypothesis'] for r in remaining)),
        'caveat':'Fixed pilot completed, not the full expanded parent sample. Mass labels are hypotheses. No detection-completeness or occurrence-rate inference.'}
    dump(ROOT/'results/all_assessed_summary.json',summary)
    inputs=[BASE,PARENT/'ranked_sources.csv',PARENT/'gaia_parameters.csv',PILOT/'targets.csv',
            COVERAGE/'vetting_decisions.csv',PILOT/'vetting_decisions.csv',PILOT/'periodic_vetting.csv']
    code=['scripts/common/archive.py','scripts/search/expand_coverage.py','scripts/search/run_coverage_blocks.py','scripts/search/expand_compact.py','scripts/search/run_compact_rank_blocks.py',
          'scripts/search/search_compact.py','scripts/search/download_lcs.py','scripts/search/ffi_remaining.py','scripts/common/pulse_search.py','scripts/pixels/pixel_vet.py',
          'scripts/search/validate_compact_extension.py','scripts/search/report_current_extensions.py','scripts/search/finalize_extensions.py',
          'scripts/followup/vet_tic382044802.py','scripts/followup/summarize_tic382044802.py','scripts/search/review_compact_singles.py']
    processed=[{'label':r['label'],'sha256':sha(PROCESSED/(r['label']+'.npz'))} for r in coverage_sectors+pilot_sectors]
    write_csv(PARENT/'processed_validation.csv',processed)
    record={'complete':True,'prior_rows':len(previous),'merged_rows':len(merged),'raw_files_validated':len(coverage_sectors)+len(pilot_sectors),
            'processed_files_hashed':len(processed),'input_sha256':{str(p.relative_to(ROOT)):sha(p) for p in inputs},
            'final_code_sha256':{p:sha(ROOT/p) for p in code},'aggregate_sha256':sha(ROOT/'results/all_assessed_status.csv'),
            'scientific_checks':len(scientific['checks']),'unresolved_processing':0,'unresolved_manual_reviews':0,
            'scope':'Final artifact and accounting audit. Historical decisions preserved; historical window metrics explicitly labelled. Scientific checks are not a completeness measurement.'}
    dump(PARENT/'final_validation.json',record)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['coverage_extension','compact_pilot']},indent=2))

if __name__=='__main__':main()
