"""Summarize extension checkpoints without conflating failures with nondetections."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from astropy.io import fits
from scripts.common.archive import ROOT
from scripts.search.expand_compact import read, dump
from scripts.common.pulse_search import write_csv

COVERAGE=ROOT/'results/coverage_extension_20261207'
PILOT=ROOT/'results/compact_pilot_20261207'
TERMINAL=['outside the CCD science region','TESScut unavailable for this target and sector']


def event_id(e):
    return f"{e['label']}_t{float(e['center_btjd']):.6f}_d{float(e['duration_days']):.6f}"


def reviews(out,events):
    wanted={event_id(e):e for e in events if float(e['score'])>=6}
    ledger={r['event_id']:r for r in read(out/'vetting_decisions.csv')}
    done=[ledger[k] for k in wanted if k in ledger and ledger[k]['vetting']!='pixel review required']
    missing=[k for k in wanted if k not in ledger or ledger[k]['vetting']=='pixel review required']
    return {'positive_triggers_ge6':len(wanted),'manually_reviewed_triggers':sum(r.get('manual_lightcurve_review')=='True' for r in done),
            'image_vetted_triggers':sum(r.get('manual_pixel_review')=='True' for r in done),
            'unresolved_reviews':len(missing),'unresolved_event_ids':missing,
            'retained_events':sum(r['vetting']=='retained' for r in done),
            'vetting_categories':dict(Counter(r['vetting_category'] for r in done))}


def validate_files(out,sectors):
    failures=[];checked=[]
    for sector in sectors:
        path=ROOT/sector['path']
        try:
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==sector['sha256'],'Raw hash mismatch'
            with fits.open(path) as h:
                value=next((hd.header.get('SECTOR') for hd in h if hd.header.get('SECTOR') is not None),None)
                assert int(value)==int(sector['sector']),'FITS sector mismatch'
                tic=next((hd.header.get('TICID') for hd in h if hd.header.get('TICID') is not None),None)
                assert tic is None or int(tic)==int(sector['tic_id']),'FITS target mismatch'
            assert (ROOT/'data/processed'/(sector['label']+'.npz')).exists(),'Missing processed series'
            checked.append({'source_id':sector['source_id'],'sector':int(sector['sector']),'path':sector['path'],'sha256':digest})
        except Exception as exc:
            failures.append({'path':str(path),'error':str(exc)})
    write_csv(out/'validated_raw_files.csv',checked)
    dump(out/'file_validation.json',{'checked':len(checked),'failures':failures})
    return failures


def coverage(validate=False):
    audit=json.loads((COVERAGE/'coverage_audit.json').read_text())
    rows=[];good=[];events=[]
    for target in audit:
        for sector in target.get('missing_sectors',[]):
            choices=[]
            for suffix in ['', '_ffi']:
                path=COVERAGE/'sectors'/f"{target['source_id']}_s{sector:04d}{suffix}.json"
                if path.exists():choices.append((path,json.loads(path.read_text())))
            found=next(((p,r) for p,r in choices if r.get('complete')),None)
            if found:
                path,result=found;good.append(result['sector']);events.extend(result['events'])
                state='searched';reason=''
            else:
                found=next(((p,r) for p,r in choices if any(x in r.get('error','') for x in TERMINAL)),None)
                if found:path,result=found;state='unusable footprint';reason=result['error']
                elif choices:path,result=choices[-1];state='unresolved';reason=result.get('error','')
                else:path=None;state='unattempted';reason=''
            rows.append({'source_id':target['source_id'],'tic_id':target['tic_id'],'sector':sector,'outcome':state,'reason':reason,
                         'checkpoint':str(path.relative_to(ROOT)) if path else ''})
    write_csv(COVERAGE/'sector_outcomes.csv',rows);write_csv(COVERAGE/'searched_sectors.csv',good);write_csv(COVERAGE/'pulse_events.csv',events)
    counts=Counter(r['outcome'] for r in rows)
    summary={**json.loads((COVERAGE/'coverage_summary.json').read_text()),'outcomes':dict(counts),
             'additional_targets_with_searched_photometry':len({r['source_id'] for r in good}),
             'additional_sectors_searched':len(good),'unresolved_processing':counts['unresolved']+counts['unattempted'],
             **reviews(COVERAGE,events)}
    if validate:summary['file_validation_errors']=validate_files(COVERAGE,good)
    summary['assessment_complete']=summary['unresolved_processing']==summary['unresolved_reviews']==0 and not summary.get('file_validation_errors')
    dump(COVERAGE/'summary.json',summary)
    return summary,good


def pilot(validate=False):
    targets=read(PILOT/'targets.csv');results=[];good=[];events=[]
    if not targets:return {'assessment_complete':False,'note':'Pilot not selected yet'},[]
    for target in targets:
        path=PILOT/'targets'/f"{target['source_id']}.json"
        results.append(json.loads(path.read_text()) if path.exists() else {'source_id':target['source_id'],'complete':False})
    selected={r['source_id'] for r in targets}
    for path in sorted((PILOT/'sectors').glob('*.json')):
        result=json.loads(path.read_text())
        if result.get('complete'):
            assert result['sector']['source_id'] in selected
            good.append(result['sector']);events.extend(result['events'])
    write_csv(PILOT/'searched_sectors.csv',good);write_csv(PILOT/'pulse_events.csv',events)
    write_csv(PILOT/'tess_matches.csv',[r['match'] for r in results if 'match' in r])
    periodic=[r['periodic_result'] for r in results if r.get('periodic_result') and r['periodic_result']['formal_depth_snr']>=6]
    write_csv(PILOT/'periodic_triggers.csv',periodic)
    decisions={r['source_id']:r for r in read(PILOT/'periodic_vetting.csv')}
    periodic_pending=[r['source_id'] for r in periodic if r['source_id'] not in decisions or decisions[r['source_id']].get('vetting')=='pending']
    classes={}
    for label in sorted({r['lens_hypothesis'] for r in targets}):
        ids={r['source_id'] for r in targets if r['lens_hypothesis']==label}
        classes[label]={'selected':len(ids),'searched':len({s['source_id'] for s in good if s['source_id'] in ids}),
                        'sectors':sum(s['source_id'] in ids for s in good),
                        'retained_periodic_candidates':sum(sid in ids and decision.get('vetting')=='retained' for sid,decision in decisions.items())}
    summary={'targets_selected':len(targets),'classes':classes,'matched_targets':sum('match' in r for r in results),
             'targets_searched':len({r['source_id'] for r in good}),'sectors_searched':len(good),
             'unusable_footprints':sum(len(r.get('unusable_sectors',[])) for r in results),
             'unresolved_targets':sum(not r['complete'] for r in results),
             'periodic_triggers_ge6':len(periodic),'unresolved_periodic_reviews':periodic_pending,
             'retained_periodic_candidates':[r['source_id'] for r in periodic if decisions.get(r['source_id'],{}).get('vetting')=='retained'],
             'period_grid_capped_targets':[r['source_id'] for r in results if r.get('periodic_result',{} ) and r['periodic_result']['period_grid_capped']],
             'expected_duration_unresolved_sectors':sum(not s['expected_duration_resolved'] for s in good),
             **reviews(PILOT,events),
             'scope':'Fixed pilot only; mass labels are hypotheses. Scores and detection efficiency are not calibrated.'}
    if validate:summary['file_validation_errors']=validate_files(PILOT,good)
    summary['assessment_complete']=summary['unresolved_targets']==summary['unresolved_reviews']==0 and not periodic_pending and not summary.get('file_validation_errors')
    dump(PILOT/'summary.json',summary)
    return summary,good


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--validate',action='store_true');args=parser.parse_args()
    for method in [coverage,pilot]:
        summary,_=method(args.validate)
        print(method.__name__,json.dumps({k:v for k,v in summary.items() if k not in ['unresolved_event_ids']},indent=2))
