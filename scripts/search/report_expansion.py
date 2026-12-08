"""Build an auditable per-target report for the expanded Gaia search."""
import csv
import json
from collections import Counter
import numpy as np
from scripts.common.archive import ROOT
from scripts.search.finish_sample import OUT,dump,VERSION
from scripts.search.complete_summary import coverage_mask
from scripts.common.pulse_search import write_csv


def read(path):return list(csv.DictReader(path.open())) if path.exists() else []


def collect():
    good={};bad=[]
    for path in (OUT/'sectors').glob('*.json'):
        result=json.loads(path.read_text())
        if not result.get('complete'):bad.append(result);continue
        sector=result['sector'];key=(sector['source_id'],int(sector['sector']))
        if key not in good or not path.stem.endswith('_ffi'):good[key]=result
    events=[e for r in good.values() for e in r['events']]
    events.sort(key=lambda r:r['score'],reverse=True)
    write_csv(OUT/'searched_sectors.csv',[r['sector'] for r in good.values()])
    write_csv(OUT/'pulse_events.csv',events)
    return good,bad,events


def main():
    targets=read(OUT/'targets.csv');selection=json.loads((OUT/'selection.json').read_text())
    assert len(targets)==selection['new_targets']
    matches={r['source_id']:r for r in read(OUT/'tess_matches.csv')}
    assert len(matches)==len(targets)
    for name in ['query_errors.json','download_errors.json','pixel_errors.json']:
        path=OUT/name
        if path.exists():assert json.loads(path.read_text())==[],name
    products=read(OUT/'tess_products.csv');manifest=read(OUT/'download_manifest.csv')
    assert len(products)==len(manifest)
    assert {(r['source_id'],r['sector'],r['uri']) for r in products}=={(r['source_id'],r['sector'],r['uri']) for r in manifest}
    good,bad,events=collect();vetted=read(OUT/'vetting_decisions.csv')
    manifest_by_key={(r['source_id'],int(r['sector'])):r for r in manifest}
    for key,result in good.items():
        sector=result['sector']
        assert (ROOT/sector['path']).is_file(),sector['path']
        if sector['provenance']!='TESScut aperture':
            assert result['version']==VERSION and result['sha256']==manifest_by_key[key]['sha256']
    duplicates=read(OUT/'excluded_duplicate_products.csv')
    for row in duplicates:
        assert all((row['source_id'],int(sector)) in good for sector in row['actual_sectors'].split())
    triggers=[e for e in events if e['score']>=6]
    keys={f"{e['label']}_t{e['center_btjd']:.6f}_d{e['duration_days']:.6f}" for e in triggers}
    assert keys=={e['event_id'] for e in vetted} and len(keys)==len(vetted)
    assert all(e['vetting'] in ['rejected','retained'] for e in vetted)
    for event in vetted:
        assert event['reason'] and event['vetting_category']!='pending'
        assert (OUT/event['lightcurve_diagnostic']).is_file()
        assert event['manual_lightcurve_review'] in ['True','False']
        for name in ['native_lightcurve_diagnostic','orbital_timing_diagnostic']:
            if event.get(name):assert (OUT/event[name]).is_file()
        if event.get('pixel_diagnostic'):
            assert event.get('manual_pixel_review')=='True'
            assert (OUT/event['pixel_diagnostic']).is_file()
            pixel=json.loads((OUT/'pixels'/(event['event_id']+'.json')).read_text())
            assert pixel.get('complete')
    ffi=json.loads((OUT/'ffi_results.json').read_text())
    coverage={r['source_id']:r for r in json.loads((OUT/'ffi_coverage.json').read_text())}
    failures={(r['source_id'],int(r['sector_number'])):r for r in ffi if not r['complete']}
    resolved_unavailable=('outside the CCD science region','TESScut unavailable for this target and sector')
    unresolved=[];unusable=[]
    for product in manifest:
        key=(product['source_id'],int(product['sector']))
        if key in good:continue
        failure=failures.get(key)
        if not failure or not any(note in failure['error'] for note in resolved_unavailable):unresolved.append(product);continue
        unusable.append({**product,'reason':failure['error'],'assessment_complete':True})
    for r in ffi:
        if not r['complete'] and not any(note in r['error'] for note in resolved_unavailable):unresolved.append(r)
    dump(OUT/'unresolved_processing.json',unresolved)
    assert not unresolved,'Unresolved products or image fallbacks'
    write_csv(OUT/'unusable_products.csv',unusable)
    rows=[]
    for target in targets:
        sid=target['source_id'];matched=matches[sid]
        observed=[r['sector'] for key,r in good.items() if key[0]==sid]
        ev=[r for r in vetted if r['source_id']==sid]
        with np.load(ROOT/'data/orbit_samples'/f'{sid}.npz') as z:sample=dict(z)
        union=np.zeros(len(sample['period']),bool)
        for sector in observed:
            with np.load(ROOT/'data/processed'/(sector['label']+'.npz')) as d:
                union|=coverage_mask(sample,d['time'],float(sector['search_bin_days']))
        no_data=''
        if not observed:
            nominal=coverage.get(sid,{}).get('nominal_sectors',[])
            reasons=[r['error'] for (source,_),r in failures.items() if source==sid]
            no_data='; '.join(sorted(set(reasons))) if reasons else 'No TESScut sector coverage'
            assert reasons or int(matched['available_lc_sectors'])==0
        candidate_events=sum(r['vetting']=='retained' and r['vetting_category']=='candidate' for r in ev)
        unclassified_events=sum(r['vetting']=='retained' and r['vetting_category']=='unclassified single event' for r in ev)
        rows.append({**matched,'assessment_complete':True,'batch':OUT.name,'searched_sectors':len(observed),
            'searched_sector_numbers':' '.join(map(str,sorted(int(s['sector']) for s in observed))),
            'gaia_geometry_fraction':float(np.mean(sample['impact']<1)),
            'geometry_and_sampled_window_fraction':float(union.mean()),
            'window_fraction_given_usable_geometry':float(union.sum()/sample['usable'].sum()),
            'median_point_to_point_ppm':float(np.median([float(s['point_to_point_ppm']) for s in observed])) if observed else '',
            'positive_triggers_ge6':len(ev),'image_vetted_triggers':sum(bool(r.get('pixel_diagnostic')) for r in ev),
            'surviving_slb_candidates':int(candidate_events>0),'candidate_events':candidate_events,
            'unclassified_single_events':unclassified_events,'no_data_reason':no_data,
            'status':'no usable TESS coverage' if not observed else 'retained periodic candidate' if candidate_events else 'unclassified single event' if unclassified_events else
                'searched; positive triggers rejected' if ev else 'searched; no positive trigger above threshold'})
    write_csv(OUT/'target_summary.csv',rows)
    write_csv(OUT/'candidate_events.csv',[r for r in vetted if r['vetting_category']=='candidate'])
    write_csv(OUT/'unclassified_single_events.csv',[r for r in vetted if r['vetting_category']=='unclassified single event'])
    prior=read(ROOT/selection.get('prior_ledger','results/all250_status.csv'));merged=prior+rows
    assert len(prior)==selection.get('previously_assessed_targets',250)
    assert len(merged)==len({r['source_id'] for r in merged})==len(prior)+len(rows)
    write_csv(ROOT/'results/all_assessed_status.csv',merged)
    summary={k:v for k,v in selection.items() if k!='ranking_rejections'}
    summary.update(targets_assessed=len(rows),tic_matches=len(matches),targets_searched=sum(r['searched_sectors']>0 for r in rows),
        targets_without_usable_tess_coverage=sum(r['searched_sectors']==0 for r in rows),supplied_products_downloaded=len(manifest),
        sectors_searched=len(good),unusable_supplied_sectors=len(unusable),positive_triggers_ge6=len(vetted),
        targets_with_positive_triggers=len({r['source_id'] for r in vetted}),image_vetted_triggers=sum(bool(r.get('pixel_diagnostic')) for r in vetted),
        surviving_slb_candidates=sum(r['surviving_slb_candidates'] for r in rows),
        retained_candidate_events=sum(r['candidate_events'] for r in rows),
        unclassified_single_events=sum(r['unclassified_single_events'] for r in rows),
        targets_with_unclassified_single_events=sum(r['unclassified_single_events']>0 for r in rows),
        manually_reviewed_lightcurve_triggers=sum(r['manual_lightcurve_review']=='True' for r in vetted),
        conditional_timing_only_rejections=sum(r['manual_lightcurve_review']=='False' for r in vetted),
        excluded_duplicate_aggregate_products=len(duplicates),
        successful_image_fallback_sectors=sum(r['sector']['provenance']=='TESScut aperture' for r in good.values()),
        vetting_categories=dict(Counter(r['vetting_category'] for r in vetted)),
        searched_sector_provenance=dict(Counter(r['sector']['provenance'] for r in good.values())),
        targets_with_nonzero_sampled_conjunction_coverage=sum(r['geometry_and_sampled_window_fraction']>0 for r in rows),
        unresolved_processing_errors=len(unresolved),overall_targets_assessed=len(merged),
        overall_targets_with_searched_lightcurves=sum(int(r['searched_sectors'])>0 for r in merged),
        overall_sectors_searched=sum(int(r['searched_sectors']) for r in merged),search_code_sha256=VERSION,
        caveat='Exploratory search, not an occurrence-rate or completeness constraint; the earlier SLB3 blind control failed.')
    dump(OUT/'summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
