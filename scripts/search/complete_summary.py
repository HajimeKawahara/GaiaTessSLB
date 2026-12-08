"""Account for every remaining target and preserve the earlier pilot results."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from scripts.common.archive import ROOT
from scripts.search.finish_sample import OUT,VERSION,dump
from scripts.common.pulse_search import write_csv
from scripts.search.rank_candidates import load_rows,draws


def read(path):
    return list(csv.DictReader(path.open()))


def coverage_mask(sample,time,bin_days):
    period=sample['period'];t0=sample['t0']
    epoch=t0+np.ceil((time.min()-t0)/period)*period
    covered=np.ones(len(period),dtype=bool)
    for fraction in [-.45,0.,.45]:
        test=epoch+fraction*sample['duration']
        j=np.clip(np.searchsorted(time,test),1,len(time)-1)
        distance=np.minimum(abs(time[j]-test),abs(time[j-1]-test))
        covered&=distance<1.5*bin_days
    return sample['usable']&covered


def main():
    targets=read(OUT/'targets.csv');matches={r['source_id']:r for r in read(OUT/'tess_matches.csv')}
    products=read(OUT/'tess_products.csv');manifest=read(OUT/'download_manifest.csv')
    sectors=read(OUT/'searched_sectors.csv');vetted=read(OUT/'vetting_decisions.csv')
    events=[r for r in read(OUT/'pulse_events.csv') if int(r['sign'])==1 and float(r['score'])>=6]
    errors=json.loads((OUT/'search_errors.json').read_text())
    image_checks=json.loads((OUT/'ffi_results.json').read_text())
    failed_checks=json.loads((OUT/'failed_product_image_checks.json').read_text())
    assert len(targets)==len(matches)==231
    assert len(products)==len(manifest)==1130
    assert len(sectors)==1129 and len(errors)==1
    assert {r['uri'] for r in manifest}=={r['uri'] for r in sectors}|{r['product']['uri'] for r in errors}
    event_ids={f"{r['label']}_t{float(r['center_btjd']):.6f}_d{float(r['duration_days']):.6f}" for r in events}
    assert event_ids=={r['event_id'] for r in vetted} and len(vetted)==len(event_ids)==104
    assert all(r['vetting'] in {'rejected','retained'} for r in vetted)
    for name in ['query_errors.json','download_errors.json','pixel_errors.json']:
        assert json.loads((OUT/name).read_text())==[],name
    for row in sectors:
        check=json.loads((OUT/'sectors'/f"{row['source_id']}_s{int(row['sector']):04d}.json").read_text())
        assert check['complete'] and check['version']==VERSION and check['sha256']==row['sha256']
    unusable=[]
    for err in errors:
        product=err['product']
        check=next(c for c in failed_checks if c['source_id']==product['source_id'] and c['sector_number']==int(product['sector']))
        assert 'outside the CCD science region' in check['error']
        unusable.append({**product,'assessment_complete':True,'reason':'All QLP SAP/KSPSAP flux values are NaN; '+check['error'],
            'original_search_error':err['error']})
    write_csv(OUT/'unusable_products.csv',unusable)
    raw={r['source_id']:r for r in load_rows()}
    rows=[]
    for target in targets:
        sid=target['source_id'];match=matches[sid]
        observed=[r for r in sectors if r['source_id']==sid]
        triggers=[r for r in vetted if r['source_id']==sid]
        with np.load(ROOT/'data/orbit_samples'/f'{sid}.npz') as data:sample=dict(data)
        if 'random_geometry' not in sample:
            fresh,_=draws(raw[sid])
            for key in sample:np.testing.assert_allclose(sample[key],fresh[key])
            sample['random_geometry']=fresh['random_geometry']
        union=np.zeros(len(sample['period']),dtype=bool)
        for sector in observed:
            with np.load(ROOT/'data/processed'/(sector['label']+'.npz')) as d:
                union|=coverage_mask(sample,d['time'],float(sector['search_bin_days']))
        geometry=float(np.mean(sample['impact']<1));isotropic=float(sample['random_geometry'].mean())
        covered=float(union.mean());usable=float(sample['usable'].mean())
        no_data=''
        if not observed:
            checks=[r for r in image_checks if r['source_id']==sid]
            assert checks and all(not r['complete'] and 'outside the CCD science region' in r['error'] for r in checks)
            no_data='; '.join(f"S{r['sector_number']}: {r['error']}" for r in checks)
        retained=sum(r['vetting']=='retained' for r in triggers)
        row={**match,'assessment_complete':True,'searched_sectors':len(observed),
             'unusable_supplied_sectors':sum(r['source_id']==sid for r in unusable),
             'gaia_geometry_fraction':geometry,'isotropic_geometry_reference':isotropic,'geometry_enrichment':geometry/isotropic,
             'geometry_and_sampled_window_fraction':covered,'window_fraction_given_usable_geometry':covered/usable,
             'median_point_to_point_ppm':float(np.median([float(s['point_to_point_ppm']) for s in observed])) if observed else '',
             'searched_sector_numbers':' '.join(map(str,sorted(int(r['sector']) for r in observed))),
             'expected_duration_resolved_in_some_sector':any(float(target['duration_days'])>=4*float(s['search_bin_days']) for s in observed),
             'usable_binned_points':sum(int(s['usable_30min_bins']) for s in observed),
             'positive_triggers_ge6':len(triggers),'image_vetted_triggers':sum(bool(r.get('pixel_diagnostic')) for r in triggers),
             'surviving_slb_candidates':retained,'no_data_reason':no_data,
             'search_scope':'All selected available supplied-lightcurve sectors; image fallback checked when no supplied lightcurve.',
             'status':('no usable TESS science-region coverage' if not observed else 'retained candidate' if retained else
                       'searched; positive triggers rejected' if triggers else 'searched; no positive trigger above threshold')}
        rows.append(row)
    write_csv(OUT/'target_summary.csv',rows)
    prior=[r for r in read(ROOT/'results/target_summary.csv') if int(r['searched_sectors'])>0]
    for r in prior:
        r.update(assessment_complete=True,search_scope='Initial pilot: sectors selected by geometry/window fraction; not all available sectors.',batch='initial19')
    merged=prior+[{**r,'batch':'remaining231'} for r in rows]
    ranked=[r['source_id'] for r in read(ROOT/'results/ranked_candidates.csv') if r['catalogue']!='control']
    assert len(prior)==19 and len(merged)==len({r['source_id'] for r in merged})==250
    assert set(ranked)=={r['source_id'] for r in merged}
    merged.sort(key=lambda r:ranked.index(r['source_id']))
    write_csv(ROOT/'results/all250_status.csv',merged)
    pixel_count=sum(bool(r.get('pixel_diagnostic')) for r in vetted)
    assert pixel_count==len(read(OUT/'pixel_summary.csv'))==35
    validation=json.loads((OUT/'validation.json').read_text());assert validation['passed']
    summary={'retrieval_date':'2026-12-06','scope':'The fixed 231 targets not searched in the initial 19-target pilot.',
        'targets_assessed':len(rows),'tic_matches':len(matches),'tic_match_methods':dict(Counter(r['tic_match'] for r in matches.values())),
        'targets_searched':sum(bool(int(r['searched_sectors'])) for r in rows),'targets_without_usable_tess_coverage':sum(not r['searched_sectors'] for r in rows),
        'supplied_products_downloaded':len(manifest),'sectors_searched':len(sectors),'unusable_supplied_sectors':len(unusable),
        'searched_sector_provenance':dict(Counter(r['provenance'] for r in sectors)),
        'positive_triggers_ge6':len(vetted),'targets_with_positive_triggers':len({r['source_id'] for r in vetted}),
        'image_vetted_triggers':pixel_count,'vetting_categories':dict(Counter(r['vetting_category'] for r in vetted)),
        'surviving_slb_candidates':sum(r['vetting']=='retained' for r in vetted),'unresolved_processing_errors':0,
        'targets_with_nonzero_sampled_conjunction_coverage':sum(r['geometry_and_sampled_window_fraction']>0 for r in rows),
        'searched_targets_without_sampled_conjunction_coverage':sum(r['searched_sectors']>0 and r['geometry_and_sampled_window_fraction']==0 for r in rows),
        'searched_targets_with_predicted_pulse_under_four_bins_in_every_sector':sum(r['searched_sectors']>0 and not r['expected_duration_resolved_in_some_sector'] for r in rows),
        'median_expected_pulse_ppm':float(np.median([float(r['pulse_ppm']) for r in rows])),
        'median_target_point_to_point_ppm':float(np.median([r['median_point_to_point_ppm'] for r in rows if r['searched_sectors']])),
        'overall_250_accounted':len(merged),'overall_targets_with_searched_lightcurves':sum(int(r['searched_sectors'])>0 for r in merged),
        'overall_sectors_searched':sum(int(r['searched_sectors']) for r in merged),'overall_positive_triggers_ge6':sum(int(r['positive_triggers_ge6']) for r in merged),
        'implementation_checks_passed':validation['passed'],'search_code_sha256':VERSION,
        'limitations':['No occurrence-rate or completeness inference; the earlier SLB3 control was not recovered blindly.',
            'Masses, geometric fractions and timing draws assume a dark companion and approximate Gaussian orbital/stellar errors.',
            'Window fractions are unions of three-point sampling checks; they do not measure detection efficiency.',
            'Score 6 is an exploratory threshold, not a calibrated global false-alarm probability.',
            'Rejected signals are not exclusions of WDs or tertiary companions; one weak transient has unclassified origin and was rejected for sampled Gaia phase mismatch.',
            'The initial 19 targets retain their original window-selected search; the remaining 231 used all selected available sectors.']}
    dump(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
