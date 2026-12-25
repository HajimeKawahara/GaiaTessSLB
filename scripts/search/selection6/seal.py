"""Generate the scoped Selection 6 inventory and schema 0.6 exploration contract.

Use .venv-mceg after records --export --final validation. This is a one-time
snapshot. Refuse to replace different outputs or a changed code selection.
"""
from pathlib import Path
import gzip

import yaml
from mceg import ContractV06, decision_basis_digest, load_contract
from scripts.search.selection6 import CAT, EVIDENCE, ROOT, OUT, sha, load


def relative(path):
    return str(path.relative_to(ROOT))


def pins(paths):
    return {relative(p):sha(p) for p in paths}


def emit(path,record):
    path.parent.mkdir(parents=True,exist_ok=True)
    body=yaml.safe_dump(record,allow_unicode=True,sort_keys=False,width=108)
    if path.exists() and path.read_text()!=body:
        raise ValueError('Check existing file '+str(path))
    path.write_text(body)


def evidence(key,kind,summary,scope,note,files):
    artifacts=[dict(source=k,sha256=v) for k,v in pins(files).items()]
    row=dict(id=key,kind=kind,summary=summary,scope=scope,sources=[v['source'] for v in artifacts],
        artifacts=artifacts,provenance=dict(role='implementation' if kind=='numerical_test' else 'primary',
        location=artifacts[0]['source'],inspection='inspected',note=note))
    if kind=='numerical_test':
        row['result']='passed'
    return row


def build(inputs,proofs,summary,subject,claims,screen,limitations,env):
    method=dict(id='selection6_review',revision='1',description='Reconcile the disjoint ledgers and the signed search with the saved per-target checks, control experiments and verified trial records.')
    implementation=dict(repository='local:GaiaTessSLB',revision='source-sha256-snapshot:selection6-openorbit-20261223',
                         entry_points=['scripts/search/selection6/'+k+'.py' for k in
                            ('roster','history','survey','diagnose','review','windows','coherent','delivery','prior_events','opposition','flanks','revisited','apertures','crossings','crossing_images','moving_flux','edge_checks','stable_fields','additional_fields','epoch_checks','nss_subset','atlas','season_test','paired','season_recovery','lead',
                             'faint_targets','edge_targets','footprint','field_search','census','repeat_images',
                             'repeat_orbits','flux_scale','faint_positions','short_single','repeat_support',
                             'dip_ephemeris','ground_check','swept_tracks','detector_search','direct_orbits','lia_search',
                             'direct_objects','direct_tracks','track_review','arc_rates',
                             'chord_test','predict_epochs','clock_ranks','rank_follow','arc_scan','lens_search',
                             'lens_forecast','lens_review','lead_dynamics','lead_recovery','lead_blend','lead_lines','lead_rear',
                             'lead_neighbor','lead_resolve','lead_report','ca_spectra','gaia_light',
                             'resolved_light','beam_fit','arc_spectra','arc_ground','summary_report','dashboard',
                             'opportunity_input','opportunity_epochs','opportunity_flux','opportunity_ranks',
                             'opportunity_lens','opportunity_images','opportunity_rates','opportunity_native',
                             'opportunity_forecast','opportunity_orbits','opportunity_shapes',
                             'opportunity_population','opportunity_review','draw_search','draw_review',
                             'draw_efficiency','draw_injections','dense_grid','dense_search','dense_review',
                             'dense_injections','wd_panel','wd_injections','wd_recovery','wd_grid','wd_scan',
                             'pulse_panel','wd_clocks','pulse_images','pulse_input','pulse_profiles','pulse_orbits',
                             'pulse_location','pulse_motion','extra_light','gaia_windows','wd_spectra','pulse_ground',
                             'wd_ground','pulse_review','pulse_calendar','external_visits','external_catalogs',
                             'external_times','external_galah','external_lrs','external_nodes','external_velocity',
                             'rvs_templates','queued_fields','gravity_grid','coverage_light',
                             'coverage_windows','gaia_phase','kepler_targets','kepler_raw','kepler_light',
                             'kepler_events','kepler_orbits','pair_search','pair_review','pair_panel',
                             'pair_data','pair_native','pair_motion','pair_findings','mission_search',
                             'mission_transfer','earlier_panel','earlier_native','earlier_frames','earlier_difference',
                             'wide_scan','wide_review','wide_panel','wide_bias','aligned_orbits','aligned_spectra',
                             'pipeline_data','pipeline_photometry','pipeline_common','held_context','held_location',
                             'held_apertures','held_ensemble','held_detector','rise_detector','sky_stability',
                             'archive_ground','rise_checks','nss_follow','final_review','viewer',
                             'crosscheck','validate')])
    common=dict(subject='selection6_snapshot',context='openorbit_tess')
    m=dict(schema_version='0.6',model=dict(id='gaiatessslb.selection6.openorbit',name='Selection 6 · OpenOrbit and TESS pulse search',
                description=summary,implementation=implementation),
        assumptions=[dict(statement=statement,evidence=keys) for statement,keys in inputs],
        domains=[dict(kind='numerical_evaluation',status='documented',description=summary,
            conditions=['Use DR4 IDs as integers, TCB at the astrometric reference epoch and BTJD TDB for TESS times.',
                        'Apply the four disjoint target lists and the indicated mask, period and duration for each check.'],
            evidence=['sample','search','trials'])],
        limitations=[dict(statement=s,evidence=p) for s,p in limitations],
        claims=[],evidence=proofs,
        subjects=[dict(id=common['subject'],implementation=implementation,selected_files=subject)],
        contexts=[dict(id=common['context'],scope=summary,settings=dict(mceg_core_version=env['mceg'],
                    mceg_commit=env['mceg_revision'],mceg_schema='0.6',catalog='OpenOrbit v2.4',
                    study='slb.selection6',tess_time='BTJD TDB',manuscript_adoption=False))],
        assessments=[])
    for key,kind,statement,scope,status,keys,reasons in claims:
        m['claims'].append(dict(id=key,revision='1',kind=kind,statement=statement,scope=scope))
        m['assessments'].append(dict(id=key+'_review',kind='evidence_support',claim=key,claim_revision='1',
                                 **common,method=method,status=status,origin='reviewed',evidence=keys,reasons=reasons))
    frozen=ContractV06.model_validate(m)
    basis=[dict(kind='assessment',id=v['id'],sha256=decision_basis_digest(frozen,'assessment',v['id']))
           for v in m['assessments']]
    m['decisions']=[dict(id='selection6_use',revision='1',question='What use do these data support at this milestone?',
                         scope=summary,**common,options=[dict(id='explore',description='Release a local exploratory catalog and a follow-up queue.'),
                         dict(id='adopt',description='Use this survey as a physical identification and a manuscript fit.')],
                         selected='explore',reasons=screen,limitations=[v[0] for v in limitations],
                         reconsider_when=['Verify a new pulse on the target with resolved photometry at a predicted epoch.',
                              'Update the orbit and compare competing companion-light, variability and noise models before any adoption.'],
                         basis=basis)]
    verified=ContractV06.model_validate(m)
    assert verified.decisions[0].selected=='explore'
    return m

def source_inventory(starts, subject):
    """Bind code to the validation trial and preserve all earlier input manifests."""
    root='scripts/search/selection6'
    reviews={relative(p):dict(sha256=subject[relative(p)],role='model',note=load(p)['scope']) for p in starts}
    roots=[root,*reviews]
    last, = {p for p in starts if load(p)['study']=='slb.selection6.validation'}
    record=load(last)['inputs']
    local={relative(p) for p in (ROOT/root).iterdir() if p.is_file()}
    planned={k for k in record if k.startswith(root+'/')}
    if not local==planned:
        raise ValueError(f'Review files in the release package {local ^ planned}')
    shared={key for path in starts for key in load(path)['inputs']
            if key.startswith('scripts/') and key.endswith(('.py','.cpp')) and not key.startswith(root+'/')}
    roots.extend(sorted(shared))
    for key in sorted(local | shared):
        if sha(ROOT/key)!=record[key]:
            raise ValueError('Review the validation snapshot of '+key)
        name=Path(key).name
        support=name.startswith(('test_','check_')) or name in {'rechecks.py','verify_followup.py','diagnostic_checks.py','validate.py','crosscheck.py','records.py','seal.py','README.md','ARCHIVE.md','WIDE.md','FOLLOWUP.md'}
        note=('Numerical tests, verification or documentation.' if support else
              'Shared implementation used by the search.' if key in shared else
              'Selection 6 implementation or individual review table.')
        if name in {'gap_light.py','gap_scan.py','gap_sweep.cpp','test_gap_scan.py',
                    'earlier_gaia.py','earlier_findings.py','wide_data.py','wide_native.py','wide_motion.py',
                    'held_motion.py'}:
            support=True
            note='Code retained at cutoff. No final results from the unfinished stages are used.'
        subject[key]=record[key]
        reviews[key]=dict(sha256=record[key],role='support' if support else 'model',note=note)
    return roots,reviews


def main():
    if not __debug__:
        raise RuntimeError('Run this verification with Python assertions enabled')
    env=load(OUT/'environment.json')
    ev=EVIDENCE
    trials=load(ev/'trials.json')
    rows=trials['entries']
    complete=[x for x in rows if x['execution']=='completed']
    assert len(complete)==trials['completed'] and not trials['open'] and not trials['changed_project_files']
    assert all(x['verify']=='PASS' for x in complete)
    starts=[ROOT/x['directory']/'start.json' for x in complete]
    finishes=[ROOT/x['directory']/'finish.json' for x in complete]
    trial_files=[ev/'trials.json',*starts,*finishes]
    subject=pins([ROOT/'mceg/requirements.txt',*trial_files])
    for r in complete:
        assert r['start_sha256']==subject[r['directory']+'/start.json']
        assert r['finish_sha256']==subject[r['directory']+'/finish.json']
    survey=load(CAT/'census.json')
    counts=survey['groups']['all']
    fresh=survey['groups']['new']
    absent=survey['groups']['no_nss_solution']
    assert not survey['preliminary']
    assert counts['targets']==74620 and fresh['targets']==46034 and absent['targets']==9920
    n=counts['with_data']
    d=counts['total_sectors']
    checked=load(ev/'validation.json')
    assert checked['passed'] and not checked['preliminary']
    extra=checked['combined']
    assert n==extra['census']['usable'] and d==extra['census']['pairs']
    checks=extra['rechecks']
    timing=checks['predictions']
    ranks=checks['signed_checks']
    grid=checks['lens_review']
    assert timing['stars']==1080 and timing['predictions']==6464
    assert ranks['measured']==938 and grid['rows']==2*ranks['measured']
    assert checks['dashboard']['physical']==ranks['measured']
    assert checks['dashboard']['gaia']==1364 and checks['dashboard']['trials']==checks['follow']['tests']
    from csv import DictReader
    def only(path,**fields):
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rt',newline='') as stream:
            row,=[q for q in DictReader(stream) if all(q[k]==v for k,v in fields.items())]
        return row
    opportunity=only(CAT/'opportunity_counts.csv',sample='missing_nss',sign='1')
    added=only(CAT/'opportunity_counts.csv',sample='additional',sign='1')
    assert int(opportunity['stars'])==632 and int(added['stars'])==499
    assert checks['opportunity_sample']['stars']==636 and checks['opportunity_overlap']['stars']==137
    assert checks['opportunity_native']['tested']==int(opportunity['available'])+4
    assert checks['opportunity_frames']['sectors']==5172
    assert checks['opportunity_physical']['other']==int(opportunity['forecast'])
    assert checks['draw_search']['stars']==7482 and checks['dense_grid']['stars']==9776
    gravity=checks['gravity_grid']
    phases=checks['gaia_phase']
    coverage=checks['coverage_windows']
    assert gravity['stars']==27 and gravity['sectors']==125 and gravity['scales']==243
    assert gravity['trials']==4095 and phases['trials']==4095
    assert gravity['stars']+checks['dense_grid']['stars']-8==absent['with_data']
    assert coverage['routes']==coverage['loaded']==659
    assert phases['clocks']>=coverage['clocks'] and phases['stars']>=1364
    large_g=only(CAT/'gaia_phase_extremes.csv.gz',group='all',mask='strict',kind='rise')
    hidden_g=only(CAT/'gaia_phase_extremes.csv.gz',group='without_nss',mask='strict',kind='rise')
    assert checks['wd_panel']['stars']==282 and checks['wd_panel']['added']==167
    assert checks['wd_injections']['injected']==252
    assert checks['pulse_review']['tests']==1059 and checks['pulse_review']['stars']==309
    assert checks['pulse_panel']['links']+checks['wd_clocks']['links']==1354
    assert checks['pulse_panel']['primary']+checks['wd_clocks']['primary']==60
    earlier=checks['kepler_coverage']
    transfer=checks['mission_transfer']
    paired=checks['pair_tess']
    readings=checks['pair_findings']
    history=dict(stars=checks['earlier_panel']['stars'],tests=checks['earlier_native']['clocks'])
    frozen=checks['final_review']
    assert frozen['stars']==1750 and frozen['missing']==absent['targets']==9920
    assert frozen['stages']==[11,5,4,1,1,1,0] and frozen['remaining']==116
    assert frozen['forecast']==0 and frozen['reverse']==1 and frozen['paired_checks']==274
    assert frozen['exposures']==83 and frozen['rise_rules']==28 and frozen['rise_stars']==19
    assert checks['sky_stability']['stars']==checks['sky_stability']['measured']==39
    assert checks['wide_summary']['stars']==n and checks['wide_bias']['tests']==5107
    assert checks['earlier_difference']['tests']==115 and checks['earlier_difference']['stars']==56
    quiet=only(CAT/'rise_sources.csv',quiet_scale='True')
    assert quiet['tic_id']=='56033923' and quiet['flag_bits']=='17' and quiet['quiet_clean']=='False'
    assert only(CAT/'final_candidates.csv',tic_id='56033923')['assessment']=='hold'
    assert only(CAT/'final_candidates.csv',tic_id='274625582')['assessment']=='priority'
    assert earlier['stars']==checks['kepler_targets']['matched']==1236
    assert earlier['stars']==checks['kepler_orbits']['stars']==checks['pair_kepler']['stars']
    assert earlier['usable']-earlier['outside']==transfer['stars']==checks['pair_joint']['stars']
    assert checks['pair_archive']['stars']==transfer['stars']
    assert history['tests']==checks['earlier_panel']['tests']==608
    assert history['stars']==191
    assert paired['stars']==absent['with_data']+7 and paired['references']==4
    assert checks['pair_panel']['stars']==73 and readings['tests']==checks['pair_panel']['clocks']==219
    a,b=[only(CAT/'pair_tess_counts.csv',group='no_nss_solution',sign=k) for k in ('1','-1')]
    assert a['strict_stars']=='6' and a['direct_stars']=='0'
    assert b['strict_stars']=='4' and b['direct_stars']=='1'
    visits=checks['external_archive']
    assert visits['associated']==24 and visits['clean_visits']==13 and visits['galah_clean_no_nss']==173
    assert checks['external_nodes']['pairs']==24 and checks['external_lrs']['bands']==41
    assert checks['external_velocity']['observed']>0
    assert checks['external_templates']['controls']==4 and checks['external_templates']['cases']==268
    lrs=only(CAT/'external_lrs.csv',tic_id='35203957')
    shifts=[only(CAT/'external_samples.csv',tic_id='35203957',sign='1',grid=g) for g in ('draw','dense')]
    assert lrs['clean']=='False' and all(float(q['predicted'])<-90 for q in shifts)
    assert only(CAT/'external_times.csv',tic_id='274625582')['fiber_mask']=='64'
    dense_counts=checks['dense_review']['review']
    white=only(CAT/'wd_counts.csv',sample='missing_nss',sign='1')
    assert int(white['stars'])==278 and int(white['forecast'])==checks['wd_physical']['other']
    small,dense=[checks['wd_recovery'][k] for k in ('small','dense')]
    adaptive=checks['wd_scan']['efficiency']['repeat']
    positive,negative=[only(CAT/'pulse_counts.csv',sample='no_nss',grid='all',subset='primary',
                            criterion='scaled',sign=d) for d in ('1','-1')]
    full=only(CAT/'lead_orbits.csv',model_id='valid.dense.chord')
    free=only(CAT/'lead_orbits.csv',model_id='valid.free.free_i')
    held=only(CAT/'lead_orbit_held.csv',velocity='valid',prescription='chord')
    assert full['tic_id']==free['tic_id']=='274625582' and full['measured']==full['positive']=='12'
    north=only(CAT/'lead_resolve_summary.csv.gz',position='2',clock='dense',filter='zr')
    passes=only(CAT/'track_counts.csv',sample='all',stage='combined')
    hidden=only(CAT/'track_counts.csv',sample='missing_nss',stage='combined')
    assert checks['track_review']['windows']==int(passes['all_tests'])
    assert checks['track_review']['groups']==int(passes['all_groups'])
    assert checks['lead_resolve']['draws']==int(north['draws'])
    recovery=checks['lead_recovery']
    assert recovery['cases']==9 and recovery['trials']==2047
    assert checks['arc_frames']['requested']==7622
    def pct(v):
        return f"{100*float(north[v]):.2f}%"
    def fmt(r):
        return f"{float(r['ppm']):+.0f} ± {float(r['error']):.0f} ppm ({r['positive']} of {r['measured']} positive)"
    survey_recovery=[]
    for family in ('periodic','isolated'):
        values=[a for b in (checked['recovery'],extra['faint']['injected'],extra['edge']['injected'])
                for a in b if a['method']==family]
        assert len(values)==3
        survey_recovery.append(dict(method=family,selected=sum(a['selected'] for a in values),
                             tested=sum(a['tested'] for a in values)))
    for name,h in checked['catalog_sha256'].items():
        path=CAT/name
        assert sha(path)==h and path.resolve().is_relative_to(CAT),name
        subject[relative(path)]=h
    desc=(f"Exploratory DR4 search of OpenOrbit v2.4 with TESS, 74,620 selected stars and {n:,} with usable coverage. "
          "The four BH table objects outside the FITS have their own single-event search. The joint manuscript analyses are separate.")
    model_id='gaiatessslb.selection6.openorbit'
    contract=ROOT/'mceg/contracts/selection6.yaml'
    roots,file_records=source_inventory(starts,subject)
    inventory=dict(inventory_version='0.1',
        scope='Selection 6 package, shared source inputs and frozen trial inputs, settings and commands for successful searches. Failed acquisition and setup attempts are indexed separately in trials.json. The joint manuscript models have their own inventory.',
        source_roots=roots,contract_roots=[relative(contract)],files=file_records,
        models=[dict(id='selection6_openorbit',description=desc,bindings=[dict(path=k) for k,v in file_records.items() if v['role']=='model'],
                 contracts=[dict(path=relative(contract),model_id=model_id)])])
    tracking=dict(format='mceg-tracking-v1',milestone='OpenOrbit 2.4 and TESS · Selection 6 starting 2026-12-23 UTC',
        adoption_roots=[relative(ev/'adoptions')],models=dict(selection6_openorbit=dict(state='incomplete',
        reason='The signal checks share TESS exposures. The physical identity remains open. The archived cutoff excludes unfinished image and orbit follow-up of the wider set and further gap data.',
        next_review='Review new independently localized events and the competing orbit and variability models before any physical adoption. Reassess coverage when additional TESS sectors become available.')))
    inputs=[
    ('The DR4 identifier is the join key. Prior target membership and previous usable photometry are tracked separately.',['sample']),
    ('The orbital covariance is local. Both node choices are propagated. Stellar masses and radii use FLAME when available. The estimated dark mass assumes negligible companion light.',['sample','search']),
    ('The four target sets are disjoint. Positive and negative scores and distinct clock hypotheses on a star reuse correlated data.',['search','controls']),
    ('The native rates have their own sky, time and detector terms. The rotation experiments condition on usable sectors. The physical grid uses dark lenses and does not assign companion classes.',['detector','lens','epochs']),
    ('Kepler and K2 use common clean cadences for two flux estimates. A single-mission clock is transported without retiming to the second mission. Jointly selected clocks use both sets of measurements.',['earlier','peak_pairs']),
    ('Some velocity checks reuse the Gaia spectra that informed the orbital estimates. A fixed sign or scale is a diagnostic of an orbital hypothesis.',['archive','epochs']),
    ('The survey injections operate on processed flux at a conditionally sampled epoch. They stop at a trigger without subsequent astrophysical vetting. A separate injection test of TIC 274625582 reuses the extracted time series.',['recovery','review'])]
    limitations=[
    ('No inference is made for all 4.14 million orbits. The target cuts, TESS gaps, saturation, mass and light priors and finite sampling may miss events.',['sample','search','recovery']),
    ('A ranking sets the order of inspection. Alternate reductions use common exposures. Survey-wide false alarm and population completeness remain uncalibrated.',['controls','review','recovery']),
    ('Adaptive sampling, local tail comparisons and injection recovery depend on the grid, noise, cadence, fitted stellar scales and selection. Predicted times assume the chosen clock persists.',['draws','white_dwarf','sampled']),
    ('The sensitivity grid for repeated signals is descriptive. Dimming masks, linear sky motion and sparse epoch data cannot rule out all competing explanations.',['controls','review']),
    ('Gaia-only timing can differ from a photometrically selected clock. Conditioning on the same upstream TESS search prevents interpreting the rotation fractions or held signal as a new independent detection.',['epochs','lens','archive']),
    ('Source association, loss of phase across many cycles, centroid shifts, unmodeled variability and the overlap of sample definitions limit inference from the earlier mission comparison.',['earlier','peak_pairs']),
    ('The search was stopped at 2026-12-24 22:46 UTC. Follow-up of 116 NSS-listed wide triggers, additional earlier-mission orbit tests, new motion tracks and additional data for targets without TESS photometry were incomplete. Missing data are not negative measurements.',['wide','earlier']),
    ('The held-field ground tables are a checksum-verified transfer of an existing full preflight. MCEG covers the transfer. The original photometric calculation predates it.',['wide','trials']),
    ('The pilot inputs and the final selector have separate snapshots. The trial store keeps the full records, including references to the largest local files.',['trials'])]
    proofs=[
     evidence('sample','observation','Exact join of the historical and OpenOrbit source lists and checks of the DR4 NSS tables.',
              'Primary, supplement, faint and boundary lists, including previous coverage.',
              'Compared row counts, membership flags and file hashes across all four inputs.',
              [ev/'selection.json', CAT/'census.json', CAT/'census_groups.csv', CAT/'census.csv.gz',
               CAT/'without_nss.csv', CAT/'edge/targets.csv', CAT/'faint/targets.csv', CAT/'targets.csv',
               CAT/'nss_breakdown.csv', CAT/'nss_missing.csv', CAT/'nss_missing.pdf', CAT/'prior_overlap.csv',
               CAT/'history.csv', CAT/'prior_events.csv.gz', CAT/'prior_links.csv.gz']),
     evidence('search','numerical_test','Survey coverage, two signs and trigger tables reconciled against the source and sector ledgers.',
              'Timed and blind tests on usable sectors with the recorded stopping conditions.',
              'Inspected final counts and per-source checks, including explicit archive gaps.',
              [CAT/'summary.json', CAT/'faint/summary.json', CAT/'edge/summary.json',
               CAT/'faint/coverage.csv', CAT/'edge/coverage.csv', CAT/'field_recovery.csv',
               CAT/'faint/field_recovery.csv', CAT/'edge/field_recovery.csv', CAT/'coverage.csv',
               CAT/'events.csv.gz', CAT/'bh45.csv', CAT/'bh_outside_events.csv', CAT/'weak_singles.csv',
               CAT/'weak_checks.csv', CAT/'ccd.csv.gz', CAT/'coherent.csv', CAT/'coherent_visits.csv.gz',
               CAT/'coherent_review.csv', CAT/'coherent_orbits.csv',
               CAT/'variability.csv',ev/'validation.json']),
     evidence('controls','numerical_test','Recovered two adopted and two previously identified candidate signals with the same blind runs as the other targets.',
              'Four positive controls. The additional robustness columns omit the documented asteroid overlap.',
              'Reviewed the per-cycle fits, signs, overlap with asteroid (71543) and leave-one-cycle tests.',
              [CAT/'overview.pdf', CAT/'repeat_support.csv', CAT/'repeat_sensitivity.csv', CAT/'controls.csv',
               CAT/'repeated.csv', CAT/'opposition.csv', CAT/'visits.csv.gz']),
     evidence('recovery','numerical_test','Stratified recovery of injected single and periodic pulses measured over usable test times.',
              'The height, width and time masks are part of each test.',
              'Checked denominator exclusions for unsampled phases and preexisting triggers.',
              [CAT/'recovery.csv', CAT/'faint/recovery.csv', CAT/'edge/recovery.csv', CAT/'summary.json']),
     evidence('detector','numerical_test','Original unnormalised TESS sector counts, local shapes and both signs of the repeat search.',
              'Native rates, the preliminary Gaia RVS solutions and selected single epochs. Supplementary tests can share the same exposures.',
              'Rebuilt the sector and epoch joins, measured negative baselines, checked controls, dip masking, moving sources and held observations.',
              [CAT/'detector_series.csv.gz', CAT/'detector_sectors.csv.gz', CAT/'detector_search.csv.gz',
               CAT/'lia_sources.csv.gz', CAT/'direct_clocks.csv', CAT/'direct_orbits.csv', CAT/'lia_orbits.csv',
               CAT/'anchor_repeats.csv.gz', CAT/'partial_epochs.csv.gz', CAT/'coeval_clocks.csv.gz',
               CAT/'follow_review.csv.gz', CAT/'follow_sensitivity.csv', CAT/'bls_controls.csv.gz',
               CAT/'track_review.csv.gz', CAT/'track_stars.csv', CAT/'track_counts.csv',
               CAT/'initial_tracks_pulses.csv', CAT/'expanded_tracks_pulses.csv', CAT/'lia_tracks_pulses.csv',
               CAT/'sampled_moving_windows.csv', CAT/'sampled_tracks_pulses.csv', CAT/'sampled_tracks_bodies.csv',
               CAT/'chord_control_summary.csv', CAT/'tic382302753.pdf']),
     evidence('peak_pairs','numerical_test','Recurrence of same-sign peaks across the period range of each measured orbit.',
              'TESS sources without a final NSS solution and seven comparison targets. Separate follow-up of 73 stars.',
              'Reconstructed the search scores, timing coincidences, positions, field fits, Gaia timing costs and sign-specific comparisons.',
              [CAT/'pair_tess_stars.csv.gz', CAT/'pair_tess_visits.csv.gz', CAT/'pair_tess_tests.csv.gz',
               CAT/'pair_tess_review.csv.gz', CAT/'pair_tess_counts.csv', CAT/'pair_panel.csv', CAT/'pair_images.csv.gz',
               CAT/'pair_rates.csv.gz', CAT/'pair_input.csv', CAT/'pair_profiles.csv.gz', CAT/'pair_visits.csv.gz',
               CAT/'pair_sides.csv.gz', CAT/'pair_local.csv.gz', CAT/'pair_orbits.csv', CAT/'pair_location_summary.csv.gz',
               CAT/'paired_moving_windows.csv', CAT/'paired_tracks_pulses.csv', CAT/'paired_tracks_bodies.csv',
               CAT/'pair_findings.csv', CAT/'pair_outcomes.csv']),
     evidence('earlier','numerical_test','Earlier mission photometry, paired and orbital measurements, and fixed-epoch predictions in both directions.',
              'Unique Kepler and K2 associations within the four source sets. The two known Kepler controls are separate from the original four TESS controls.',
              'Checked times, common exposures, peak pairs, local visits and existing pixel contrasts. Additional Gaia fits for the earlier-mission panel did not finish.',
              [CAT/'kepler_targets.csv', CAT/'kepler_counts.csv', CAT/'kepler_files.csv.gz', CAT/'kepler_coverage.csv',
               CAT/'kepler_local.csv.gz', CAT/'kepler_events.csv.gz', CAT/'kepler_single_review.csv.gz',
               CAT/'kepler_stars.csv.gz', CAT/'kepler_winners.csv.gz', CAT/'kepler_visits.csv.gz',
               CAT/'pair_kepler_review.csv.gz', CAT/'pair_joint_review.csv.gz', CAT/'pair_archive_review.csv.gz',
               CAT/'mission_stars.csv.gz', CAT/'mission_visits.csv.gz', CAT/'mission_clocks.csv.gz', CAT/'mission_counts.csv',
               CAT/'earlier_panel.csv', CAT/'earlier_frames.csv', CAT/'earlier_profiles.csv.gz', CAT/'earlier_local.csv.gz',
               CAT/'earlier_sides.csv.gz', CAT/'earlier_epochs.csv.gz', CAT/'earlier_anchors.csv.gz',
               CAT/'earlier_differences.csv', CAT/'earlier_contrasts.csv.gz', ROOT/'scripts/search/selection6/ARCHIVE.md']),
     evidence('epochs','numerical_test','Independent evaluation of Gaia-only Keplerian predictions and alignment with the TESS observations.',
              'Selected stars with along-scan astrometry. Both nodes, signed velocities when available and fixed timing alternatives.',
              'Re-evaluated the raw Gaia observations and orbit predictions and checked the per-source tests and held predictions.',
              [CAT/'gaia_predictions.csv.gz', CAT/'predicted_summary.csv.gz', CAT/'rank_sources.csv.gz',
               CAT/'rank_peaks.csv.gz', CAT/'transfer_tests.csv.gz', CAT/'rank_review.csv',
               CAT/'arc_frames.csv.gz', CAT/'arc_rates.csv.gz',
               CAT/'arc_review.csv', CAT/'arc_counts.csv', CAT/'wider_summary.csv', CAT/'wider_matches.csv']),
     evidence('opportunity','numerical_test','Signed pulse tests on sources with no matched NSS solution selected by potential repeat coverage.',
              'Nominal box S/N at least six in quadrature at two or more observed conjunctions on one or more OpenOrbit draws. The noise is measured on TESS data.',
              'Compared by exact DR4 ID. Reconstructed the overlapping Gaia and TESS predictions, repeated the signed tests on calibrated images and checked the maxima over stars.',
              [CAT/'opportunity_input.csv', CAT/'opportunity_predictions.csv.gz', CAT/'opportunity_fixed.csv.gz',
               CAT/'opportunity_visits.csv.gz', CAT/'opportunity_rank_sources.csv.gz', CAT/'opportunity_rank_peaks.csv.gz',
               CAT/'opportunity_lens_fits.csv.gz', CAT/'opportunity_images.csv.gz', CAT/'opportunity_rates.csv.gz',
               CAT/'opportunity_native_fits.csv.gz', CAT/'opportunity_native_visits.csv.gz', CAT/'opportunity_forecasts.csv.gz',
               CAT/'opportunity_held.csv.gz', CAT/'opportunity_orbits.csv', CAT/'opportunity_shapes.csv.gz',
               CAT/'opportunity_pairs.csv.gz', CAT/'opportunity_extremes.csv', CAT/'opportunity_population.csv.gz',
               CAT/'opportunity_review.csv.gz', CAT/'opportunity_counts.csv']),
     evidence('draws','numerical_test','Original and enlarged samples of physically scaled positive and negative templates and their maxima.',
              'Targets without checked NSS solutions, FLAME scale inputs and usable TESS sectors, plus the four controls. Selection varies by grid.',
              'Verified the potential crossings, exposure opportunities, signed ratings and empirical ranks. Reconciled injected epochs and prior triggers.',
              [CAT/'draw_sources.csv.gz', CAT/'draw_review.csv.gz', CAT/'draw_visits.csv.gz', CAT/'draw_counts.csv',
               CAT/'draw_extremes.csv', CAT/'draw_injection_cases.csv', CAT/'draw_injection_results.csv',
               CAT/'draw_sensitivity.csv', CAT/'draw_efficiency.csv', CAT/'dense_grid.csv.gz',
               CAT/'dense_review.csv.gz', CAT/'dense_visits.csv.gz', CAT/'dense_counts.csv', CAT/'dense_extremes.csv',
               CAT/'dense_injection_cases.csv', CAT/'dense_injection_results.csv', CAT/'dense_injection_summary.csv',
               CAT/'gravity_stars.csv.gz', CAT/'gravity_scales.csv.gz', CAT/'gravity_winners.csv.gz',
               CAT/'gravity_visits.csv.gz']),
     evidence('white_dwarf','numerical_test','Adaptive timing search and a separate native image analysis centered on Gaia predictions.',
              'Unflagged stars with a nominal white dwarf repeat S/N of at least six in the enlarged sample, alongside the four references.',
              'Reconciled the three distinct data sources, the adaptive batch and draw identities, the held predictions, and the matches to fresh injected templates.',
              [CAT/'wd_panel.csv.gz', CAT/'wd_batches.csv.gz', CAT/'wd_grid.csv.gz',
               CAT/'wd_injection_cases.csv', CAT/'wd_injection_epochs.csv', CAT/'wd_recovery_summary.csv.gz',
               CAT/'wd_scan_winners.csv.gz', CAT/'wd_scan_visits.csv.gz', CAT/'wd_scan_extremes.csv.gz',
               CAT/'wd_scan_comparison.csv.gz', CAT/'wd_scan_efficiency.csv.gz',
               CAT/'wd_input.csv', CAT/'wd_images.csv.gz', CAT/'wd_rates.csv.gz', CAT/'wd_predictions.csv.gz',
               CAT/'wd_native_fits.csv.gz', CAT/'wd_native_visits.csv.gz', CAT/'wd_forecasts.csv.gz',
               CAT/'wd_held.csv.gz', CAT/'wd_shapes.csv.gz', CAT/'wd_pairs.csv.gz', CAT/'wd_orbits.csv',
               CAT/'wd_review.csv.gz', CAT/'wd_counts.csv', CAT/'wd_extremes.csv', CAT/'wd_population.csv.gz']),
     evidence('sampled','numerical_test','Joined samples of fixed pulse times, native image remeasurements and archival checks.',
              'Both signs at the indicated sampled clock hypotheses. Prospective sectors are conditional on a fixed extrapolation and published planning data.',
              'Rebuilt the exact model links, measured and unobserved windows, image and Gaia comparisons, projected contact intervals and time conversions.',
              [CAT/'pulse_panel.csv', CAT/'pulse_links.csv', CAT/'wd_clocks.csv', CAT/'wd_clock_links.csv',
               CAT/'pulse_input.csv', CAT/'pulse_images.csv.gz', CAT/'pulse_rates.csv.gz',
               CAT/'pulse_profiles.csv.gz', CAT/'pulse_visits.csv.gz', CAT/'aligned_orbits.csv', CAT/'alignment_changes.csv',
               CAT/'wd_clock_profiles.csv.gz', CAT/'wd_clock_visits.csv.gz', CAT/'wd_clock_orbits.csv',
               CAT/'pulse_location_summary.csv.gz', CAT/'pulse_location_pairs.csv.gz',
               CAT/'wd_location_summary.csv.gz', CAT/'wd_location_pairs.csv.gz',
               CAT/'extra_light_targets.csv.gz', CAT/'pulse_light_tests.csv.gz', CAT/'pulse_light_links.csv.gz',
               CAT/'aligned_ca_orbits.csv.gz', CAT/'wd_ca_orbits.csv.gz',
               CAT/'ztf_pulse_tests.csv.gz', CAT/'ztf_wd_tests.csv.gz',
               CAT/'pulse_review.csv.gz', CAT/'pulse_counts.csv', CAT/'pulse_calendar_sources.csv',
               CAT/'pulse_calendar_links.csv', CAT/'pulse_calendar_windows.csv']),
     evidence('lens','numerical_test','Signed, physically scaled pulse tests and predictions at withheld epochs.',
              'Native TESS images for the fixed set with measurable timing tests. The selection and available imaging condition the comparisons.',
              'Checked both signs, masks, measured and missing epochs, constrained Gaia fits and per-star and sample maxima.',
              [CAT/'lens_sources.csv.gz', CAT/'lens_fits.csv.gz', CAT/'lens_visits.csv.gz', CAT/'lens_forecasts.csv.gz',
               CAT/'lens_predictions.csv.gz', CAT/'lens_population.csv.gz', CAT/'lens_review.csv.gz', CAT/'lens_counts.csv',
               CAT/'lead_lines_tests.csv.gz', CAT/'lead_lines_grid.csv.gz', CAT/'lead_blend_summary.csv', CAT/'lead_blend_profiles.csv', CAT/'lead_orbits.csv', CAT/'lead_orbit_visits.csv', CAT/'lead_orbit_held.csv', CAT/'lead_location_summary.csv.gz',
               CAT/'lead_detector_summary.csv.gz', CAT/'lead_rotation_tests.csv', CAT/'lead_flip_summary.csv.gz',
               CAT/'lead_neighbor_images.csv.gz', CAT/'lead_neighbor_visits.csv.gz', CAT/'lead_neighbor_summary.csv.gz',
               CAT/'lead_resolve_injections.csv.gz', CAT/'lead_resolve_summary.csv.gz',
               CAT/'lead_recovery_trials.csv.gz', CAT/'lead_recovery_summary.csv.gz',
               CAT/'lead_profile_bins.csv.gz', CAT/'lead_rear_summary.csv.gz', CAT/'lead_windows.csv', CAT/'followup_274625582.pdf']),
     evidence('archive','numerical_test','Spectroscopic velocity scale and direction checks and independent epochs of photometry.',
              'Available DR4 transit spectra, Gaia photometry, adjacent stars and ZTF DR24 fields. Coverage and usable epochs differ between targets.',
              'Checked joins, direction tests, resampling and absence of in-window observations separately.',
              [CAT/'ca_orbits.csv.gz', CAT/'ca_comparisons.csv.gz', CAT/'arc_ca_comparisons.csv.gz',
               CAT/'rvs_templates.csv.gz', CAT/'rvs_profiles.csv.gz', CAT/'rvs_transits.csv.gz', CAT/'rvs_curves.csv.gz',
               CAT/'gaia_light_targets.csv.gz', CAT/'gaia_light_tests.csv.gz', CAT/'gaia_extra_tests.csv.gz',
               CAT/'coverage_routes.csv.gz', CAT/'coverage_light_targets.csv.gz', CAT/'coverage_light_samples.csv.gz',
               CAT/'coverage_links.csv.gz', CAT/'coverage_windows.csv.gz', CAT/'coverage_tests.csv.gz',
               CAT/'gaia_phase_links.csv.gz', CAT/'gaia_phase_stars.csv.gz', CAT/'gaia_phase_visits.csv.gz',
               CAT/'gaia_phase_clocks.csv.gz', CAT/'gaia_phase_extremes.csv.gz',
               CAT/'resolved_tests.csv.gz', CAT/'ztf_more_tests.csv.gz', CAT/'ztf_arc_tests.csv.gz',
               CAT/'beam_tests.csv.gz', CAT/'gaia_spectra.pdf']),
     evidence('external','numerical_test','Ground velocity checks on the sampled orbits and Gaia fits.',
              'Public GALAH DR4 measurements around the complete roster. Public APOGEE DR17, RAVE DR6 and LAMOST spectra for 61 selected stars, including previously studied observations.',
              'Verified visit matching, timing and quality masks, LRS velocity differences and the Keplerian predictions. Flagged velocities remain diagnostic only.',
              [CAT/'external_sources.csv', CAT/'external_visits.csv.gz', CAT/'external_coverage.csv',
               CAT/'external_times.csv', CAT/'external_galah.csv.gz', CAT/'external_hermes.csv.gz',
               CAT/'external_lrs.csv', CAT/'external_bands.csv', CAT/'external_ccf.csv.gz',
               CAT/'external_nodes.csv', CAT/'external_samples.csv', CAT/'external_velocity.csv',
               CAT/'external_predictions.csv', CAT/'external_differences.csv']),
     evidence('review','observation','Individual screening decisions, supporting diagnostics and event figures.',
              'TESS archive light curves and pixels and Gaia epoch data where available.',
              'Reviewed the retained leads and documented ambiguity from variable flux, timing and off-target signals.',
              [CAT/'README.md', CAT/'selection6.pdf', CAT/'index.html', CAT/'highlights.csv', CAT/'inspect.html',
               CAT/'inspection.csv', CAT/'edge/dispositions.csv',
               CAT/'faint/dispositions.csv', CAT/'edge/atlas.pdf', CAT/'faint/atlas.pdf',
               CAT/'faint/tic293339885.pdf', CAT/'tic232617745.pdf', CAT/'nss_repeats.pdf',
               CAT/'swept_pulses.csv', CAT/'asteroid_15283.pdf', CAT/'ztf_coverage.csv',
               CAT/'eclipse_contrasts.csv', CAT/'image_apertures.csv.gz', CAT/'s108_visits.csv',
               CAT/'flanks.pdf', CAT/'flanks.csv', CAT/'flank_visits.csv.gz', CAT/'revisited.pdf',
               CAT/'single_shapes.csv', CAT/'single_orbits.csv', CAT/'single_residuals.csv',
               CAT/'asteroid_3477.csv', CAT/'minor_planets.csv', CAT/'minor_planet_matches.csv',
               CAT/'crossings.csv', CAT/'crossings.pdf', CAT/'edge_apertures.csv', CAT/'epoch_checks.csv',
               CAT/'epoch_visits.csv', CAT/'moving_flux.csv', CAT/'dispositions.csv', CAT/'review.csv',
               CAT/'atlas.csv', CAT/'atlas.pdf', CAT/'asteroids.csv', CAT/'asteroids.pdf',
               CAT/'additional_checks.pdf', CAT/'asteroids_additional.csv', CAT/'baseline_checks.csv',
               CAT/'season_test.csv', CAT/'season_visits.csv', CAT/'season_recovery.csv',
               CAT/'season_comparison.csv', CAT/'paired.csv', CAT/'paired_visits.csv', CAT/'tic274625582.pdf',
               CAT/'timing_2027.csv', CAT/'waveforms.csv', CAT/'waveforms.pdf']),
     evidence('wide','numerical_test','Signed TESS comparisons and source-level decisions at cutoff.',
              'All stars with usable TESS photometry. Detailed checks on the 19 wide triggers without an NSS solution. The seasonal sample is separate.',
              'Reconciled trigger, clock, CCD, motion and source identifiers including both signs, coverage gaps, and ground links. The published tables retain the held forecasts and the clock-specific failures.',
              [CAT/'final_candidates.csv', CAT/'nss_status.csv.gz', CAT/'wide_targets.csv.gz', CAT/'wide_counts.csv',
               CAT/'wide_clocks.csv.gz', CAT/'wide_visits.csv.gz', CAT/'wide_panel.csv', CAT/'wide_bias_tests.csv.gz',
               CAT/'wide_bias_visits.csv.gz', CAT/'gravity_extra_stars.csv.gz', CAT/'gravity_extra_winners.csv.gz',
               CAT/'rise_sources.csv', CAT/'rise_checks.csv', CAT/'rise_counts.csv', CAT/'rise_detector_links.csv.gz',
               CAT/'rise_detector_summary.csv.gz', CAT/'rise_detector_visits.csv.gz', CAT/'sky_stability.csv',
               CAT/'sky_folds.csv.gz', CAT/'sky_predictions.csv.gz', CAT/'nss_followup.csv', CAT/'nss_reversals.csv',
               CAT/'held_location_clocks.csv.gz', CAT/'held_location_summary.csv.gz', CAT/'held_context_tests.csv.gz',
               CAT/'held_aperture_tests.csv.gz', CAT/'held_ensemble_summary.csv.gz', CAT/'held_detector_summary.csv.gz',
               CAT/'ztf_held_tests.csv.gz', CAT/'ztf_held_links.csv.gz', CAT/'pipeline_common.csv.gz',
               CAT/'pipeline_difference.csv.gz', CAT/'pipeline_summary.csv.gz',
               ROOT/'scripts/search/selection6/WIDE.md', ROOT/'scripts/search/selection6/FOLLOWUP.md']),
     evidence('trials','numerical_test','Trial metadata, parent digests and file checks in the pinned MCEG reader.',
              'Completed trials in the final lineage. Incomplete attempts are listed outside the scientific result.',
              'Rechecked all retained files in the local store and all paths kept by reference. Reviewed historical snapshots.',
              [ev/'trials.json',ev/'README.md',ROOT/'scripts/search/selection6/README.md'])]
    for p in proofs:
        subject.update({v['source']:v['sha256'] for v in p['artifacts']})
    claims=[
     ('coverage','numerical_verification',f'{n:,} selected stars contributed {d:,} usable TESS star-sector pairs.',
      'The archived data through this reduction, using distinct DR4 source IDs in the FITS subset. Sector 111 coverage is partial.', 'supported',['sample','search','trials'],
      [f"The four target lists contain {counts['targets']:,} unique stars including {fresh['targets']:,} outside earlier selections.",
       f"Of {absent['targets']:,} stars with no matched DR4 NSS solution, {absent['with_data']:,} contributed at least one usable sector."]),
     ('recovery_controls','numerical_verification','All four previously selected systems have positive repeated matches.',
      'With the recorded OpenOrbit clocks and filters. No change to earlier classifications.', 'supported',['controls','search','trials'],
      ['The blind search recovers three BLS signals and the longer-period signal with a sampled orbit stack.',
       'The detected width for TIC 63082902 retains seven positive cycles after masking the one asteroid-contaminated center.']),
     ('motion','numerical_verification','Moving-object coincidence and suppression tests cover individual epochs of the additional detector searches.',
      'Connected intervals of selected events in each star and sector. Tests exclude neither unresolved contaminants nor smaller catalogued or uncatalogued bodies.', 'supported',['detector','trials'],
      [f"{passes['all_tests']} windows form {passes['all_groups']} groups. In {passes['attenuated_groups']} groups a positive excess of at least three fell below three in absolute signal-to-noise in both flexible track fits, with evidence for directed motion.",
       f"{hidden['attenuated_groups']} such groups belong to stars without a DR4 NSS solution. A result at one epoch does not decide the origin of any other pulse."]),
     ('sensitivity','numerical_verification','Conditional recovery was measured at three heights for each of the two tested pulse families.',
      'Conditional on photometry and a usable placement in the deterministic stratified sample.', 'supported',['search','recovery','trials'],
      [f"{r['method']} has {r['tested']} eligible injection locations from {r['selected']} selected stars." for r in survey_recovery]),
     ('timing','numerical_verification','The Gaia-only predictions were evaluated on TESS light curves and compared with their signed, variable-epoch alternatives.',
      'Follow-up of the selected stellar systems with a local covariance approximation. The timings used to choose the search sample can be correlated with the test data.',
      'supported',['epochs','lens','detector','trials'],
      [f"Re-evaluated {timing['predictions']:,} orbital predictions for {timing['stars']:,} stars, {timing['joint']:,} with joint velocity fits.",
       f"The signed timing search measured {ranks['measured']} stars. Per-star rotation fractions at most 0.01 occurred for {ranks['rise']} rises and {ranks['dip']} dips.",
       f"Of the {checks['arc_frames']['requested']} requested images by sector, {checks['arc_frames']['usable']} have native PRF fits including {checks['arc_frames']['cropped']} with a cropped fixed border.",
       f"The physical template review retained both directions at {grid['rows']//2} stars, including unmeasured cases."]),
     ('coverage_selected','numerical_verification','The signed Gaia timing search extends to 499 additional stars with potential TESS repeats and no matched DR4 NSS solution.',
      'The selection uses potential coverage and empirical noise without requiring an observed brightening. It is a subset of the original survey.',
      'supported',['opportunity','sample','detector','epochs','trials'],
      [f"The set has {opportunity['stars']} stars with no matched NSS solution. Its 133 overlapping sources and four controls agree exactly with the previous Gaia and TESS predictions.",
       f"Native image repeats could be measured on {opportunity['available']} of these stars including {added['available']} additional stars.",
       f"The positive three-event screen including season prediction selected {opportunity['forecast']} such stars. The separate two-event screen selected {opportunity['double_clean']}.",
       'The measured scatter, photometric products and archived fields condition these figures. The tests do not provide a survey false-alarm rate.']),
     ('sampling','numerical_verification','The search also tested sampled orbital clocks before adjusting the timing to the Gaia-only epoch fit.',
      'Each set includes four references. Injected and observed signals use separate streams of orbital draws. The adaptive WD comparison conditions on predicted repeat sensitivity and available photometry.',
      'supported',['sample','draws','white_dwarf','sampled','trials'],
      [f"The initial sample has {checks['draw_search']['stars']-4:,} nonreference stars with a positive orbital draw. The denser calculation includes {checks['dense_grid']['stars']-4:,} nonreference stars.",
       f"The denser physical repeat rule passed {dense_counts.get('missing_nss.repeat.1',0)} positive and {dense_counts.get('missing_nss.repeat.-1',0)} negative cases in the missing-NSS sample.",
       f"The gravity comparison includes the remaining {gravity['stars']-4} nonreference sources with photometry. The {gravity['eligible']} with at least one positive covered model include {gravity['repeated']} with repeat coverage. The template masses and radii are hypothetical.",
       f"The white dwarf set adds {checks['wd_panel']['added']} sources to the earlier coverage tests. Its adaptive grid has {checks['wd_grid']['templates']:,} templates. The Gaia-centered seasonal screen passed {white['forecast']} nonreference positive cases.",
       f"After excluding pre-existing matched triggers, the same white dwarf injections were recovered through all physical reading cuts in {small['reviewed']}/{small['trials']}, {dense['reviewed']}/{dense['trials']} and {adaptive['selected']}/{adaptive['trials']} cases on successively larger grids.",
       'The injection denominator can vary by grid. A missed injected clock does not establish a lack of real pulses.']),
     ('gaia_visits','numerical_verification','Gaia G measurements were tested for repeated flux changes near the combined set of proposed conjunctions.',
      'Tests condition on recorded centers and widths, quality masks, available samples and choice of source. They do not measure the overall false alarm rate.',
      'supported',['archive','draws','opportunity','trials'],
      [f"The unified set has {phases['clocks']:,} clocks on {phases['stars']:,} stars. The strict mask merges {phases['merged']:,} excess transits within one minute. It gives repeat coverage at {phases['strict_repeats']:,} clocks.",
       f"After repeating the maximum across nonreference rise proposals, {large_g['ge']} of {large_g['trials']} phase shifts matched or exceeded the strongest recorded score. The corresponding missing-NSS comparison gave {hidden_g['ge']} of {hidden_g['trials']}.",
       'The same fractional shift is used across all clocks for a star. This correction does not include other choices in the broader search.']),
     ('selected_times','numerical_verification','The two signs at the chosen sampled pulse times were linked to independent Gaia timing fits and native TESS comparisons.',
      'The 309 stars include the controls. Cases may repeat across methods, observations or proposals. Timing extrapolations include disfavored hypotheses.',
      'supported',['sampled','draws','white_dwarf','archive','detector','trials'],
      [f"The {checks['pulse_review']['tests']:,} signed clock tests have {checks['pulse_panel']['links']+checks['wd_clocks']['links']:,} links to input maxima.",
       f"After the timing, image, shape and scale checks, the primary missing-NSS set includes {positive['stars']} distinct sources on the positive side and {negative['stars']} on the negative side.",
       f"Nominal contact windows on the proposed TESS detectors form {checks['pulse_calendar']['planned']} groups across timing hypotheses, including {checks['pulse_calendar']['interior']} groups passing the sector and detector margin checks.",
       'Timing selections and imaging checks share observations. A position on a planned detector is not a measurement.']),
     ('external_velocity','numerical_verification','The velocity checks separate associations and flagged visits, paired observations and competing optical ephemerides.',
      'Available archive epochs with absolute or relative velocity predictions. The sampled primary axis assumes negligible companion light.',
      'supported',['external','sampled','epochs','archive','trials'],
      [f"Within the 61-star panel {visits['clean_visits']} of the {visits['associated']} associated visits to LAMOST, APOGEE or RAVE pass these quality masks.",
       f"The independent GALAH catalogue provides usable measurements for {visits['galah_clean_no_nss']} selected stars without a final NSS solution.",
       f"The two positive sampled TIC 35203957 clocks predict {float(shifts[0]['predicted']):+.1f} and {float(shifts[1]['predicted']):+.1f} km/s of velocity change. Registering the LRS spectra gives {float(lrs['shift']):+.1f} km/s. Both observations have caveats.",
       f"The empirical RVS templates recover the velocity direction of all four controls on the full band. There are {checks['external_templates']['cases']} mask, band, template and clock combinations. This is a sensitivity check on the same exposures.",
       'A mismatch can point to a wrong orbit, a luminous companion, an identification problem or a velocity measurement problem.']),
     ('period_pairs','numerical_verification','Allowing a free phase while retaining period consistency gives different results from matching a common orbital realization at both peaks.',
      'Positive and negative clocks in TESS without a final NSS solution. Local ranks and timing criteria are conditional on the searched sample.',
      'supported',['peak_pairs','detector','trials'],
      [f"On the {absent['with_data']:,} TESS sources without a DR4 NSS solution, {a['ranked_stars']} rising and {b['ranked_stars']} dimming sources pass the signed local and rank tests.",
       f"Allowing a phase moment approximation leaves {a['strict_stars']} and {b['strict_stars']} respectively. Requiring one shared sample at both anchors leaves {a['direct_stars']} and {b['direct_stars']}.",
       f"The follow-up panel includes 73 sources. On the positive side {readings['persistent']} nonreference sources retain repeat and flank support on native images and {readings['consistent']} also pass the fixed-clock timing comparison."]),
     ('earlier_missions','numerical_verification','Kepler and K2 data provide earlier observations of selected systems, including stars without TESS coverage.',
      'Earlier long-cadence observations and fixed-clock forecasts on the common sample.',
      'supported',['earlier','peak_pairs','trials'],
      [f"Of 1,236 unique positional and magnitude matches, {earlier['usable']:,} have usable measurements, including {earlier['missing_nss']} without a DR4 NSS solution and {earlier['outside']} without usable TESS observations.",
       f"On {transfer['stars']:,} stars observed by both programs there are {transfer['tests']:,} clock and photometric band tests across the two directions, including repeated use of the same exposures.",
       f"Checked {history['tests']} earlier-mission clock hypotheses on {history['stars']} stars. Local repeat and timing support must be read separately from numerical or physical identification."]),
     ('absence_screen','numerical_verification','The wide positive screen leaves no source without a DR4 NSS solution that meets all recorded criteria including unflagged orbital parameters.',
      'Usable TESS data for 9,795 distinct sources with no matched NSS solution, evaluated at the saved clocks. No physical completeness claim.',
      'supported',['wide','sampled','peak_pairs','review','trials'],
      ['The 28 rule triggers reduce to 19 distinct stars and 19 distinct clocks. Eleven pass image repetition and four retain support including time correlations and both sides of the pulse.',
       'Only TIC 56033923 retains deblending, timing, scale, position and CCD support. Its OpenOrbit flag sum is 17. Repeated rules and shared images do not constitute independent evidence.',
       'The separate seasonal panel has 133 stars without NSS solutions. The signed forecast screen has zero positive and one negative pass in that group. Three of four controls pass on the positive side.',
       'Seven single-epoch constraints were aligned to their actual observation times before the final comparisons. The original and aligned measurements have distinct records.']),
     ('followup','numerical_verification','TIC 274625582 has a coherent positive TESS signal at a photometrically selected clock under a finite-size, dark-companion model.',
      'The selected central path and its season-by-season predictions. The survey did not prespecify this clock.',
      'supported',['lens','epochs','review','archive','external','trials'],
      [f"The full comparison has {fmt(full)}. When each season was withheld the combined measurement was {fmt(held)}.",
       f"The best-fitting unconstrained Gaia-only timing instead gives {fmt(free)}. Fitting the selected central path costs {float(full['delta']):.2f} in Gaia chi-square.",
       f"With the selected central signal injected into rotated TESS score maps, {recovery['may_2h']} of the {recovery['dense_ge']} trials matching or exceeding the observed score placed the May 2027 center within two hours. These are conditional recovery experiments.",
       'The single LAMOST LRS measurement has fiber bit 64 set and lacks the precision to adjudicate the competing timings.',
       'The companion flux test is sensitive to how the velocity centroid is measured. The Gaia data alone do not resolve its spectral contribution.',
       f"At the northern neighbor the ZTF r measurement is {pct('measured')} with comparison scatter {pct('scatter')}. The injection experiment recovered {pct('empirical')} from {pct('level')} assuming constant color and recurrence.",
       'The primary saturates in these ZTF images. The TESS positions overlap. Correlated visits, clock selection and unresolved flux leave the source uncertain.']),
     ('physical_identity','physical_validation','A new signal from this survey has secure localization, lensing mechanism and compact companion identity.',
      'Only systems beyond the four controls. No manuscript adoption.', 'unknown',['review','search','controls','epochs','opportunity','draws','white_dwarf','sampled','lens','archive','external','earlier','peak_pairs','wide','trials'],
      ['The survey selection alone does not establish independent localization or the identity of a companion.',
       'A new observation at a predicted epoch would help distinguish lensing from a blend, an instrumental excursion or periodic variability.'])]
    decision=['The permitted use is exploratory prioritization at the recorded epoch. Existing control classifications are preserved.',
             'The positive-control test, independent timing checks and injections support numerical interpretation within the specified domain.']
    model=build(inputs,proofs,desc,subject,claims,decision,limitations,env)
    emit(contract,model)
    emit(ev/'models.yaml',inventory)
    emit(ev/'tracking.yaml',tracking)
    assert load_contract(contract).model.id==model_id
    print(len(starts),'completed trials.',len(subject),'pinned files.')


if __name__=='__main__':
    main()
