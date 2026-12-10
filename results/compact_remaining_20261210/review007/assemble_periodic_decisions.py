from pathlib import Path
import json
from scripts.search.expand_compact import read
from scripts.common.pulse_search import write_csv
B=Path('results/compact_remaining_20261210');F=B/'followup007';R=B/'review007'
SCOPE='Decision on the selected periodic signal under the adopted Gaia-associated search, not exclusion of all compact companions or low-amplitude SLBs.'
shape={
'59742810':'Two deep eclipses and broad surrounding variation dominate; the selected positive feature is not an isolated repeated lensing pulse.',
'58639941':'Eclipses and smooth phase-dependent variability; the selected broad positive feature follows this continuum.',
'121435233':'The selected positive feature is part of the eclipse-related folded structure.',
'273771479':'A sector outlier dominates the selected excess.',
'310785613':'The broad phase maximum is part of eclipse-related variability.',
'346717258':'Large broad variability on multiple timescales rather than isolated constant pulses.',
'444358358':'One asymmetric excursion or step dominates; no stable repeated pulse.',
'59611692':'Weak local excess with no isolated stable folded pulse.',
'251075427':'Large negative eclipses dominate and the selected positive residual follows eclipse-related baseline structure.',
'288392117':'Sector-dependent discontinuities dominate the selected excess.',
'381198782':'Deep eclipses and a sector excursion dominate the selected positive signal.',
'271773721':'The selected positive structure follows eclipse egress and local-baseline variation.',
'377606369':'The broad positive maximum follows a deep dip rather than forming an isolated pulse.',
'371219247':'Eclipse-dominated waveform; selected positive residual is not an isolated lensing pulse.',
'306769218':'Strong sinusoidal variation and negative excursions dominate.',
'120389368':'Weak positive folded structure without robust independent phase localization.',
'60146389':'Eclipse-related broad variation dominates.',
'269201241':'Smooth orbital modulation; residual folded profile does not show an isolated positive pulse.',
'255736788':'Broad contact-binary-like modulation; no detached isolated positive pulse.',
'293833234':'Eclipse-related phase structure rather than an isolated positive pulse.',
'302978379':'Smooth sinusoidal modulation; harmonic residual is approximately flat.',
'154792332':'Repeated broad positive and negative oscillations, rather than isolated pulses.',
'453487':'Very large eclipse-related variation dominates the fitted positive residual.',
'211872512':'Multiple comparable humps and rapid variability; selected maximum is not isolated.',
'446487018':'Nonrepeating sharp steps and ramps dominate.',
'387547652':'Broad multiple humps and a strongly changing negative continuum.',
'320371159':'Very large segment/gap-related excursions; no stable isolated pulse.',
'303911595':'Weak local excess without a stable isolated pulse.',
'143150847':'Bipolar heartbeat-like shape: positive and negative lobes of comparable amplitude.',
'111380533':'The selected positive feature belongs to an eclipse-related broad waveform.',
'446738470':'Broad variable continuum; folded residual median has no stable isolated peak.',
'397896402':'Eclipse-related waveform rather than an isolated positive pulse.',
'295062122':'Deep eclipses and observing-segment ramps dominate the selected feature.',
'197084207':'Smooth sinusoidal variability with approximately flat harmonic residual.',
'73088974':'Broad contact-binary-like modulation; no isolated pulse.',
'112471028':'Large ramps at observing gaps and inconsistent cycle amplitudes.',
'214651448':'Two covered cycles contribute very differently; rough spikes lie on a broad varying negative baseline, with excess far above the nominal lensing scale.',
'75007121':'Two-cycle broad continuous variability, with excess far above the nominal lensing scale.'}
specific={
'260690868':('gaia_amplitude_and_variable_shape','The folded curve contains comparable adjacent oscillations. Quartic selected-width fits are 1250 +/- 180 ppm in corrected flux and 1019 +/- 188 ppm in SAP. The refined Gaia timing-compatible point-lens amplitude reaches only 217 ppm before the generous factor of two; only three joint tail draws survive the original quadratic-amplitude 3-sigma test. This is not a robust Gaia-associated lensing interpretation.'),
'198278974':('broad_variability_and_baseline_sensitivity','The apparent peak is a smooth approximately 2-day hump, not the predicted approximately 0.194-day pulse. At the predicted duration the quartic fits are 33 +/- 20 ppm and 44 +/- 22 ppm in corrected/SAP flux; no sampled orbit jointly explains all original selected pulses.'),
'167474385':('not_reproduced_in_independent_photometry','Original strict quadratic mean is 708 +/- 143 ppm, but the selected-width quartic SAP result is 222 +/- 147 ppm. Independent cutout photometry across all nine strictly covered epochs is 78 +/- 176 ppm. No robust repeated target pulse remains. This does not exclude a weaker lensing signal.'),
'447362994':('gaia_amplitude_and_variable_shape','Folded light curve has broad variable structure and a negative excursion, with strongly epoch-dependent amplitudes. At the predicted duration the quartic SAP excess is 566 +/- 185 ppm. No jointly compatible refined Gaia draw explains the original amplitude and all epochs; 11/281 fixed-period phase controls are at least as strong, without accounting for the additional search trials.'),
'11302807':('gaia_amplitude_and_extraction_sensitivity','No isolated stable pulse is resolved in the zoomed fold. The selected-width quartic result changes from 1165 +/- 266 ppm in corrected flux to 961 +/- 363 ppm in SAP. Only one extreme joint Gaia draw survives the generous original-amplitude diagnostic; the typical timing-compatible predicted amplitude is about 51 ppm. The shorter predicted duration is unresolved by the strict fit, not a nondetection.')}
timing={r['tic_id']:r for r in json.loads((F/'gaia_timing.json').read_text())}
mismatched={'273771479','310785613','59611692','288392117','306769218','120389368','60146389','303911595'}
new=[]
for r in read(R/'selected_periodic_metrics.csv'):
 e=dict(r);tic=e['tic_id']
 e.update(vetting='not retained',manual_lightcurve_review=True,review_round='007',vetting_scope=SCOPE)
 if tic in specific:cat,reason=specific[tic]
 else:cat,reason='variable_shape_or_baseline',shape[tic]
 if tic in mismatched:
  z=timing[tic];cat='gaia_timing_and_shape'
  reason+=f" With 65536 catalogue draws, none of {z['usable_any_mass_draws']} detached transiting point-lens draws overlaps the selected conjunction window; the smallest offset is {z['absolute_offset_days_min_q025_q50_q975'][0]:.3f} days. This is a conditional sampled check."
 e.update(vetting_category=cat,reason=reason)
 new.append(e)
assert len(new)==43
old=read(B/'status006/periodic_vetting.csv');assert len(old)==66
assert not ({r['source_id'] for r in old}&{r['source_id'] for r in new})
for e in old:
 if e['tic_id']=='439002789':
  e.update(vetting='not retained',vetting_category='weak_correction_dependent_signal',review_round='007',vetting_scope=SCOPE,
    reason='The approximately 311 +/- 52 ppm corrected-flux quadratic signal becomes 105 +/- 55 ppm in selected-width quartic SAP, and 53 +/- 61 ppm at the predicted duration. Previously checked independent images have dipolar residuals and do not provide a stable positive target PSF. Gaia timing can be compatible, but the observed residual is not a robust detection. Non-retention closes candidate triage; physical absence of a weaker SLB remains unestablished.')
write_csv(R/'new_periodic_decisions.csv',new);write_csv(B/'periodic_vetting.csv',old+new)
print('periodic decisions',len(old)+len(new))
