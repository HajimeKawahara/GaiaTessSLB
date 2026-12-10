import csv,json
from pathlib import Path
from scripts.search.expand_compact import read,dump
from scripts.common.pulse_search import write_csv
B=Path('results/compact_remaining_20261210');F=B/'followup007';R=B/'review007'
SCOPE='Decision on the detected signal under the adopted Gaia-associated pulse search. Not a proof that the system contains no compact companion or undetectable SLB.'
# Observed morphology from the 21 extended light-curve sheets, in frozen row order.
notes='''Short isolated spike; time-resolved image follow-up.
Repeated long ramps tied to observing segments.
Broad recovery around a segment transition, with adjacent negative excursions.
Broad variable continuum before a deep dip.
Short isolated spike with very small Gaia timing overlap.
Asymmetric humps recurring on the observing-segment timescale.
Selected positive baseline next to a much deeper negative event.
Broad noisy hump at a segment discontinuity.
Repeated long observing-segment ramps.
Weak broad hump; independent image check.
Selected feature immediately precedes a large data gap.
Short isolated spike with very small Gaia timing overlap.
Noisy broad variation rather than a resolved isolated pulse.
Strong excursions and a short feature; independent image check.
Short positive feature; independent image check.
Multiple comparable short variations rather than a unique isolated pulse.
Persistent flux step across the selected time.
Broad decay from an observing-segment boundary.
Flux discontinuity at the mid-sector gap.
Selected spike lies on a very large segment-start recovery.
Broad recovery at an observing-segment start.
Segment-scale slope change around the selected feature.
Broad hump near a segment gap; independent image check.
Post-gap recovery and flux step.
Broad low-amplitude hump; independent image check.
Broad low-amplitude hump; independent image check.
Short late-sector feature; independent image check.
Asymmetric broad feature; independent image check.
Broad sinusoidal variation and a turning point in the local baseline.
Large gap and decay at the following segment start.
Short spike near the independent S70 artifact at BTJD 3227.87.
Positive feature immediately precedes a deep dip; independent image check.
Asymmetric sector-scale peak around BTJD 3676.
Peak and decay at the mid-sector gap around BTJD 3028.
Weak mid-sector hump; independent image check.
Weak mid-sector hump; independent image check.
Noisy transition with negative excursions; independent image check.
Short spike near another S82 event at BTJD 3545.24.
Rounded broad hump; independent image check.
Asymmetric sector-scale peak around BTJD 3676.
Recovery at an observing-segment start.
Broad step after a data gap.
Short spike on a changing continuum; independent image check.
Post-gap step.
Mid-segment ramp and step.
Selected feature is the end of a long ramp followed by a flux drop.
Short positive feature; independent image check.
Recovery at a segment start, followed by a long decay.
Abrupt late-sector flux drop with a positive residual before it.
Short isolated spike; independent image check.
One dominant short excursion on a broad variable continuum.
Positive baseline after a gap and before a deep eclipse.
Selected feature lies on a rapid ramp into a gap.
Broad plateau followed by a persistent step.
Sharp asymmetric feature at a continuum discontinuity; independent image check.
Short spike with very small Gaia timing overlap.
Short feature on a variable continuum; independent image check.
Weak broad noisy hump; independent image check.
Broad positive feature; independent image check.
Positive residual is the recovery after a gap.
Short feature on an observing-segment ramp; independent image check.
Broad asymmetric feature around the S108 background episode.
Short positive feature; independent image check.
Gap recovery followed by a plateau.
Selected feature lies at a step on a long sector-scale ramp.
Recovery after a gap followed by a long decline.
Positive residual directly follows a deep eclipse and gap.
Short isolated excursion with very small sampled Gaia timing support.
Narrow spike on an observing-segment-scale variable continuum.
Short positive feature; independent image check.
Short positive feature; independent image check.
Broad local hump embedded in strongly changing segment baselines.
Weak broad positive feature; independent image check.
Small positive residual on a very large segment-scale trend.
Short feature on a smoothly varying continuum.
Broad positive feature that depends strongly on pipeline correction.
Short positive feature; time-resolved image follow-up.
Short spike at a persistent flux step.
Short positive feature; independent image check.
Low-amplitude positive feature; independent image check.
Low-amplitude positive feature; independent image check.
Strong ramp into a mid-sector data gap.
Short positive feature; independent image check.
Isolated short excursion amid repeated long sector-scale ramps.
Positive residual adjacent to a deep eclipse.
Short positive feature; independent image check.
Rounded feature followed by a persistent flux decline; independent image check.
Strong asymmetric feature with a long decay; independent image check.
Multiple comparable short variations on a changing continuum.
Selected feature occurs on a steep baseline recovery.
Step to a persistent higher-flux plateau.
Asymmetric positive feature at a data gap.
Short positive feature; independent image check.
Mid-sector recovery and subsequent long decay.
Strong asymmetric peak at a data gap.
Short positive feature; time-resolved image follow-up.
Positive feature immediately precedes deep negative excursions and a gap.
Short feature on a strongly changing continuum; independent image check.
Broad asymmetric peaks recurring on the observing-segment timescale.
Weak feature on a long baseline decline; independent image check.
Short positive feature; time-resolved image follow-up.
Short excursion on a large changing continuum.'''.splitlines()
extended=read(R/'review_roundextended007.csv');assert len(notes)==len(extended)==102
ref={r['event_id']:r for r in read(F/'single_gaia_refined.csv')}
pixel={};pixel_batch={}
for batch in [F,F/'extended',F/'short_events']:
 for p in json.loads((batch/'pixel_results.json').read_text()):pixel[p['event_id']]=p;pixel_batch[p['event_id']]=batch
motion={json.loads(p.read_text())['event_id']:p for p in (F/'motion').glob('*.json')}
image_reasons={
'38425548':'Independent aperture becomes negative during a large background excursion; diffuse image residuals.',
'46482681':'The difference image contains a frame-wide gradient and stellar dipoles, with a large background rise; the aperture excess is not a clean target PSF.',
'139857617':'Independent aperture is negative; strong broad image gradient and background rise.',
'219248872':'The original excess is not reproduced in the independent aperture; target/neighbor dipoles accompany the background change.',
'349192821':'Positive and negative lobes around the target and neighboring stars indicate image motion; the independent excess is weak.',
'424864839':'Frame-wide column residuals and background variation dominate; no isolated target PSF excess.',
'157173270':'A positive/negative dipole surrounds the target and another star; the independent aperture has no significant positive event.',
'177114520':'A bright neighboring star dominates the dipolar residual; the target aperture is negative during a large background excursion.',
'224974998':'Both sectors show alternating positive/negative residuals around the stellar core, rather than a positive PSF. The broad selected duration is also inconsistent with jointly sampled Gaia pulse parameters.',
'219289016':'Frame-wide column residuals and a strong background excursion; the two event halves differ substantially.',
'229008677':'Column-wide residuals dominate and the independent aperture is negative during the background change.',
'233055799':'A negative central lobe and adjacent positive lobes, plus a spatial background gradient, accompany the broad background hump.',
'260432428':'The independent aperture does not reproduce the selected positive pulse; the image has a stellar dipole and structured residuals. The nearby eclipse alone was not used as a veto.',
'283229786':'Both sectors show opposite-sign lobes around the target; S82 becomes negative and S83 has only a weak independent excess.',
'32498861':'A clear stellar dipole is present; the independent aperture excess is weak and the background is changing.',
'287087441':'A frame-wide gradient and a target dipole accompany the large background excursion; the positive aperture signal is not a target PSF.',
'349091983':'Opposite-sign lobes around the target and a neighboring source; the independent excess is weak.',
'329865668':'The positive difference signal is at a bright star near the stamp edge, about four pixels from the target.',
'35245101':'The positive signal is an extended column gradient away from the target, accompanying a large background decay.',
'354775423':'Frame-wide column stripes dominate the difference image and track a background excursion.',
'369623533':'A strong positive/negative dipole at the stellar core is present in both event halves.',
'416813833':'Opposite-sign residuals around more than one source and a changing background; the independent excess is weak.',
'447194499':'Both sectors show stellar/neighbor dipoles; independent aperture residuals are negative or fail strict coverage.',
'466662080':'Both selected features have strong opposite-sign lobes around the stellar core and coincide with background/continuum changes.',
'68686170':'The weak positive image feature changes position between halves and is displaced from the target; the original pulse is not reproduced significantly.',
'364539931':'Independent aperture is 875 +/- 326 ppm rather than the original approximately 2700 ppm. The difference image is diffuse and background-dominated, without a reproducible positive target PSF; not retained as a robust candidate.',
'174201857':'The strong positive residual is at the bright source on the stamp edge, far from the target.',
'284277421':'A stellar dipole and a large background change dominate; independent aperture fails strict coverage.',
'350813192':'Weak diffuse residuals plus a bright edge source and a strong background ramp; no significant independent pulse.',
'300091812':'A strong opposite-sign stellar dipole is present and the independent aperture amplitude is consistent with zero.',
'366441319':'Target and neighbor residuals contain opposite-sign lobes; the independent pulse is weak.',
'422720955':'A frame-wide column gradient tracks a large background excursion; no positive target PSF.',
'443854301':'Mixed-sign residuals around the blended source and no significant independent pulse.',
'46119673':'The independent excess is below one formal sigma; the image halves do not show a stable positive target PSF.',
'453080115':'A strong stellar dipole is present; independent aperture amplitude is consistent with zero.',
'94351013':'The difference image and independent aperture are negative at the selected event.',
'92141337':'The positive core is accompanied by comparably strong negative lobes; strict independent-aperture coverage fails.'}
new=[]
for r,note in zip(extended,notes):
 e=dict(r);eid=e['event_id'];tic=e['tic_id'];e.update(vetting='not retained',vetting_scope=SCOPE,manual_lightcurve_review=True,morphology_note=note,review_round='007')
 if eid in motion:
  m=json.loads(motion[eid].read_text());a,z=m['bins'][0],m['bins'][-1]
  e.update(vetting_category='moving_image_source',reason=f"The positive residual moves from ({a['x']:.2f}, {a['y']:.2f}) to ({z['x']:.2f}, {z['y']:.2f}) pixels across the event. This is inconsistent with a fixed target-star pulse; moving-contaminant interpretation, without object identification.",motion_diagnostic=str(motion[eid]))
 elif eid in pixel:
  e.update(vetting_category='image_artifact_or_not_reproduced',reason=image_reasons[tic])
 elif tic=='427604606':
  e.update(vetting_category='correction_dependent',reason='Quartic fit gives 921 +/- 166 ppm in corrected flux but 290 +/- 158 ppm in SAP (conservative formal/HAC error). No jointly compatible Gaia draw among 46258 transiting point-lens draws. TESScut ZIP failed: no pixel rejection is claimed.')
 elif int(ref[eid]['joint_draws'])==0:
  e.update(vetting_category='not_supported_by_gaia_and_morphology',reason=note+' No jointly compatible sampled Gaia point-lens draw in the refined amplitude/duration/timing diagnostic. This is a conditional non-retention, not an absolute physical exclusion.')
 else:
  e.update(vetting_category='baseline_step_or_variable_shape',reason=note+' The positive template fits a baseline transition or broader variability, rather than a stable isolated pulse.')
 if eid in pixel:
  p=pixel[eid];f=p['strict_aperture_fit'];e['pixel_diagnostic']=str(pixel_batch[eid]/'pixels'/(eid+'.png'))
  e['independent_aperture_amplitude_ppm']=f['amplitude_ppm'] if f else '';e['independent_aperture_error_ppm']=f['error_ppm'] if f else '';e['strict_independent_coverage']=bool(f)
 e['refined_geometric_draws']=ref[eid]['geometric_draws'];e['refined_joint_draws']=ref[eid]['joint_draws']
 new.append(e)
priority_reasons={
'63841936':'The fitted positive plateau borders a much deeper eclipse and follows a changing baseline; no isolated pulse is resolved.',
'100738529':'The signal lies on a large monotonic observing-segment ramp rather than an isolated pulse.',
'139207332':'The selected residual immediately follows a very deep eclipse egress and represents its local-baseline recovery.',
'259232393':'The selected positive residual follows a deep dip and reflects the local recovery.',
'348476662':'The signal is a persistent step at a mid-sector gap with a long asymmetric tail.',
'370234198':'Large segment-scale ramps and steps repeat; the selected positive residual follows a negative excursion.'}
for r in read(R/'review_roundpriority007.csv'):
 e=dict(r);eid=e['event_id'];tic=e['tic_id'];e.update(vetting='not retained',vetting_scope=SCOPE,manual_lightcurve_review=True,review_round='007')
 if eid in pixel:
  e.update(vetting_category='image_artifact_or_not_reproduced',reason=image_reasons[tic],pixel_diagnostic=str(pixel_batch[eid]/'pixels'/(eid+'.png')))
 else:e.update(vetting_category='baseline_step_or_variable_shape',reason=priority_reasons[tic])
 new.append(e)
assert len(new)==114 and len({r['event_id'] for r in new})==114
old=read(B/'status006/vetting_decisions.csv');assert len(old)==56
for e in old:
 if e['tic_id']=='364539931':
  e.update(vetting='not retained',vetting_category='weak_unlocalized_signal',reason=image_reasons[e['tic_id']],review_round='007',vetting_scope=SCOPE,pixel_diagnostic=str(F/'extended/pixels'/(e['event_id']+'.png')))
assert not ({r['event_id'] for r in old}&{r['event_id'] for r in new})
write_csv(R/'new_single_decisions.csv',new)
write_csv(B/'vetting_decisions.csv',old+new)
print('single decisions',len(old)+len(new))
