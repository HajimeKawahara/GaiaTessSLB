"""Independent images at the candidate's predicted, not blind-search, epochs."""
import csv, json
from scripts.pixels.pixel_vet import inspect,plot
from scripts.search.finish_sample import OUT
from scripts.common.pulse_search import write_csv

output=OUT/'candidate_272090787'
results=[];errors=[]
for row in csv.DictReader((output/'forced_pulses.csv').open()):
    if row['fit_available']!='True':continue
    e=dict(source_id='5213080743808714112',tic_id='272090787',sector=row['sector'],
        center_btjd=row['center_btjd'],duration_days=.2296896746,
        event_id=f"candidate_tic272090787_s{int(row['sector']):04d}_cycle{row['cycle']}")
    try:
        result=inspect(e);plot(result);results.append({**result,'cycle':row['cycle'],'selection':'Forced at four-trigger ephemeris; not a blind detection'})
        print('CANDIDATE IMAGE',row['sector'],result['difference_offset_pixels'],result['independent_aperture_amplitude_ppm'],flush=True)
    except Exception as exc:errors.append(dict(event_id=e['event_id'],error=str(exc)))
write_csv(output/'forced_pixel_summary.csv',results)
(output/'forced_pixel_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
print('CANDIDATE IMAGES COMPLETE',len(results),'errors',len(errors),flush=True)
