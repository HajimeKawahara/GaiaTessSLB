"""Check all predicted pulses and independently image a time-spaced subset."""
import csv, json, os
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import numpy as np
os.environ['GAIA_TESS_BATCH']='compact_pilot_20261207'
from scripts.search.search_compact import OUT
from scripts.common.pulse_search import PROCESSED,fit_pulse,write_csv
from scripts.pixels.pixel_vet import inspect,plot

SID='4763604543604790272'
TARGET=OUT/'tic382044802';TARGET.mkdir(exist_ok=True)
result=json.loads((OUT/'targets'/f'{SID}.json').read_text());fit=result['periodic_result']
p=fit['period_days'];epoch=fit['center_btjd'];width=fit['duration_days']
rows=[]
for file in sorted((OUT/'sectors').glob(SID+'_*.json')):
    item=json.loads(file.read_text())
    if not item.get('complete'):continue
    sector=item['sector']
    with np.load(PROCESSED/(sector['label']+'.npz')) as d:
        time=d['time'];cadence=float(sector['search_bin_days'])
        for cycle in range(int(np.ceil((time.min()-epoch)/p)),int(np.floor((time.max()-epoch)/p))+1):
            center=epoch+cycle*p
            f=fit_pulse(time,d['flux'],center,width,bin_days=cadence)
            if not f:continue
            sap=fit_pulse(time,d['sap'],center,width,bin_days=cadence)
            row={k:v for k,v in f.items() if k not in ['baseline','half_window']}
            row.update(source_id=SID,tic_id='382044802',sector=sector['sector'],cycle=cycle,
                label=sector['label'],provenance=sector['provenance'],
                sap_amplitude_ppm=sap['amplitude_ppm'] if sap else None,sap_error_ppm=sap['error_ppm'] if sap else None,
                event_id=f"{sector['label']}_periodic_t{center:.6f}_d{width:.6f}")
            rows.append(row)
rows.sort(key=lambda r:r['center_btjd']);write_csv(TARGET/'all_predicted_pulses.csv',rows)
# Selection is by time, not measured positive amplitude.
indices=np.unique(np.rint(np.linspace(0,len(rows)-1,min(8,len(rows)))).astype(int))
selected=[rows[i] for i in indices];write_csv(TARGET/'pixel_check_events.csv',selected)
images=[];failures=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    futures={pool.submit(inspect,r):r for r in selected}
    for future in as_completed(futures):
        try:images.append(future.result())
        except Exception as exc:failures.append({'event_id':futures[future]['event_id'],'error':str(exc)})
for r in images:plot(r)
(TARGET/'pixel_checks.json').write_text(json.dumps({'selection':'Eight approximately equally spaced fully covered predicted epochs; no amplitude selection.','checks':images,'failures':failures},indent=2)+'\n')
print('All predicted fits:',len(rows),'independent image checks:',len(images),'failures:',failures,flush=True)
