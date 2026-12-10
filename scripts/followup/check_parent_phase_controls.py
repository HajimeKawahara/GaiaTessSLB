"""Fixed-period phase controls for weak full-parent triggers, not a global FAP."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import numpy as np
from scripts.common.pulse_search import PROCESSED, fit_pulse, write_csv
from scripts.followup.check_parent_survivors import BATCH, OUT
from scripts.search.expand_compact import read,dump


def check(row):
    sid=row['source_id'];p,c,d=[float(row[k]) for k in ['period_days','center_btjd','duration_days']]
    series=[]
    for path in (BATCH/'sectors').glob(sid+'_*.json'):
        item=json.loads(path.read_text())
        if not item.get('complete'):continue
        meta=item['sector']
        with np.load(PROCESSED/(meta['label']+'.npz')) as z:
            series.append((z['time'],z['flux'],meta['search_bin_days']))
    rows=[]
    for offset in np.r_[0.,np.linspace(-p/2,p/2,401,endpoint=False)]:
        epoch=c+offset;a=[];errors=[];cycles=[]
        for t,y,cadence in series:
            for cycle in range(int(np.floor((t.min()-epoch)/p)),int(np.ceil((t.max()-epoch)/p))+1):
                f=fit_pulse(t,y,epoch+cycle*p,d,bin_days=cadence)
                if f:
                    a.append(f['amplitude_ppm']);errors.append(f['error_ppm']);cycles.append(cycle)
        if not a:continue
        a=np.array(a);errors=np.array(errors);w=errors**-2
        rows.append(dict(offset_days=float(offset),fits=len(a),unique_cycles=len(set(cycles)),
            mean_ppm=float(np.sum(w*a)/np.sum(w)),formal_error_ppm=float(np.sum(w)**-.5),
            conditional_snr=float(np.sum(w*a)/np.sqrt(np.sum(w)))))
    observed=next(r for r in rows if r['offset_days']==0)
    controls=[r for r in rows if abs(r['offset_days'])>2*d and r['unique_cycles']>=max(3,.8*observed['unique_cycles'])]
    result=dict(tic_id=row['tic_id'],source_id=sid,observed=observed,controls=len(controls),
        controls_at_least_observed_snr=sum(r['conditional_snr']>=observed['conditional_snr'] for r in controls),
        controls_at_least_observed_amplitude=sum(r['mean_ppm']>=observed['mean_ppm'] for r in controls),
        note='Fixed selected period and width; offsets overlap, original search trials are omitted, and coverage varies. This is an empirical shape/noise diagnostic, not a calibrated false-alarm probability.')
    write_csv(OUT/f"phase_control_tic{row['tic_id']}.csv",rows)
    print(json.dumps(result),flush=True)
    return result


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('fork')) as pool:
        results=list(pool.map(check,read(OUT/'photometry_targets.csv')))
    dump(OUT/'phase_controls.json',results)
