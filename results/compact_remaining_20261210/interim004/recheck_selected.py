"""Reproduce targeted round-004 timing and local-cycle diagnostics from saved inputs."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.pulse_search import fit_pulse, template, PROCESSED
from scripts.search.expand_compact import SAMPLES

OUT = Path(__file__).resolve().parent
BATCH = OUT.parent
rows = list(csv.DictReader((OUT / 'selected_periodic_metrics.csv').open()))
parent = {r['source_id']: r for r in csv.DictReader((BATCH / 'targets.csv').open())}
checks = []
for r in rows:
    if r['tic_id'] not in {'20227700','65957236','374853169','155470087','251190573','280938109','334514675','281859121'}:
        continue
    sid = r['source_id']
    center, period = float(r['center_btjd']), float(r['period_days'])
    with np.load(SAMPLES / (parent[sid]['orbit_key'] + '.npz')) as z:
        good = z['usable'].astype(bool)
        epoch = z['t0'] + np.round((center-z['t0'])/z['period'])*z['period']
        delta = (epoch-center+period/2)%period-period/2
        checks.append(dict(tic_id=r['tic_id'], source_id=sid,
            selected_center_btjd=center, selected_period_days=period,
            usable_draws=int(good.sum()),
            predicted_minus_observed_days=np.percentile(delta[good],[2.5,16,50,84,97.5]).tolist(),
            conditional_timing_overlap=float(r['timing_overlap']),
            absolute_timing_offset_days=np.percentile(np.abs(delta[good]),[0,2.5,50,97.5,100]).tolist(),
            timing_note='Wrapped offsets; signed percentiles can cross the half-period boundary. Small usable-draw counts do not establish a robust timing exclusion.',
            expected_amplitude_ppm=(1e6*np.percentile(z['amplitude'][good],[2.5,50,97.5])).tolist(),
            expected_duration_days=np.percentile(z['duration'][good],[2.5,50,97.5]).tolist()))
    if r['tic_id'] not in {'20227700','155470087'}:
        continue
    cycles, sectors = json.loads(r['local_cycles']), json.loads(r['local_sectors'])
    fig, axes = plt.subplots(len(cycles),2,figsize=(12,3*len(cycles)),squeeze=False,layout='constrained')
    fits = []
    for axrow,cycle,sector in zip(axes,cycles,sectors):
        item = json.loads((BATCH/'sectors'/f'{sid}_s{sector:04d}.json').read_text())
        with np.load(PROCESSED/(item['sector']['label']+'.npz')) as z:
            t,y=z['time'],z['flux']
        c,d=center+cycle*period,float(r['duration_days'])
        fit=fit_pulse(t,y,c,d,bin_days=item['sector']['search_bin_days'])
        assert fit is not None
        m=np.abs(t-c)<fit['half_window'];t,y=t[m],y[m]
        x=(t-c)/fit['half_window']
        baseline=np.polynomial.polynomial.polyval(x,fit['baseline'])
        model=fit['amplitude_ppm']*template(t,c,d)
        axrow[0].plot(t-c,y*1e6,'.',ms=2)
        axrow[0].plot(t-c,baseline*1e6,'C1-')
        axrow[1].plot(t-c,(y-baseline)*1e6,'.',ms=2)
        axrow[1].plot(t-c,model,'C3-')
        for ax,yy in zip(axrow,[y*1e6,(y-baseline)*1e6]):
            low,high=np.percentile(yy,[1,99]);pad=(high-low)*.1
            ax.set(xlabel='Offset from fitted center (days)',ylabel='Flux (ppm)',ylim=(low-pad,high+pad))
            ax.axvspan(-d/2,d/2,color='C3',alpha=.07)
        axrow[0].set_title(f'S{sector}, cycle {cycle}, {item["sector"]["provenance"]}; before harmonic removal')
        axrow[1].set_title(f'Local quadratic residual; {fit["amplitude_ppm"]:.0f} +/- {fit["error_ppm"]:.0f} ppm (formal)')
        fits.append(dict(cycle=cycle,sector=sector,**{k:v for k,v in fit.items() if k not in ['baseline','half_window']}))
    fig.suptitle(f'TIC {r["tic_id"]}: fixed selected ephemeris and width; display limits only, all fit points retained')
    fig.savefig(OUT/'plots'/f'local_cycles_tic{r["tic_id"]}.png',dpi=140);plt.close(fig)
    (OUT/f'local_cycles_tic{r["tic_id"]}.json').write_text(json.dumps(fits,indent=2)+'\n')
(OUT/'timing_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
