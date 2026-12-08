"""Native light curves and nominal-period recurrence checks for weak single events."""
import argparse, csv, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.pulse_search import prepare_spoc,fit_pulse,write_csv
from scripts.search.finish_sample import OUT

parser=argparse.ArgumentParser()
parser.add_argument('--round',type=int,default=3)
parser.add_argument('--indices',type=int,nargs='+',default=[406,452])
args=parser.parse_args()
selected=[r for r in csv.DictReader((OUT/f'review_round{args.round}.csv').open()) if int(r['review_index']) in args.indices]
assert len(selected)==len(set(args.indices))
targets={r['source_id']:r for r in csv.DictReader((OUT/'targets.csv').open())}
output=OUT/'single_event_followup';output.mkdir(exist_ok=True)
forced=[]
for e in selected:
 sid=e['source_id'];center=float(e['center_btjd']);duration=float(e['duration_days']);period=float(targets[sid]['period_days'])
 row=json.loads((OUT/'sectors'/f'{sid}_s{int(e["sector"]):04d}.json').read_text())['sector']
 data,meta=prepare_spoc(row,bin_days=1/1440)
 fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
 for name,color in [('flux','C0'),('sap','C1')]:
  if name not in data:continue
  x=data['time']-center;y=data[name];mask=np.isfinite(y)&(abs(x)<max(2.,3*duration));x=x[mask];y=y[mask]
  off=abs(x)>duration*.65
  if off.sum()<5:continue
  b=np.polyval(np.polyfit(x[off],y[off],2),x)
  for ax,width in zip(axes,[2.,max(.25,duration)]):
   ax.plot(x,(y-b)*1e6,'.',ms=2,alpha=.45,color=color,label=name);ax.set(xlim=(-width,width),xlabel='Offset (days)',ylabel='Residual (ppm)')
 axes[0].legend();fig.suptitle(f'TIC {e["tic_id"]} / S{e["sector"]} / BTJD {center:.6f}: native cadence')
 fig.savefig(output/f'{e["event_id"]}_native.png',dpi=130);plt.close(fig)
 for path in sorted((OUT/'sectors').glob(sid+'_s*.json')):
  item=json.loads(path.read_text())
  if not item.get('complete'):continue
  row=item['sector'];d,_=prepare_spoc(row,bin_days=1/144);t=d['time']
  for n in range(int(np.floor((t.min()-center)/period)),int(np.ceil((t.max()-center)/period))+1):
   c=center+n*period
   if t.min()<=c<=t.max():
    f=fit_pulse(t,d['flux'],c,duration,bin_days=1/144)
    forced.append({**(f or {}),'event_id':e['event_id'],'tic_id':e['tic_id'],'sector':row['sector'],'cycle':n,'center_btjd':c,'fit_available':f is not None})
write_csv(output/f'nominal_period_checks_round{args.round}.csv',forced)
print('Single-event nominal recurrence checks',len(forced))
