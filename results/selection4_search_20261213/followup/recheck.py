from pathlib import Path
import json,csv
from collections import Counter
import numpy as np


def rd(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def j(path):
    return json.loads(path.read_text())


from scripts.search.selection4_parent import ROOT,OUT,dump
from scripts.search.selection3_review import clean
from scripts.search.selection4_orbits import sample
from scripts.common.pulse_search import fit_pulse, PROCESSED
events={r['source_id']:r for r in rd(OUT/'checks/coherence.csv') if r['tic_id'] in ['461334177','231121561','356241663','165992260']}
with (OUT/'new_sources.csv').open() as f:
 targets={r['source_id']:r for r in csv.DictReader(f) if r['source_id'] in events}
for sid,row in targets.items():
 e=events[sid]
 x=j(OUT/'screen/targets'/(sid+'.json'))
 ep=x['periodic']
 fits=next(r['fits'] for r in x['repeated_local_fits'] if r['event_id']==ep['event_id'])
 fits=sorted([r for r in fits if r['series']=='raw'],key=lambda r:r['center_btjd'])
 p0=ep['period_days']
 t0=ep['center_btjd']
 nom=float(e['period_days'])
 w=ep['duration_days']
 amp=float(e['mean_ppm']);err=float(e['error_ppm'])
 _,z=sample(row,262144)
 p=z['period'];d=z['duration']
 delta=np.zeros(len(p))
 for f in fits:
  delta=np.maximum(delta,abs((f['center_btjd']-z['t0']+p/2)%p-p/2))
 valid=z['usable']
 contact=valid & (delta<.5*(w+d))
 compatible=contact & (d>w/2.2)&(d<w/.4)
 aps=z['amplitude']*1e6
 out=dict(tic_id=e['tic_id'],source_id=sid,requested=262144,physical=len(p),trials_perturbation='Gaussian catalog covariance and stratified uniform cos(i). Counts depend on the adopted priors.',
    period=nom,search_period=p0,duration=w,measured_ppm=amp,formal_error=err,positive=int(valid.sum()),joint=int(contact.sum()),
    ns_bh=int((valid&z['usable_nsbh']).sum()),width_fit=int(compatible.sum()),matching_height=int((compatible&(1.5*aps>amp-2*err)).sum()),
    width_fit_max_ppm=float(aps[compatible].max()) if compatible.any() else None,
    width_fit_q995_ppm=float(np.quantile(aps[compatible],.995)) if compatible.any() else None)
 print(out,flush=True)
 if e['tic_id'] in ('461334177','231121561'):
  series={}
  for r in fits:
   k=r['sector']
   if k in series:continue
   meta=j(OUT/'sectors'/f"{sid}_s{k:04d}.json")['sector']
   with np.load(PROCESSED/(meta['label']+'.npz')) as f:
    series[k]=(meta['search_bin_days'],{key:f[key] for key in ['time','flux','sap']})
  def measure(period,dt,key):
   seq=[]
   for r in fits:
    cadence,data=series[r['sector']]
    tm=t0+r['cycle']*period+dt
    fit=fit_pulse(data['time'],data[key],tm,w,bin_days=cadence)
    if fit:seq.append((tm,fit['amplitude_ppm'],fit['error_ppm']))
   if len(seq)<len(fits)/2:return None
   t,a,er=np.array(seq).T
   def combine(s):
    iv=er[s]**-2
    return dict(epochs=len(iv),ppm=np.average(a[s],weights=iv),formal_snr=np.sum(a[s]*iv)/np.sqrt(iv.sum()))
   return dict(all=combine(slice(None)),early=combine(t<=np.median(t)),late=combine(t>np.median(t)))
  out['comparison']={}
  for key in ['flux','sap']:
   check=measure(p0,0.,key)
   catalog=measure(nom,0.,key)
   shifts=np.arange(-.5*p0,.5*p0,w/4)
   tests=[v['all']['formal_snr'] for dt in shifts if abs(dt)>w and (v:=measure(p0,dt,key))]
   out['comparison'][key]=dict(fitted=check,catalog_period_same_anchor=catalog,n_shift=len(tests),
                              stronger=sum(t>=check['all']['formal_snr'] for t in tests),
                              scope='Shifts use the same phase offset at every cycle and can overlap. The period was selected on these data.')
   print(key,out['comparison'][key],flush=True)
 dump(OUT/'followup'/(sid+'_compact_scale.json'),clean(out))
from scripts.search.selection4_parent import ROOT, OUT, read
from scripts.search import selection4_epoch as test
from scripts.fitting import fetch_candidate_epochs as get
sources=['531211901750497920','4656388660824690048']
events={r['source_id']:r for r in read(OUT/'screen/supplement.csv') if r['source_id'] in sources}
assert len(events)==2
with (OUT/'new_sources.csv').open() as f:
 targets={s['source_id']:s for s in csv.DictReader(f) if s['source_id'] in sources}
for sid in sources:
 get.SID=sid
 get.OUT=get.RAWOUT=OUT/'followup'/sid
 get.OUT.mkdir(exist_ok=True)
 response=get.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')
 print(sid,response['complete'],response.get('rows'),response.get('error'))
 if response['complete']:test.test(targets[sid],events[sid])
