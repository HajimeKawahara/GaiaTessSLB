"""Save diagnostic figures for high scoring pulses and the known control."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.pulse_search import ROOT, RESULTS, PROCESSED, fit_pulse, template

PLOTS=RESULTS/'plots';PLOTS.mkdir(exist_ok=True)

def event_plot(event):
    label=event['label'];c=float(event['center_btjd']);duration=float(event['duration_days'])
    with np.load(PROCESSED/f'{label}.npz') as z:data=dict(z)
    t=data['time'];y=data['flux'];fit=fit_pulse(t,y,c,duration)
    fig,axes=plt.subplots(3,1,figsize=(10,8),layout='constrained')
    axes[0].plot(t,y*1e3,'.',ms=2,color='0.3');axes[0].axvline(c,color='C3')
    axes[0].set(xlabel='BTJD (days)',ylabel='Relative flux (ppt)',title=f"{label}; score {float(event['score']):.2f}; orbit overlap {float(event['orbit_overlap_fraction']):.3f}")
    w=fit['half_window'];sel=np.abs(t-c)<w
    x=(t[sel]-c)/w;B=np.column_stack([np.ones(len(x)),x,x*x])
    residual=(y[sel]-B@fit['baseline'])*1e6
    axes[1].plot(t[sel]-c,residual,'.',ms=3,label='PDCSAP / corrected')
    if 'sap' in data:
        sf=fit_pulse(t,data['sap'],c,duration)
        if sf:axes[1].plot(t[sel]-c,(data['sap'][sel]-B@sf['baseline'])*1e6,'.',ms=2,alpha=.4,label='SAP')
    grid=np.linspace(-w,w,1000)
    axes[1].plot(grid,fit['amplitude_ppm']*template(grid,0,duration),color='C3',label='Pulse template')
    axes[1].set(xlabel='Time from fitted center (days)',ylabel='Detrended flux (ppm)');axes[1].legend(fontsize=8)
    for key in ['background','cx','cy']:
        if key not in data:continue
        val=data[key][sel];scale=np.nanstd(val)
        if scale>0:axes[2].plot(t[sel]-c,(val-np.nanmedian(val))/scale,'.-',ms=2,lw=.5,label=key)
    axes[2].axvspan(-duration/2,duration/2,color='C3',alpha=.1)
    axes[2].set(xlabel='Time from fitted center (days)',ylabel='Ancillary data (standardized)')
    if axes[2].lines:axes[2].legend(fontsize=8)
    fig.savefig(PLOTS/f'{label}_t{c:.2f}.png',dpi=130);plt.close(fig)


def main():
    events=list(csv.DictReader((RESULTS/'pulse_events.csv').open()))
    selected=[e for e in events if float(e['score'])>=6 and float(e['orbit_overlap_fraction'])>.001]
    for e in selected:event_plot(e)
    for sector,center in [(41,2424.734),(56,2843.449)]:
        event_plot({'label':f'slb3_s{sector:04d}','center_btjd':center,'duration_days':.6,'score':0,'orbit_overlap_fraction':0})
    print('Saved',len(selected)+2,'diagnostic figures')

if __name__=='__main__':main()
