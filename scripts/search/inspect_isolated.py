"""Inspect native-cadence profiles of the most nearly target-centered flashes."""
import csv, json
import numpy as np
from astropy.io import fits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.search.finish_sample import OUT
from scripts.common.archive import ROOT


def main():
    selected={'51035958','436528028'}
    sectors={(r['tic_id'],r['sector']):r for r in csv.DictReader((OUT/'searched_sectors.csv').open())}
    for e in csv.DictReader((OUT/'vetting_decisions.csv').open()):
        if e['tic_id'] not in selected:continue
        r=sectors[(e['tic_id'],e['sector'])];c=float(e['center_btjd']);duration=float(e['duration_days'])
        with fits.open(ROOT/r['path']) as h:
            d=h[1].data;good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&(abs(d['TIME']-c)<1)
            t=d['TIME'][good].astype(float);series={k:d[k][good].astype(float) for k in ['PDCSAP_FLUX','SAP_FLUX']}
        fig,axes=plt.subplots(2,2,figsize=(12,6),layout='constrained')
        for (name,y),axs in zip(series.items(),axes):
            y=y/np.nanmedian(y)-1;x=t-c;outside=abs(x)>.2;finite=np.isfinite(y)
            baseline=np.polyval(np.polyfit(x[outside&finite],y[outside&finite],2),x)
            residual=(y-baseline)*1e6
            for ax,width in zip(axs,[1.,.22]):
                ax.plot(x,residual,'.-',ms=2,lw=.4);ax.axvline(0,color='C3',alpha=.4)
                ax.set(xlim=(-width,width),xlabel='Offset from trigger (days)',ylabel=name+' (ppm)')
            near=(abs(x)<.2)&finite
            print(e['tic_id'],name,'cadence_minutes',np.median(np.diff(t))*1440,
                'peak_ppm',residual[near].max(),flush=True)
            table=[{'btjd':float(tt),'offset_days':float(xx),'residual_ppm':float(yy)} for tt,xx,yy in zip(t[near],x[near],residual[near])]
            (OUT/'pixels'/(e['event_id']+'_'+name+'_native.json')).write_text(json.dumps(table,indent=2)+'\n')
        fig.suptitle(f"TIC {e['tic_id']} / S{e['sector']} / BTJD {c:.6f}")
        fig.savefig(OUT/'pixels'/(e['event_id']+'_native.png'),dpi=130);plt.close(fig)

if __name__=='__main__':main()
