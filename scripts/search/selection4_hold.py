"""Check the other three nominal cycles of TIC 165313195 after the S22 trigger."""
from astropy.io import fits
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.search.selection4_parent import ROOT, OUT, dump
from scripts.common.pulse_search import PROCESSED, bin_series, robust_sigma, fit_pulse
from scripts.search.selection3_review import clean, write_table

DST = OUT/'followup'
TIC = '165313195'


def curves(record):
    source = record['source_id']
    sector = record['sector']
    meta = json.loads((OUT/'sectors'/f'{source}_s{sector:04d}.json').read_text())['sector']
    with np.load(PROCESSED/(meta['label']+'.npz')) as data:
        yield 'PDCSAP', data['time'], data['flux']
        yield 'SAP', data['time'], data['sap']
    with fits.open(ROOT/record['cutout_path']) as h:
        data = h[1].data
        valid = (data['QUALITY']==0)&np.isfinite(data['TIME'])
        t = data['TIME'][valid].astype(float)
        cube = data['FLUX'][valid].astype(float)
    x0,y0=record['target_pixel']
    y,x=np.indices(cube.shape[1:])
    radius = np.hypot(x-x0,y-y0)
    ok = np.all(np.isfinite(cube),axis=0)
    sky = np.nanmedian(cube[:,ok & (radius>3.3)],axis=1)
    for width in [1.25,1.6,2.,2.5,3.]:
        inside = ok & (radius<width)
        raw = cube[:,inside].sum(axis=1)-sky*inside.sum()
        time, values = bin_series(t,dict(flux=raw/np.median(raw)-1))
        yield f'{width:g} px',time,values['flux']


def main():
    files = sorted((OUT/'pixels').glob('tic'+TIC+'_s*json'))
    assert len(files)==4
    rng = np.random.default_rng(165313195)
    fig, axes = plt.subplots(4,3,figsize=(10.4,6.65),sharex=True,sharey='row')
    fig.subplots_adjust(left=.083,right=.985,top=.86,bottom=.13,wspace=.08,hspace=.23)
    table=[];trials={}
    for i,file in enumerate(files):
        rec=json.loads(file.read_text())
        s,c,w = rec['sector'],rec['center_btjd'],rec['duration_days']
        for name,t,y in curves(rec):
            local=fit_pulse(t,y,c,w)
            grid=np.arange(t.min(),t.max(),w/3)
            null=np.array([r['amplitude_ppm'] for x in grid if abs(x-c)>1.5*w and (r:=fit_pulse(t,y,x,w))])
            scatter=robust_sigma(null)
            amp=local['amplitude_ppm']
            table.append(dict(tic_id=TIC,sector=s,center_btjd=c,product=name,amplitude_ppm=amp,
                formal_error_ppm=local['error_ppm'],off_window_mad_sigma_ppm=scatter,
                windows=len(null),at_least_as_bright=int(sum(null>=amp))))
            if s!=22:
                trials.setdefault(name,[]).append((amp,scatter,null))
            show=['PDCSAP','SAP','2.5 px']
            if name not in show:
                continue
            j=show.index(name)
            ax=axes[i,j]
            dt=t-c
            use=abs(dt)<1.1
            baseline=np.polynomial.polynomial.polyval(dt[use]/local['half_window'],local['baseline'])
            v=(y[use]-baseline)*1e6
            ax.axvspan(-w*12,w*12,color='#e8ac4e',alpha=.23,lw=0)
            ax.axhline(0,color='#738693',lw=.6)
            ax.scatter(dt[use]*24,v,s=6,color='#194b66',linewidths=0)
            ax.set_xlim(-24,24)
            ax.set_xticks([-24,-12,0,12,24])
            ax.text(.96,.87,f'{amp:+.0f} ppm',ha='right',va='center',transform=ax.transAxes,
                    fontsize=9,color='#183949',bbox=dict(fc='white',alpha=.85,ec='none',pad=1))
            if i==0:
                ax.set_title(['TESS-SPOC PDCSAP','TESS-SPOC SAP','Independent aperture · 2.5 px'][j],fontsize=10,pad=7)
            if j==0:
                ax.set_ylabel(f'S{s}\nppm',fontsize=9)
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(labelsize=8)
    fig.text(.083,.946,'TIC 165313195    /    Four nominal conjunction windows',fontsize=15,weight='bold',color='#183949')
    fig.text(.083,.907,'The S22 trigger sets the epoch. Shading marks 12 h at the Gaia period of 180.02984 d.',fontsize=10)
    fig.text(.53,.063,'Hours from extrapolated pulse center',ha='center',fontsize=10)
    fig.text(.53,.018,'Each panel uses a local quadratic baseline. Apertures share the same exposures.',ha='center',fontsize=9)
    fig.savefig(DST/'tic165313195_windows.png',dpi=165)
    plt.close(fig)
    output={}
    for name,rows in trials.items():
        weight=np.array([scatter**-2 for amp,scatter,null in rows])
        actual=np.average([amp for amp,_,_ in rows],weights=weight)
        mock=np.average([rng.choice(null,50000) for _,_,null in rows],axis=0,weights=weight)
        output[name]=dict(mean_ppm=actual,empirical_scatter_ppm=robust_sigma(mock),
                          greater_fraction=float(np.mean(mock>=actual)))
        print(name,round(actual),round(robust_sigma(mock)),round(output[name]['greater_fraction'],4))
    write_table(DST/'tic165313195_apertures.csv',table)
    dump(DST/'tic165313195_controls.json',clean(dict(excluded_sector=22,other_sectors=[15,48,75],
        samples=50000,results=output,scope='One window per sector drawn independently with replacement from a sliding grid outside the event. This is a sensitivity comparison. Window overlap, target selection and period trials preclude a calibrated false-alarm probability.')))


if __name__=='__main__':
    main()
