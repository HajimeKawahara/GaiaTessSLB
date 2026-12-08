"""Aperture growth and leave-S39-out checks of the candidate localization."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.common.archive import ROOT,RAW
from scripts.common.pulse_search import template,write_csv
from scripts.pixels.inspect_382044802_pixels import BASE,OUT,RA,DEC,DURATION
from scripts.pixels.summarize_382044802_pixels import JointImages


def main():
    events=list(csv.DictReader((BASE/'all_predicted_pulses.csv').open()));rows=[]
    radii=[1.,1.6,2.5,3.5]
    for sector in sorted({int(e['sector']) for e in events}):
        path=next((RAW/'tesscut').glob(f'tess-s{sector:04d}-*_79.350523_-56.552819_9x9_astrocut.fits'))
        with fits.open(path) as h:
            d=h[1].data;good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
            time=d['TIME'][good].astype(float);cube=d['FLUX'][good].astype(float)
            xy=np.array(WCS(h[2].header).world_to_pixel_values(RA,DEC))
        yy,xx=np.indices((9,9));distance=np.hypot(xx-xy[0],yy-xy[1]);background=np.median(cube[:,distance>3.5],axis=1)
        cube-=background[:,None,None]
        for e in [e for e in events if int(e['sector'])==sector]:
            center=float(e['center_btjd']);mask=abs(time-center)<1.5;t=time[mask];pixels=cube[mask]
            x=(t-center)/1.5;B=np.column_stack([np.ones(len(t)),x,x*x]);shape=template(t,center,DURATION)
            X=np.column_stack([B,shape]);assert np.linalg.matrix_rank(X)==4
            inverse=np.linalg.inv(X.T@X)
            for radius in radii:
                flux=pixels[:,distance<radius].sum(axis=1);coef=np.linalg.lstsq(X,flux,rcond=None)[0]
                norm=float(np.median(B@coef[:3]));residual=flux-X@coef
                error=float(np.std(residual,ddof=4)*np.sqrt(inverse[-1,-1])/norm*1e6)
                rows.append(dict(event_id=e['event_id'],sector=sector,center_btjd=center,radius_pixels=radius,
                                 pixels=int(np.sum(distance<radius)),amplitude_ppm=float(coef[-1]/norm*1e6),formal_error_ppm=error))
    write_csv(OUT/'aperture_growth.csv',rows)
    sectors=sorted({r['sector'] for r in rows});rng=np.random.default_rng(382044802)
    draws=rng.integers(len(sectors),size=(2000,len(sectors)));statistics=[];boot=[];weighted_boot=[]
    for radius in radii:
        selected=[r for r in rows if r['radius_pixels']==radius]
        groups=[np.array([r['amplitude_ppm'] for r in selected if r['sector']==s]) for s in sectors]
        sums=np.array([x.sum() for x in groups]);count=np.array([len(x) for x in groups])
        sampled=sums[draws].sum(axis=1)/count[draws].sum(axis=1);boot.append(sampled)
        weight_sums=np.array([sum(1/r['formal_error_ppm']**2 for r in selected if r['sector']==sector) for sector in sectors])
        weighted_sums=np.array([sum(r['amplitude_ppm']/r['formal_error_ppm']**2 for r in selected if r['sector']==sector) for sector in sectors])
        weighted_sample=weighted_sums[draws].sum(axis=1)/weight_sums[draws].sum(axis=1);weighted_boot.append(weighted_sample)
        statistics.append(dict(radius_pixels=radius,events=len(selected),positive_events=sum(r['amplitude_ppm']>0 for r in selected),
                               unweighted_mean_ppm=float(np.mean([r['amplitude_ppm'] for r in selected])),
                               sector_bootstrap_std_ppm=float(np.std(sampled,ddof=1)),
                               median_ppm=float(np.median([r['amplitude_ppm'] for r in selected])),
                               inverse_variance_mean_ppm=float(weighted_sums.sum()/weight_sums.sum()),
                               weighted_sector_bootstrap_std_ppm=float(np.std(weighted_sample,ddof=1))))
    records=[json.loads(p.read_text()) for p in sorted(OUT.glob('s[0-9][0-9][0-9][0-9].json'))]
    records=[r for r in records if r['event_count']]
    subset=[r for r in records if r['sector']!=39];model=JointImages(subset);fit=model.fit()
    report=dict(aperture_growth=statistics,largest_minus_1p6_mean_ppm=statistics[-1]['unweighted_mean_ppm']-statistics[1]['unweighted_mean_ppm'],
                largest_minus_1p6_sector_bootstrap_std_ppm=float(np.std(boot[-1]-boot[1],ddof=1)),
                largest_minus_1p6_weighted_mean_ppm=statistics[-1]['inverse_variance_mean_ppm']-statistics[1]['inverse_variance_mean_ppm'],
                largest_minus_1p6_weighted_sector_bootstrap_std_ppm=float(np.std(weighted_boot[-1]-weighted_boot[1],ddof=1)),
                weighting_note='Formal-error inverse-variance weighting retains all signed measurements and downweights very noisy local fits. The unweighted mean is dominated by a noisy S6 baseline; both summaries are retained. Sector bootstrap does not calibrate a detection significance.',
                leave_s39_out=dict(sectors=len(subset),events=sum(r['event_count'] for r in subset),observed=fit,
                    reason='Exploratory sensitivity to the sector with the largest PRF residual (reduced chi2 about 48); it remains in the main analysis.'),
                scope='Quadratic local temporal baselines plus the frozen pulse template in independent pixel apertures. All 38 covered epochs retained; no amplitude clipping. Sector resampling describes scatter, not a calibrated false-alarm probability.',
                coordinate_note='Apertures use the fixed Gaia reference coordinate; the proper-motion displacement is much smaller than a pixel.',
                code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (OUT/'robustness.json').write_text(json.dumps(report,indent=2)+'\n')
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    ax=axes[0];ax.errorbar(radii,[r['inverse_variance_mean_ppm'] for r in statistics],yerr=[r['weighted_sector_bootstrap_std_ppm'] for r in statistics],fmt='o-')
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='Aperture radius (pixels)',ylabel='Weighted pulse-template amplitude (ppm)',title='38 epochs; sector-bootstrap scatter')
    ax=axes[1]
    for radius in radii:
        group=[r for r in rows if r['radius_pixels']==radius];ax.plot([r['center_btjd'] for r in group],[r['amplitude_ppm'] for r in group],'.',label=f'r={radius}')
    ax.axhline(0,color='.5',lw=.7);ax.set(xlabel='BTJD',ylabel='Pixel-aperture pulse amplitude (ppm)',title='All signed event amplitudes');ax.legend(fontsize=8)
    fig.savefig(OUT/'aperture_growth.png',dpi=160);fig.savefig(OUT/'aperture_growth.pdf');plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
