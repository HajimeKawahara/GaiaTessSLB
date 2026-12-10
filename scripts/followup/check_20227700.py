"""Fixed-ephemeris photometric checks for TIC 20227700; no new pulse search.

Errors are conditional on the selected ephemeris and baseline. The six-hour
Bartlett covariance accounts for local residual correlations, not search trials.
Run from the repository root: python -m scripts.followup.check_20227700
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from scripts.common.archive import ROOT
from scripts.common.pulse_search import fit_pulse, template, robust_sigma, bin_series, write_csv

SID = '3399438031779344000'
BATCH = ROOT / 'results/compact_remaining_20261210'
OUT = BATCH / 'followup_tic20227700'
EPHEMERIS = json.loads((BATCH / 'interim004' / 'targets' / f'{SID}.json').read_text())['periodic_result']
PERIOD, EPOCH, WIDTH = [EPHEMERIS[k] for k in ['period_days', 'center_btjd', 'duration_days']]
EVENTS = [(44, 0), (45, 1), (72, 17)]


def local_fit(t, y, center, duration, order=2, half_window=1.5):
    ok = np.isfinite(t) & np.isfinite(y) & (np.abs(t-center) < half_window)
    t, y = t[ok], y[ok]
    h = template(t, center, duration)
    inside = h > 0
    if len(t) < 25 or inside.sum() < 4:
        return None
    base = np.polynomial.polynomial.polyvander((t-center)/half_window, order)
    design = np.column_stack([base, h])
    keep = np.ones(len(t), dtype=bool)
    for _ in range(4):
        coeff = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
        residual = y - design @ coeff
        noise = robust_sigma(residual[keep & ~inside])
        new_keep = inside | (np.abs(residual) < 5*noise)
        if np.array_equal(new_keep, keep):
            break
        if np.sum(new_keep & ~inside) < 20:
            return None
        keep = new_keep
    coeff = np.linalg.lstsq(design[keep], y[keep], rcond=None)[0]
    residual = y - design @ coeff
    inverse = np.linalg.inv(design[keep].T @ design[keep])
    noise = robust_sigma(residual[keep & ~inside])
    error = noise*np.sqrt(inverse[-1, -1])
    # Irregular-time Bartlett covariance of the OLS amplitude influence values.
    influence = (design[keep] @ inverse[:, -1])*residual[keep]
    separation = np.abs(t[keep, None]-t[None, keep])
    kernel = np.maximum(0., 1.-separation/.25)
    variance = influence @ kernel @ influence * keep.sum()/(keep.sum()-len(coeff))
    return dict(amplitude_ppm=float(coeff[-1]*1e6), formal_error_ppm=float(error*1e6),
                hac_6h_error_ppm=float(np.sqrt(max(variance, 0))*1e6), points=int(len(t)),
                retained_points=int(keep.sum()), in_pulse_points=int(inside.sum()),
                time=t, flux=y, baseline=base @ coeff[:-1], residual=residual,
                model=coeff[-1]*h)


def summarize(rows, key):
    amp=np.array([r['amplitude_ppm'] for r in rows]);err=np.array([r[key] for r in rows])
    w=err**-2
    return dict(amplitude_ppm=float(np.sum(w*amp)/w.sum()),error_ppm=float(w.sum()**-.5),
                conditional_snr=float(np.sum(w*amp)/np.sqrt(w.sum())),events=len(rows))


def main():
    OUT.mkdir(exist_ok=True);(OUT/'plots').mkdir(exist_ok=True)
    native, binned, metadata, manifest = {}, {}, [], []
    eclipses, coverage = [], []
    for checkpoint in sorted((OUT/'sector_checkpoints').glob(SID+'_*.json')):
        item=json.loads(checkpoint.read_text());s=item['sector'];sector=s['sector'];path=ROOT/s['path']
        if not path.exists():
            from scripts.search.download_lcs import download
            downloaded=download(s)
            assert downloaded['path']==s['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==s['sha256'], f'Input changed: {path}'
        with fits.open(path) as hdul:
            data=hdul[1].data
            good=(data['QUALITY']==0)&np.isfinite(data['TIME'])&np.isfinite(data['PDCSAP_FLUX'])&(data['PDCSAP_FLUX']>0)
            t=data['TIME'][good].astype(float)
            arrays={}
            for key,col in [('pdcsap','PDCSAP_FLUX'),('sap','SAP_FLUX')]:
                y=data[col][good].astype(float);arrays[key]=y/np.nanmedian(y)-1
            arrays['background']=data['SAP_BKG'][good].astype(float)
            native[sector]=(t,arrays)
            binned[sector]=bin_series(t,arrays)
            metadata.append(dict(sector=sector,start_btjd=float(t.min()),stop_btjd=float(t.max()),
                quality_zero_points=int(good.sum()),cadence_days=float(np.median(np.diff(t))),
                crowdsap=hdul[1].header.get('CROWDSAP'),flfrcsap=hdul[1].header.get('FLFRCSAP')))
        manifest.append(dict(path=s['path'],sha256=hashlib.sha256(path.read_bytes()).hexdigest(),uri=s.get('uri',''),
                             checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
        np.savez_compressed(OUT/f'binned_s{sector:04d}.npz',time=binned[sector][0],**binned[sector][1])
        dip=np.flatnonzero(arrays['pdcsap']<-.01)
        if len(dip):
            for group in np.split(dip,np.flatnonzero(np.diff(t[dip])>.2)+1):
                if len(group)<3:continue
                weights=-arrays['pdcsap'][group]
                center=float(np.average(t[group],weights=weights))
                eclipses.append(dict(sector=sector,depth_weighted_center_btjd=center,
                    minimum_flux_ppt=float(np.min(arrays['pdcsap'][group])*1e3),
                    duration_below_minus_10ppt_days=float(np.ptp(t[group])),
                    offset_from_selected_brightening_days=float((center-EPOCH+PERIOD/2)%PERIOD-PERIOD/2),
                    note='Descriptive threshold/centroid, not a fitted eclipse ephemeris.'))
        for cycle in range(int(np.floor((t.min()-EPOCH)/PERIOD)),int(np.ceil((t.max()-EPOCH)/PERIOD))+1):
            center=EPOCH+cycle*PERIOD
            if not t.min()<=center<=t.max():continue
            f=fit_pulse(t,arrays['pdcsap'],center,WIDTH,bin_days=np.median(np.diff(t)))
            coverage.append(dict(sector=sector,cycle=cycle,center_btjd=center,strict_local_fit_available=f is not None,
                                 in_pulse_points=int(np.sum(np.abs(t-center)<WIDTH/2))))
    write_csv(OUT/'input_manifest.csv',manifest);write_csv(OUT/'sectors.csv',metadata)
    write_csv(OUT/'eclipses.csv',eclipses);write_csv(OUT/'coverage.csv',coverage)
    rows=[];reference={}
    for sampling,series in [('native',native),('30min',binned)]:
        settings=[(2,1.5,WIDTH)] if sampling=='native' else [(o,w,d) for o in [1,2,3,4] for w in [1.,1.5,2.] for d in [WIDTH/2,WIDTH]]
        for sector,cycle in EVENTS:
            t,arrays=series[sector];center=EPOCH+cycle*PERIOD
            for column in ['pdcsap','sap']:
                for order,window,duration in settings:
                    f=local_fit(t,arrays[column],center,duration,order,window)
                    if f is None:continue
                    record={k:v for k,v in f.items() if not isinstance(v,np.ndarray)}
                    record.update(sector=sector,cycle=cycle,center_btjd=center,sampling=sampling,column=column,
                                  baseline_order=order,half_window_days=window,duration_days=duration)
                    rows.append(record)
                    if order==2 and window==1.5 and duration==WIDTH:
                        old=fit_pulse(t,arrays[column],center,duration,coverage=False)
                        assert abs(old['amplitude_ppm']-f['amplitude_ppm'])<1e-5
                        reference[(sampling,sector,column)]=f
    write_csv(OUT/'baseline_sensitivity.csv',rows)
    totals=[]
    keys=['sampling','column','baseline_order','half_window_days','duration_days']
    for setting in sorted({tuple(r[k] for k in keys) for r in rows}):
        selected=[r for r in rows if tuple(r[k] for k in keys)==setting]
        assert len(selected)==3
        for error in ['formal_error_ppm','hac_6h_error_ppm']:
            totals.append(dict(zip(keys,setting),error_model=error,**summarize(selected,error)))
    write_csv(OUT/'combined_sensitivity.csv',totals)
    fig,axes=plt.subplots(6,1,figsize=(13,13),layout='constrained')
    for ax,(sector,(t,a)) in zip(axes,sorted(binned.items())):
        ax.plot(t,a['sap']*1e3,'.',ms=1.5,alpha=.5,label='SAP')
        ax.plot(t,a['pdcsap']*1e3,'.',ms=1.5,label='PDCSAP')
        for r in coverage:
            if r['sector']==sector:ax.axvline(r['center_btjd'],color='C3',lw=.8)
        ax.set(title=f'Sector {sector}',xlabel='BTJD',ylabel='Flux (ppt)')
    axes[0].legend();fig.savefig(OUT/'plots/all_sectors.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(3,2,figsize=(13,10),layout='constrained')
    for axrow,(sector,cycle) in zip(axes,EVENTS):
        for ax,col in zip(axrow,['pdcsap','sap']):
            f=reference[('30min',sector,col)];center=EPOCH+cycle*PERIOD
            ax.plot(f['time']-center,(f['flux']-f['baseline'])*1e6,'.',ms=3)
            ax.plot(f['time']-center,f['model']*1e6,color='C3')
            ax.axvspan(-WIDTH/2,WIDTH/2,color='C3',alpha=.05)
            ax.set(title=f'S{sector} {col.upper()}: {f["amplitude_ppm"]:.0f} ppm; errors {f["formal_error_ppm"]:.0f} white, {f["hac_6h_error_ppm"]:.0f} 6h HAC',xlabel='Offset (days)',ylabel='Quadratic residual (ppm)')
    fig.savefig(OUT/'plots/sap_pdcsap_local.png',dpi=130);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    for ax,(sector,cycle) in zip(axes,EVENTS):
        t,arrays=binned[sector];center=EPOCH+cycle*PERIOD
        for order in [2,4]:
            f=local_fit(t,arrays['pdcsap'],center,WIDTH,order,1.5)
            ax.plot(f['time']-center,(f['flux']-f['baseline'])*1e6,'.-',ms=2,lw=.6,label=f'Order {order}: {f["amplitude_ppm"]:.0f} ppm')
        ax.set(title=f'Sector {sector}',xlabel='Offset (days)',ylabel='PDCSAP baseline residual (ppm)');ax.legend()
    fig.savefig(OUT/'plots/baseline_comparison.png',dpi=140);plt.close(fig)
    reference_totals=[r for r in totals if r['baseline_order']==2 and r['half_window_days']==1.5 and r['duration_days']==WIDTH]
    summary=dict(tic_id='20227700',source_id=SID,selected_ephemeris=EPHEMERIS,sectors=metadata,coverage=coverage,
        reference_totals=reference_totals,eclipses=eclipses,
        method='Fixed selected ephemeris; QUALITY=0; separate median normalization of SAP and PDCSAP. The 30-min baseline grid uses polynomial orders 1..4, half-windows 1, 1.5, 2 d, and selected or half-selected width. Native-cadence fits use only the original quadratic/1.5 d window and selected width. Outside-template residuals alone can be clipped; all in-template points are retained. Six-hour irregular-time Bartlett covariance is conditional on this fit and is not a global false-alarm calibration.',
        validation='The default generalized amplitude matches the existing fit_pulse implementation to 1e-5 ppm in both products and samplings.')
    (OUT/'photometry_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(reference_totals=reference_totals,eclipses=eclipses,coverage=coverage),indent=2))


def pixel_checks():
    from scripts.pixels import pixel_vet as pv
    pv.PIX=OUT/'pixels';pv.PIX.mkdir(exist_ok=True)
    pv.TARGETS[SID]=next(r for r in csv.DictReader((BATCH/'targets.csv').open()) if r['source_id']==SID)
    events=[dict(source_id=SID,tic_id='20227700',sector=s,center_btjd=EPOCH+k*PERIOD,
        duration_days=WIDTH,event_id=f'tic20227700_s{s:04d}_cycle{k}_selected',event_kind='brightening') for s,k in EVENTS]
    eclipses=list(csv.DictReader((OUT/'eclipses.csv').open()))
    for i,r in enumerate(r for r in eclipses if r['sector']=='72' or (r['sector']=='44' and float(r['offset_from_selected_brightening_days'])>0) or r['sector']=='45'):
        events.append(dict(source_id=SID,tic_id='20227700',sector=int(r['sector']),
            center_btjd=float(r['depth_weighted_center_btjd']),duration_days=WIDTH,
            event_id=f'tic20227700_s{int(r["sector"]):04d}_eclipse_t{float(r["depth_weighted_center_btjd"]):.6f}',event_kind='eclipse'))
    write_csv(OUT/'pixel_events.csv',events)
    results=[]
    for event in events:
        result=pv.inspect(event);result['event_kind']=event['event_kind']
        if event['event_kind']=='brightening':
            pv.plot(result)
        else:
            with np.load(pv.PIX/(event['event_id']+'.npz')) as z:data=dict(z)
            centroid=pv.centroid(-data['delta'],data['sigma'])
            result['negative_difference_centroid_pixel']=centroid
            result['negative_difference_offset_pixels']=float(np.linalg.norm(np.array(centroid)-data['target'])) if centroid else None
            footprint=(-data['delta']>3*data['sigma']) & np.isfinite(data['delta'])
            yy,xx=np.indices(footprint.shape)
            radius=np.hypot(xx-data['target'][0],yy-data['target'][1])
            sky=np.nanmedian(data['median_image'][radius>3])
            weights=np.where(footprint,np.maximum(data['median_image']-sky,0),0)
            light_center=[float((xx*weights).sum()/weights.sum()),float((yy*weights).sum()/weights.sum())]
            result['mean_light_centroid_same_pixels']=light_center
            result['eclipse_to_mean_light_offset_pixels']=float(np.linalg.norm(np.array(centroid)-light_center))
            result['centroid_note']='Flux-weighted centroids, not PRF astrometry; unresolved blends and WCS/PRF systematics remain possible. The fixed lens-template amplitude is not an eclipse depth measurement.'
            fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
            for ax,key,sign in [(axes[0],'median_image',1),(axes[1],'delta',-1)]:
                array=data[key]*sign
                if key=='median_image':array=np.log10(np.maximum(array-np.nanmin(array)+1,1))
                im=ax.imshow(array,origin='lower');ax.plot(*data['target'],'wx',ms=10,mew=2)
                if key=='delta' and centroid:ax.plot(*centroid,'r+',ms=10,mew=2)
                ax.set_title('Mean flux' if key=='median_image' else 'Eclipse decrement; cross = target');fig.colorbar(im,ax=ax,shrink=.7)
            dt=data['time']-float(data['center'])
            axes[2].plot(dt,data['aperture']/1000,'.',ms=3)
            axes[2].plot(dt,data['amplitude']/1000*template(dt,0,float(data['duration'])))
            axes[2].set(xlabel='Offset (days)',ylabel='Independent aperture (ppt)')
            fig.suptitle(f'S{event["sector"]} eclipse at BTJD {event["center_btjd"]:.5f}; centroid offset {result["negative_difference_offset_pixels"]:.3f} pixel')
            fig.savefig(pv.PIX/(event['event_id']+'_decrement.png'),dpi=140);plt.close(fig)
        path=ROOT/result['cutout_path']
        result['cutout_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        results.append(result)
        print('PIXEL',event['event_id'],result['independent_aperture_amplitude_ppm'],result.get('negative_difference_offset_pixels'),flush=True)
    write_csv(OUT/'pixel_summary.csv',results)
    (OUT/'pixel_results.json').write_text(json.dumps(results,indent=2)+'\n')


def orbital_checks():
    from astropy.time import Time
    from scripts.search.rank_candidates import ORDERS
    gaia_path=OUT/'gaia_parameters.json'
    if not gaia_path.exists():
        row=next(r for r in csv.DictReader((ROOT/'results/compact_extension_20261207/gaia_parameters.csv').open()) if r['source_id']==SID)
        gaia_path.write_text(json.dumps(row,indent=2)+'\n')
    row=json.loads(gaia_path.read_text())
    eclipses=list(csv.DictReader((OUT/'eclipses.csv').open()))
    time=np.array([float(r['depth_weighted_center_btjd']) for r in eclipses])
    primary=np.array([float(r['offset_from_selected_brightening_days'])<0 for r in eclipses])
    cycle=np.rint((time-time.min())/PERIOD).astype(int)
    design=np.column_stack([primary,~primary,cycle])
    first,second,period=np.linalg.lstsq(design,time,rcond=None)[0]
    reference=2451545.+(float(row['ref_epoch'])-2000)*365.25
    nominal_period=float(row['period'])*(1-1.550519768e-8)
    tp=Time(reference+float(row['t_periastron']),format='jd',scale='tcb').tdb.jd-2457000
    nominal_peri=tp+np.round((EPOCH-tp)/nominal_period)*nominal_period
    order=ORDERS[row['solution_type']];corr=np.eye(len(order))
    values=np.fromstring(row['correlations'].strip('()'),sep=',');k=0
    for j in range(1,len(order)):
        for i in range(j):corr[i,j]=corr[j,i]=values[k];k+=1
    chosen=[order.index(x) for x in ['period','t_periastron']]
    errors=np.array([float(row[x+'_error']) for x in ['period','t_periastron']])
    cov=corr[np.ix_(chosen,chosen)]*np.outer(errors,errors)
    draws=np.random.default_rng(20227700).multivariate_normal([float(row['period']),float(row['t_periastron'])],cov,32768)
    p=draws[:,0]*(1-1.550519768e-8)
    t=Time(reference+draws[:,1],format='jd',scale='tcb').tdb.jd-2457000
    offset=(t-EPOCH+p/2)%p-p/2
    output=dict(photometric_period_days=float(period),primary_epoch_btjd=float(first),secondary_epoch_btjd=float(second),
        eclipse_separation_days=float(second-first),eclipse_phase_separation=float((second-first)/period),
        eclipse_centroid_residual_minutes=((time-design@np.array([first,second,period]))*1440).tolist(),
        selected_brightening_after_primary_days=float(EPOCH-first),selected_brightening_before_secondary_days=float(second-EPOCH),
        nominal_gaia_periastron_btjd=float(nominal_peri),nominal_periastron_minus_selected_brightening_days=float(nominal_peri-EPOCH),
        gaia_periastron_minus_brightening_days_quantiles=np.percentile(offset,[2.5,16,50,84,97.5]).tolist(),
        note='Descriptive shared period from eclipse depth-weighted centroids, not a physical eclipse fit or formal uncertainty. Gaia periastron uses the catalogue period/t_periastron covariance without conditioning on eclipses or compact-companion mass. The foreground branch is ambiguous in astrometry alone. No heartbeat model has been fitted.')
    (OUT/'orbital_checks.json').write_text(json.dumps(output,indent=2)+'\n')
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True,layout='constrained')
    for sector,color in [(44,'C0'),(45,'C1'),(72,'C2')]:
        with np.load(OUT/f'binned_s{sector:04d}.npz') as z:
            x=(z['time']-first+period/2)%period-period/2;y=z['pdcsap']*1e3
        for ax in axes:ax.plot(x,y,'.',ms=2,alpha=.5,color=color,label=f'S{sector}')
    for ax in axes:
        ax.axvspan(EPOCH-first-WIDTH/2,EPOCH-first+WIDTH/2,color='C3',alpha=.13,label='Selected pulse window')
        ax.axvline(nominal_peri-first,color='k',ls='--',lw=.9,label='Nominal Gaia periastron')
        ax.set(xlim=(-2,12),ylabel='PDCSAP flux (ppt)')
    axes[0].set(ylim=(-52,2),title=f'TIC 20227700: two repeating eclipses, P ~ {period:.5f} d')
    axes[1].set(ylim=(-1.5,1.5),xlabel='Days from the deeper eclipse',title='Same data expanded outside eclipse; no orbital harmonic subtraction')
    axes[0].legend(ncol=2,fontsize=8)
    fig.savefig(OUT/'plots/eclipse_phase_context.png',dpi=150);plt.close(fig)
    print('ORBIT',json.dumps(output),flush=True)


if __name__=='__main__':
    import sys
    main()
    orbital_checks()
    if '--pixels' in sys.argv:pixel_checks()
