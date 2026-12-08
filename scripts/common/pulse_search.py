"""Exploratory positive-pulse search with local quadratic baselines.

The reported scores are local, empirically rescaled matched-filter scores, not
Gaussian detection significances or global false-alarm probabilities.
"""
import csv
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.signal import find_peaks
from scripts.common.archive import ROOT, RAW

RESULTS=ROOT/'results'
PROCESSED=ROOT/'data/processed'
PROCESSED.mkdir(parents=True,exist_ok=True)
BIN=1/48
DURATIONS=np.array([.12,.2,.32,.5,.8,1.2])


def robust_sigma(x):
    x=np.asarray(x);x=x[np.isfinite(x)]
    return float(1.4826*np.median(np.abs(x-np.median(x)))) if len(x) else np.nan


def template(t,center,duration):
    """A positive, linear-limb-darkened central transit profile; unit peak."""
    x=(np.asarray(t)-center)/(duration/2)
    return np.where(np.abs(x)<1,.4+.6*np.sqrt(np.maximum(0,1-x*x)),0.)


def bin_series(t,arrays,bin_days=BIN):
    index=np.floor((t-t.min())/bin_days).astype(int)
    unique,inverse,count=np.unique(index,return_inverse=True,return_counts=True)
    expected=max(1,bin_days/np.median(np.diff(t)))
    good=count>=max(1,int(.4*expected))
    btime=(np.bincount(inverse,weights=t)/count)[good]
    output={}
    for key,value in arrays.items():
        value=np.asarray(value);ok=np.isfinite(value)
        n=np.bincount(inverse,weights=ok,minlength=len(count))
        sums=np.bincount(inverse,weights=np.where(ok,value,0.),minlength=len(count))
        output[key]=np.divide(sums,n,out=np.full(len(count),np.nan),where=n>0)[good]
    return btime,output


def prepare_spoc(row,bin_days=BIN):
    with fits.open(ROOT/row['path']) as h:
        d=h[1].data
        if 'PDCSAP_FLUX' not in d.columns.names and 'SAP_FLUX' in d.columns.names:
            # QLP SYS_RM_FLUX preserves stellar variability; DET_FLUX does not.
            column='SYS_RM_FLUX' if 'SYS_RM_FLUX' in d.columns.names else 'SAP_FLUX'
            good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.isfinite(d[column])&(d[column]>0)
            arrays={}
            for name,col in [('flux',column),('sap','SAP_FLUX'),('background','SAP_BKG'),('cx','SAP_X'),('cy','SAP_Y')]:
                if col not in d.columns.names:continue
                value=d[col][good].astype(float)
                arrays[name]=value/np.nanmedian(value)-1 if name in ('flux','sap') else value
            time,arrays=bin_series(d['TIME'][good].astype(float),arrays,bin_days)
            return {'time':time,**arrays},{'crowdsap':None,'flfrcsap':None,
                'quality_zero_fraction':float(good.mean()),'cadence_days':float(np.nanmedian(np.diff(d['TIME']))),
                'flux_column':column,'quality_note':'QLP QUALITY = 0; SYS_RM_FLUX preferred, otherwise SAP_FLUX'}
        if 'PDCSAP_FLUX' not in d.columns.names:
            good=np.isfinite(d['TIME'])&np.isfinite(d['FLUX'])&(d['FLUX']>0)
            value=d['FLUX'][good].astype(float)
            time,arrays=bin_series(d['TIME'][good].astype(float),{'flux':value/np.median(value)-1},bin_days)
            arrays['sap']=np.full(len(time),np.nan)
            return {'time':time,**arrays},{'crowdsap':None,'flfrcsap':None,'quality_zero_fraction':None,
                'cadence_days':float(np.median(np.diff(d['TIME']))),'flux_column':'FLUX','quality_note':'TARS normalized flux; no per-cadence quality or SAP columns'}
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.isfinite(d['PDCSAP_FLUX'])&(d['PDCSAP_FLUX']>0)
        time=d['TIME'][good].astype(float)
        arrays={}
        for name,col in [('flux','PDCSAP_FLUX'),('sap','SAP_FLUX'),('background','SAP_BKG'),('cx','MOM_CENTR1'),('cy','MOM_CENTR2')]:
            value=d[col][good].astype(float)
            arrays[name]=value/np.nanmedian(value)-1 if name in ('flux','sap') else value
        time,arrays=bin_series(time,arrays,bin_days)
        metadata={'flux_column':'PDCSAP_FLUX','crowdsap':h[1].header.get('CROWDSAP'),'flfrcsap':h[1].header.get('FLFRCSAP'),
                  'quality_zero_fraction':float(good.mean()),'cadence_days':float(h[1].header.get('TIMEDEL',np.nan))}
    return {'time':time,**arrays},metadata


def prepare_control(sector):
    path=next((RAW/'tesscut').glob(f'tess-s{sector:04d}*.fits'))
    with fits.open(path) as h:
        d=h[1].data
        good=(d['QUALITY']==0)&np.isfinite(d['TIME'])&np.all(np.isfinite(d['FLUX']),axis=(1,2))
        time=d['TIME'][good].astype(float);pixels=d['FLUX'][good].astype(float)
        x,y=WCS(h[2].header).world_to_pixel_values(289.3738401756204,50.93430434281395)
    yy,xx=np.indices(pixels.shape[1:]);dist=np.hypot(xx-x,yy-y)
    aperture=dist<1.6;background_mask=dist>2.5
    background=np.median(pixels[:,background_mask],axis=1)
    raw=pixels[:,aperture].sum(axis=1)-aperture.sum()*background
    # Three outer-pixel principal components, fitted without using pulse epochs.
    # The small aperture and background model are deliberately simple controls.
    regressors=pixels[:,background_mask]-background[:,None]
    regmedian=np.median(regressors,axis=0)
    scale=np.maximum(np.std(regressors,axis=0),1.)
    u,_,_=np.linalg.svd((regressors-regmedian)/scale,full_matrices=False)
    X=np.column_stack([np.ones(len(raw)),u[:,:3]])
    keep=np.ones(len(raw),dtype=bool)
    for _ in range(3):
        coef=np.linalg.lstsq(X[keep],raw[keep],rcond=None)[0]
        residual=raw-X@coef
        keep=np.abs(residual-np.median(residual))<5*robust_sigma(residual)
    corrected=raw-X[:,1:]@coef[1:]
    time,arrays=bin_series(time,{'flux':corrected/np.median(corrected)-1,
                               'sap':raw/np.median(raw)-1,'background':background})
    return {'time':time,**arrays},{'sector':sector,'aperture_pixels':int(aperture.sum()),
                                'background_pixels':int(background_mask.sum())}


def fit_pulse(time,flux,center,duration,coverage=True,bin_days=BIN):
    half_window=max(1.5,2.5*duration)
    lo,hi=np.searchsorted(time,[center-half_window,center+half_window])
    t=time[lo:hi];y=flux[lo:hi];finite=np.isfinite(y);t=t[finite];y=y[finite]
    x=(t-center)/half_window
    h=template(t,center,duration)
    inside=h>0
    if len(t)<25 or inside.sum()<4:return None
    if coverage:
        if t.min()>center-duration/2-.6 or t.max()<center+duration/2+.6:return None
        if np.sum(t<center-duration/2)<15 or np.sum(t>center+duration/2)<15:return None
        if inside.sum()<.7*duration/bin_days:return None
        near=t[np.abs(t-center)<duration/2+.08]
        if len(near)<3 or np.max(np.diff(near))>max(.07,2.5*bin_days):return None
    B=np.column_stack([np.ones(len(t)),x,x*x])
    # Reject deep eclipses/outliers only from the baseline samples. Keeping all
    # in-pulse samples prevents positive clipping from manufacturing a pulse.
    keep=np.ones(len(y),dtype=bool)
    for _ in range(4):
        bh=np.linalg.lstsq(B[keep],h[keep],rcond=None)[0]
        hp=h[keep]-B[keep]@bh
        denom=hp@hp
        if denom<=0:return None
        amplitude=float(hp@y[keep]/denom)
        baseline=np.linalg.lstsq(B[keep],(y-amplitude*h)[keep],rcond=None)[0]
        residual=y-B@baseline-amplitude*h
        sigma=robust_sigma(residual[keep&~inside])
        new_keep=inside|(np.abs(residual)<5*sigma)
        if np.array_equal(new_keep,keep):break
        if np.sum(new_keep&~inside)<20:return None
        keep=new_keep
    # Refit after the final clipping update, so amplitude and uncertainty agree.
    bh=np.linalg.lstsq(B[keep],h[keep],rcond=None)[0]
    hp=h[keep]-B[keep]@bh;denom=hp@hp
    if denom<=0:return None
    amplitude=float(hp@y[keep]/denom)
    baseline=np.linalg.lstsq(B[keep],(y-amplitude*h)[keep],rcond=None)[0]
    residual=y-B@baseline-amplitude*h
    sigma=robust_sigma(residual[keep&~inside])
    if not np.isfinite(sigma) or sigma<=0:return None
    error=sigma/np.sqrt(denom)
    return {'center_btjd':float(center),'duration_days':float(duration),'amplitude_ppm':amplitude*1e6,
            'error_ppm':float(error*1e6),'local_snr':float(amplitude/error),
            'noise_ppm':float(sigma*1e6),'inside_bins':int(inside.sum()),
            'baseline':baseline,'half_window':half_window}


def search(time,flux,durations=DURATIONS,bin_days=BIN):
    centers=np.arange(time.min()+1.,time.max()-1.,bin_days)
    all_events=[];scales=[]
    for duration in durations:
        fits_=[fit_pulse(time,flux,c,duration,bin_days=bin_days) for c in centers]
        snr=np.array([f['local_snr'] if f else np.nan for f in fits_])
        scale=max(1.,robust_sigma(snr))
        scales.append({'duration_days':float(duration),'score_scale':scale})
        scores=snr/scale
        for sign in (1,-1):
            peaks,_=find_peaks(np.nan_to_num(sign*scores,nan=-1e9),height=3.,distance=max(1,int(.5*duration/bin_days)))
            for j in peaks:
                f={k:v for k,v in fits_[j].items() if k not in ('baseline','half_window')}
                f.update(score=float(scores[j]),score_scale=scale,sign=sign)
                all_events.append(f)
    all_events.sort(key=lambda f:abs(f['score']),reverse=True)
    # Merge overlapping template detections of the same event.
    selected=[]
    for event in all_events:
        if any(event['sign']==x['sign'] and abs(event['center_btjd']-x['center_btjd'])<max(event['duration_days'],x['duration_days'])/2 for x in selected):continue
        selected.append(event)
    return selected,scales


def orbit_compatibility(sid,center,duration):
    with np.load(ROOT/'data/orbit_samples'/f'{sid}.npz') as s:
        phase=(center-s['t0']+.5*s['period'])%s['period']-.5*s['period']
        close=np.abs(phase)<max(.25,duration)
        return float(np.mean(s['usable']&close))


def actual_window_fraction(sid,time):
    with np.load(ROOT/'data/orbit_samples'/f'{sid}.npz') as s:
        epoch=s['t0']+np.ceil((time.min()-s['t0'])/s['period'])*s['period']
        # Require nearby data at pulse center and each quarter-duration point.
        covered=np.ones(len(epoch),dtype=bool)
        for factor in [-.45,0.,.45]:
            test=epoch+factor*s['duration']
            j=np.searchsorted(time,test);j=np.clip(j,1,len(time)-1)
            distance=np.minimum(np.abs(time[j]-test),np.abs(time[j-1]-test))
            covered&=distance<1.5*BIN
        return float(np.mean(s['usable']&covered))


def write_csv(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def main():
    manifest=list(csv.DictReader((RESULTS/'download_manifest.csv').open()))
    all_events=[];sectors=[];errors=[]
    for row in manifest:
        sid=row['source_id'];sector=int(row['sector']);label=f"tic{row['tic_id']}_s{sector:04d}"
        try:
            data,meta=prepare_spoc(row)
            np.savez_compressed(PROCESSED/f'{label}.npz',**data)
            events,scales=search(data['time'],data['flux'])
            for event in events:
                event.update(source_id=sid,tic_id=row['tic_id'],sector=sector,label=label)
                event['orbit_overlap_fraction']=orbit_compatibility(sid,event['center_btjd'],event['duration_days'])
                sap=fit_pulse(data['time'],data['sap'],event['center_btjd'],event['duration_days'])
                event['sap_amplitude_ppm']=sap['amplitude_ppm'] if sap else np.nan
                event['sap_local_snr']=sap['local_snr'] if sap else np.nan
            all_events.extend(events)
            sectors.append({**row,**meta,'usable_30min_bins':len(data['time']),
                'actual_window_fraction':actual_window_fraction(sid,data['time']),
                'point_to_point_ppm':robust_sigma(np.diff(data['flux']))/np.sqrt(2)*1e6,
                'largest_positive_score':max([e['score'] for e in events if e['sign']==1],default=0),
                'largest_negative_score':min([e['score'] for e in events if e['sign']==-1],default=0),
                'duration_scales':json.dumps(scales)})
            print(label,'bins',len(data['time']),'events',len(events),'max',round(sectors[-1]['largest_positive_score'],2),flush=True)
        except Exception as exc:
            errors.append({'label':label,'error':str(exc)});print('ERROR',label,str(exc),flush=True)
    all_events.sort(key=lambda e:e['score'],reverse=True)
    write_csv(RESULTS/'pulse_events.csv',all_events)
    write_csv(RESULTS/'searched_sectors.csv',sectors)
    (RESULTS/'search_errors.json').write_text(json.dumps(errors,indent=2)+'\n')
    control=[]
    for sector,epoch in [(41,2424.734),(56,2843.449)]:
        data,meta=prepare_control(sector);label=f'slb3_s{sector:04d}'
        np.savez_compressed(PROCESSED/f'{label}.npz',**data)
        events,scales=search(data['time'],data['flux'])
        for event in events:event.update(label=label,sector=sector)
        write_csv(RESULTS/f'{label}_events.csv',events)
        forced=fit_pulse(data['time'],data['flux'],epoch,.6)
        if forced:forced={k:v for k,v in forced.items() if k not in ('baseline','half_window')}
        control.append({**meta,'known_epoch_btjd':epoch,'forced_duration_days':.6,'forced_fit':forced,
                        'closest_blind_event':min(events,key=lambda e:abs(e['center_btjd']-epoch)) if events else None,
                        'largest_blind_positive_score':max([e['score'] for e in events if e['sign']==1],default=0),
                        'scales':scales})
        print('Control',sector,'forced',forced,flush=True)
    (RESULTS/'control_validation.json').write_text(json.dumps(control,indent=2)+'\n')
    print('Finished:',len(sectors),'sectors',len(all_events),'events;',len(errors),'errors',flush=True)

if __name__=='__main__':main()
