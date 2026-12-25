"""Fast grid scoring with the historical Python event fit and merger."""
from functools import lru_cache
import ctypes
import numpy as np
from scipy.signal import find_peaks
from scripts.common.pulse_search import BIN, DURATIONS, fit_pulse, robust_sigma
from . import OUT


@lru_cache(maxsize=1)
def library():
    f = ctypes.CDLL(str(OUT/'local_snr.so')).local_snr
    pointer = np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
    f.argtypes = [pointer,pointer,ctypes.c_int,pointer,ctypes.c_int,
                  ctypes.c_double,ctypes.c_double,pointer]
    f.restype = None
    return f


def scan(t,y,centers,width,cadence):
    t,y,centers = (np.ascontiguousarray(x,dtype=float) for x in (t,y,centers))
    if (len(t)!=len(y) or np.any(np.diff(t)<0) or not np.isfinite(t).all()
            or np.any(np.diff(centers)<0) or width<=0 or cadence<=0):
        raise ValueError("Invalid grid")
    a = np.empty_like(centers)
    library()(t,y,len(t),centers,len(centers),float(width),float(cadence),a)
    for j in np.flatnonzero(np.isinf(a)):
        f = fit_pulse(t,y,centers[j],width,bin_days=cadence)
        a[j] = f['local_snr'] if f else np.nan
    return a


def search(time,flux,durations=DURATIONS,bin_days=BIN):
    centers = np.arange(time.min()+1.,time.max()-1.,bin_days)
    events,scales = [],[]
    for width in durations:
        snr = scan(time,flux,centers,width,bin_days)
        scale = max(1.,robust_sigma(snr))
        scales.append({'duration_days':float(width),'score_scale':scale})
        scores=snr/scale
        for sign in (1,-1):
            peaks,_ = find_peaks(np.nan_to_num(sign*scores,nan=-1e9),height=3.-1e-8,
                                 distance=max(1,int(.5*width/bin_days)))
            for j in peaks:
                f=fit_pulse(time,flux,centers[j],width,bin_days=bin_days)
                if not f or abs(f['local_snr']-snr[j])>1e-6*max(1.,abs(snr[j])):
                    # Preserve the reference result if a numerical boundary changed.
                    from scripts.common.pulse_search import search as reference
                    return reference(time,flux,durations,bin_days)
                value=f['local_snr']/scale
                if sign*value < 3.:
                    continue
                item={k:v for k,v in f.items() if k not in ('baseline','half_window')}
                item.update(score=float(value),score_scale=scale,sign=sign)
                events.append(item)
    events.sort(key=lambda f:abs(f['score']),reverse=True)
    kept=[]
    for event in events:
        if not any(event['sign']==x['sign'] and
                   abs(event['center_btjd']-x['center_btjd'])<max(event['duration_days'],x['duration_days'])/2
                   for x in kept):
            kept.append(event)
    return kept,scales


def check(file):
    from . import load
    meta = load(file)
    if not meta['complete']:
        return []
    row=meta['sector']
    with np.load(OUT/'pilot/processed'/(row['label']+'.npz')) as z:
        widths = [r['duration_days'] for r in row['duration_scales']]
        found,scales = search(z['time'],z['search_flux'],widths,row['search_bin_days'])
    ref=meta['events']
    def key(e):
        return (e['sign'],e['center_btjd'],e['duration_days'])
    assert list(map(key,ref))==list(map(key,found)),file
    return [(len(found),sum(e['score']>=6 for e in found),
             max([abs(f['score']-e['score']) for f,e in zip(found,ref)]+[0]),
             max(abs(a['score_scale']-b['score_scale']) for a,b in zip(scales,row['duration_scales'])))]


if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    from . import dump
    files = sorted((OUT/'pilot/sectors').glob('*.json'))
    with ProcessPoolExecutor(6) as pool:
        rows=[r for group in pool.map(check,files) for r in group]
    assert len(rows)==84
    events,triggers,scores,scales=zip(*rows)
    results=dict(sectors=len(rows),both_sign_events=sum(events),single_triggers=sum(triggers),
                 max_abs_score_difference=max(scores),max_abs_scale_difference=max(scales))
    assert max(scores)<1e-6 and max(scales)<1e-6
    dump(OUT/'pilot/validation.json',results)
    print(results)
