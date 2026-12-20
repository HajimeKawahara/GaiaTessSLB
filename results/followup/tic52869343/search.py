"""Replay the short-period survey search on one object."""
from cut import *
from scripts.search.search_compact import prepare_spoc,harmonic_residual,periodic_search,overlap,extract_cutout,robust_sigma,search,DURATIONS
from scripts.search.expand_compact import sample_orbit
import json
cat=read('gaia_source')|read('ap_xp')|nss
sample,physical=sample_orbit(cat,'NS_BH')
sel=sample['usable']
dur=np.median(sample['duration'][sel])
cad=min(1/48,dur/6)
print('physical, usable, duration, amplitude',physical,np.mean(sel),dur,np.median(sample['amplitude'][sel]))
def replay(s):
    if s<100:
        path=next(Path('raw/lightcurves').glob(f'*tars*s{s:04}*fits'))
        d,_=prepare_spoc(dict(path=path.resolve()),cad)
    else:
        path=Path(f'raw/s{s}_exact.fits')
        d,_=extract_cutout(path,float(nss['ra']),float(nss['dec']),cad)
    t=d['time'];f=harmonic_residual(t,d['flux'],p)[0]
    c=max(cad,round(np.median(np.diff(t))*86400)/86400)
    events,_=search(t,f,durations=sorted({*DURATIONS,max(4*c,dur)}),bin_days=c)
    print(s,len(t),robust_sigma(np.diff(f))/2**.5,[(x['center_btjd'],x['duration_days'],round(x['score'],2),round(x['amplitude_ppm'])) for x in events if x['score']>=5])
    return t,f,c,events
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as pool:out=list(pool.map(replay,sectors))
    results={}
    for stop in [5,8]:
        t,f,c,ev=zip(*out[:stop])
        r=periodic_search(np.concatenate(t),np.concatenate(f),float(nss['period']),float(nss['period_error']),dur,np.median(c))
        r['offset_days']=(r['center_btjd']-t0+p/2)%p-p/2
        r['overlap']=overlap(sample,r['center_btjd'],r['duration_days'])
        print(r)
        results[stop]=r
    Path('search.json').write_text(json.dumps(dict(periodic=results,singles=dict(zip(sectors,ev))),indent=2))
