"""Within-sector cyclic shifts of residuals, retaining the survey period and width trials."""
from search import *
from concurrent.futures import ProcessPoolExecutor
from astropy.timeseries import BoxLeastSquares
from scripts.common.pulse_search import prepare_spoc
def get(s):
    if s<100:
        path=next(Path('raw/lightcurves').glob(f'*tars*s{s:04}*fits'))
        d,_=prepare_spoc(dict(path=path.resolve()),cad)
    else:
        d,_=extract_cutout(Path(f'raw/s{s}_exact.fits'),float(nss['ra']),float(nss['dec']),cad)
    t=d['time']
    return t,harmonic_residual(t,d['flux'],p)[0]
def trials(seed):
    rng=np.random.default_rng(seed)
    out=[]
    for i in range(128):
        flux=np.concatenate([np.roll(f,rng.integers(len(f))) for f in residuals])
        best=periodic_search(times,flux,float(nss['period']),float(nss['period_error']),dur,cadence)
        dt=(best['center_btjd']-t0+p/2)%p-p/2
        out.append([best['formal_depth_snr'],best['period_days'],best['duration_days'],dt])
    return out
if __name__=='__main__':
    split,residuals=zip(*map(get,sectors))
    times=np.concatenate(split)
    cadence=np.median([max(cad,round(np.median(np.diff(t))*86400)/86400) for t in split])
    r=periodic_search(times,np.concatenate(residuals),float(nss['period']),float(nss['period_error']),dur,cadence)
    print('exact',r)
    score=r['formal_depth_snr']
    with ProcessPoolExecutor(16) as pool:mock=np.vstack(list(pool.map(trials,52869343+np.arange(64))))
    np.savetxt('scrambles.csv',mock,header='max_snr,period,duration,dt',delimiter=',',comments='')
    print(len(mock),np.percentile(mock[:,0],[50,95,99,99.9,100]),sum(mock[:,0]>=score),sum((mock[:,0]>=score)&(abs(mock[:,3])<.25)))
