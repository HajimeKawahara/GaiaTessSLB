"""Estimate beaming from the displayed 220 equal-sector bins, with sector deletion errors."""
import json
from pathlib import Path
import numpy as np

def estimate(out):
    pred=json.loads((out/'prediction.json').read_text())
    blocks=[]
    with np.load(out/'qlp_series.npz') as d:
        sectors=np.unique(d['sector'])
        for sector in sectors:
            use=d['sector']==sector
            t=d['btjd'][use]
            phi=2*np.pi*(t-pred['primary_epoch_btjd'])/pred['period_days']
            ix=d['bin_index'][use].astype(int)
            w=d['sector_error_scale_ppm'][use]**-2
            matrix=np.column_stack([d['beaming_ppm'][use]/pred['beaming_mean_ppm'],np.cos(phi),
                d['ellipsoidal_ppm'][use]/pred['ellipsoidal_mean_ppm'],np.sin(2*phi),d['sap_ppm'][use]])
            B=np.c_[np.ones(len(t)),(t-t.mean())/np.ptp(t)]
            # The phase display removes a fitted line from SAP only. Measure its response
            # to each template before fitting the displayed data.
            matrix-=B@np.linalg.solve((B.T*w)@B,(B.T*w)@matrix)
            np.testing.assert_allclose(matrix[:,-1],d['detrended_ppm'][use],atol=1.e-7,rtol=0)
            sums=np.zeros((220,5))
            np.add.at(sums,ix,w[:,None]*matrix)
            total=np.bincount(ix,weights=w,minlength=220)[:,None]
            blocks.append(np.divide(sums,total,out=np.full_like(sums,np.nan),where=total>0))
    blocks=np.array(blocks)
    assert np.min(np.sum(np.isfinite(blocks[:,:,0]),axis=0))>=3
    def fit(z):
        x=np.nanmean(z,axis=0)
        matrix=np.c_[x[:,:4],np.ones(len(x))]
        return np.linalg.lstsq(matrix,x[:,4],rcond=None)[0]
    value=fit(blocks)
    leave=np.array([fit(np.delete(blocks,i,axis=0)) for i in range(len(sectors))])
    error=np.sqrt(len(sectors)-1)*leave.std(axis=0)
    injection=np.array([pred['beaming_mean_ppm'],0.,pred['ellipsoidal_mean_ppm'],0.,0.])
    test=blocks.copy()
    test[:,:,4]+=test[:,:,:4]@injection[:4]
    np.testing.assert_allclose(fit(test)-value,injection,rtol=0,atol=1.e-8)
    saved=np.load(out/'qlp_sectors.npz')
    np.testing.assert_allclose(blocks[:,:,4],saved['data'],rtol=0,atol=1.e-8,equal_nan=True)
    return dict(sectors=sectors.astype(int),order=['beaming','cosine','ellipsoidal','sine_harmonic_2','offset'],
        coefficients_ppm=value,sector_jackknife_sd_ppm=error,leave_one_out_ppm=leave,
        note='Fit the displayed data with equal bin weights after applying the same sector baselines and phase-bin operator to the templates. All phases retained. The plotted theoretical overlay stays fixed.')
if __name__=='__main__':
    import sys
    d=estimate(Path(sys.argv[1]))
    print(d['coefficients_ppm'],d['sector_jackknife_sd_ppm'],d['leave_one_out_ppm'][:,0])
