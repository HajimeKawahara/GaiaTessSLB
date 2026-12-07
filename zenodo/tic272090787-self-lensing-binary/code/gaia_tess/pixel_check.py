"""Pixel-level check of a pulse with a TESScut cutout: difference image (in-pulse minus
out-of-pulse) versus the direct image, centroids of both, and per-pixel pulse amplitudes.
Usage: python pixel_check.py <tpf.fits> <t_mid BTJD> <dur_h> <out.png> [label]"""
import sys, numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

fn, tc, dur, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
label = sys.argv[5] if len(sys.argv) > 5 else ''
ra0 = float(sys.argv[6]) if len(sys.argv) > 6 else None; de0 = float(sys.argv[7]) if len(sys.argv) > 7 else None
h = fits.open(fn); d = h[1].data
t = np.array(d['TIME'], float); F = np.array(d['FLUX'], float); q = np.array(d['QUALITY'])
ok = np.isfinite(t) & (q == 0) & np.all(np.isfinite(F), axis=(1, 2))
t, F = t[ok], F[ok]
half = dur / 48.0
win = np.abs(t - tc) < 1.0
tin = np.abs(t - tc) < 0.8 * half
tout = (np.abs(t - tc) > 1.4 * half) & (np.abs(t - tc) < 0.75)
print(f'{fn}: {ok.sum()} good cadences; in-pulse {tin.sum()}, out-of-pulse {tout.sum()}')
# remove a per-pixel linear trend fitted to the out-of-pulse cadences (background/pointing drifts)
x = t[win] - tc
A = np.column_stack([np.ones(tout.sum()), t[tout] - tc])
Fw = F[win].reshape(win.sum(), -1); Fo = F[tout].reshape(tout.sum(), -1)
coef, *_ = np.linalg.lstsq(A, Fo, rcond=None)
res = Fw - np.column_stack([np.ones(win.sum()), x]) @ coef
inw = tin[win]; outw = tout[win]
diff = (res[inw].mean(0) - res[outw].mean(0)).reshape(F.shape[1:])
err = (res[outw].std(0) * np.sqrt(1.0 / inw.sum() + 1.0 / outw.sum())).reshape(F.shape[1:])
# direct image: median minus a background level (faintest 20% of pixels)
med = np.median(F[tout], axis=0)
bkg = np.median(np.sort(med.ravel())[:max(3, med.size // 5)])
direct = med - bkg
yy, xx = np.mgrid[:F.shape[1], :F.shape[2]]
def cen(im):
    w = np.clip(im, 0, None); return (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
cd = cen(direct); cdf = cen(np.where(diff / err > 2, diff, 0))
print(f'direct-image centroid (x,y) = ({cd[0]:.2f}, {cd[1]:.2f}); difference-image centroid = ({cdf[0]:.2f}, {cdf[1]:.2f}); '
      f'offset = {np.hypot(cd[0]-cdf[0], cd[1]-cdf[1]):.2f} px')
snr = diff / err
print('difference image S/N map:'); print(np.round(snr, 1))
frac = diff / np.where(direct > 0.02 * direct.max(), direct, np.nan)
print('pulse amplitude / direct flux per pixel [ppm] (pixels with > 2% of peak flux):'); print(np.round(frac * 1e6, 0))
tot_in = (diff * (direct > 0.05 * direct.max())).sum(); tot_dir = (direct * (direct > 0.05 * direct.max())).sum()
print(f'summed over pixels > 5% of peak: pulse = {tot_in/tot_dir*1e6:.0f} ppm of the direct flux')
tx = ty = None
try:
    w = WCS(h[2].header)
    if ra0 is not None:
        tx, ty = w.all_world2pix([[ra0, de0]], 0)[0]
        print(f'target (Gaia position) at pixel ({tx:.2f}, {ty:.2f})')
except Exception as ex:
    print('wcs fail', ex)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
im = ax[0].imshow(direct, origin='lower', cmap='viridis'); ax[0].set_title('direct image (out-of-pulse median − bkg)'); plt.colorbar(im, ax=ax[0], fraction=0.046)
im = ax[1].imshow(diff, origin='lower', cmap='RdBu_r', vmin=-np.abs(diff).max(), vmax=np.abs(diff).max()); ax[1].set_title('difference image (in − out of pulse) [e-/s]'); plt.colorbar(im, ax=ax[1], fraction=0.046)
im = ax[2].imshow(snr, origin='lower', cmap='RdBu_r', vmin=-6, vmax=6); ax[2].set_title('difference image S/N per pixel'); plt.colorbar(im, ax=ax[2], fraction=0.046)
for a in ax:
    a.plot(*cd, 'k+', ms=12, mew=1.5); a.plot(*cdf, 'mx', ms=10, mew=1.5)
    if tx is not None: a.plot(tx, ty, 'o', mfc='none', mec='w', ms=14, mew=1.2)
fig.suptitle(f'{label}  pulse at BTJD {tc:.2f}: + direct centroid, x difference centroid, o Gaia position', fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(out, dpi=100)
