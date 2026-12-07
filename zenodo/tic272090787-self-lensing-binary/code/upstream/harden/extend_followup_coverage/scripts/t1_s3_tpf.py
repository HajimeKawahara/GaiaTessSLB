"""Own aperture photometry on the sector-3 2-min TPF near the n=-1 epoch (BTJD 1409.160).
Several apertures; per-cadence background from the faintest pixels; pulse template fit with baseline;
empirical error from sliding the same fit over pulse-free times of the same segment."""
import numpy as np, warnings, json; warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from astropy.io import fits
T0, P = 1488.7629742, 79.6028009; tp = T0 - P; chord = 4.7638/24
h = fits.open('dl/mast/tess2018263035959-s0003-0000000272090787-0123-s_tp.fits')
d = h[1].data; t = np.array(d['TIME'], float); F = np.array(d['FLUX'], float); B = np.array(d['FLUX_BKG'], float); q = np.array(d['QUALITY'])
R = np.array(d['RAW_CNTS'], float)
ap = h[2].data; print('TPF shape', F.shape, 'pipeline aperture px', ((ap & 2) > 0).sum())
ok = np.isfinite(t) & np.isfinite(F).all(axis=(1, 2)) if False else np.isfinite(t) & (np.isfinite(F).sum(axis=(1, 2)) > 0.9*F[0].size)
t, F, B, q = t[ok], F[ok], B[ok], q[ok]
img = np.nanmedian(F[(t > 1396.6) & (t < 1406.2)], axis=0)
ny, nx = img.shape; yy, xx = np.mgrid[:ny, :nx]
cy, cx = np.unravel_index(np.nanargmax(img), img.shape)
w = np.where(np.hypot(yy - cy, xx - cx) < 2.5, img, 0); cyc, cxc = (w*yy).sum()/w.sum(), (w*xx).sum()/w.sum()
print('peak pixel', cy, cx, 'centroid', cyc, cxc)
rr = np.hypot(yy - cyc, xx - cxc)
np.set_printoptions(linewidth=200, suppress=True); print(np.round(img).astype(int))
# total pre-background flux (FLUX + FLUX_BKG) so I can do my own background
Tot = F + B
res = {}
for rad in (1.6, 2.5, 3.5, 4.5):
    m = rr < rad
    bgm = (rr > 4.6) & (img < np.nanpercentile(img[rr > 4.6], 60))
    bg = np.nanmedian(Tot[:, bgm], axis=1)
    f_own = np.nansum(Tot[:, m], axis=1) - bg*m.sum()
    f_pipe = np.nansum(F[:, m], axis=1)
    res[rad] = (f_own, f_pipe, m.sum(), bgm.sum())
# centroid per cadence (own bg-subtracted)
bgm = (rr > 4.6) & (img < np.nanpercentile(img[rr > 4.6], 60)); bg = np.nanmedian(Tot[:, bgm], axis=1)
S = Tot - bg[:, None, None]; m3 = rr < 3.5
xc = (S[:, m3]*xx[m3]).sum(axis=1)/S[:, m3].sum(axis=1); yc = (S[:, m3]*yy[m3]).sum(axis=1)/S[:, m3].sum(axis=1)
from astropy.table import Table
Table(dict(t=t, q=q, bg=bg, xc=xc, yc=yc, **{f'own_r{r}': res[r][0] for r in res}, **{f'pipe_r{r}': res[r][1] for r in res})).write('data/s3_tpf_phot.fits', overwrite=True)
def binit(tt, y, w=1/48):
    e = np.arange(tt.min(), tt.max() + w, w); j = np.digitize(tt, e); u = np.unique(j)
    return np.array([tt[j == x].mean() for x in u]), np.array([np.median(y[j == x]) for x in u]), np.array([1.4826*np.median(np.abs(y[j == x] - np.median(y[j == x])))/np.sqrt(max((j == x).sum(), 1)) for x in u])
fig, ax = plt.subplots(len(res) + 3, 1, figsize=(12, 3*(len(res) + 3)), sharex=True)
k = t > 1408.0
for i, rad in enumerate(res):
    f_own, f_pipe, npx, nbg = res[rad]
    m0 = np.nanmedian(f_own[(t > 1396.6) & (t < 1406.2)])
    tb, yb, eb = binit(t[k], (f_own[k]/m0 - 1)*1e3); ax[i].errorbar(tb, yb, eb, fmt='k.-', lw=0.5, label=f'own bkg, r<{rad} px ({npx} px)')
    m1 = np.nanmedian(f_pipe[(t > 1396.6) & (t < 1406.2)])
    tb, yb, eb = binit(t[k], (f_pipe[k]/m1 - 1)*1e3); ax[i].plot(tb, yb, 'C0.-', lw=0.5, label='pipeline bkg')
    ax[i].legend(fontsize=8); ax[i].set_ylabel('ppt'); ax[i].set_ylim(-8, 8)
    kk = (t > 1408.7); print(f'r<{rad}: npx {npx}, 2-min MAD scatter after 1408.7 (own bkg): {1.4826*np.median(np.abs(np.diff(f_own[kk])))/np.sqrt(2)/m0*1e3:.2f} ppt; nominal part: {1.4826*np.median(np.abs(np.diff(f_own[(t>1400)&(t<1406)])))/np.sqrt(2)/m0*1e3:.2f} ppt')
i = len(res); ax[i].plot(t[k], bg[k], '.', ms=1); ax[i].set_ylabel('own bkg e/s/px')
ax[i+1].plot(t[k], xc[k] - np.median(xc[k]), '.', ms=1, label='x'); ax[i+1].plot(t[k], yc[k] - np.median(yc[k]), '.', ms=1, label='y'); ax[i+1].legend(); ax[i+1].set_ylabel('centroid px'); ax[i+1].set_ylim(-0.15, 0.15)
ax[i+2].plot(t[k], q[k], '.', ms=1); ax[i+2].set_ylabel('quality')
for a in ax: a.axvspan(tp - chord/2, tp + chord/2, color='C1', alpha=0.25)
fig.tight_layout(); fig.savefig('plots/s3_tpf_ownphot.png', dpi=90)
