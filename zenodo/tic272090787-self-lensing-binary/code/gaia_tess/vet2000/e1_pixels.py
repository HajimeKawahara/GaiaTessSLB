"""Is the brightening on the target?  TESScut difference images, time-resolved.

For an event at (t0, D): each frame is background-subtracted with the median of the cutout's border pixels;
baseline = mean of good frames with D/2 + 0.1 d < |t - t0| < D/2 + 0.1 d + max(1.5 D, 0.4 d);
difference image = mean(in-event frames) - baseline.  The same is done in 6 consecutive time slices of length
D/2 from t0 - 1.5 D to t0 + 1.5 D: a source fixed on the target stays put, a moving object (asteroid) walks.
Per-pixel noise = scatter of baseline frames / sqrt(n frames).  Centroid of the positive excess is the
flux-weighted mean over pixels with S/N > 2 in a 7x7 box; its error comes from 300 noise realisations.
An independent 3x3-pixel aperture light curve gives the in-event excess relative to the baseline.

Usage: python -I e1_pixels.py TIC SECTOR T0 D_HOURS    -> pix_<TIC>_s<SECTOR>.json and .png
"""
import sys, os, json, glob, warnings
warnings.filterwarnings('ignore')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
tic, sec, t0, Dh = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
D = Dh / 24.0
fn = glob.glob(os.path.join(HERE, 'data', 'tesscut', str(tic), f'*-s{sec:04d}-*astrocut.fits'))[0]
with fits.open(fn, memmap=False) as f:
    d = f[1].data
    t = np.array(d['TIME'], float); F = np.array(d['FLUX'], float); q = np.array(d['QUALITY'], int)
ok = np.isfinite(t) & (q == 0) & np.isfinite(F).all(axis=(1, 2))
t, F = t[ok], F[ok]
ny, nx = F.shape[1:]; cy, cx = ny // 2, nx // 2
border = np.ones((ny, nx), bool); border[1:-1, 1:-1] = False
F = F - np.median(F[:, border], axis=1)[:, None, None]
gap = 0.1; wid = max(1.5 * D, 0.4)
base = (np.abs(t - t0) > D / 2 + gap) & (np.abs(t - t0) < D / 2 + gap + wid)
inev = np.abs(t - t0) < D / 2
B = F[base].mean(0)
# the star is taken to be the brightest baseline pixel of the central 3x3 (TESScut centring is good to ~1 px)
_c = np.unravel_index(np.argmax(B[cy - 1:cy + 2, cx - 1:cx + 2]), (3, 3)); cy, cx = cy - 1 + int(_c[0]), cx - 1 + int(_c[1])
sig1 = 1.4826 * np.median(np.abs(F[base] - np.median(F[base], axis=0)), axis=0)     # per-frame, per-pixel
rng = np.random.default_rng(3)


def centroid(img, sig):
    yy, xx = np.mgrid[:ny, :nx]
    box = (np.abs(yy - cy) <= 3) & (np.abs(xx - cx) <= 3)
    w = np.where(box & (img / sig > 2), img, 0.0)
    if w.sum() <= 0:
        return np.nan, np.nan
    return float((w * xx).sum() / w.sum() - cx), float((w * yy).sum() / w.sum() - cy)


def analyse(mask):
    n = int(mask.sum())
    if n < 3:
        return None
    img = F[mask].mean(0) - B
    sig = sig1 * np.sqrt(1.0 / n + 1.0 / base.sum())
    cxo, cyo = centroid(img, sig)
    mc = np.array([centroid(img + rng.normal(0, sig), sig) for _ in range(300)])
    pk = np.unravel_index(np.argmax(img / sig), img.shape)
    ap = img[cy - 1:cy + 2, cx - 1:cx + 2].sum(); ap_e = np.sqrt((sig[cy - 1:cy + 2, cx - 1:cx + 2] ** 2).sum())
    pos = np.where(img / sig > 2, img, 0.0)
    return dict(n=n, img=img, sig=sig, dx=cxo, dy=cyo, dx_err=float(np.nanstd(mc[:, 0])), dy_err=float(np.nanstd(mc[:, 1])),
                peak_dx=int(pk[1] - cx), peak_dy=int(pk[0] - cy), peak_snr=float((img / sig)[pk]),
                ap3_excess=float(ap), ap3_err=float(ap_e), ap3_snr=float(ap / ap_e),
                frac_in_3x3=float(pos[cy - 1:cy + 2, cx - 1:cx + 2].sum() / pos.sum()) if pos.sum() > 0 else np.nan)


full = analyse(inev)
edges = t0 + D * np.arange(-1.5, 1.51, 0.5)
slices = [analyse((t >= a) & (t < b)) for a, b in zip(edges[:-1], edges[1:])]
star3 = B[cy - 1:cy + 2, cx - 1:cx + 2].sum()
lc3 = F[:, cy - 1:cy + 2, cx - 1:cx + 2].sum(axis=(1, 2))
out = dict(tic=tic, sector=sec, t0=t0, D_h=Dh, file=os.path.relpath(fn, HERE), n_in=int(inev.sum()), n_base=int(base.sum()),
           star_flux_3x3=float(star3),
           full={k: v for k, v in full.items() if k not in ('img', 'sig')} if full else None,
           frac_amp_3x3=float(full['ap3_excess'] / star3) if full else np.nan,
           frac_amp_3x3_err=float(full['ap3_err'] / star3) if full else np.nan,
           slices=[dict(t_mid=float(0.5 * (a + b) - t0), **{k: v for k, v in s.items() if k not in ('img', 'sig')}) if s else None
                   for s, a, b in zip(slices, edges[:-1], edges[1:])])
# motion: straight-line fit of the slice centroids against time (px per hour), using slices with a peak S/N > 4
g = [s for s in out['slices'] if s and s['peak_snr'] > 4 and np.isfinite(s['dx'])]
if len(g) >= 3:
    tt = np.array([s['t_mid'] for s in g]) * 24
    for k in ('dx', 'dy'):
        y = np.array([s[k] for s in g]); e = np.maximum(np.array([s[k + '_err'] for s in g]), 0.05)
        A = np.vstack([np.ones_like(tt), tt]).T / e[:, None]
        cov = np.linalg.inv(A.T @ A); p = cov @ A.T @ (y / e)
        out['rate_' + k + '_px_per_h'] = float(p[1]); out['rate_' + k + '_err'] = float(np.sqrt(cov[1, 1]))
    out['n_slices_fit'] = len(g)
    # peak-pixel track (robust to the centroid box): total displacement of the brightest-S/N pixel
    out['peak_track'] = [(s['peak_dx'], s['peak_dy']) for s in g]
json.dump(out, open(os.path.join(HERE, f'pix_{tic}_s{sec}.json'), 'w'), indent=1)

fig, axs = plt.subplots(2, 5, figsize=(13, 5.2))
ax = axs[0, 0]; ax.imshow(B, origin='lower', cmap='gray_r'); ax.set_title('baseline image', fontsize=8)
ax = axs[0, 1]; v = np.nanmax(np.abs(full['img'] / full['sig']))
im = ax.imshow(full['img'] / full['sig'], origin='lower', cmap='RdBu_r', vmin=-v, vmax=v); ax.set_title(f'in-event diff (S/N), peak {v:.1f}', fontsize=8)
ax = axs[0, 2]; m = np.abs(t - t0) < D / 2 + gap + wid
ax.plot((t[m] - t0) * 24, (lc3[m] / star3 - 1) * 1e3, '.k', ms=2); ax.axvspan(-Dh / 2, Dh / 2, color='gold', alpha=0.3)
ax.set_title('3x3 px aperture [ppt] vs hours', fontsize=8)
ax = axs[0, 3]
for dxo, dyo, col in ((-3, 0, 'C0'), (3, 0, 'C1'), (0, -3, 'C2'), (0, 3, 'C3')):
    l = F[:, cy + dyo - 1:cy + dyo + 2, cx + dxo - 1:cx + dxo + 2].sum(axis=(1, 2))
    ax.plot((t[m] - t0) * 24, (l[m] - np.median(l[base])) / star3 * 1e3, '.', ms=2, color=col, label=f'({dxo},{dyo})')
ax.axvspan(-Dh / 2, Dh / 2, color='gold', alpha=0.3); ax.legend(fontsize=6); ax.set_title('offset 3x3 apertures [ppt of star]', fontsize=8)
axs[0, 4].axis('off')
axs[0, 4].text(0, 0.5, f"TIC {tic} S{sec}\nt0={t0:.2f} D={Dh:.1f} h\n3x3 excess {out['frac_amp_3x3']*1e3:.2f}+-{out['frac_amp_3x3_err']*1e3:.2f} ppt\n"
               f"centroid dx={full['dx']:.2f}+-{full['dx_err']:.2f}\n dy={full['dy']:.2f}+-{full['dy_err']:.2f} px\nfrac in 3x3 {full['frac_in_3x3']:.2f}", fontsize=8)
for k, s in enumerate(slices[:5] if len(slices) > 5 else slices):
    pass
sl = [s for s in slices]
idxs = np.linspace(0, len(sl) - 1, 5).round().astype(int)
for k, i in enumerate(idxs):
    ax = axs[1, k]; s = sl[i]
    if s is None:
        ax.axis('off'); continue
    ax.imshow(s['img'] / s['sig'], origin='lower', cmap='RdBu_r', vmin=-v, vmax=v)
    ax.plot(cx, cy, 'k+', ms=10)
    ax.set_title(f"t0{(edges[i]+edges[i+1])/2-t0:+.2f} d: peak ({s['peak_dx']},{s['peak_dy']}) S/N {s['peak_snr']:.1f}", fontsize=8)
for ax in axs.ravel():
    ax.tick_params(labelsize=6)
fig.tight_layout(); fig.savefig(os.path.join(HERE, f'pix_{tic}_s{sec}.png'), dpi=65)
o = {k: v for k, v in out.items() if k not in ('slices',)}
print(json.dumps(o)[:900])
print('slices:', [(round(s['t_mid'], 2), s['peak_dx'], s['peak_dy'], round(s['peak_snr'], 1), round(s['ap3_snr'], 1)) if s else None for s in out['slices']])
