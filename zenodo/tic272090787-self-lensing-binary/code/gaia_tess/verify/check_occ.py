"""Independent check of the dip at the opposite conjunction of TIC 272090787.
Quadratic baseline outside +-5 h in a +-36 h window; in-window = |dt| < 2 h. Same recipe as plot_slb.py, shifted in phase.
Null: the same statistic at 400 other phases (excluding +-0.03 around phases 0 and 0.5)."""
import numpy as np, glob, warnings, sys
warnings.filterwarnings('ignore')
from astropy.io import fits
D = '/PROJECT_ROOT/discovery/gaia_tess'
T0, P = 1488.763, 79.6028
def load(path, col='SAP_FLUX'):
    with fits.open(path) as h:
        d = h[1].data; t = np.array(d['TIME'], float); f = np.array(d[col], float); q = np.array(d['QUALITY'])
    ok = np.isfinite(t) & np.isfinite(f) & (q == 0); return t[ok], f[ok]
LC = []
for p in sorted(glob.glob(f'{D}/lc/787/qlp_s*_272090787.fits')):
    try: LC.append((p[-22:-18], *load(p)))
    except Exception as e: pass
def stat(phase, shift_h=0.0, half=2.0):
    out = []
    for sec, t, f in LC:
        for n in range(int(np.floor((t.min() - T0)/P)) - 1, int(np.ceil((t.max() - T0)/P)) + 1):
            tc = T0 + (n + phase)*P + shift_h/24
            x = (t - tc)*24; k = np.abs(x) < 36
            if (np.abs(x) < half).sum() < 4 or (k & (x < -5)).sum() < 15 or (k & (x > 5)).sum() < 15: continue
            o = k & (np.abs(x) > 5)
            c = np.polyfit(x[o], f[o], 2); y = (f[k]/np.polyval(c, x[k]) - 1)*1e6; xx = x[k]
            inn = np.abs(xx) < half
            out.append((sec, n, np.mean(y[inn]), np.std(y[np.abs(xx) > 5])/np.sqrt(inn.sum()), inn.sum()))
    return out
def combine(o):
    if not o: return np.nan, np.nan, 0
    a = np.array([r[2] for r in o]); e = np.array([r[3] for r in o]); w = 1/e**2
    return np.sum(w*a)/np.sum(w), 1/np.sqrt(np.sum(w)), len(o)
for ph, sh, lab in ((0.0, 0, 'pulse (phase 0)'), (0.5, 0, 'phase 0.5'), (0.5, 0.5, 'phase 0.5 + 0.5 h'), (0.5, 24*0.97, 'Gaia-eccentric prediction (phase 0.5 + 0.97 d)'), (0.5, -24*0.97, 'phase 0.5 - 0.97 d')):
    o = stat(ph, sh); m, e, n = combine(o)
    print(f'{lab}: mean {m:7.0f} +- {e:4.0f} ppm (white), {n} epochs')
    if ph == 0.5 and sh in (0, 0.5):
        for r in o: print(f'    S{r[0]} n={r[1]}+0.5: {r[2]:7.0f} +- {r[3]:4.0f} ppm ({r[4]} pts)')
rng = np.random.default_rng(1); null = []
for ph in np.linspace(0.04, 0.96, 461):
    if abs(ph - 0.5) < 0.03: continue
    m, e, n = combine(stat(ph))
    if n >= 3: null.append((ph, m, e, n))
null = np.array(null); z = null[:, 1]/null[:, 2]
print(f'null: {len(null)} phases, mean-amplitude rms {null[:,1].std():.0f} ppm, z rms {z.std():.2f}, min z {z.min():.1f} at phase {null[z.argmin(),0]:.3f}, max z {z.max():.1f}; most negative mean {null[:,1].min():.0f} ppm')
m, e, n = combine(stat(0.5, 0.5)); print(f'phase-0.5 dip: {m:.0f} ppm; empirical sigma from null rms -> {m/null[:,1].std():.1f} sigma; null phases as deep: {(null[:,1] <= m).sum()} of {len(null)}')
