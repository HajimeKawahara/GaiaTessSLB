"""s04_mass_age.py -- (1) mass and age of the primary from MIST v1.2 tracks (Choi et al. 2016), [Fe/H]=0..+0.5;
(2) empirical cross-checks: Torres, Andersen & Gimenez (2010) M(Teff, logg, [Fe/H]) and Eker et al. (2018) M-L;
(3) progenitor quantities from the same tracks: pre-white-dwarf lifetime, core mass at the first thermal pulse,
    final mass, maximum radii on the RGB / early AGB / TP-AGB, radius when the core reaches the white-dwarf mass.
Inputs: data/primary.json (Teff, L, R from s02_primary.py), data/mist_tracks_compact.npz (s01_mist_compact.py).
Run: python -I s04_mass_age.py
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

Z = np.load(os.path.join(HERE, 'data/mist_tracks_compact.npz'), allow_pickle=True)
COLS = list(Z['cols'])
ci = {c: i for i, c in enumerate(COLS)}
FEHS = [0.0, 0.25, 0.5]
tracks = {}
for k in Z.files:
    if '|' in k:
        f, m = k.split('|')
        tracks[(float(f), float(m))] = Z[k]
masses = sorted({m for (f, m) in tracks})
ZX_SUN = 0.0181          # (Z/X) photospheric, Asplund et al. 2009 (MIST reference)

prim = json.load(open(os.path.join(HERE, 'data/primary.json')))['adopted']
TEFF, ETEFF = prim['Teff_K']; LUM, ELUM = prim['L_Lsun']; RAD, ERAD = prim['R1_Rsun']
FEH_OBS, EFEH_OBS = 0.30, 0.12
ETEFF_MODEL = 60.0       # allowance for the model Teff scale (mixing length, boundary conditions)
print('inputs: Teff %.0f+-%.0f  L %.3f+-%.3f  R %.3f+-%.3f  [Fe/H] %.2f+-%.2f' % (TEFF, ETEFF, LUM, ELUM, RAD, ERAD, FEH_OBS, EFEH_OBS))


def ms_grid(mlo=0.70, mhi=1.30, dfeh=0.025):
    """points (mass, feh_init, eep) on ZAMS..RGB-tip with age < 13.8 Gyr; tracks interpolated linearly in [Fe/H]_init
    at fixed (mass, EEP).  Returns arrays and prior weights (flat in mass, flat in age, flat in [Fe/H]_init)."""
    ms = [m for m in masses if mlo <= m <= mhi and all((f, m) in tracks for f in FEHS)]
    dm = np.gradient(np.array(ms))
    rows = []
    for m, dmi in zip(ms, dm):
        t3 = [tracks[(f, m)] for f in FEHS]
        n = min(len(t) for t in t3); n = min(n, 605)
        e0 = 201                                   # index of EEP 202 (ZAMS)
        if n <= e0 + 5:
            continue
        for fa in np.arange(-0.0, 0.5001, dfeh):
            j = 0 if fa <= 0.25 else 1
            a = (fa - FEHS[j]) / 0.25
            t = (1 - a) * t3[j][e0:n] + a * t3[j + 1][e0:n]
            age = t[:, ci['star_age']]
            dage = np.gradient(age)
            ok = age < 13.8e9
            feh_s = t[:, ci['log_surf_z']] - np.log10(np.clip(t[:, ci['surface_h1']], 1e-3, None)) - np.log10(ZX_SUN)
            w = dage * dmi * dfeh
            rows.append(np.c_[np.full(ok.sum(), m), np.full(ok.sum(), fa), age[ok], t[ok, ci['log_Teff']], t[ok, ci['log_L']],
                              t[ok, ci['log_R']], t[ok, ci['log_g']], feh_s[ok], w[ok], np.arange(e0 + 1, n + 1)[ok]])
    return np.concatenate(rows)


G_ = ms_grid()
gm, gf, gage, glt, glL, glR, glg, gfs, gw, geep = G_.T
print('grid points:', len(gm), ' surface-minus-initial [Fe/H] median %.3f' % np.median(gfs - gf))


def wq(x, w, qs=(0.1587, 0.5, 0.8413, 0.025, 0.975)):
    o = np.argsort(x); c = np.cumsum(w[o]); c /= c[-1]
    return [float(np.interp(q, c, x[o])) for q in qs]


def posterior(teff, eteff, obs2, eobs2, kind='L', feh=FEH_OBS, efeh=EFEH_OBS, extra=None):
    et = np.hypot(eteff, ETEFF_MODEL)
    chi = ((10 ** glt - teff) / et) ** 2 + ((gfs - feh) / efeh) ** 2
    if kind == 'L':
        chi += ((10 ** glL - obs2) / eobs2) ** 2
    else:
        chi += ((10 ** glR - obs2) / eobs2) ** 2
    w = gw * np.exp(-0.5 * chi)
    if extra is not None:
        w = w * extra
    r = {}
    for name, x in [('M1', gm), ('age_Gyr', gage / 1e9), ('logg', glg), ('feh_init', gf), ('R', 10 ** glR), ('Teff', 10 ** glt)]:
        lo, md, hi, l2, h2 = wq(x, w)
        mu = float(np.sum(w * x) / np.sum(w)); sd = float(np.sqrt(np.sum(w * (x - mu) ** 2) / np.sum(w)))
        r[name] = dict(median=md, minus=md - lo, plus=hi - md, lo95=l2, hi95=h2, mean=mu, sd=sd)
    r['rho_cgs'] = dict(median=wq(gm * 1.98841e33 / (4 / 3 * np.pi * (10 ** glR * 6.957e10) ** 3), w)[1])
    r['frac_on_MS_before_TAMS'] = float(np.sum(w[geep <= 454]) / np.sum(w))
    r['min_chi2'] = float(chi.min())
    r['frac_age_lt_1Gyr'] = float(np.sum(w[gage < 1e9]) / np.sum(w)); r['frac_age_gt_8Gyr'] = float(np.sum(w[gage > 8e9]) / np.sum(w))
    return r, w


out = {}
out['mist_Teff_L'], w_main = posterior(TEFF, ETEFF, LUM, ELUM, 'L')
out['mist_Teff_R'], _ = posterior(TEFF, ETEFF, RAD, ERAD, 'R')
out['mist_fixed_feh'] = {}
for f in (0.20, 0.30, 0.45):
    out['mist_fixed_feh']['%.2f' % f], _ = posterior(TEFF, ETEFF, LUM, ELUM, 'L', feh=f, efeh=0.03)
out['mist_Teff_plus100'], _ = posterior(TEFF + 100, ETEFF, LUM * 1.065, ELUM, 'L')     # if E(B-V) were 0.03 higher (spectroscopic Teff)
# with the system-age lower bound from the white dwarf (cooling age + shortest plausible progenitor life ~ 1.6 Gyr)
out['mist_age_gt_1p6Gyr'], _ = posterior(TEFF, ETEFF, LUM, ELUM, 'L', extra=(gage > 1.6e9))
for k in ['mist_Teff_L', 'mist_Teff_R', 'mist_Teff_plus100', 'mist_age_gt_1p6Gyr']:
    r = out[k]
    print('%-20s M1 = %.3f -%.3f +%.3f   age = %.1f -%.1f +%.1f Gyr (95%%: %.1f-%.1f)  logg %.3f  [Fe/H]i %.2f' % (
        k, r['M1']['median'], r['M1']['minus'], r['M1']['plus'], r['age_Gyr']['median'], r['age_Gyr']['minus'], r['age_Gyr']['plus'],
        r['age_Gyr']['lo95'], r['age_Gyr']['hi95'], r['logg']['median'], r['feh_init']['median']))
for f, r in out['mist_fixed_feh'].items():
    print('  [Fe/H]=%s: M1 = %.3f -%.3f +%.3f  age %.1f -%.1f +%.1f' % (f, r['M1']['median'], r['M1']['minus'], r['M1']['plus'],
                                                                         r['age_Gyr']['median'], r['age_Gyr']['minus'], r['age_Gyr']['plus']))

# ------------------------------------------------------------------ empirical relations
RNG = np.random.default_rng(1)
N = 20000
T = RNG.normal(TEFF, ETEFF, N); R = RNG.normal(RAD, ERAD, N); F = RNG.normal(FEH_OBS, EFEH_OBS, N); Lm = RNG.normal(LUM, ELUM, N)
a = [1.5689, 1.3787, 0.4243, 1.139, -0.1425, 0.01969, 0.1010]      # Torres et al. 2010, eq. for log M (checked vs arXiv:0908.2624 source)
M = np.full(N, 0.95)
for _ in range(60):          # logg depends on M: fixed-point iteration
    logg = np.log10(6.67430e-8 * M * 1.98841e33 / (R * 6.957e10) ** 2)
    X = np.log10(T) - 4.1
    M = 10 ** (a[0] + a[1] * X + a[2] * X ** 2 + a[3] * X ** 3 + a[4] * logg ** 2 + a[5] * logg ** 3 + a[6] * F)
M_t = M * 10 ** RNG.normal(0, 0.027, N)                              # intrinsic scatter 0.027 dex
out['torres2010'] = dict(M1=float(np.median(M_t)), err=float(np.std(M_t)), M1_no_scatter_sd=float(np.std(M)),
                         note='self-consistent with logg from M and R; steep in logg, so effectively weak')
M_e = 10 ** ((np.log10(Lm) + RNG.normal(0.007, 0.026, N)) / RNG.normal(5.743, 0.413, N))
out['eker2018_MLR'] = dict(M1=float(np.median(M_e)), err=float(np.std(M_e)), note='log L = 5.743 log M - 0.007 (0.72-1.05 Msun); solar-neighbourhood mix, no [Fe/H] term')
print('Torres 2010: %.3f +- %.3f ;  Eker 2018 MLR: %.3f +- %.3f' % (out['torres2010']['M1'], out['torres2010']['err'], out['eker2018_MLR']['M1'], out['eker2018_MLR']['err']))

# adopted M1: MIST (Teff, L) posterior, error enlarged by the spread between input choices
r = out['mist_Teff_L']['M1']
alt = [out['mist_Teff_R']['M1']['mean'], out['mist_Teff_plus100']['M1']['mean']]
sys_m = float(np.max(np.abs(np.array(alt) - r['mean'])))
out['adopted'] = dict(M1_Msun=[r['mean'], float(np.hypot(r['sd'], sys_m))], M1_stat_sd=r['sd'], M1_sys=sys_m, M1_mean_by_variant=dict(Teff_R=alt[0], Teff_plus100K=alt[1]),
                      M1_mean_fixed_feh={k: [v['M1']['mean'], v['M1']['sd']] for k, v in out['mist_fixed_feh'].items()}, min_chi2=out['mist_Teff_L']['min_chi2'],
                      frac_age_lt_1Gyr=out['mist_Teff_L']['frac_age_lt_1Gyr'], frac_age_gt_8Gyr=out['mist_Teff_L']['frac_age_gt_8Gyr'],
                      age_Gyr_68=[out['mist_Teff_L']['age_Gyr']['median'] - out['mist_Teff_L']['age_Gyr']['minus'], out['mist_Teff_L']['age_Gyr']['median'] + out['mist_Teff_L']['age_Gyr']['plus']],
                      age_Gyr_95=[out['mist_Teff_L']['age_Gyr']['lo95'], out['mist_Teff_L']['age_Gyr']['hi95']],
                      age_Gyr_median=out['mist_Teff_L']['age_Gyr']['median'], logg=out['mist_Teff_L']['logg']['median'])
print('ADOPTED', json.dumps(out['adopted']))

# ------------------------------------------------------------------ progenitor tracks
prog = {}
for f in FEHS:
    rows = []
    for m in masses:
        if m < 1.0 or m > 4.0 or (f, m) not in tracks:
            continue
        t = tracks[(f, m)]
        n = len(t)
        if n < 1409:
            continue
        age = t[:, ci['star_age']]; R = 10 ** t[:, ci['log_R']]; mc = t[:, ci['he_core_mass']]; cc = t[:, ci['c_core_mass']]
        tp = slice(807, 1409)
        # radius on the TP-AGB when the H-exhausted core first reaches 0.58, 0.61, 0.64 Msun
        rc = {}
        for target in (0.58, 0.61, 0.64):
            i = np.where(mc[707:1409] >= target)[0]
            rc['%.2f' % target] = float(R[707 + i[0]]) if len(i) and mc[707] < target else (float('nan') if not len(i) else float(R[707]))
        rows.append(dict(M_init=m, t_TAMS_Gyr=float(age[453] / 1e9), t_RGBtip_Gyr=float(age[604] / 1e9), t_TPAGB_start_Gyr=float(age[807] / 1e9),
                         t_end_AGB_Gyr=float(age[1408] / 1e9), Mcore_RGBtip=float(mc[604]), Mcore_first_TP=float(mc[807]),
                         Mcore_end_AGB=float(mc[1408]), M_final=float(t[min(n, 1710) - 1, ci['star_mass']]),
                         Rmax_RGB=float(R[453:605].max()), Rmax_EAGB=float(R[706:808].max()), Rmax_TPAGB=float(R[tp].max()),
                         R_when_core=rc))
    prog['%.2f' % f] = rows
out['progenitor_tracks'] = prog
for f in ('0.25',):
    print('MIST [Fe/H]=%s progenitor tracks:' % f)
    for r in prog[f]:
        if abs(r['M_init'] * 100 % 20) < 1e-6 or r['M_init'] in (1.5, 2.5):
            print('  Mi %.2f  t_TPAGB %.2f Gyr  t_end %.2f  Mc(RGBtip) %.3f  Mc(1TP) %.3f  Mfin %.3f  Rmax RGB %.0f EAGB %.0f TPAGB %.0f  R(core=0.61) %.0f' % (
                r['M_init'], r['t_TPAGB_start_Gyr'], r['t_end_AGB_Gyr'], r['Mcore_RGBtip'], r['Mcore_first_TP'], r['M_final'], r['Rmax_RGB'],
                r['Rmax_EAGB'], r['Rmax_TPAGB'], r['R_when_core']['0.61']))
json.dump(out, open(os.path.join(HERE, 'data/mass_age.json'), 'w'), indent=1)
