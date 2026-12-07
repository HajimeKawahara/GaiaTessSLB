"""s06_wd.py -- the white dwarf of TIC 272090787 from the occultation depth, and predictions for the ultraviolet.

Method.  Occultation depth in the TESS band  delta = F_WD / (F_1 + F_WD)  (photon-counting, real TESS response v2.0).
F_1: composite dereddened SED of the primary from s02_primary.py (Gaia XP spectrum 336-1020 nm, PHOENIX-shaped
extension forced through 2MASS/WISE and GALEX NUV).  F_WD = (R_WD/d)^2 x surface flux of a model atmosphere:
pure-H 1D spectra of Tremblay et al. (2011) [Warwick grid_IR], pure-He spectra of Cukanovaite et al. (2021);
R_WD(M, Teff), cooling age from the Montreal sequences (Bedard et al. 2020; thick-H for DA, thin-H for He).
Solve for Teff by bisection for each Monte Carlo draw of (delta, M2, distance, F_1 scale).
Then: progenitor mass (Cummings et al. 2018 IFMR), progenitor lifetime (MIST v1.2, data/mass_age.json), total age;
predicted WD magnitudes and occultation depths in GALEX FUV/NUV, Swift UVOT uvw2/uvm2/uvw1/u/b, Johnson U B V,
SDSS u, TESS; consistency with the GALEX NUV detection and FUV limit.
Run: python -I s06_wd.py
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phot as P

RNG = np.random.default_rng(61)
NMC = 20000
DELTA, EDELTA = 513e-6, 73e-6          # occultation depth, TESS band: final joint light-curve fit, 56 (stat) and 37 (sys incl. the QLP product shift) in quadrature
                                       # (first version of this script used the provisional 500 +- 50 ppm and M2 = 0.61 +- 0.03; outputs kept in data/wd_v1_500ppm.json)
EDELTA_PLUS, EDELTA_MINUS = 66e-6, 80e-6   # asymmetric total error (lightcurve_v2/t6_final.py, 'conservative': stat +54/-57, sys +37/-57 incl. the 43 ppm by which sector 87 with its uniform-rule error would lower the depth)
M2, EM2 = 0.615, 0.021                 # combined/dynamical white-dwarf mass of joint/system_solution.json
prim = json.load(open(os.path.join(HERE, 'data/primary.json')))
DIST, EDIST = prim['adopted']['distance_pc']
EBV = prim['mc']['ebv']['median']
sed = np.loadtxt(os.path.join(HERE, 'data/primary_sed_composite_dereddened.csv'), delimiter=',')
W1, F1 = sed[:, 0], sed[:, 1]
BANDS = ['TESS', 'FUV', 'NUV', 'uvw2', 'uvm2', 'uvw1', 'uvot_u', 'uvot_b', 'U', 'B', 'V', 'u', 'G', 'Ic']
F1_SYS = 0.02                            # absolute scale of the primary's TESS-band flux (XP calibration + composite)

# primary: band-mean f_nu (dereddened), only where the composite covers the band
f1 = {}
for b in BANDS:
    fw, ft = P.filt(b)
    f1[b] = P.band_fnu(W1, F1, b) if fw[0] >= W1[0] else np.nan
print('primary dereddened AB mags:', {b: round(-2.5 * np.log10(v) - 48.6, 3) for b, v in f1.items() if np.isfinite(v)})

# WD grids: band-mean surface f_nu x R^2 on (mass, Teff)
MG = np.arange(0.50, 0.741, 0.02); TG = np.arange(4500.0, 16001.0, 250.0)


def build(atm):
    kind = 'DA' if atm == 'H' else 'He'
    Q = {b: np.zeros((len(MG), len(TG))) for b in BANDS}
    Rg = np.zeros((len(MG), len(TG))); Ag = np.zeros_like(Rg); Lg = np.zeros_like(Rg); Gg = np.zeros_like(Rg)
    for i, m in enumerate(MG):
        for j, t in enumerate(TG):
            logg, R, age, mbol = P.wd_cool(m, t, atm)
            w, f = P.wd_spectrum(t, logg, kind)
            for b in BANDS:
                Q[b][i, j] = P.band_fnu(w, f, b) * (R * P.RSUN) ** 2
            Rg[i, j] = R; Ag[i, j] = age; Gg[i, j] = logg
            Lg[i, j] = R ** 2 * (t / 5772.0) ** 4
    return dict(Q=Q, R=Rg, age=Ag, L=Lg, logg=Gg)


def interp2(grid, m, t, log=True):
    i = np.clip(np.searchsorted(MG, m) - 1, 0, len(MG) - 2); j = np.clip(np.searchsorted(TG, t) - 1, 0, len(TG) - 2)
    a = (m - MG[i]) / (MG[i + 1] - MG[i]); b = (t - TG[j]) / (TG[j + 1] - TG[j])
    g = np.log(grid) if log else grid
    v = (1 - a) * (1 - b) * g[i, j] + a * (1 - b) * g[i + 1, j] + (1 - a) * b * g[i, j + 1] + a * b * g[i + 1, j + 1]
    return np.exp(v) if log else v


GR = {'H': build('H'), 'He': build('He')}
print('grids built')


def solve_teff(atm, m, ratio, d_pc, f1_tess):
    """Teff such that F_WD/F_1 (TESS, photon-weighted f_nu ratio) = ratio"""
    lo, hi = TG[0], TG[-1]
    target = ratio * f1_tess * (d_pc * P.PC) ** 2
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if interp2(GR[atm]['Q']['TESS'], m, mid) > target:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def q3(x):
    lo, md, hi = np.percentile(x, [15.87, 50, 84.13])
    return dict(median=float(md), minus=float(md - lo), plus=float(hi - md), sd=float(np.std(x)))


out = {'inputs': dict(delta_ppm=[DELTA * 1e6, EDELTA * 1e6], delta_ppm_plus_minus=[EDELTA_PLUS * 1e6, EDELTA_MINUS * 1e6], M2=[M2, EM2], distance_pc=[DIST, EDIST], EBV=EBV, F1_sys=F1_SYS,
                      T_AB_primary_dereddened=float(-2.5 * np.log10(f1['TESS']) - 48.6))}
A_band = {b: 0.0 for b in BANDS}
# band extinction for a ~8000 K WD and for the primary (to quote apparent magnitudes)
wq_, fq_ = P.wd_spectrum(8000.0, 8.02, 'DA')
for b in BANDS:
    A_band[b] = float(-2.5 * np.log10(P.band_fnu(wq_, P.redden(wq_, fq_, EBV), b) / P.band_fnu(wq_, fq_, b)))
mc = {}
for atm in ('H', 'He'):
    r = {k: [] for k in ['teff', 'R', 'logg', 'L', 'age', 'm2'] + ['mag_' + b for b in BANDS] + ['depth_' + b for b in BANDS]}
    for it in range(NMC):
        m = RNG.normal(M2, EM2)
        if not (0.50 <= m <= 0.74):
            continue
        z_ = RNG.normal(); dlt = DELTA + z_ * (EDELTA_PLUS if z_ > 0 else EDELTA_MINUS)
        if dlt <= 0:
            continue
        d = RNG.normal(DIST, EDIST); sc = 1 + RNG.normal(0, F1_SYS)
        t = solve_teff(atm, m, dlt / (1 - dlt), d, f1['TESS'] * sc)
        r['teff'].append(t); r['m2'].append(m)
        r['R'].append(interp2(GR[atm]['R'], m, t)); r['logg'].append(interp2(GR[atm]['logg'], m, t, log=False))
        r['L'].append(interp2(GR[atm]['L'], m, t)); r['age'].append(interp2(GR[atm]['age'], m, t))
        for b in BANDS:
            fw = interp2(GR[atm]['Q'][b], m, t) / (d * P.PC) ** 2
            r['mag_' + b].append(-2.5 * np.log10(fw) - 48.6 + A_band[b])
            r['depth_' + b].append(fw / (fw + f1[b] * sc) if np.isfinite(f1[b]) else np.nan)
    mc[atm] = {k: np.array(v) for k, v in r.items()}
    s = {k: q3(v) for k, v in mc[atm].items() if np.all(np.isfinite(v))}
    out['DA' if atm == 'H' else 'DB_He'] = s
    print('%s: Teff %.0f -%.0f +%.0f K   R %.5f +- %.5f Rsun   logg %.3f   L %.2e Lsun (+-%.1e)   t_cool %.2f -%.2f +%.2f Gyr' % (
        atm, s['teff']['median'], s['teff']['minus'], s['teff']['plus'], s['R']['median'], s['R']['sd'], s['logg']['median'],
        s['L']['median'], s['L']['sd'], s['age']['median'] / 1e9, s['age']['minus'] / 1e9, s['age']['plus'] / 1e9))
    print('   apparent AB mags (reddened E(B-V)=%.3f):' % EBV, {b: '%.2f+-%.2f' % (s['mag_' + b]['median'], s['mag_' + b]['sd']) for b in BANDS})
    print('   occultation depths (ppm):', {b: '%.0f' % (s['depth_' + b]['median'] * 1e6) for b in BANDS if 'depth_' + b in s})

# sensitivities (DA): d Teff / d delta, d Teff / d M2
tt = mc['H']['teff']
out['DA']['sensitivity'] = dict(
    dTeff_per_50ppm=float(solve_teff('H', M2, DELTA + 50e-6, DIST, f1['TESS']) - solve_teff('H', M2, DELTA, DIST, f1['TESS'])),
    dTeff_per_0p03Msun=float(solve_teff('H', M2 + 0.03, DELTA, DIST, f1['TESS']) - solve_teff('H', M2, DELTA, DIST, f1['TESS'])),
    Teff_for_M2_0p622=float(solve_teff('H', 0.622, DELTA, DIST, f1['TESS'])),
    Teff_blackbody_same_radius=None)
# blackbody cross-check
Rn = out['DA']['R']['median']
lo, hi = 4000.0, 20000.0
for _ in range(50):
    mid = 0.5 * (lo + hi)
    wbb = np.arange(3000.0, 13000.0, 5.0)
    fbb = np.pi * P.planck(wbb, mid)
    val = P.band_fnu(wbb, fbb, 'TESS') * (Rn * P.RSUN / (DIST * P.PC)) ** 2 / f1['TESS']
    if val > DELTA / (1 - DELTA):
        hi = mid
    else:
        lo = mid
out['DA']['sensitivity']['Teff_blackbody_same_radius'] = float(mid)
# top-hat 600-1000 nm instead of the real response (for the record)
wth = np.arange(6000.0, 10000.1, 5.0)
print('sensitivities:', out['DA']['sensitivity'])

# ------------------------------------------------------------------ GALEX consistency
FUV_UL3, FUV_MARG, NUV_OBS = 21.33, 22.36, 16.8545        # harden/priorart_A_catalogues/galex_forced.json, sed_photometry.csv
gal = {}
for atm, nm in (('H', 'DA'), ('He', 'DB_He')):
    s = out[nm]
    nuv_wd = s['mag_NUV']['median']; fuv_wd = s['mag_FUV']['median']
    # Teff at which the WD alone would reach the 3-sigma FUV limit (M2 = 0.61)
    ts = np.arange(5000, 15001, 50.0)
    fu = np.array([-2.5 * np.log10(interp2(GR[atm]['Q']['FUV'], M2, t) / (DIST * P.PC) ** 2) - 48.6 + A_band['FUV'] for t in ts])
    t_ul = float(np.interp(-FUV_UL3, -fu, ts))
    gal[nm] = dict(NUV_WD=nuv_wd, NUV_WD_err=s['mag_NUV']['sd'], frac_of_observed_NUV=float(10 ** (-0.4 * (nuv_wd - NUV_OBS))),
                   FUV_WD=fuv_wd, FUV_WD_err=s['mag_FUV']['sd'], FUV_limit_3sigma=FUV_UL3, FUV_marginal_2p5sigma=FUV_MARG,
                   WD_FUV_flux_over_3sigma_limit=float(10 ** (-0.4 * (fuv_wd - FUV_UL3))),
                   Teff_max_from_FUV_limit_K=t_ul, consistent_with_FUV_limit=bool(fuv_wd > FUV_UL3))
# K-star chromospheric FUV: field dwarfs of the same BP-RP have FUV-NUV = 5.6-6.7 (FUV-detected third of the sample;
# harden/priorart_A_catalogues/uv_empirical.json), i.e. FUV ~ 22.4-23.6 for NUV = 16.85
gal['primary_chromospheric_FUV_expected'] = [NUV_OBS + 5.6, NUV_OBS + 6.7]
out['galex'] = gal
print('GALEX:', json.dumps(gal, indent=0)[:900])

# ------------------------------------------------------------------ progenitor and total age
ma = json.load(open(os.path.join(HERE, 'data/mass_age.json')))
ages = {}
for feh in ('0.00', '0.25', '0.50'):
    tr = ma['progenitor_tracks'][feh]
    mi = np.array([t['M_init'] for t in tr]); tl = np.array([t['t_end_AGB_Gyr'] for t in tr])
    mfin = np.array([t['M_final'] for t in tr]); mc1 = np.array([t['Mcore_first_TP'] for t in tr])
    ages[feh] = (mi, tl, mfin, mc1)
mi, tl, mfin, mc1 = ages['0.25']
N = 40000
mf = RNG.normal(M2, EM2, N)
# Cummings et al. 2018 (MIST-based) IFMR, low-mass segment; intrinsic scatter ~0.03 Msun in M_f added
mi_c = (mf + RNG.normal(0, 0.03, N) - RNG.normal(0.489, 0.0, N)) / 0.080
ok = (mi_c > 0.9) & (mi_c < 2.85)
tpro = np.exp(np.interp(mi_c[ok], mi, np.log(tl)))
tcool = RNG.choice(mc['H']['age'], ok.sum()) / 1e9
ttot = tpro + tcool
keep = ttot < 13.8
prog = dict(
    ifmr='Cummings et al. 2018, M_f = 0.080 M_i + 0.489 (0.83 < M_i < 2.85), scatter 0.03 Msun',
    M_init=q3(mi_c[ok][keep]), t_progenitor_Gyr=q3(tpro[keep]), t_total_Gyr=q3(ttot[keep]),
    frac_draws_rejected_older_than_universe=float(1 - keep.mean()),
    M_init_point=float((M2 - 0.489) / 0.080),
    t_progenitor_point_Gyr={f: float(np.exp(np.interp((M2 - 0.489) / 0.080, ages[f][0], np.log(ages[f][1])))) for f in ages},
    # MIST's own (theoretical) initial-final relation at [Fe/H]=+0.25 and the truncated-AGB bracket
    mist_Minit_for_Mfinal_0p61=float(np.interp(M2, mfin[mi < 3.3], mi[mi < 3.3])),
    mist_t_for_that_Gyr=float(np.exp(np.interp(np.interp(M2, mfin[mi < 3.3], mi[mi < 3.3]), mi, np.log(tl)))),
    mist_Minit_where_core_at_first_TP_is_0p61=float(np.interp(M2, mc1[mi > 2.2], mi[mi > 2.2])),
    mist_t_for_that_Gyr_max_mass=float(np.exp(np.interp(np.interp(M2, mc1[mi > 2.2], mi[mi > 2.2]), mi, np.log(tl)))))
t_cool_med = out['DA']['age']['median'] / 1e9
prog['total_age_bracket_truncated_AGB_Gyr'] = [t_cool_med + prog['mist_t_for_that_Gyr_max_mass'],
                                               t_cool_med + prog['t_progenitor_Gyr']['median'] + prog['t_progenitor_Gyr']['plus']]
out['progenitor'] = prog
print('progenitor:', json.dumps(prog, indent=0)[:1500])

# nominal WD spectrum at Earth (DA and He) for the figure
for atm, nm, kind in (('H', 'DA', 'DA'), ('He', 'DB_He', 'He')):
    t = out[nm]['teff']['median']; logg = out[nm]['logg']['median']; R = out[nm]['R']['median']
    w, f = P.wd_spectrum(t, logg, kind)
    m = (w > 1000) & (w < 60000)
    np.savetxt(os.path.join(HERE, 'data/wd_spectrum_%s_earth_dereddened.csv' % nm), np.c_[w[m], f[m] * (R * P.RSUN / (DIST * P.PC)) ** 2],
               delimiter=',', header='wavelength_A,flam_erg_s_cm2_A  Teff=%.0f logg=%.3f R=%.5f Rsun d=%.2f pc' % (t, logg, R, DIST))
json.dump(out, open(os.path.join(HERE, 'data/wd.json'), 'w'), indent=1)
