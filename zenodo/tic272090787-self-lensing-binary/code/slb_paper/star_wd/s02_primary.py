"""s02_primary.py -- radius, Teff, luminosity of the primary of TIC 272090787 by routes that do not use the
Castelli-Kurucz SED grid of the earlier quick analysis (harden/refute_A_astrophysics/s10_sed.py).

Route (a)  angular diameter from surface-brightness / IRFM colour relations + NSS parallax:
           Kervella et al. 2004 (V-K; interferometry), Boyajian et al. 2014 (V-K; interferometry),
           Casagrande et al. 2010 (m_J with V-J, V-H, V-Ks; IRFM).
Route (b)  bolometric flux by direct integration of the observed SED: Gaia DR3 XP sampled spectrum (336-1020 nm),
           2MASS JHKs + AllWISE W1 W2 (interpolated with a PHOENIX shape forced through the photometry), GALEX NUV
           anchoring the UV tail; Teff from colour relations (Casagrande et al. 2010; Mucciarelli et al. 2021);
           theta = 2 sqrt(Fbol / sigma Teff^4).
Cross-check: Fbol from the Casagrande et al. 2010 flux calibrations; Teff from Fbol + interferometric theta.
Extinction: prior E(B-V) = 0.015 +- 0.015 (>= 0) from s03_nad_extinction.py and Gaia field stars (see results json).
All uncertainties by Monte Carlo over photometry, [Fe/H], E(B-V), parallax, calibration scatter and K-band system.
Coefficients were checked against the arXiv sources in cache/papers (x_casagrande2010, x_kervella2004,
x_boyajian2014, x_mucciarelli2021).
Run: python -I s02_primary.py
"""
import os, sys, csv, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phot as P

RNG = np.random.default_rng(20261115)
NMC = 4000
PLX, EPLX = 8.114932754146958, 0.01459052       # Gaia DR3 NSS (AstroSpectroSB1) parallax [mas]
FEH0, EFEH = 0.30, 0.12                         # [Fe/H] prior: +0.2..+0.45 (GSP-Spec [M/H]=+0.43, [Fe/M]=-0.10; GSP-Phot +0.20)
EBV0, EEBV = 0.015, 0.015                       # reddening prior, truncated at 0: Na D limit (<0.015 nominal, <0.03-0.05 with the 0.3-0.5 dex
                                                # scatter of N(NaI)-N(H)), Gaia field stars (A0~0 to 115 pc, median 0.08 at 115-160 pc), GSP-Phot A0=0.002

# ---------------------------------------------------------------- photometry (mag, error incl. 0.008 variability floor)
VAR = 0.008          # rotational modulation (median R_var 1.8 % peak-to-peak) sampled at random phase
PH = {'B': (11.47425, 0.012), 'V': (10.713955, 0.010), 'Rc': (10.290056, 0.010), 'Ic': (9.919827, 0.010),   # Gaia GSPC (XP synth., standardised)
      'G': (10.528019, 0.004), 'BP': (10.903816, 0.005), 'RP': (9.990730, 0.005),                         # Gaia DR3
      'J': (9.467, 0.024), 'H': (9.074, 0.022), 'Ks': (8.999, 0.019),                                      # 2MASS PSC (AAA)
      'W1': (8.948, 0.022), 'W2': (9.002, 0.019), 'W3': (8.940, 0.024),                                    # AllWISE
      'NUV': (16.8545, 0.035)}                                                                             # GALEX GUVcat AIS (+0.03 sys)
r = list(csv.DictReader(open(os.path.join(HERE, 'cache/gaia/xp_sampled.csv'))))[0]
FX = np.array([float(x) for x in r['flux'].strip('{}').split(',')]) * 100.0          # W m-2 nm-1 -> erg/s/cm2/A
EFX = np.array([float(x) for x in r['flux_error'].strip('{}').split(',')]) * 100.0
WX = np.arange(336, 1021, 2) * 10.0

# ---------------------------------------------------------------- extinction coefficients k = A_band / E(B-V)
wm, fm = P.phoenix(5600, 0.25)
K = {}
for b in ['B', 'V', 'Rc', 'Ic', 'G', 'BP', 'RP', 'J', 'H', 'Ks', 'W1', 'W2', 'W3', 'NUV', 'TESS']:
    e = 0.02
    K[b] = float(-2.5 * np.log10(P.band_flam(wm, P.redden(wm, fm, e), b) / P.band_flam(wm, fm, b)) / e)
print('k = A/E(B-V):', {b: round(v, 3) for b, v in K.items()})


# ---------------------------------------------------------------- calibrations
def teff_c10(col, x, feh):
    c = {'B-V': (0.5665, 0.4809, -0.0060, -0.0613, -0.0042, -0.0055, 73), 'V-Rc': (0.4386, 1.4614, -0.7014, -0.0807, 0.0142, -0.0015, 62),
         'V-Ic': (0.4033, 0.8171, -0.1987, -0.0409, 0.0319, 0.0012, 59), 'V-J': (0.4669, 0.3849, -0.0350, -0.0140, 0.0225, 0.0011, 42),
         'V-H': (0.5251, 0.2553, -0.0119, -0.0187, 0.0410, 0.0025, 33), 'V-Ks': (0.5057, 0.2600, -0.0146, -0.0131, 0.0288, 0.0016, 25),
         'J-Ks': (0.6393, 0.6104, 0.0920, -0.0330, 0.0291, 0.0020, 132)}[col]
    th = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x * feh + c[4] * feh + c[5] * feh ** 2
    return 5040.0 / th, c[6]


def teff_m21(col, x, feh):
    c = {'BP-RP': (0.4929, 0.5092, -0.0353, 0.0192, -0.0020, -0.0395, 61), 'BP-G': (0.5316, 1.2452, -0.4677, 0.0068, -0.0031, -0.0752, 58),
         'G-RP': (0.5050, 0.6532, 0.2284, 0.0260, -0.0011, -0.0726, 62), 'BP-Ks': (0.5342, 0.2044, -0.0021, 0.0276, 0.0005, -0.0158, 44),
         'RP-Ks': (0.5526, 0.3712, -0.0121, 0.0330, 0.0029, -0.0220, 53), 'G-Ks': (0.5351, 0.2440, 0.0016, 0.0289, 0.0015, -0.0163, 48)}[col]
    th = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * feh + c[4] * feh ** 2 + c[5] * feh * x
    return 5040.0 / th, c[6]


def fbol_c10(band, col, m, x, feh):
    """Casagrande et al. 2010 Table 5; result in erg/s/cm2 (coefficients in 1e-5 erg/s/cm2)"""
    c = {('V', 'B-V'): (1.2581, 5.8828, -9.9287, 6.8432, 0.2290, -0.3935, -0.0420, 1.9),
         ('V', 'V-Rc'): (2.6659, -1.6396, 3.9243, 2.9911, 0.0978, -0.2339, -0.0252, 0.7),
         ('V', 'V-Ic'): (3.4468, -3.8760, 4.5692, -0.7285, 0.1832, -0.2991, -0.0231, 0.8),
         ('V', 'V-J'): (1.8195, 1.5562, -1.3322, 0.5627, 0.1249, -0.3112, -0.0213, 0.8),
         ('V', 'V-H'): (2.0139, 1.0845, -0.8071, 0.2761, 0.0567, -0.2147, -0.0124, 0.9),
         ('V', 'V-Ks'): (1.7662, 1.4154, -0.9302, 0.2726, 0.0692, -0.2506, -0.0160, 0.9),
         ('J', 'V-J'): (2.7915, -2.8096, 1.2799, -0.2049, 0.0479, -0.1059, -0.0054, 0.8),
         ('Ks', 'V-Ks'): (2.5097, -2.0732, 0.6972, -0.0836, 0.0229, -0.0641, -0.0017, 1.1)}[(band, col)]
    phi = c[0] + c[1] * x + c[2] * x ** 2 + c[3] * x ** 3 + c[4] * x * feh + c[5] * feh + c[6] * feh ** 2
    return 1e-5 * 10 ** (-0.4 * m) * phi, c[7]


def theta_c10(col, mJ, x):
    c = {'V-J': (0.00015, 4.65293, 2.2), 'V-H': (0.00004, 4.15613, 1.8), 'V-Ks': (0.00020, 4.05037, 1.9)}[col]
    return c[0] + c[1] * np.sqrt(10 ** (-0.4 * mJ) * x), c[2]


def theta_k04(V, K):       # Kervella et al. 2004, Johnson V, K; dwarfs and subgiants; dispersion <= 1 %
    return 10 ** (0.0755 * (V - K) + 0.5170 - 0.2 * K), 1.0


def theta_b14(V, K):       # Boyajian et al. 2014, Table 1: V with (V-K), Johnson K; sigma 4.6 %
    return 10 ** (0.53246 + 0.26382 * (V - K) - 0.2 * V), 4.6


# ---------------------------------------------------------------- bolometric flux by direct integration
def fbol_direct(ebv, teff, feh, mags, nir='phoenix', return_sed=False):
    """integrate the dereddened SED.  mags: dict of (reddened) magnitudes for J,H,Ks,W1,W2,NUV for this MC draw."""
    dr = lambda w, f: f * 10 ** (0.4 * P.ccm89(w) * 3.1 * ebv)
    fx = dr(WX, FX)
    f_xp = P._integ(fx, WX)
    w, f = P.phoenix(teff, feh)
    # scale factors model -> observed at anchor points
    sc_blue = np.median(fx[(WX >= 3400) & (WX <= 3800)]) / np.median(np.interp(WX[(WX >= 3400) & (WX <= 3800)], w, f))
    m = (WX >= 9300) & (WX <= 10200)
    sc_red = P._integ(fx[m], WX[m]) / P._integ(np.interp(WX[m], w, f), WX[m])
    anchors_w = [9750.0]; anchors_s = [sc_red]
    for b in ['J', 'H', 'Ks', 'W1', 'W2']:
        fobs = P.FLAM0[b] * 10 ** (-0.4 * (mags[b] - K[b] * ebv))
        anchors_w.append(P.pivot(b)); anchors_s.append(fobs / P.band_flam(w, f, b))
    anchors_w = np.array(anchors_w); anchors_s = np.array(anchors_s)
    if nir == 'phoenix':
        s_ir = lambda ww: np.interp(np.log(ww), np.log(anchors_w), anchors_s)
        mi = w > 10200
        wi = w[mi]; fi = f[mi] * s_ir(wi)
        wi = np.concatenate([[10200.0], wi]); fi = np.concatenate([[np.interp(10200.0, w, f) * s_ir(10200.0)], fi])
    else:   # blackbody through the NIR points (least squares in log flux), tied to XP at 0.975 um
        from scipy.optimize import least_squares
        pw = np.array([P.pivot(b) for b in ['J', 'H', 'Ks', 'W1', 'W2']])
        pf = np.array([P.FLAM0[b] * 10 ** (-0.4 * (mags[b] - K[b] * ebv)) for b in ['J', 'H', 'Ks', 'W1', 'W2']])
        fun = lambda p: np.log(p[0] * P.planck(pw, p[1])) - np.log(pf)
        sol = least_squares(fun, [pf[0] / P.planck(pw[0], 5000.0), 5000.0])
        wi = np.exp(np.arange(np.log(10200.0), np.log(54000.0), 0.002)); fi = sol.x[0] * P.planck(wi, sol.x[1])
    f_ir = P._integ(fi, wi)
    f_rj = fi[-1] * wi[-1] / 3.0                       # Rayleigh-Jeans tail beyond the last point: int f lam^-4
    # UV tail: model x linear scale, s(3400)=sc_blue, s(2300) fixed by the observed GALEX NUV flux
    mu = w < 3360
    wu = w[mu]
    fnu_obs = 10 ** (-0.4 * (mags['NUV'] - K['NUV'] * ebv + 48.6))

    def uv(s2300):
        s = np.interp(wu, [2300.0, 3400.0], [s2300, sc_blue])
        return f[mu] * s
    # NUV band extends to 3000 A only -> all inside the model part; solve for s2300 by bisection
    lo, hi = 0.05 * sc_blue, 5 * sc_blue
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if P.band_fnu(wu, uv(mid), 'NUV') > fnu_obs:
            hi = mid
        else:
            lo = mid
    fu = uv(0.5 * (lo + hi))
    f_uv = P._integ(fu, wu) + 0.5 * (fu[-1] + fx[0]) * (WX[0] - wu[-1])
    tot = f_xp + f_ir + f_rj + f_uv
    if return_sed:
        wall = np.concatenate([wu, WX, wi[1:]]); fall = np.concatenate([fu, fx, fi[1:]])
        return tot, dict(f_xp=f_xp, f_ir=f_ir, f_rj=f_rj, f_uv=f_uv, s2300_over_sblue=0.5 * (lo + hi) / sc_blue,
                         sc_blue=sc_blue, sc_red=sc_red, anchors=dict(zip(['XPred', 'J', 'H', 'Ks', 'W1', 'W2'], anchors_s.tolist()))), (wall, fall)
    return tot, (f_xp, f_ir, f_rj, f_uv)


# ---------------------------------------------------------------- Monte Carlo
res = {k: [] for k in ['ebv', 'feh', 'teff_c10', 'teff_m21', 'teff_col', 'fbol_dir', 'fbol_dir_bb', 'fbol_c10', 'theta_dir',
                       'theta_c10', 'theta_k04', 'theta_b14', 'theta_sbc', 'teff_sbc', 'R_a', 'R_b', 'R_c10', 'R_k04', 'R_b14', 'L', 'dist',
                       'frac_xp', 'frac_ir', 'frac_uv', 'T_ab_dered']}
per_col = {}
for it in range(NMC):
    ebv = -1
    while ebv < 0:
        ebv = RNG.normal(EBV0, EEBV)
    feh = float(np.clip(RNG.normal(FEH0, EFEH), -0.1, 0.5))
    var = RNG.normal(0, VAR)        # common-mode brightness state of the optical epoch (Gaia) vs 2MASS epoch
    mg = {b: RNG.normal(v[0], v[1]) for b, v in PH.items()}
    m0 = {b: mg[b] - K.get(b, 0) * ebv for b in mg}        # dereddened
    # 2MASS and Gaia were taken at different rotational phases: add the variability to optical-minus-IR colours
    cols = {'B-V': m0['B'] - m0['V'], 'V-Rc': m0['V'] - m0['Rc'], 'V-Ic': m0['V'] - m0['Ic'], 'V-J': m0['V'] - m0['J'] + var,
            'V-H': m0['V'] - m0['H'] + var, 'V-Ks': m0['V'] - m0['Ks'] + var, 'J-Ks': m0['J'] - m0['Ks'],
            'BP-RP': m0['BP'] - m0['RP'], 'BP-G': m0['BP'] - m0['G'], 'G-RP': m0['G'] - m0['RP'], 'BP-Ks': m0['BP'] - m0['Ks'] + var,
            'RP-Ks': m0['RP'] - m0['Ks'] + var, 'G-Ks': m0['G'] - m0['Ks'] + var}
    tc, wc = [], []
    for c in ['B-V', 'V-Rc', 'V-Ic', 'V-J', 'V-H', 'V-Ks']:
        t, s = teff_c10(c, cols[c], min(feh, 0.4)); t += RNG.normal(0, s); tc.append(t); wc.append(1 / s ** 2); per_col.setdefault('C10 ' + c, []).append(t)
    tm, wmm = [], []
    for c in ['BP-RP', 'BP-G', 'G-RP', 'BP-Ks', 'RP-Ks', 'G-Ks']:
        t, s = teff_m21(c, cols[c], feh); t += RNG.normal(0, s); tm.append(t); wmm.append(1 / s ** 2); per_col.setdefault('M21 ' + c, []).append(t)
    t_c10 = np.average(tc, weights=wc); t_m21 = np.average(tm, weights=wmm)
    # scale systematic: the two IRFM scales (C10, and GHB09 on which M21 is built) are averaged; zero-point +-20 K
    teff = 0.5 * (t_c10 + t_m21) + RNG.normal(0, 20.0)
    fb, parts = fbol_direct(ebv, teff, feh, mg)
    fb *= (1 + RNG.normal(0, 0.012))                    # XP absolute flux scale (CALSPEC/Vega system, ~1 %)
    fb_bb, _ = fbol_direct(ebv, teff, feh, mg, nir='bb') if it < 400 else (np.nan, None)
    fc, wf = [], []
    for band, c in [('V', 'B-V'), ('V', 'V-Rc'), ('V', 'V-Ic'), ('V', 'V-J'), ('V', 'V-H'), ('V', 'V-Ks'), ('J', 'V-J'), ('Ks', 'V-Ks')]:
        f_, s = fbol_c10(band, c, m0[band], cols[c], min(feh, 0.4)); fc.append(f_ * (1 + RNG.normal(0, s / 100))); wf.append(1 / s ** 2)
    fb_c10 = np.average(fc, weights=wf)
    th_dir = 2 * np.sqrt(fb / (P.SIGMA * teff ** 4)) / P.MAS
    thc = []
    for c in ['V-J', 'V-H', 'V-Ks']:
        t_, s = theta_c10(c, m0['J'], cols[c]); thc.append(t_ * (1 + RNG.normal(0, s / 100)))
    th_c10 = np.mean(thc)
    KJ = m0['Ks'] + RNG.normal(0.040, 0.020) - var      # 2MASS Ks -> Johnson K (Carpenter 2001-type offset), unverified size
    th_k, s = theta_k04(m0['V'], KJ); th_k *= (1 + RNG.normal(0, 0.015))     # 1 % dispersion + 1 % calibration
    th_b, s = theta_b14(m0['V'], KJ); th_b *= (1 + RNG.normal(0, 0.046))
    th_sbc = np.average([th_k, th_b], weights=[1 / 0.015 ** 2, 1 / 0.046 ** 2])
    plx = RNG.normal(PLX, EPLX); d = 1000.0 / plx
    toR = lambda th: th * P.MAS * d * P.PC / 2 / P.RSUN
    th_a = np.average([th_k, th_b, th_c10], weights=[1 / 0.015 ** 2, 1 / 0.046 ** 2, 1 / 0.019 ** 2])
    for k, v in [('ebv', ebv), ('feh', feh), ('teff_c10', t_c10), ('teff_m21', t_m21), ('teff_col', teff), ('fbol_dir', fb),
                 ('fbol_dir_bb', fb_bb), ('fbol_c10', fb_c10), ('theta_dir', th_dir), ('theta_c10', th_c10), ('theta_k04', th_k),
                 ('theta_b14', th_b), ('theta_sbc', th_sbc), ('teff_sbc', (4 * fb / (P.SIGMA * (th_sbc * P.MAS) ** 2)) ** 0.25),
                 ('R_a', toR(th_a)), ('R_b', toR(th_dir)), ('R_c10', toR(th_c10)), ('R_k04', toR(th_k)), ('R_b14', toR(th_b)),
                 ('L', 4 * np.pi * (d * P.PC) ** 2 * fb / P.LSUN), ('dist', d),
                 ('frac_xp', parts[0] / (sum(parts))), ('frac_ir', (parts[1] + parts[2]) / sum(parts)), ('frac_uv', parts[3] / sum(parts))]:
        res[k].append(v)
A = {k: np.array(v, float) for k, v in res.items() if len(v)}


def q(x):
    x = x[np.isfinite(x)]
    lo, md, hi = np.percentile(x, [15.87, 50, 84.13])
    return dict(median=float(md), minus=float(md - lo), plus=float(hi - md), mean=float(x.mean()), sd=float(x.std()))


S = {k: q(v) for k, v in A.items() if k != 'T_ab_dered'}
# combined radius: routes (a) and (b); systematic = half the difference between the two route medians
Ra, Rb = S['R_a']['median'], S['R_b']['median']
Rcomb = 0.5 * (A['R_a'] + A['R_b'])
R_sys = 0.5 * abs(Ra - Rb)
R_fin = float(np.median(Rcomb)); R_err = float(np.hypot(np.std(Rcomb), R_sys))
# Teff: colour relations (two IRFM scales) vs Fbol + interferometric SBCR; adopt colour-based, add half-difference
T_col, T_sbc = S['teff_col']['median'], S['teff_sbc']['median']
T_fin = float(T_col); T_err = float(np.hypot(S['teff_col']['sd'], 0.5 * abs(S['teff_c10']['median'] - S['teff_m21']['median'])))
L_fin = S['L']['median']; L_err = S['L']['sd']
# consistency: L from R_fin, T_fin
L_from_RT = R_fin ** 2 * (T_fin / 5772.0) ** 4
# derivative w.r.t. extinction (linear fits through the MC cloud)
dd = {k: float(np.polyfit(A['ebv'], A[k], 1)[0]) for k in ['teff_col', 'fbol_dir', 'R_a', 'R_b', 'L']}
# nominal SED (median parameters) for the figure and for the white-dwarf flux ratios
ebv_n = float(np.median(A['ebv']))
tot_n, parts_n, (wall, fall) = fbol_direct(ebv_n, T_fin, FEH0, {b: v[0] for b, v in PH.items()}, return_sed=True)
np.savetxt(os.path.join(HERE, 'data/primary_sed_composite_dereddened.csv'), np.c_[wall, fall], delimiter=',',
           header='wavelength_A,flam_erg_s_cm2_A  (dereddened with E(B-V)=%.4f; XP 3360-10200 A, scaled PHOENIX elsewhere)' % ebv_n)
out = dict(
    inputs=dict(parallax_mas=[PLX, EPLX], feh_prior=[FEH0, EFEH], ebv_prior=[EBV0, EEBV], photometry=PH, k_ext=K, n_mc=NMC),
    mc=S, per_colour_teff={k: [float(np.median(v)), float(np.std(v))] for k, v in per_col.items()},
    sed_parts_nominal=parts_n,
    adopted=dict(R1_Rsun=[R_fin, R_err], R1_route_a=[Ra, S['R_a']['sd']], R1_route_b=[Rb, S['R_b']['sd']],
                 R1_route_a_members=dict(K04=[S['R_k04']['median'], S['R_k04']['sd']], B14=[S['R_b14']['median'], S['R_b14']['sd']],
                                         C10_IRFM=[S['R_c10']['median'], S['R_c10']['sd']]),
                 Teff_K=[T_fin, T_err], Teff_C10=[S['teff_c10']['median'], S['teff_c10']['sd']],
                 Teff_M21=[S['teff_m21']['median'], S['teff_m21']['sd']], Teff_from_Fbol_and_SBCR_theta=[T_sbc, S['teff_sbc']['sd']],
                 L_Lsun=[L_fin, L_err], L_from_R_and_Teff=L_from_RT,
                 Fbol_direct_erg_s_cm2=[S['fbol_dir']['median'], S['fbol_dir']['sd']],
                 Fbol_C10_calibration=[S['fbol_c10']['median'], S['fbol_c10']['sd']],
                 Fbol_direct_blackbody_NIR_variant_ratio=float(np.nanmedian(A['fbol_dir_bb'] / A['fbol_dir'])),
                 theta_LD_mas=dict(direct=[S['theta_dir']['median'], S['theta_dir']['sd']], C10=[S['theta_c10']['median'], S['theta_c10']['sd']],
                                   K04=[S['theta_k04']['median'], S['theta_k04']['sd']], B14=[S['theta_b14']['median'], S['theta_b14']['sd']]),
                 distance_pc=[S['dist']['median'], S['dist']['sd']],
                 flux_fractions=dict(xp_336_1020nm=S['frac_xp']['median'], nir_ir=S['frac_ir']['median'], uv_below_336nm=S['frac_uv']['median']),
                 d_per_0p01_EBV=dict(Teff_K=dd['teff_col'] * 0.01, Fbol_pct=dd['fbol_dir'] / S['fbol_dir']['median'], R_a=dd['R_a'] * 0.01,
                                     R_b=dd['R_b'] * 0.01, L=dd['L'] * 0.01),
                 comparison_with_earlier=dict(R1_earlier=[0.905, 0.03], Teff_earlier=[5600, 120], L_earlier=0.73,
                                              dR_sigma=float((R_fin - 0.905) / np.hypot(R_err, 0.03)),
                                              dTeff_sigma=float((T_fin - 5600) / np.hypot(T_err, 120)))))
json.dump(out, open(os.path.join(HERE, 'data/primary.json'), 'w'), indent=1)
print(json.dumps(out['adopted'], indent=1))
print('per-colour Teff:', {k: [round(x) for x in v] for k, v in out['per_colour_teff'].items()})
