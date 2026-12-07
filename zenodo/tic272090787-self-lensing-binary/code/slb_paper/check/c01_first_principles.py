"""Independent first-principles recomputation for TIC 272090787 (own code, no imports from the analysis).
Run: python -I c01_first_principles.py      Output: c01_first_principles.json + short printout."""
import json
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

# constants (IAU 2015 nominal)
GM = 1.3271244e20          # m^3 s^-2
C = 299792458.0
AU = 1.495978707e11
RSUN = 6.957e8
DAY = 86400.0
rng = np.random.default_rng(20261115)
N = 400000
out = {}


def med(x):
    q = np.percentile(x, [16, 50, 84])
    return float(q[1]), float(q[1] - q[0]), float(q[2] - q[1])


def show(name, mine, theirs, their_err=None, unit=''):
    v = mine[0] if isinstance(mine, tuple) else mine
    e = 0.5 * (mine[1] + mine[2]) if isinstance(mine, tuple) else float('nan')
    d = v - theirs
    flag = ''
    if their_err is not None and abs(d) > their_err:
        flag = '  <-- exceeds quoted error'
    elif abs(d) > 0.02 * abs(theirs):
        flag = '  <-- exceeds 2 per cent'
    print(f"{name:42s} mine {v:.6g} +- {e:.2g}   analysts {theirs:.6g}" + (f" +- {their_err:.2g}" if their_err else '') + f" {unit}  diff {d:+.3g}{flag}")
    out[name] = dict(mine=v, mine_err=e, analysts=theirs, analysts_err=their_err, diff=d, unit=unit)


# ---------------- inputs (from the three analysis files, final values)
P = 79.603022
P_s = P * DAY
M1 = 0.9966 + 0.0389 * rng.normal(size=N)            # star_wd
R1 = 0.9032 + 0.0142 * rng.normal(size=N)            # star_wd
K1 = 22.1786 + 0.0617 * rng.normal(size=N)           # spectra (adopted)
esw = 0.0022 + 0.0045 * rng.normal(size=N)
ecw = 3.5e-4
e2 = esw ** 2 + ecw ** 2
b_fit = 0.595                                        # LC d_aR_rvk
u1, u2 = 0.35, 0.24

# ---------------- 1 mass function, a1 sin i
fm = P_s * (K1 * 1e3) ** 3 * (1 - e2) ** 1.5 / (2 * np.pi * GM)
a1 = K1 * 1e3 * P_s * np.sqrt(1 - e2) / (2 * np.pi) / AU
show('f(M) [Msun] (K1=22.179)', med(fm), 0.08997, 0.00075)
show('a1 sin i [AU]', med(a1), 0.16228, 0.00045)
fmJ = P_s * (22.190e3) ** 3 / (2 * np.pi * GM)
show('f(M) [Msun] joint K1=22.190', fmJ, 0.09012, 0.00072)

# ---------------- 2 M2 from f(M), M1, sin i=1 (i=89.66)
sini = np.sin(np.radians(89.66))


def m2_of(m1, f):
    return brentq(lambda m: (m * sini) ** 3 / (m1 + m) ** 2 - f, 0.05, 5)


idx = rng.integers(0, N, 20000)
M2 = np.array([m2_of(M1[i], fm[i]) for i in idx])
M1s, R1s = M1[idx], R1[idx]
show('M2 dyn [Msun] (M1=0.9966+-0.039)', med(M2), 0.6173, 0.0135)
out['dM2_dM1'] = float(np.polyfit(M1s, M2, 1)[0])

# ---------------- 3 Kepler III
a_m = np.cbrt(GM * (M1s + M2) * P_s ** 2 / (4 * np.pi ** 2))
a_AU = a_m / AU
show('a [AU]', med(a_AU), 0.4247, 0.0038)
aR = a_m / (R1s * RSUN)
show('a/R1', med(aR), 101.1, 1.4)
show('a/R1 (LC prior value)', med(aR), 101.24, 1.93)

# ---------------- 4 orbital speed, crossing times
v = 2 * np.pi * a_m / P_s
out['v_rel_kms'] = med(v / 1e3)[0]
t_cen = 2 * R1s * RSUN / v / 3600.0
t_ch = t_cen * np.sqrt(1 - b_fit ** 2)
print(f"relative orbital speed {out['v_rel_kms']:.2f} km/s; central crossing 2R1/v = {med(t_cen)[0]:.3f} h")
out['t_central_h'] = med(t_cen)[0]
show('chord at b=0.595 [h]', med(t_ch), 4.80, 0.11)
show('inclination from b,a/R1 [deg from 90]', float(np.degrees(np.arccos(b_fit / med(aR)[0])) - 90) * -1, 0.340, 0.017)

# ---------------- 5 Einstein radius, amplitude
RE = np.sqrt(4 * GM * M2 * a_m / C ** 2) / RSUN
show('R_E [Rsun]', med(RE), 0.02183, 0.00029)
Rwd = 0.01248 + 0.00014 * rng.normal(size=len(idx))
Kp = (2 * RE ** 2 - Rwd ** 2) / R1s ** 2 * 1e6
show('K predicted [ppm]', med(Kp), 978.0, 53.0)
show('K predicted vs LC measured (aR prior)', med(Kp), 974.0, 59.0)
out['Rwd_term_ppm'] = med(Rwd ** 2 / R1s ** 2 * 1e6)[0]
out['Rwd_over_RE'] = med(Rwd / RE)[0]
# limb darkening: I(mu)/<I>, quadratic law
mu = np.sqrt(1 - b_fit ** 2)
ld = (1 - u1 * (1 - mu) - u2 * (1 - mu) ** 2) / (1 - u1 / 3 - u2 / 6)
out['limb_factor_at_b'] = float(ld)
show('peak height = K * I(b)/<I> [ppm]', med(Kp * ld), 1065.0, 45.0)
show('peak from measured K=974 [ppm]', 974.0 * ld, 1064.0, 60.0)
# lensing mass from measured K (974 +- 59 ppm), own inversion: K R1^2 = 8 G M a / c^2 - Rwd^2, a from Kepler(M1+M)
Kmeas = 974.0 + 59.0 * rng.normal(size=len(idx))


def mlens(k, r1, m1, rwd):
    def f(m):
        a = np.cbrt(GM * (m1 + m) * P_s ** 2 / (4 * np.pi ** 2))
        return (8 * GM * m * a / C ** 2 / RSUN ** 2 - rwd ** 2) / r1 ** 2 * 1e6 - k
    return brentq(f, 0.05, 3)


ML = np.array([mlens(Kmeas[i], R1s[i], M1s[i], Rwd[i]) for i in range(5000)])
show('M_lens [Msun] (fixed R_WD; K=974+-59)', med(ML), 0.616, 0.027)
out['ratio_lens_dyn'] = med(ML / M2[:5000])
print('M_lens/M_dyn (own MC, K independent of M1,R1):', ['%.3f' % x for x in out['ratio_lens_dyn']], ' analysts 0.998 -0.049/+0.053')

# ---------------- 6 light travel, e cos w
ltt = 2 * a_m / C * (M1s - M2) / (M1s + M2) / 60.0
show('light-travel delay [min]', med(ltt), 1.67, 0.05)
off = 27.588
dt = (off - med(ltt)[0]) * 60.0
ecw_lin = np.pi * dt / (2 * P_s)
show('e cos w from +27.59 min (1st order)', float(ecw_lin), 3.52e-4, 1.05e-4)
out['ecosw_total_err_stat_sys'] = float(np.pi * np.hypot(7.74, 11.17) * 60 / (2 * P_s))
out['ecosw_err_jackknife'] = float(np.pi * 14.36 * 60 / (2 * P_s))
print(f"e cos w error: stat+sys {out['ecosw_total_err_stat_sys']:.2e} ({ecw_lin/out['ecosw_total_err_stat_sys']:.1f} sigma); "
      f"epoch-jackknife {out['ecosw_err_jackknife']:.2e} ({ecw_lin/out['ecosw_err_jackknife']:.1f} sigma)")

# ---------------- 7 WD flux ratio in the TESS band, blackbody, photon weighted top hat 600-1000 nm
H, KB = 6.62607015e-34, 1.380649e-23


def band(T):
    f = lambda lam: lam * (2 * H * C ** 2 / lam ** 5) / np.expm1(H * C / (lam * KB * T))
    return quad(f, 600e-9, 1000e-9)[0]


for tag, Tw, Rw, R, T1, ref in [('star_wd (7922 K, 0.01256)', 7922, 0.01256, 0.9032, 5575, 500.0), ('joint (8050 K, 0.01248)', 8050, 0.01248, 0.9037, 5575, 513.0)]:
    ratio = (Rw / R) ** 2 * band(Tw) / band(T1)
    depth = ratio / (1 + ratio) * 1e6
    show('BB occultation depth ' + tag + ' [ppm]', float(depth), ref, 0.10 * ref)
# temperature a blackbody needs for 513 ppm at R=0.01248
Tbb = brentq(lambda T: (0.01248 / 0.9037) ** 2 * band(T) / band(5575) - 513e-6 / (1 - 513e-6), 5000, 12000)
out['T_blackbody_for_513ppm'] = float(Tbb)
dTd = (brentq(lambda T: (0.01248 / 0.9037) ** 2 * band(T) / band(5575) - 563e-6, 5000, 12000) - Tbb)
out['dT_per_50ppm_blackbody'] = float(dTd)
print(f"blackbody Teff for 513 ppm: {Tbb:.0f} K; dT per +50 ppm {dTd:.0f} K (analysts +286 K, DA models); per 1 per cent of depth {dTd/50*5.13:.0f} K")

# ---------------- 8 rotation
veq = 2 * np.pi * R1 * RSUN / ((14.82 + 0.20 * rng.normal(size=N)) * DAY) / 1e3
show('v_eq for 14.82 d [km/s]', med(veq), 3.0766, None)
out['veq_vs_vsini_ul95'] = 'v_eq %.2f vs v sin i < 3.09 (95%%)' % med(veq)[0]

# ---------------- 9 log g, density, Gaia cross-checks
logg = np.log10(GM * M1 / (R1 * RSUN) ** 2 * 100)
show('log g from M1,R1', med(logg), 4.525, 0.015)
show('log g star_wd file (MIST posterior)', med(logg), 4.500, 0.02)
rho = (M1s + M2) / R1s ** 3
show('(M1+M2)/R1^3 [solar]', med(rho), 2.19, 0.13)
show('orbital parallax a0/(a1 sin i) [mas]', 1.335 / (0.16237 * (1 - 0.0017)), 8.24, 0.11)
show('distance 1/8.104 mas [pc]', 1e3 / 8.104, 123.40, 0.18)
show('Pdot*P [s/orbit]', -3.0e-7 * P * DAY, -2.1, 4.0)

# ---------------- 10 ephemeris covariance arithmetic
cov = np.array([[9.310366692581567e-06, -3.708607600125247e-07], [-3.708607600125247e-07, 2.3854782167759174e-08]])
out['corr_T0_P'] = float(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]))
out['n_zero_cov'] = float(-cov[0, 1] / cov[1, 1])
for n in (12, 36.5, 37, 45):
    s = np.sqrt(cov[0, 0] + n ** 2 * cov[1, 1] + 2 * n * cov[0, 1]) * 1440
    out[f'sigma_stat_min_n{n}'] = float(s)
print('corr(T0,P) %.3f; zero-cov epoch %.2f; stat sigma at n=12/36.5/37/45: %.2f %.2f %.2f %.2f min (a_free cov)' % (
    out['corr_T0_P'], out['n_zero_cov'], out['sigma_stat_min_n12'], out['sigma_stat_min_n36.5'], out['sigma_stat_min_n37'], out['sigma_stat_min_n45']))

json.dump(out, open(__file__.replace('.py', '.json'), 'w'), indent=1, default=float)
