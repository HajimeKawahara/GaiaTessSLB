"""s08_gyro.py -- gyrochronological age for the adopted rotation period.

(1) Empirical interpolation between the slow-rotator sequences of benchmark open clusters, using the per-star data
    behind Fig. 12 of Curtis et al. (2020, ApJ 904, 140; file Benchmark_Clusters.txt shipped with arXiv:2010.02272):
    Pleiades 0.12, Praesepe 0.67, NGC 6811 1.0, NGC 752 1.4, NGC 6819 2.5, Ruprecht 147 2.7 Gyr.  This is the same
    idea as gyro-interp (Bouma et al. 2023) but implemented here (no third-party code): at the star's dereddened
    BP-RP a local linear fit gives each cluster's sequence period; age is interpolated in (log P, log t).
(2) Closed-form relations for comparison: Mamajek & Hillenbrand (2008), Angus et al. (2019) (no stalling).
Also: the period expected today if the star had been spun up at white-dwarf formation (age = cooling age).
Run: python -I s08_gyro.py
"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(8)

rot = json.load(open(os.path.join(HERE, 'data/rotation.json')))['adopted']
prim = json.load(open(os.path.join(HERE, 'data/primary.json')))
wd = json.load(open(os.path.join(HERE, 'data/wd.json')))
P0 = rot['P_rot_d']; EP_MEAS = rot['P_rot_scatter_d']
EP = float(np.hypot(EP_MEAS, 0.05 * P0))          # + 5 % for latitudinal differential rotation (spot latitude unknown)
EBV = prim['mc']['ebv']['median']
BPRP0 = 0.9131 - 1.28 * EBV; EBPRP = 0.012        # k(BP)-k(RP) = 1.28 from s02; +0.01 for DR2/DR3 colour system
BV0 = (11.474 - 10.714) - EBV
print('P = %.2f +- %.2f d (meas. scatter %.2f); (BP-RP)0 = %.3f; (B-V)0 = %.3f' % (P0, EP, EP_MEAS, BPRP0, BV0))

rows = []
for line in open(os.path.join(HERE, 'cache/papers/x_curtis2020/Benchmark_Clusters.txt'), encoding='latin-1'):
    tok = line.split()
    if len(tok) < 12 or tok[-6][0] not in '0123456789' or 'Gaia' not in line:
        continue
    try:        # columns are not strictly fixed-width for all clusters: take the last six numeric fields
        rows.append((line[0:12].strip(), float(line[13:18]), float(tok[-5]), float(tok[-2]), float(tok[-1])))
    except ValueError:
        pass
cl = {}
for name, age, c0, teff, p in rows:
    cl.setdefault(name, dict(age=age, c=[], p=[], t=[]))
    cl[name]['c'].append(c0); cl[name]['p'].append(p); cl[name]['t'].append(teff)
AGE_ERR = {'Pleiades': 0.01, 'Praesepe': 0.067, 'NGC 6811': 0.07, 'NGC 752': 0.1, 'NGC 6819': 0.2, 'Ruprecht 147': 0.2}
seq = {}
for name, d in cl.items():
    c = np.array(d['c']); p = np.array(d['p'])
    for half in (0.08, 0.12, 0.20, 0.30):
        m = np.abs(c - BPRP0) < half
        if m.sum() >= 5:
            break
    if m.sum() < 3:
        seq[name] = None; continue
    cc, pp = c[m], p[m]
    keep = np.ones(len(cc), bool)
    for _ in range(3):
        co = np.polyfit(cc[keep] - BPRP0, pp[keep], 1 if keep.sum() >= 5 else 0)
        r = pp - np.polyval(co, cc - BPRP0)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-3
        keep = np.abs(r) < 3 * s
    boots = []
    idx = np.where(keep)[0]
    for _ in range(300):
        j = RNG.choice(idx, len(idx))
        co_b = np.polyfit(cc[j] - BPRP0, pp[j], 1 if len(idx) >= 5 else 0)
        boots.append(np.polyval(co_b, RNG.normal(0, EBPRP)))
    seq[name] = dict(age=d['age'], P_seq=float(np.polyval(co, 0.0)), P_err=float(np.std(boots)), n=int(keep.sum()), half_width=half,
                     rms=float(np.std(r[keep])), slope_d_per_mag=float(co[0]) if len(co) > 1 else 0.0)
    print('%-13s age %.2f Gyr  P_seq(%.3f) = %.2f +- %.2f d  (n=%d, window +-%.2f, rms %.2f)' % (name, d['age'], BPRP0, seq[name]['P_seq'], seq[name]['P_err'], keep.sum(), half, np.std(r[keep])))

names = [n for n in ['Praesepe', 'NGC 6811', 'NGC 752', 'NGC 6819', 'Ruprecht 147'] if seq.get(n)]
ages_mc = []
for _ in range(20000):
    a = np.array([max(RNG.normal(seq[n]['age'], AGE_ERR[n]), 0.05) for n in names])
    p = np.array([RNG.normal(seq[n]['P_seq'], np.hypot(seq[n]['P_err'], 0.0)) for n in names])
    o = np.argsort(a); a, p = a[o], p[o]
    if np.any(np.diff(p) <= 0):                 # enforce monotonic sequence: merge by sorting periods
        p = np.sort(p)
    ps = RNG.normal(P0, EP)
    la = np.interp(np.log(ps), np.log(p), np.log(a), left=np.nan, right=np.nan)
    if not np.isfinite(la):                     # extrapolate with the end-segment slope
        if ps < p[0]:
            la = np.log(a[0]) + (np.log(ps) - np.log(p[0])) * (np.log(a[1]) - np.log(a[0])) / (np.log(p[1]) - np.log(p[0]))
        else:
            la = np.log(a[-1]) + (np.log(ps) - np.log(p[-1])) * (np.log(a[-1]) - np.log(a[-2])) / (np.log(p[-1]) - np.log(p[-2]))
    ages_mc.append(np.exp(la))
ages_mc = np.array(ages_mc)
lo, md, hi = np.percentile(ages_mc, [15.87, 50, 84.13])

# closed forms
def mh08(P, bv):
    return (P / (0.407 * (bv - 0.495) ** 0.325)) ** (1 / 0.566) / 1e3          # Gyr


def angus19(P, bprp):
    x = np.log10(bprp)
    s = -4.7 + 0.72 * x - 4.9 * x ** 2 + 29 * x ** 3 - 38 * x ** 4
    return 10 ** ((np.log10(P) - s) / 0.65) / 1e9


Ps = RNG.normal(P0, EP, 20000)
a_mh = mh08(Ps, RNG.normal(BV0, 0.015, 20000)); a_an = angus19(Ps, RNG.normal(BPRP0, EBPRP, 20000))
# period expected if spun up at WD formation: sequence period at t = cooling age
tc = wd['DA']['age']['median'] / 1e9
a = np.array([seq[n]['age'] for n in names]); p = np.array([seq[n]['P_seq'] for n in names]); o = np.argsort(a)
P_at_tcool = float(np.exp(np.interp(np.log(tc), np.log(a[o]), np.log(np.sort(p)))))
# and at the 7.4 d alternative (for the record)
age_74 = float(np.exp(np.interp(np.log(P0 / 2), np.log(np.concatenate([[cl['Pleiades'] and 0.0] , []])) if False else np.log(np.sort(p)), np.log(a[o]))))
out = dict(P_rot_d=[P0, EP], BPRP0=BPRP0, cluster_sequences=seq,
           age_cluster_interp_Gyr=dict(median=float(md), minus=float(md - lo), plus=float(hi - md)),
           age_MH08_Gyr=[float(np.median(a_mh)), float(np.std(a_mh))], age_Angus19_Gyr=[float(np.median(a_an)), float(np.std(a_an))],
           P_expected_at_cooling_age_d=P_at_tcool, cooling_age_Gyr=tc,
           age_if_P_were_half_Gyr='< Praesepe (0.67 Gyr): P/2 = %.1f d is below the Praesepe sequence period' % (P0 / 2) if P0 / 2 < np.sort(p)[0] else age_74,
           caveats=['[Fe/H] ~ +0.3: metal-rich stars have deeper convection zones and spin down faster at fixed Teff '
                    '(Amard & Matt 2020), so a solar-metallicity calibration overestimates the age',
                    'the star may have been spun up by accretion when the white dwarf formed; then the rotation clock '
                    'measures time since mass transfer (compare cooling age) not stellar age'])
json.dump(out, open(os.path.join(HERE, 'data/gyro.json'), 'w'), indent=1)
print('gyro age (cluster interpolation): %.2f -%.2f +%.2f Gyr;  MH08 %.2f+-%.2f;  Angus19 %.2f+-%.2f;  P expected at t_cool=%.2f Gyr: %.1f d' % (
    md, md - lo, hi - md, np.median(a_mh), np.std(a_mh), np.median(a_an), np.std(a_an), tc, P_at_tcool))
