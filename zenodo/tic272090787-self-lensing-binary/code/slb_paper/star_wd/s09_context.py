"""s09_context.py -- evolutionary context numbers.

1. Period / eccentricity of TIC 272090787 against (a) the five Kepler self-lensing binaries (values copied from the
   papers' own tables: Kruse & Agol 2014; Kawahara et al. 2018; Masuda et al. 2019 -- sources in cache/papers) and
   (b) the Gaia DR3 astrometric WD+MS candidates of Shahaf et al. (2024, MNRAS 529, 3729; Table I shipped with
   arXiv:2309.15143): their NSS periods and eccentricities are fetched from a Gaia mirror (cache/gaia/shahaf_nss.csv).
2. Progenitor size on the AGB against the present separation; common-envelope energy budget (alpha*lambda).
3. What e cos(omega) from the occultation timing implies (light-travel-time corrected), against the Gaia eccentricity,
   and the tidal circularisation time of the present configuration.
Run: python -I s09_context.py
"""
import os, sys, csv, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phot as P

RNG = np.random.default_rng(9)
SID = '5213080743808714112'
PORB, EPORB = 79.60280, 0.00037
ma = json.load(open(os.path.join(HERE, 'data/mass_age.json')))
wd = json.load(open(os.path.join(HERE, 'data/wd.json')))
prim = json.load(open(os.path.join(HERE, 'data/primary.json')))
M1, EM1 = ma['adopted']['M1_Msun']
out = {}

# ------------------------------------------------------------------ dynamical M2 for the adopted M1 (SB1 mass function)
K1, EK1, PG, E_G = 22.41, 0.27, 79.566, 0.027
fm = 1.036149e-7 * K1 ** 3 * PG * (1 - E_G ** 2) ** 1.5


def m2_from(m1, f):
    m2 = 0.6
    for _ in range(100):
        m2 = (f * (m1 + m2) ** 2) ** (1 / 3.0)
    return m2


m2s = np.array([m2_from(RNG.normal(M1, EM1), 1.036149e-7 * RNG.normal(K1, EK1) ** 3 * PG) for _ in range(5000)])
out['dynamics'] = dict(mass_function_Msun=float(fm), M2_for_adopted_M1=[float(np.median(m2s)), float(np.std(m2s))],
                       M2_for_M1_0p94=float(m2_from(0.94, fm)), dM2_dM1=float((m2_from(1.04, fm) - m2_from(0.94, fm)) / 0.10),
                       note='sin i = 1 (i = 91.5 deg); spectroscopic mass function from the Gaia K1, P; astrometric a0 not used here')
M2 = float(np.median(m2s))
a_au = ((M1 + M2) * (PORB / 365.25) ** 2) ** (1 / 3.0)
a_rsun = a_au * P.AU / P.RSUN
out['dynamics'].update(a_AU=float(a_au), a_Rsun=float(a_rsun))
print('dynamics:', out['dynamics'])

# ------------------------------------------------------------------ 1. comparison samples
SLB = {'KOI-3278': dict(P=88.18, e=None, ecosw=0.014713, M_WD=0.634, M1=1.04, ref='Kruse & Agol 2014'),
       'SLB1 (KIC 3835482)': dict(P=683.27, e=0.061, M_WD=0.52, M1=1.3, ref='Kawahara et al. 2018'),
       'SLB2 (KIC 6233093)': dict(P=727.98, e=0.10, M_WD=0.53, M1=1.1, ref='Kawahara et al. 2018'),
       'SLB3 (KIC 12254688)': dict(P=418.72, e=0.20, M_WD=0.5, M1=1.4, ref='Kawahara et al. 2018'),
       'KIC 8145411': dict(P=455.83, e=0.143, M_WD=0.20, M1=None, ref='Masuda et al. 2019')}
out['kepler_slb'] = SLB
out['kepler_slb_note'] = 'this system has the shortest period of the six self-lensing binaries (79.6 d vs 88.2-728 d)'

ids = []
rows_I = {}
for i, r in enumerate(csv.DictReader(open(os.path.join(HERE, 'cache/papers/x_shahaf2024/table_I.dat')))):
    ids.append(r['source_id']); rows_I[r['source_id']] = r
dest = os.path.join(HERE, 'cache/gaia/shahaf_nss.csv')
if not os.path.exists(dest):
    import requests
    got = ['source_id,nss_solution_type,period,period_error,eccentricity,eccentricity_error']
    for k in range(0, len(ids), 400):
        q = ("select source_id,nss_solution_type,period,period_error,eccentricity,eccentricity_error from gaiadr3.nss_two_body_orbit "
             "where source_id in (%s)" % ','.join(ids[k:k + 400]))
        for base in ('https://gaia.ari.uni-heidelberg.de/tap/sync', 'https://gaia.aip.de/tap/sync'):
            try:
                r = requests.post(base, data={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': q},
                                  headers={'User-Agent': 'astro-data-client/1.0'}, timeout=180)
                if r.status_code == 200 and r.text.startswith('source_id'):
                    got += r.text.strip().split('\n')[1:]
                    break
            except Exception as e:  # noqa
                print('retry', repr(e)[:80])
        time.sleep(0.5)
    open(dest, 'w').write('\n'.join(got) + '\n')
nss = [r for r in csv.DictReader(open(dest)) if r['nss_solution_type'].strip('"') in ('Orbital', 'AstroSpectroSB1')]
best = {}
for r in nss:
    best[r['source_id']] = r
per = np.array([float(r['period']) for r in best.values()]); ecc = np.array([float(r['eccentricity']) for r in best.values()])
eerr = np.array([float(r['eccentricity_error']) if r['eccentricity_error'] not in ('', 'null') else np.nan for r in best.values()])
sid = np.array(list(best.keys()))
pr_red = np.array([float(rows_I[s]['red prob']) for s in sid])
ce = np.array([float(rows_I[s]['CE'].split('(')[0]) for s in sid])
tgt = rows_I.get(SID)
nce = ce < 0.01            # proxy for the 'no colour excess' class (exact Pr(red) threshold of the paper not reproduced)
out['shahaf2024'] = dict(
    target_row_table_I=tgt, in_table_I=bool(tgt is not None), n_table_I=len(ids), n_with_nss_orbit=int(len(per)),
    period_percentiles_all_d=[float(x) for x in np.percentile(per, [1, 5, 16, 50, 84])],
    frac_all_with_P_lt_80d=float(np.mean(per < 80.0)), n_all_with_P_lt_80d=int(np.sum(per < 80.0)),
    frac_all_with_P_lt_100d=float(np.mean(per < 100.0)),
    n_no_colour_excess_proxy=int(nce.sum()), frac_nce_with_P_lt_80d=float(np.mean(per[nce] < 80.0)),
    n_nce_with_P_lt_80d=int(np.sum(per[nce] < 80.0)), period_percentiles_nce_d=[float(x) for x in np.percentile(per[nce], [1, 5, 16, 50, 84])],
    ecc_median_all=float(np.median(ecc)), ecc_median_nce=float(np.median(ecc[nce])),
    ecc_median_P_lt_150d=float(np.median(ecc[per < 150])), n_P_lt_150d=int(np.sum(per < 150)),
    frac_ecc_lt_0p03_P_lt_150d=float(np.mean(ecc[per < 150] < 0.03)),
    frac_ecc_lt_0p03_all=float(np.mean(ecc < 0.03)),
    target_period_rank_percent_nce=float(100 * np.mean(per[nce] < 79.566)),
    note='class proxy: colour excess CE < 0.01 in Table I; Gaia eccentricities of near-circular orbits are biased high (Lucy-Sweeney)')
print('Shahaf 2024:', json.dumps({k: v for k, v in out['shahaf2024'].items() if k != 'target_row_table_I'}))
print(' target row:', tgt)
out['yamaguchi2024'] = dict(sample='31 Gaia AstroSpectroSB1 WD+MS candidates with P = 40-300 d followed up with RVs (29 confirmed)',
                            median_e=0.1, formation='CEE starting on the AGB, initial separations 2-5 au', ref='Yamaguchi et al. 2024 (arXiv:2405.06020), abstract')

# ------------------------------------------------------------------ 2. AGB radius versus separation; CE energy budget
def roche(q):                     # Eggleton 1983, q = M_donor / M_accretor
    return 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log(1 + q ** (1 / 3)))


tr = ma['progenitor_tracks']['0.25']
tab = []
for t in tr:
    mi = t['M_init']
    if mi not in (1.2, 1.5, 1.6, 2.0, 2.4, 2.5, 2.8, 3.0, 3.2):
        continue
    # radius at which the star must have filled its Roche lobe to leave a 0.61 Msun core: either the radius when the
    # core reaches 0.61 on the TP-AGB (massive progenitors) or the maximum TP-AGB radius (low-mass progenitors,
    # whose single-star final mass is < 0.61 in MIST)
    Rrl = t['R_when_core']['0.61']
    truncated = bool(np.isfinite(Rrl) if Rrl is not None else False)
    Rd = Rrl if truncated else t['Rmax_TPAGB']
    Md = mi                                             # donor mass at onset (wind mass loss neglected -> upper limit on binding energy)
    q = Md / M1
    a_i = Rd / roche(q)
    Mc = M2; Menv = Md - Mc
    # alpha-lambda from the energy formalism (Webbink 1984): G Md Menv/(lambda R) = alpha [G Mc M1/(2 a_f) - G Md M1/(2 a_i)]
    al = (Md * Menv / Rd) / (Mc * M1 / (2 * a_rsun) - Md * M1 / (2 * a_i))
    tab.append(dict(M_init=mi, Rmax_RGB=t['Rmax_RGB'], Rmax_EAGB=t['Rmax_EAGB'], Rmax_TPAGB=t['Rmax_TPAGB'], R_at_core_0p61=Rrl,
                    R_donor_used=Rd, a_initial_Rsun=float(a_i), a_initial_AU=float(a_i * P.RSUN / P.AU),
                    P_initial_d=float(365.25 * np.sqrt((a_i * P.RSUN / P.AU) ** 3 / (Md + M1))), shrink_factor=float(a_i / a_rsun),
                    alpha_lambda=float(al), Mcore_first_TP=t['Mcore_first_TP'], M_final_single=t['M_final']))
    print('  Mi %.1f: Rmax RGB/EAGB/TPAGB %.0f/%.0f/%.0f Rsun; R used %.0f; a_i %.2f AU (P_i %.0f d); shrink x%.1f; alpha*lambda %.2f' % (
        mi, t['Rmax_RGB'], t['Rmax_EAGB'], t['Rmax_TPAGB'], Rd, a_i * P.RSUN / P.AU, tab[-1]['P_initial_d'], a_i / a_rsun, al))
out['agb'] = dict(table=tab, present_a_Rsun=float(a_rsun), present_a_AU=float(a_au),
                  present_roche_radius_of_WD_progenitor_Rsun_if_Md_1p5=float(a_rsun * roche(1.5 / M1)),
                  note='MIST v1.2 [Fe/H]=+0.25; core mass 0.61 Msun exceeds the RGB-tip core mass (0.47 Msun) so the interaction '
                       'happened on the AGB; a 0.61 Msun core is only reached on the TP-AGB, at R = 120-600 Rsun >> a = %.0f Rsun' % a_rsun)

# ------------------------------------------------------------------ 3. e cos(omega)
dt_min = RNG.uniform(30.0, 43.0, 20000)                      # occultation centre later than phase 0.5 by 30-43 min (task value)
a1 = a_au * M2 / (M1 + M2); a2 = a_au * M1 / (M1 + M2)
# light-travel time: the occultation of the lighter body is delayed by 2 a (M1 - M2)/(M1 + M2) / c  (Kaplan 2010)
dt_lt = 2 * a_au * 499.004784 * (M1 - M2) / (M1 + M2) / 60.0
ecw = np.pi * (dt_min - dt_lt) / 1440.0 / (2 * PORB)
eg = RNG.normal(0.027, 0.014, 200000); wg = np.radians(RNG.normal(45.0, 20.0, 200000))
okg = eg > 0
pred = (eg * np.cos(wg))[okg]
out['ecosw'] = dict(dt_occ_min=[30.0, 43.0], light_travel_delay_min=float(dt_lt),
                    ecosw=[float(np.median(ecw)), float(np.std(ecw))], ecosw_range=[float(ecw.min()), float(ecw.max())],
                    e_min=float(np.percentile(ecw, 2.5)),
                    gaia_e=[0.027, 0.014], gaia_omega_deg=[45, 20], gaia_predicted_ecosw=[float(np.median(pred)), float(np.std(pred))],
                    gaia_predicted_occultation_offset_d=float(2 * PORB * np.median(pred) / np.pi),
                    frac_gaia_draws_with_abs_ecosw_lt_0p001=float(np.mean(np.abs(pred) < 0.001)),
                    koi3278_ecosw=0.014713,
                    note='e >= |e cos w|; if omega is not within ~2 deg of +-90 deg, e ~ 0.0005-0.01, i.e. the Gaia value '
                         'e = 0.027 +- 0.014 (1.9 sigma) mostly reflects the positive bias of e for a circular orbit')
# tidal circularisation of the present configuration (equilibrium tide, convective envelope; Zahn 1977 / Hurley et al. 2002 eq. 25-31)
R1 = prim['adopted']['R1_Rsun'][0]
Menv, Renv, L1 = 0.025, 0.30 * R1, prim['adopted']['L_Lsun'][0]          # convective-envelope mass and depth of a ~1 Msun dwarf (assumed)
tau_conv = 0.4311 * (Menv * Renv * (R1 - 0.5 * Renv) / (3 * L1)) ** (1 / 3.0)      # yr
kT = (2 / 21.0) * (1.0 / tau_conv) * (Menv / M1)                                  # f_conv = 1
q2 = M2 / M1
t_circ = 1.0 / (10.5 * kT * q2 * (1 + q2) * (R1 / a_rsun) ** 8)
out['tides'] = dict(t_circ_present_yr=float(t_circ), R1_over_a=float(R1 / a_rsun), assumed=dict(Menv=Menv, Renv_over_R=0.30, f_conv=1.0),
                    note='>> Hubble time: the main-sequence star cannot circularise or synchronise the orbit (P_rot = 14.8 d vs '
                         'P_orb = 79.6 d); the near-circular orbit was set while the white-dwarf progenitor filled a large '
                         'fraction of its Roche lobe')
print('ecosw:', json.dumps(out['ecosw'])); print('tides:', json.dumps(out['tides']))
json.dump(out, open(os.path.join(HERE, 'data/context.json'), 'w'), indent=1)
