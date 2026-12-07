"""Cross-file consistency, table arithmetic, BJD_TDB -> UTC conversions (own, astropy).
Run: python -I c02_consistency.py      Output: c02_consistency.json"""
import json
import os
import numpy as np
import pandas as pd
from astropy.time import Time
from astropy.coordinates import SkyCoord, get_body_barycentric
import astropy.units as u
import astropy.constants as const

B = '/PROJECT_ROOT/discovery/slb_paper/'
HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(B + 'lightcurve/lc_results.json'))
S = json.load(open(B + 'spectra/spec_results.json'))
W = json.load(open(B + 'star_wd/star_wd_results.json'))
J = json.load(open(B + 'joint/system_solution.json'))
JP = {p['name']: p for p in J['parameters']}
out = {}

# ------------------------------------------------------------ 1. same quantity in different files
A = L['adopted']
rows = [
    ('R1 [Rsun]', dict(star_wd=W['primary']['R1']['value'], lc_prior=A['geometry']['aR_prior_inputs']['R1'][0], joint=JP['R1']['value']), 0.014),
    ('M1 [Msun]', dict(star_wd=W['primary']['M1']['value'], lc_prior=A['geometry']['aR_prior_inputs']['M1'][0], joint=JP['M1']['value'],
                       spec_M2_calc=0.94, star_wd_WD_calc_M2=W['white_dwarf']['inputs']['M2'][0]), 0.039),
    ('K1 [km/s]', dict(spec=S['orbit']['adopted']['K1'], joint=JP['K1']['value'], gaia=22.41), 0.062),
    ('f(M) [Msun]', dict(spec=S['orbit']['derived']['mass_function_Msun'], lc_prior=A['geometry']['aR_prior_inputs']['fm'][0], joint=JP['f_M']['value'],
                         star_wd_context=W['context']['dynamics']['mass_function_Msun']), 0.00075),
    ('M2 [Msun]', dict(lc_prior=A['geometry']['aR_prior_inputs']['M2'][0], joint_dyn=JP['M2_dyn']['value'], star_wd_WD_input=W['white_dwarf']['inputs']['M2'][0],
                       star_wd_context=W['context']['dynamics']['M2_for_adopted_M1'][0], spec_derived=S['orbit']['derived']['M2_for_M1_0p94pm0p07_i_91p54']['median']), 0.0135),
    ('P [d]', dict(lc=A['ephemeris']['P_d']['value'], joint=JP['P']['value']), 0.00016),
    ('T0 [BJD]', dict(lc=A['ephemeris']['T0_bjd_tdb'], joint=JP['T_conj_0']['value']), 0.0031),
    ('e cos w [1e-4]', dict(lc=A['occultation']['ecosw']['value'] * 1e4, joint=JP['ecosw']['value'], spec_fixed=S['orbit']['adopted']['ecosw_fixed'] * 1e4,
                            star_wd_context=W['context']['ecosw']['ecosw'][0] * 1e4), 1.9),
    ('e sin w', dict(spec=S['orbit']['adopted']['esinw'], lc_prior=A['geometry']['rv_esinw_prior'][0], joint=JP['esinw']['value']), 0.0045),
    ('occ depth [ppm]', dict(lc=A['occultation']['depth_ppm']['value'], joint=JP['flux_ratio']['value'], star_wd_input=W['white_dwarf']['inputs']['delta_ppm'][0]), 61.0),
    ('Teff_WD [K]', dict(star_wd=W['white_dwarf']['DA']['Teff']['value'], joint=JP['Teff_wd']['value']), 360.0),
    ('R_WD [Rsun]', dict(star_wd=W['white_dwarf']['DA']['R']['value'], joint=JP['R_wd_MR']['value'], lc_fixed=L['model']['fixed']['rwd_over_r1'] * 0.903), 0.00041),
    ('light-travel [min]', dict(lc=L['model']['fixed']['light_travel_delay_min'], star_wd_context=W['context']['ecosw']['light_travel_delay_min']), 0.05),
    ('log g', dict(star_wd=W['primary']['logg']['value'], joint=JP['logg']['value'], spec_parallax=S['stellar_parameters']['logg_parallax'], spec=S['stellar_parameters']['logg_spec']), 0.02),
    ('distance [pc]', dict(star_wd=W['primary']['distance']['value'], joint=JP['distance']['value']), 0.22),
    ('a/R1', dict(lc_prior=A['geometry']['aR_prior'][0], joint=JP['a_over_R1']['value'], star_wd_context=W['context']['dynamics']['a_Rsun'] / W['primary']['R1']['value']), 1.9),
    ('K [ppm]', dict(lc_aRprior=A['pulse']['K_ppm_with_aR_prior']['value'], lc_d=A['geometry']['K_ppm_with_aR_prior_and_rv_esinw']['value'], joint=JP['K']['value'],
                     lc_pred=A['pulse']['K_ppm_predicted_from_dynamics']['value']), 59.0),
    ('b', dict(lc_aRprior=A['geometry']['b_with_aR_prior']['value'], lc_d=A['geometry']['b_with_aR_prior_and_rv_esinw']['value'], joint=JP['b']['value']), 0.03),
    ('v_eq assumed R1', dict(spec=S['vsini']['v_eq_kms']['R1'], star_wd=W['primary']['R1']['value']), 0.014),
]
print('--- same quantity in different files (spread / quoted 1-sigma) ---')
cons = {}
for name, d, sig in rows:
    v = np.array(list(d.values()), float)
    sp = float(v.max() - v.min())
    cons[name] = dict(values=d, spread=sp, sigma=sig, spread_over_sigma=sp / sig)
    flag = '  <-- > 1 sigma' if sp > sig else ''
    print('%-20s spread %.3g = %.2f sigma%s   %s' % (name, sp, sp / sig, flag, {k: float('%.7g' % x) for k, x in d.items()}))
out['cross_file'] = cons

# ------------------------------------------------------------ 2. ephemeris and prediction arithmetic
T0, P = A['ephemeris']['T0_bjd_tdb'], A['ephemeris']['P_d']['value']
fb = L['fits']['b_aRprior']
def val(x):
    return x['value'] if 'value' in x else x.get('median')
T0b, Pb, offb = val(fb['T0']) + 2457000.0, val(fb['P']), val(fb['occ_offset_min'])
pred = pd.read_csv(B + 'lightcurve/predictions.csv')
star = SkyCoord(115.74718853 * u.deg, -77.18864788 * u.deg)
nhat = star.cartesian.xyz.value
chk = []
print('--- predictions: recomputed epoch and UTC (astropy) ---')
for i in [0, 1, 8, 17, 18]:
    r = pred.iloc[i]
    tcalc = T0b + r['n'] * Pb + (offb / 1440.0 if r['event'] == 'occultation' else 0.0)
    t = Time(r['bjd_tdb'], format='jd', scale='tdb')
    utc_bary = t.utc.strftime('%Y-%m-%d %H:%M:%S')
    # geocentric arrival: t_geo = BJD - r_earth.n/c  (Roemer term; iterate once)
    tg = t
    for _ in range(2):
        rE = get_body_barycentric('earth', tg).xyz.to(u.m).value
        roemer = float(np.dot(rE, nhat) / const.c.value)      # s; BJD = t_geo + roemer
        tg = Time(r['bjd_tdb'] - roemer / 86400.0, format='jd', scale='tdb')
    utc_geo = tg.utc.strftime('%Y-%m-%d %H:%M:%S')
    d_bary = (Time(r['utc_of_bjd'], scale='utc') - t.utc).to(u.s).value
    d_geo = (Time(r['utc_geocentric'], scale='utc') - tg.utc).to(u.s).value
    chk.append(dict(event=r['event'], n=float(r['n']), bjd=float(r['bjd_tdb']), bjd_recomputed_from_b_aRprior=float(tcalc), diff_min=float((r['bjd_tdb'] - tcalc) * 1440),
                    utc_bary_mine=utc_bary, utc_bary_file=r['utc_of_bjd'], diff_s=float(d_bary), utc_geo_mine=utc_geo, utc_geo_file=r['utc_geocentric'], diff_geo_s=float(d_geo),
                    bary_minus_geo_min_mine=roemer / 60.0, bary_minus_geo_min_file=float(r['bary_minus_geo_min'])))
    print('%-11s n=%-5s BJD %.5f (recomputed %+.2f min)  UTC %s (file %s, %+.1f s)  geo %s (file %s, %+.1f s)' % (
        r['event'], r['n'], r['bjd_tdb'], chk[-1]['diff_min'], utc_bary, r['utc_of_bjd'], d_bary, utc_geo, r['utc_geocentric'], d_geo))
out['predictions'] = chk
# prediction error propagation, pulse n=37 and 45, from the b_aRprior covariance + systematics
cv = fb.get('_ephemeris_covariance', {})
out['b_aRprior_cov_keys'] = list(cv.keys()) if isinstance(cv, dict) else str(type(cv))
sysT, sysP = A['ephemeris']['T_ref_btjd']['sys'], A['ephemeris']['P_d']['sys']
for n in (37, 45):
    s_sys = np.hypot(sysT, (n - 12) * sysP) * 1440
    r = pred[(pred.event == 'pulse') & (pred.n == n)].iloc[0]
    print('pulse n=%d: sys recomputed %.2f min (file %.2f); stat file %.2f min' % (n, s_sys, r['sigma_sys_min'], r['sigma_stat_min']))
    out[f'pred_sys_n{n}'] = dict(mine=float(s_sys), file=float(r['sigma_sys_min']))

# ------------------------------------------------------------ 3. epochs table arithmetic
E = pd.read_csv(B + 'lightcurve/epochs_table.csv')
pu = E[E.kind == 'pulse']
x, y, s = pu.epoch.values, pu.tmid_btjd.values, pu.tmid_err_d.values
Am = np.vstack([np.ones_like(x), x]).T
Cw = np.linalg.inv(Am.T @ (Am / s[:, None] ** 2))
co = Cw @ (Am.T @ (y / s ** 2))
res = (y - Am @ co)
chi2 = float(np.sum((res / s) ** 2))
out['pulse_linear_fit'] = dict(T0=float(co[0]), T0_err=float(np.sqrt(Cw[0, 0])), P=float(co[1]), P_err=float(np.sqrt(Cw[1, 1])), chi2=chi2, dof=len(x) - 2,
                               rms_min=float(np.sqrt(np.mean(res ** 2)) * 1440), file=A['ephemeris']['independent_check_linear_fit_of_single_epoch_times'])
print('--- pulse linear ephemeris (own WLS on epochs_table): T0 %.5f +- %.5f  P %.6f +- %.6f  chi2 %.1f/%d  rms %.1f min   [file: 1488.75789 +- 0.00288, 79.603064 +- 0.000145, 4.6/9]' % (
    co[0], np.sqrt(Cw[0, 0]), co[1], np.sqrt(Cw[1, 1]), chi2, len(x) - 2, out['pulse_linear_fit']['rms_min']))
# quadratic term
Aq = np.vstack([np.ones_like(x), x, 0.5 * x ** 2]).T
Cq = np.linalg.inv(Aq.T @ (Aq / s[:, None] ** 2)); cq = Cq @ (Aq.T @ (y / s ** 2))
out['Pdot'] = dict(value=float(cq[2] / co[1]), err=float(np.sqrt(Cq[2, 2]) / co[1]), file='(-3.0 +- 5.7)e-7')
print('    quadratic term: Pdot = %.2e +- %.2e   [file (-3.0 +- 5.7)e-7]' % (out['Pdot']['value'], out['Pdot']['err']))


def wmean(v, e):
    w = 1 / e ** 2
    m = np.sum(w * v) / np.sum(w)
    return float(m), float(1 / np.sqrt(np.sum(w))), float(np.sum(w * (v - m) ** 2)), len(v) - 1


oc = E[(E.kind == 'occ') & (E.epoch != 27.5)]
tab = {}
for lab, sub in (('pulse', pu), ('occ', oc)):
    tab[lab] = dict(amp=wmean(sub.amp_ppm.values, sub.amp_err_ppm.values), dur=wmean(sub.duration_h.values, sub.duration_err_h.values))
    print('%-5s single-epoch weighted means: amplitude %.0f +- %.0f ppm (chi2 %.1f/%d); duration %.3f +- %.3f h (chi2 %.1f/%d)' % ((lab,) + tab[lab]['amp'] + tab[lab]['dur']))
print('    joint fit: pulse chord %.2f +%.2f/-%.2f h ; occultation chord %.2f +%.2f/-%.2f h' % (
    A['pulse']['chord_duration_h']['value'], A['pulse']['chord_duration_h']['stat_plus'], A['pulse']['chord_duration_h']['stat_minus'],
    A['occultation']['chord_duration_h']['value'], A['occultation']['chord_duration_h']['stat_plus'], A['occultation']['chord_duration_h']['stat_minus']))
out['single_epoch_weighted'] = tab
out['duration_err_values_h'] = dict(unique_pulse=sorted(set(np.round(pu.duration_err_h.values, 4))), unique_occ=sorted(set(np.round(oc.duration_err_h.values, 4))),
                                    repeated_duration_values=int(len(pu) - len(set(np.round(pu.duration_h.values, 5)))))
# occultation single-epoch offsets from phase 0.5 relative to joint ephemeris
off = (oc.tmid_btjd.values - (A['ephemeris']['T0_btjd']['value'] + oc.epoch.values * P)) * 1440
eo = oc.tmid_err_min.values
m, e_, c2, dof = wmean(off, eo)
out['occ_offsets_single_epoch'] = dict(offsets_min=off.tolist(), err_min=eo.tolist(), wmean=m, werr=e_, chi2=c2, dof=dof, werr_scaled=float(e_ * max(1, np.sqrt(c2 / dof))),
                                       scatter_sem=float(np.std(off, ddof=1) / np.sqrt(len(off))))
print('occultation single-epoch offsets from phase 0.5 (joint ephemeris): %s -> weighted %.1f +- %.1f min (chi2 %.1f/%d; scaled err %.1f; unweighted SEM %.1f)   [adopted +24.7 +- 5.3, 6.9/5]' % (
    np.round(off, 1).tolist(), m, e_, c2, dof, out['occ_offsets_single_epoch']['werr_scaled'], out['occ_offsets_single_epoch']['scatter_sem']))
print('joint-fit offset: %.1f stat -%.1f/+%.1f, sys %.1f, epoch jackknife sigma %.1f min; e cos w jackknife sigma %.2e vs stat %.2e' % (
    A['occultation']['offset_from_phase_half_min']['value'], A['occultation']['offset_from_phase_half_min']['stat_minus'], A['occultation']['offset_from_phase_half_min']['stat_plus'],
    A['occultation']['offset_from_phase_half_min']['sys'], A['occultation']['offset_from_phase_half_min']['jackknife_sigma'],
    A['occultation']['ecosw']['jackknife_sigma'], A['occultation']['ecosw']['stat_plus']))
out['jackknife_vs_stat'] = {k: dict(stat=0.5 * (v['stat_minus'] + v['stat_plus']), sys=v.get('sys'), jackknife=v.get('jackknife_sigma'))
                            for grp in ('ephemeris', 'pulse', 'occultation', 'geometry') for k, v in A[grp].items() if isinstance(v, dict) and 'jackknife_sigma' in v}
bad = {k: v for k, v in out['jackknife_vs_stat'].items() if v['jackknife'] > 1.3 * np.hypot(v['stat'], v['sys'] or 0)}
print('quantities whose epoch-jackknife sigma exceeds 1.3 x (stat+sys):', {k: (round(v['stat'], 4), round(v['sys'] or 0, 4), round(v['jackknife'], 4)) for k, v in bad.items()})

# ------------------------------------------------------------ 4. significance block
sg = L['significance']
out['significance_keys'] = {k: list(v.keys())[:14] for k, v in sg.items() if isinstance(v, dict)}
print('significance.pulse keys:', out['significance_keys']['pulse'])
json.dump(out, open(os.path.join(HERE, 'c02_consistency.json'), 'w'), indent=1, default=float)
