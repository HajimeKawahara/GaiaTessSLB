"""Numbers behind the caveats (stale inputs, error budgets, flags).  Run: python -I c04_caveat_numbers.py"""
import json
import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq

B = '/PROJECT_ROOT/discovery/slb_paper/'
HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(B + 'lightcurve/lc_results.json'))
S = json.load(open(B + 'spectra/spec_results.json'))
W = json.load(open(B + 'star_wd/star_wd_results.json'))
J = json.load(open(B + 'joint/system_solution.json'))
JP = {p['name']: p for p in J['parameters']}
A = L['adopted']
out = {}
GM, RSUN = 1.3271244e20, 6.957e8

# 1 log g of star_wd vs its own M1, R1 -> implied model radius
M1, R1, lg = W['primary']['M1']['value'], W['primary']['R1']['value'], W['primary']['logg']['value']
lg_calc = np.log10(GM * M1 / (R1 * RSUN) ** 2 * 100)
R_impl = np.sqrt(GM * M1 / (10 ** lg / 100)) / RSUN
out['logg'] = dict(star_wd_file=lg, from_M1_R1=float(lg_calc), implied_radius_for_file_logg=float(R_impl), R1=R1, R1_err=W['primary']['R1']['err'],
                   nsig_R=float((R_impl - R1) / W['primary']['R1']['err']))
print('1 log g: star_wd file %.3f, from its M1,R1 %.3f; file value implies R = %.3f Rsun vs adopted %.3f +- %.3f (%.1f sigma)' % (lg, lg_calc, R_impl, R1, W['primary']['R1']['err'], out['logg']['nsig_R']))
m = W['primary']['M1']
out['M1_variants'] = {k: m[k] for k in m if k in ('by_feh', 'torres2010', 'eker2018', 'earlier_value', 'value', 'err')}
print('  M1 variants:', json.dumps(out['M1_variants'])[:420])


def m2_of(m1, f):
    return brentq(lambda x: x ** 3 / (m1 + x) ** 2 - f, 0.05, 5)


fm = S['orbit']['derived']['mass_function_Msun']
for tag, mm in (('MIST 0.9966', 0.9966), ('+1 sigma 1.0355', 1.0355), ('Torres 2010', m['torres2010'][0] if isinstance(m.get('torres2010'), list) else np.nan), ('spec file 0.94', 0.94)):
    if np.isfinite(mm):
        out['M2_for_' + tag] = m2_of(mm, fm)
        print('  M2(f=%.5f, M1=%s) = %.4f' % (fm, tag, out['M2_for_' + tag]))
print('  spec_results.json still lists M2 = %.3f +- %.3f (M1 = 0.94 +- 0.07, i = 91.54)' % (S['orbit']['derived']['M2_for_M1_0p94pm0p07_i_91p54']['median'], S['orbit']['derived']['M2_for_M1_0p94pm0p07_i_91p54']['err']))
print('  star_wd context still lists f(M) = %.5f, M2 = %.4f (Gaia K1); e cos w = %.2e (30-43 min); WD inputs %s' % (
    W['context']['dynamics']['mass_function_Msun'], W['context']['dynamics']['M2_for_adopted_M1'][0], W['context']['ecosw']['ecosw'][0], W['white_dwarf']['inputs']['delta_ppm']))

# 2 occultation depth: quoted sys vs shifts not included; WD Teff dependence
d = A['occultation']['depth_ppm']
stat = 0.5 * (d['stat_minus'] + d['stat_plus'])
sens = W['white_dwarf']['sensitivity']['dTeff_per_50ppm'] / 50.0
alt = dict(sys_quoted=d['sys'], shift_QLP=d['shift_with_QLP'], shift_S87=d['shift_if_S87_included'])
alt['sys_with_QLP'] = float(np.hypot(d['sys'], d['shift_with_QLP']))
alt['sys_with_QLP_S87'] = float(np.sqrt(d['sys'] ** 2 + d['shift_with_QLP'] ** 2 + d['shift_if_S87_included'] ** 2))
alt['total_quoted'] = float(np.hypot(stat, d['sys'])); alt['total_with_QLP'] = float(np.hypot(stat, alt['sys_with_QLP'])); alt['total_with_QLP_S87'] = float(np.hypot(stat, alt['sys_with_QLP_S87']))
share = np.mean([e['dilution_share'] for e in L['epochs'] if 'dilution_share' in e]) if isinstance(L['epochs'][0], dict) and 'dilution_share' in L['epochs'][0] else 0.935
teff = dict(K_per_ppm=sens, per_1pct_of_depth_K=sens * d['value'] * 0.01, dilution_correction_ppm=d['value'] * (1 - share), dilution_correction_K=sens * d['value'] * (1 - share),
            dilution_sys_1p3pct_K=sens * d['value'] * 0.013, QLP_shift_K=sens * d['shift_with_QLP'], S87_shift_K=-sens * d['shift_if_S87_included'],
            depth_total_err_K=sens * alt['total_quoted'], depth_total_err_with_QLP_S87_K=sens * alt['total_with_QLP_S87'],
            He_minus_H_K=J['caveats'] and 8281 - JP['Teff_wd']['value'], joint_Teff=JP['Teff_wd']['value'], joint_err=0.5 * (JP['Teff_wd']['minus'] + JP['Teff_wd']['plus']),
            mean_dilution_share=float(share))
out['occ_depth_budget'] = alt; out['Teff_wd_dependence'] = teff
print('2 depth %.0f: stat %.0f, sys quoted %.0f; QLP shift %.0f and S87 shift %.0f not in sys -> total %.0f (quoted) / %.0f (+QLP) / %.0f (+QLP+S87) ppm' % (
    d['value'], stat, d['sys'], d['shift_with_QLP'], d['shift_if_S87_included'], alt['total_quoted'], alt['total_with_QLP'], alt['total_with_QLP_S87']))
print('  Teff_WD: %.2f K/ppm = %.0f K per 1%% of depth; dilution correction (share %.3f) = %.0f ppm = %.0f K; 1.3%% dilution sys = %.0f K; QLP %+.0f K; S87 %+.0f K; He-H %+.0f K; total depth error -> %.0f K (%.0f K with QLP+S87)' % (
    sens, teff['per_1pct_of_depth_K'], share, teff['dilution_correction_ppm'], teff['dilution_correction_K'], teff['dilution_sys_1p3pct_K'], teff['QLP_shift_K'], teff['S87_shift_K'], teff['He_minus_H_K'],
    teff['depth_total_err_K'], teff['depth_total_err_with_QLP_S87_K']))

# 3 significance wording
sg = L['significance']
p_emp = 1.0 / sg['pulse']['null_draws']
out['significance'] = dict(pulse_SNR=sg['pulse']['significance_sigma_empirical'], occ_SNR=sg['occultation']['significance_sigma_empirical'],
                           empirically_demonstrated_p=p_emp, equivalent_sigma=float(stats.norm.isf(p_emp)), n_null_trials_pulse=sg['pulse']['total_null_trials'],
                           n_null_trials_occ=sg['occultation']['total_null_trials'], single_null_max_S_pulse=sg['pulse']['null_max_S'], single_null_max_S_occ=sg['occultation']['null_max_S'],
                           occ_chi2_constant_amp=sg['occultation']['chi2_constant_amp'], p_chi2_le=float(stats.chi2.cdf(sg['occultation']['chi2_constant_amp'], 5)))
print('3 significance: quoted %.1f / %.1f "sigma" are S/N against the empirical null scatter; the null itself (%d / %d single-epoch trials, 1e6 combinations, none exceeding) demonstrates only p < 1e-6 = %.2f sigma' % (
    out['significance']['pulse_SNR'], out['significance']['occ_SNR'], sg['pulse']['total_null_trials'], sg['occultation']['total_null_trials'], out['significance']['equivalent_sigma']))
print('  occultation single-epoch depths: chi2 about a constant = %.2f for 5 dof, P(chi2 <= this) = %.3f (errors conservative or depths not independent)' % (sg['occultation']['chi2_constant_amp'], out['significance']['p_chi2_le']))

# 4 table flags: quantities flagged "measured" whose joint error is smaller than the direct measurement, or that need models
flags = {p['name']: p['flag'] for p in J['parameters']}
Kj = 0.5 * (JP['K']['minus'] + JP['K']['plus']); Km = J['white_dwarf_mass']['K_measured_ppm']
bj = 0.5 * (JP['b']['minus'] + JP['b']['plus']); bph = A['geometry']['b_photometry_only']
out['flags'] = dict(K_joint_err=Kj, K_measured_err=Km['minus'], b_joint_err=bj, b_photometry_only_err=[bph['stat_minus'], bph['stat_plus']],
                    flagged_measured=[k for k in ('b', 'i', 'K', 'R_E', 'R_E_over_R1', 'M2_dyn', 'M2_lens', 'M2_comb', 'ratio', 'Teff_wd', 'distance') if flags.get(k) == 'measured'])
print('4 flags "measured": K joint +-%.0f vs TESS measurement +-%.0f ppm; b joint +-%.3f vs photometry-only -%.2f/+%.2f; flagged measured: %s' % (
    Kj, Km['minus'], bj, bph['stat_minus'], bph['stat_plus'], out['flags']['flagged_measured']))

# 5 rotation vs v sin i
veq = 2 * np.pi * JP['R1']['value'] * RSUN / (JP['Prot']['value'] * 86400) / 1e3
out['rotation'] = dict(v_eq=float(veq), vsini_ul95=S['vsini']['upper_limit_95'], prob_vsini_ge_veq=S['vsini']['prob_vsini_ge_veq']['P14p8'], vsini_best=S['vsini']['value'])
print('5 v_eq(14.82 d, R1 %.4f) = %.2f km/s; v sin i best %.2f, < %.2f (95%%); P(v sin i >= v_eq) = %.3f' % (JP['R1']['value'], veq, S['vsini']['value'], S['vsini']['upper_limit_95'], S['vsini']['prob_vsini_ge_veq']['P14p8']))

# 6 RV: degrees of freedom, phases with the final ephemeris
T0, P = A['ephemeris']['T0_bjd_tdb'], A['ephemeris']['P_d']['value']
tab = S['radial_velocities']['table']
ph = [((r['bjd_tdb_mid'] - T0) / P) % 1 for r in tab]
out['rv'] = dict(n_rv=len(tab), n_free=3, dof=len(tab) - 3, phases_final_ephemeris=ph, phases_in_file=[r.get('phase_tess') for r in tab], rv=[r['rv'] for r in tab],
                 bjd=[r['bjd_tdb_mid'] for r in tab], hours_from_midpulse_epoch3=float(min(ph[2], 1 - ph[2]) * P * 24),
                 residuals=S['orbit']['adopted']['residuals_kms'], ecosw_fixed=S['orbit']['adopted']['ecosw_fixed'], ecosw_final=A['occultation']['ecosw']['value'],
                 gamma_shift_kms=float(S['orbit']['adopted']['K1'] * (S['orbit']['adopted']['ecosw_fixed'] - A['occultation']['ecosw']['value'])),
                 dK1_d_esinw=S['orbit']['K1_improvement']['dK1_d_esinw'])
print('6 RV: %d velocities, 3 free parameters (K1, gamma, e sin w) -> %d dof; phases (final ephemeris) %s (file %s); epoch 3 is %.1f h from mid-pulse; e cos w fixed %.1e vs final %.2e -> gamma shift %.4f km/s' % (
    len(tab), len(tab) - 3, np.round(ph, 4).tolist(), np.round(out['rv']['phases_in_file'], 4).tolist(), out['rv']['hours_from_midpulse_epoch3'], out['rv']['ecosw_fixed'], out['rv']['ecosw_final'], out['rv']['gamma_shift_kms']))
print('  spec [Ba/Fe] value %.3f +- %.3f; verdict text says "%s"' % (S['s_process']['Ba_Fe']['value'], S['s_process']['Ba_Fe']['err_total'], S['s_process']['verdict'][S['s_process']['verdict'].find('[Ba/Fe]'):][:22]))

# 7 S11 note vs table
E = pd.read_csv(B + 'lightcurve/epochs_table.csv')
r = E[(E.kind == 'occ') & (E.epoch == 1.5)].iloc[0]
out['S11'] = dict(table_depth=float(r['amp_ppm']), err=float(r['amp_err_ppm']), order=int(r['baseline_order']), note=r['notes'])
print('7 S11 occultation: table %.0f +- %.0f ppm (order %d) but note says "%s"' % (r['amp_ppm'], r['amp_err_ppm'], r['baseline_order'], r['notes']))

# 8 e cos w
e = A['occultation']['ecosw']; o = A['occultation']['offset_from_phase_half_min']
tot = np.hypot(0.5 * (e['stat_minus'] + e['stat_plus']), e['sys'])
out['ecosw'] = dict(value=e['value'], stat=0.5 * (e['stat_minus'] + e['stat_plus']), sys=e['sys'], total=float(tot), jackknife=e['jackknife_sigma'], nsig_stat=e['value'] / (0.5 * (e['stat_minus'] + e['stat_plus'])),
                    nsig_total=float(e['value'] / tot), nsig_jackknife=e['value'] / e['jackknife_sigma'], upper95_total=float(e['value'] + 1.645 * tot),
                    offset_stat=0.5 * (o['stat_minus'] + o['stat_plus']), offset_sys=o['sys'], offset_jackknife=o['jackknife_sigma'], offset_map=o['map'])
print('8 e cos w = %.2e: %.1f sigma (stat), %.1f sigma (stat+sys), %.1f sigma (epoch jackknife); offset stat %.1f, sys %.1f, jackknife %.1f min, MAP %.1f vs median %.1f min; one-sided 95%% upper limit %.1e' % (
    e['value'], out['ecosw']['nsig_stat'], out['ecosw']['nsig_total'], out['ecosw']['nsig_jackknife'], out['ecosw']['offset_stat'], o['sys'], o['jackknife_sigma'], o['map'], o['value'], out['ecosw']['upper95_total']))

# 9 lensing coincidence
z = (J['white_dwarf_mass']['K_measured_ppm']['value'] - J['white_dwarf_mass']['K_predicted_from_dynamics_ppm']['value']) / np.hypot(57, 53)
out['coincidence'] = dict(z=float(z), p_abs_z_smaller=float(2 * stats.norm.cdf(abs(z)) - 1))
print('9 measured minus predicted K: z = %.3f; chance of |z| this small = %.3f' % (z, out['coincidence']['p_abs_z_smaller']))
json.dump(out, open(os.path.join(HERE, 'c04_caveat_numbers.json'), 'w'), indent=1, default=float)
