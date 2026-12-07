"""s11_collect.py -- gather every final number of the star / white-dwarf analysis into star_wd_results.json.
Each entry: value, uncertainty (err or minus/plus), unit, one-line method, script that produces it, verified flag.
Run after s02..s09:  python -I s11_collect.py
"""
import os, sys, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phot as P

L = lambda f: json.load(open(os.path.join(HERE, 'data', f)))
prim, ma, rot, gy, wd, kin, ctx, nad = (L('primary.json'), L('mass_age.json'), L('rotation.json'), L('gyro.json'), L('wd.json'),
                                        L('kinematics.json'), L('context.json'), L('nad_extinction.json'))
A = prim['adopted']


def E(value, err=None, unit='', method='', script='', verified=True, minus=None, plus=None, **kw):
    d = dict(value=value, unit=unit, method=method, script=script, verified=verified)
    if err is not None:
        d['err'] = err
    if minus is not None:
        d['minus'] = minus; d['plus'] = plus
    d.update(kw)
    return d


# ---- field-star extinction summary (Gaia GSP-Phot A0 of warm stars within 2 deg)
rows = list(csv.DictReader(open(os.path.join(HERE, 'cache/gaia/field.csv'))))
fv = lambda r, k: float(r[k]) if r[k] not in ('', 'null', 'NULL') else np.nan
d = np.array([1000 / fv(r, 'parallax') for r in rows]); a0 = np.array([fv(r, 'azero_gspphot') for r in rows]); tg = np.array([fv(r, 'teff_gspphot') for r in rows])
warm = (tg > 5300) & np.isfinite(a0)
fs = {}
for lo, hi in ((60, 115), (115, 160), (160, 220), (220, 300)):
    m = warm & (d >= lo) & (d < hi)
    fs['%d-%d pc' % (lo, hi)] = dict(n=int(m.sum()), median_A0=float(np.median(a0[m])), frac_A0_lt_0p05=float(np.mean(a0[m] < 0.05)))

sh = ctx['shahaf2024']['target_row_table_I']
R = {}
R['meta'] = dict(target='TIC 272090787 = Gaia DR3 5213080743808714112', date='2026-11-15', folder=HERE,
                 scripts=['s00_fetch.py', 's00b_unpack_papers.py', 's01_mist_compact.py', 's02_primary.py', 's03_nad_extinction.py',
                          's04_mass_age.py', 's05_rotation.py', 's06_wd.py', 's07_kinematics.py', 's08_gyro.py', 's09_context.py',
                          's10_figures.py', 's11_collect.py', 'phot.py'],
                 figures=['fig/fig_sed_wd.pdf', 'fig/fig_rotation.pdf', 'fig/fig_ages.pdf'],
                 note='verified = recomputed here from data/models named in the method; False = number or coefficient not recomputed here and not checked against its source')

R['extinction'] = dict(
    EBV_adopted=E(prim['mc']['ebv']['median'], minus=prim['mc']['ebv']['minus'], plus=prim['mc']['ebv']['plus'], unit='mag',
                  method='prior N(0.015, 0.015) truncated at 0, motivated by the bounds below', script='s02_primary.py'),
    NaD_EW_D2_2sigma_upper_mA=E(nad['result']['EW_D2_2sigma_upper_mA_any_v'], unit='mA', method='matched filter for a line fixed in the barycentric frame in 3 FEROS spectra (stellar RV differs by 37 km/s); noise from placebo velocities (D2 %.0f mA, D1 %.0f mA), injection recovery 1.07; no significant line (best 2.2 sigma, D1 > D2)' % (nad['D2']['ew_noise_sd_mA'], nad['D1']['ew_noise_sd_mA']), script='s03_nad_extinction.py'),
    EBV_from_NaD_2sigma_upper=E(nad['result']['EBV_2sigma_upper'], unit='mag', method='N(NaI) linear curve of growth -> N(H) (Ferlet et al. 1985) -> E(B-V)=N(H)/5.8e21; allowing the 0.3-0.5 dex scatter of the relation gives %.3f-%.3f' % (nad['result']['EBV_2sigma_upper_incl_0p3dex'], nad['result']['EBV_2sigma_upper'] * 3.16), script='s03_nad_extinction.py', verified=True,
                                relation_check='log N(NaI) = 1.04 log N(HI+H2) - 9.09 confirmed in citing papers (arXiv:astro-ph/0601363, astro-ph/0102147); original paper not read'),
    SFD_total_line_of_sight_EBV=E(0.267, unit='mag', method='IRSA dust service, SFD98 (Schlafly & Finkbeiner 2011: 0.230); the star lies in front of nearly all of this column (Chamaeleon complex)', script='s00_fetch.py (cache/ext/irsa_dust.xml)'),
    gaia_field_stars_A0=E(fs, method='GSP-Phot A0 of stars with Teff_gspphot > 5300 K within 2 deg, by distance; dust onset beyond ~115-200 pc; target at 123 pc has A0_gspphot = 0.002', script='s11_collect.py (cache/gaia/field.csv)'),
    shahaf2024_AV=E(0.008, err=0.062, unit='mag', method='A_V listed for this source in Table I of Shahaf et al. 2024', script='s09_context.py'),
    three_d_maps='NOT obtained: STILISM (DNS failure), EXPLORE/G-TOMO (discontinued), CDS/VizieR (unavailable) on 2026-11-15')

R['primary'] = dict(
    Teff=E(A['Teff_K'][0], err=A['Teff_K'][1], unit='K', method='mean of two IRFM colour-Teff scales (Casagrande et al. 2010: B-V, V-Rc, V-Ic, V-J, V-H, V-Ks; Mucciarelli et al. 2021: six Gaia/2MASS colours) with [Fe/H]=0.30+-0.12, MC over photometry, reddening, calibration scatter, 20 K zero point', script='s02_primary.py',
           by_scale=dict(C10=A['Teff_C10'], M21=A['Teff_M21']), independent_check_Fbol_plus_interferometric_SBCR=A['Teff_from_Fbol_and_SBCR_theta'],
           gaia_gspspec=5650, shift_per_0p01_EBV=A['d_per_0p01_EBV']['Teff_K']),
    Fbol=E(A['Fbol_direct_erg_s_cm2'][0], err=A['Fbol_direct_erg_s_cm2'][1], unit='erg s-1 cm-2', method='direct integration of dereddened SED: Gaia XP 336-1020 nm (66 %), PHOENIX shape forced through 2MASS+WISE (31 %), UV tail tied to GALEX NUV (2.4 %); 1.2 % XP scale error included', script='s02_primary.py',
           check_casagrande2010_flux_calibration=A['Fbol_C10_calibration'], blackbody_NIR_variant_ratio=A['Fbol_direct_blackbody_NIR_variant_ratio']),
    L=E(A['L_Lsun'][0], err=A['L_Lsun'][1], unit='Lsun', method='4 pi d^2 Fbol with NSS parallax 8.1149+-0.0146 mas', script='s02_primary.py'),
    theta_LD=E(A['theta_LD_mas']['direct'][0], err=A['theta_LD_mas']['direct'][1], unit='mas', method='2 sqrt(Fbol/sigma Teff^4)', script='s02_primary.py', others=A['theta_LD_mas']),
    R1=E(A['R1_Rsun'][0], err=A['R1_Rsun'][1], unit='Rsun', method='mean of route a (SBCR/IRFM angular diameter) and route b (Fbol + colour Teff); error = MC scatter + half the route difference', script='s02_primary.py',
         route_a=A['R1_route_a'], route_a_members=A['R1_route_a_members'], route_b=A['R1_route_b'], earlier_value=[0.905, 0.03]),
    distance=E(A['distance_pc'][0], err=A['distance_pc'][1], unit='pc', method='1/parallax (NSS)', script='s02_primary.py'),
    M1=E(ma['adopted']['M1_Msun'][0], err=ma['adopted']['M1_Msun'][1], unit='Msun', method='MIST v1.2 tracks, [Fe/H]_surface=0.30+-0.12, likelihood on Teff (+60 K model allowance) and L, flat priors in mass and age; posterior mean, sd + spread between input variants', script='s04_mass_age.py',
         by_feh=ma['adopted']['M1_mean_fixed_feh'], torres2010=[ma['torres2010']['M1'], ma['torres2010']['err']], eker2018_MLR=[ma['eker2018_MLR']['M1'], ma['eker2018_MLR']['err']], earlier_value=[0.95, 0.07]),
    logg=E(ma['adopted']['logg'], err=0.02, unit='cgs', method='MIST posterior', script='s04_mass_age.py'),
    age_MS=E(ma['adopted']['age_Gyr_median'], minus=ma['adopted']['age_Gyr_median'] - ma['adopted']['age_Gyr_68'][0], plus=ma['adopted']['age_Gyr_68'][1] - ma['adopted']['age_Gyr_median'], unit='Gyr',
             method='MIST posterior (68 per cent); 95 per cent interval %.2f-%.1f Gyr -- the isochrone age is essentially unconstrained' % tuple(ma['adopted']['age_Gyr_95']), script='s04_mass_age.py'),
    feh_prior=E(0.30, err=0.12, unit='dex', method='adopted from Gaia GSP-Spec ([M/H]=+0.43, [Fe/M]=-0.10), GSP-Phot (+0.20) and Shahaf et al. 2024 (+0.359+-0.026); not measured here', script='-', verified=False))

ad = rot['adopted']
R['rotation'] = dict(
    P_rot=E(ad['P_rot_d'], err=ad['P_rot_scatter_d'], unit='d', method=ad['method'], script='s05_rotation.py',
            long_stretch_values=ad['P_from_long_stretches_d'], err_with_5pct_differential_rotation=gy['P_rot_d'][1]),
    decision='14.8 d, not 7.4 d: ACF peak at ~14.8 d exceeds that at ~7.4 d in %d of %d multi-sector stretches; fundamental amplitude exceeds first harmonic in %d of %d; in the 138-d stretch S63-67 a single sinusoid at 14.82 d explains 72 %% of the variance against 8 %% at the 13.7-d TESS orbit and 13 %% at 7.4 d' % (
        ad['n_stretch_acf_peak_at_P_higher_than_at_half'], ad['n_stretch'], ad['n_stretch_fundamental_gt_harmonic'], ad['n_stretch']),
    amplitude_Rvar=E(rot['Rvar_median_pct'], minus=rot['Rvar_median_pct'] - rot['Rvar_16_84_pct'][0], plus=rot['Rvar_16_84_pct'][1] - rot['Rvar_median_pct'], unit='percent (5-95 percentile range per sector)',
                     method='QLP SAP, 27 sectors; full range %.2f-%.2f %%' % tuple(rot['Rvar_range_pct']), script='s05_rotation.py'),
    harmonic_amplitudes_pct={k: [v['A1_fund_pct'], v['A2_harm_pct']] for k, v in rot['stretches'].items()},
    asas3=dict(result='no significant periodicity (strongest peak %.2f d, permutation FAP %.2f, amplitude %.1f mmag; at 12-18 d: %.1f d, %.1f mmag); not decisive' % (
        rot['asas3']['P_peak_d'], rot['asas3']['fap_peak'], rot['asas3']['amp_at_best_6_9_mmag'], rot['asas3']['best_12_18'][0], rot['asas3']['amp_at_best_12_18_mmag']), n=rot['asas3']['n']),
    weakening=['PDCSAP suppresses the signal (S10-13: A1 0.15 %% vs 0.63 %% in SAP), so the amplitude rests on SAP/QLP photometry',
               'two-sector stretches cannot separate 14.8 d from the 13.7-d spacecraft orbit; the decision rests on the three >100-d stretches',
               'S3-4 and S93-94 (low-amplitude epochs) do not show a clear 14.8-d fundamental'],
    gyro_age=E(gy['age_cluster_interp_Gyr']['median'], minus=gy['age_cluster_interp_Gyr']['minus'], plus=gy['age_cluster_interp_Gyr']['plus'], unit='Gyr',
               method='interpolation in (log P, log t) between slow-rotator sequences of Praesepe, NGC 6811, NGC 6819, Ruprecht 147 at (BP-RP)0=%.3f (data of Curtis et al. 2020); P error includes 5 %% differential rotation; calibration/metallicity systematics (~0.3 Gyr) not included' % gy['BPRP0'], script='s08_gyro.py',
               MH08=gy['age_MH08_Gyr'], Angus19=gy['age_Angus19_Gyr'], cluster_sequences={k: (v['P_seq'], v['P_err']) for k, v in gy['cluster_sequences'].items() if v}),
    P_expected_if_spun_up_at_WD_formation=E(gy['P_expected_at_cooling_age_d'], unit='d', method='cluster-sequence period at t = cooling age %.2f Gyr' % gy['cooling_age_Gyr'], script='s08_gyro.py'),
    half_period_note=str(gy['age_if_P_were_half_Gyr']))

def wdblock(nm):
    s = wd[nm]
    return dict(
        Teff=E(s['teff']['median'], minus=s['teff']['minus'], plus=s['teff']['plus'], unit='K', method='TESS-band flux ratio delta/(1-delta), delta and M2 as listed under white_dwarf.inputs (final light-curve depth and joint mass), real TESS response; model spectra x Montreal radius; MC', script='s06_wd.py'),
        R=E(s['R']['median'], err=s['R']['sd'], unit='Rsun', method='Montreal sequences (Bedard et al. 2020)', script='s06_wd.py'),
        logg=E(s['logg']['median'], err=s['logg']['sd'], unit='cgs', method='same', script='s06_wd.py'),
        L=E(s['L']['median'], err=s['L']['sd'], unit='Lsun', method='R^2 Teff^4', script='s06_wd.py'),
        t_cool=E(s['age']['median'] / 1e9, minus=s['age']['minus'] / 1e9, plus=s['age']['plus'] / 1e9, unit='Gyr', method='Montreal sequences; statistical only (other model families differ by ~5-10 per cent, not evaluated here)', script='s06_wd.py'),
        apparent_AB_mag={b: [s['mag_' + b]['median'], s['mag_' + b]['sd']] for b in ['FUV', 'NUV', 'uvw2', 'uvm2', 'uvw1', 'uvot_u', 'uvot_b', 'U', 'B', 'V', 'G', 'TESS']},
        occultation_depth_ppm={b: [s['depth_' + b]['median'] * 1e6, s['depth_' + b]['minus'] * 1e6, s['depth_' + b]['plus'] * 1e6] for b in ['NUV', 'uvw2', 'uvm2', 'uvw1', 'uvot_u', 'uvot_b', 'U', 'B', 'V', 'G', 'TESS']})


R['white_dwarf'] = dict(inputs=wd['inputs'], DA=wdblock('DA'), DB_pure_He=wdblock('DB_He'), sensitivity=wd['DA']['sensitivity'],
                        notes=['depth taken as intrinsic (dilution-corrected); if 500 ppm were still diluted by 5.6 % (CROWDSAP 0.944) Teff rises by ~170 K',
                               'top-hat 600-1000 nm instead of the real response changes the model flux ratio by -1.4 % (~8 K)',
                               'UVOT/Johnson U and B magnitudes are AB; depths are flux fractions F_WD/(F_WD+F_1)',
                               'model spectra: Tremblay et al. 2011 1D pure-H grid, Cukanovaite et al. 2021 pure-He grid (Warwick); my synthetic magnitudes reproduce the Montreal tables to <= 0.01 mag (g r i z NUV V)'])
g = wd['galex']
# FUV with the K star's chromosphere: FUV(primary) expected 22.45-23.55 from field analogues
fK = np.array(g['primary_chromospheric_FUV_expected'])
fuv_depth = {}
for nm in ('DA', 'DB_He'):
    fw = 10 ** (-0.4 * g[nm]['FUV_WD']); fk = 10 ** (-0.4 * fK)
    fuv_depth[nm] = [float(x) for x in (fw / (fw + fk))]
R['uv_predictions'] = dict(
    galex=g, FUV_depth_fraction_with_chromosphere=E(fuv_depth, method='WD FUV flux over WD + K-star chromospheric FUV (FUV-NUV = 5.6-6.7 of FUV-detected field dwarfs of the same colour; earlier sample in harden/priorart_A_catalogues/uv_empirical.json)', script='s11_collect.py', verified=False,
                                                    why_unverified='chromospheric FUV of this star is not measured; range from a biased (FUV-detected) field sample'),
    consistency='GALEX NUV (16.855+-0.018): the WD supplies %.1f %% (DA) / %.1f %% (He) of the observed flux, far below the +-0.2 mag scatter of the NUV-G locus of field dwarfs, so no excess is expected or seen (Shahaf et al. 2024 list UV excess 0.9+-1.2). GALEX FUV 3-sigma limit 21.33: predicted WD FUV %.1f (DA) / %.1f (He), both fainter; the limit alone requires Teff < %.0f K (DA) / %.0f K (He).' % (
        100 * g['DA']['frac_of_observed_NUV'], 100 * g['DB_He']['frac_of_observed_NUV'], g['DA']['FUV_WD'], g['DB_He']['FUV_WD'], g['DA']['Teff_max_from_FUV_limit_K'], g['DB_He']['Teff_max_from_FUV_limit_K']),
    best_bands='NUV/uvm2 (depth 4-6 %); uvw2 and uvw1 are diluted by the K star through their red leaks (1.5-2 % and 0.8 %); U 0.25 %, B 0.11 %')
pg = wd['progenitor']
R['progenitor_and_system_age'] = dict(
    M_init_IFMR=E(pg['M_init']['median'], minus=pg['M_init']['minus'], plus=pg['M_init']['plus'], unit='Msun', method=pg['ifmr'] + '; draws older than 13.8 Gyr removed; point value %.2f' % pg['M_init_point'], script='s06_wd.py'),
    t_progenitor=E(pg['t_progenitor_Gyr']['median'], minus=pg['t_progenitor_Gyr']['minus'], plus=pg['t_progenitor_Gyr']['plus'], unit='Gyr', method='MIST v1.2 [Fe/H]=+0.25 time to the end of the AGB', script='s06_wd.py', point_by_feh=pg['t_progenitor_point_Gyr']),
    t_total=E(pg['t_total_Gyr']['median'], minus=pg['t_total_Gyr']['minus'], plus=pg['t_total_Gyr']['plus'], unit='Gyr', method='cooling age + progenitor lifetime (single-star IFMR)', script='s06_wd.py'),
    t_total_minimum=E(pg['total_age_bracket_truncated_AGB_Gyr'][0], unit='Gyr', method='if the AGB was truncated by the interaction the progenitor can be as massive as %.2f Msun (MIST core mass at the first thermal pulse = 0.61), lifetime %.2f Gyr' % (pg['mist_Minit_where_core_at_first_TP_is_0p61'], pg['mist_t_for_that_Gyr_max_mass']), script='s06_wd.py'),
    mist_theoretical_IFMR=dict(M_init=pg['mist_Minit_for_Mfinal_0p61'], t_Gyr=pg['mist_t_for_that_Gyr'], note='MIST own final masses at [Fe/H]=+0.25 give a more massive progenitor than the semi-empirical IFMR'),
    comparison=dict(gyro_age_Gyr=gy['age_cluster_interp_Gyr'], cooling_age_Gyr=wd['DA']['age']['median'] / 1e9, primary_isochrone_age_Gyr_68=ma['adopted']['age_Gyr_68'],
                    statement='rotation age (1.6 Gyr) is below the IFMR-based system age (3.9 +3.7/-1.2 Gyr) and close to the minimum (1.65 Gyr) and to the cooling age (1.2 Gyr): either the progenitor was >~ 2.5 Msun or the primary was spun up when the white dwarf formed (then P ~ 12 d would be expected today, 14.8 d observed)'))
R['kinematics'] = dict(UVW_LSR=E(kin['UVW_LSR'], unit='km/s', method='NSS astrometry + gamma; LSR of Schoenrich et al. 2010', script='s07_kinematics.py'),
                       v_tot_LSR=E(kin['v_tot_LSR'], unit='km/s', method='same', script='s07_kinematics.py'),
                       TD_over_D=E(kin['TD_over_D'], method='Bensby et al. velocity ellipsoids', script='s07_kinematics.py', verified=False, why_unverified='local fractions not checked against the source'),
                       statement='thin-disc kinematics with a 39 km/s lag in V: compatible with an age of several Gyr, not diagnostic')
R['context'] = dict(
    dynamics=ctx['dynamics'], kepler_self_lensing_binaries=ctx['kepler_slb'], kepler_note=ctx['kepler_slb_note'],
    gaia_population=dict({k: v for k, v in ctx['shahaf2024'].items()}), yamaguchi2024=ctx['yamaguchi2024'],
    agb=ctx['agb'], ecosw=ctx['ecosw'], tides=ctx['tides'])
# lensing consistency (uniform disc, no limb darkening): 2 (R_E/R1)^2 - (R_WD/R1)^2
out_l = {}
for m2 in (0.61, ctx['dynamics']['M2_for_adopted_M1'][0]):
    m1 = ma['adopted']['M1_Msun'][0]
    a = ((m1 + m2) * (79.6028 / 365.25) ** 2) ** (1 / 3.0) * P.AU
    RE = np.sqrt(4 * P.G * m2 * P.MSUN * a) / 2.99792458e10 / P.RSUN
    r1 = A['R1_Rsun'][0]; rw = wd['DA']['R']['median']
    out_l['M2=%.3f' % m2] = dict(R_E_Rsun=float(RE), lens_ppm=float(2 * (RE / r1) ** 2 * 1e6), wd_transit_ppm=float((rw / r1) ** 2 * 1e6),
                                 net_ppm=float((2 * (RE / r1) ** 2 - (rw / r1) ** 2) * 1e6))
R['lensing_consistency'] = E(out_l, method='uniform-disc pulse amplitude 2(R_E/R1)^2 - (R_WD/R1)^2 for the R1, M1 derived here; SUPERSEDED by joint/system_solution.json (measured K = 974 +- 57 ppm, predicted 978 +- 53 ppm); limb darkening and impact parameter not modelled here', script='s11_collect.py')
json.dump(R, open(os.path.join(HERE, 'star_wd_results.json'), 'w'), indent=1)
print('written', os.path.join(HERE, 'star_wd_results.json'))
print(json.dumps(R['lensing_consistency']['value'], indent=0))
print(json.dumps(fs)); print(fuv_depth)
