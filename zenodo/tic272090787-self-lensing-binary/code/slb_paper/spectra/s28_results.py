"""Assemble all final numbers into spec_results.json from the intermediate products in data/ (each produced by the script
named in the 'source' fields).   Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, pandas as pd
from common import *
J = lambda n: json.load(open(HERE + f"/data/{n}.json"))
ep, hdr, rvf, orb, tz, tc, lamp, sky = J("epochs"), json.load(open(HERE + "/header_summary.json")), J("rv_final"), J("orbit_fit"), J("telluric_zero"), J("telluric_check"), J("lsf_lamp"), J("lsf_skylines")
pf, vs, ln, act, sl, praw = J("params_final"), J("vsini"), J("lines"), J("activity"), J("second_lines"), J("params_fit_raw")
drift = np.load(HERE + "/data/lamp_drift.npz"); disp = np.load(HERE + "/data/dispersion_recovered.npz")
wm = pd.read_csv(HERE + "/data/wavemap.csv"); piv = wm.pivot(index="lo", columns="epoch", values="rv")
V0 = [rvf["epochs"][i]["rv_bary"] - (ep[i]["barycorr_astropy_kms"] - ep[i]["barycorr_header_kms"]) for i in range(3)]      # true velocity on the pipeline's barycentric scale
err1 = (piv[0] - V0[0]).dropna(); err2 = (piv[1] - V0[1]).dropna(); err3 = (piv[2] - V0[2]).dropna()
def rng_(s, lo, hi):
    x = s[(s.index >= lo) & (s.index < hi)]
    return dict(min=float(x.min()), max=float(x.max()), median=float(x.median()), rms=float(np.sqrt(np.mean(x**2))), n=int(len(x)))
R = {}
R["target"] = dict(names=["TIC 272090787", "Gaia DR3 5213080743808714112", "CPD-76 472"], ra_deg=RA_DEG, dec_deg=DEC_DEG)
R["data"] = dict(instrument="FEROS / MPG-ESO 2.2 m, La Silla", programme=ep[0]["prog"], object_header=ep[0]["object"], mode="OBJCAL (simultaneous ThAr+Ne lamp in the second fibre)",
    pipeline="FEROS-DRS (MIDAS) via ESO Phase 3 'FERN_DRS_1.0'", wavelength_frame_ADP="air wavelengths (TUCD1 em.wl;obs.atmos), shifted to the solar-system barycentre by the pipeline (SPECSYS = BARYCENT)",
    flux="uncalibrated, flat-fielded, orders merged; no error array (ERR = NaN)", sampling_A=0.03, nominal_R=48000,
    header_pointing_note="header RA/DEC are telescope encoder values 70-77 arcsec from the star (known 2.2-m pointing offsets); the OB target coordinates (ESO TEL TARG ALPHA/DELTA) are within 0.26 arcsec of the Gaia position and the velocities follow the orbit, so the target is correct",
    epochs=[dict(file=e["file"], date_obs_utc_start=e["date_obs"], exptime_s=e["exptime_s"], mjd_mid_utc=e["mjd_mid_utc"], bjd_tdb_mid=e["bjd_tdb_mid"], btjd_mid=e["btjd_mid"], airmass=e["airmass"],
                 snr_header_median=e["snr_header"], barycorr_header_kms=e["barycorr_header_kms"], barycorr_astropy_kms=e["barycorr_astropy_kms"], header_minus_astropy_kms=e["barycorr_diff_kms"],
                 thar_solution_rms_A=e["wlc_rms_A"], thar_solution_nlines=e["wlc_nlines"], phase_tess=e["phase_tess"], tess_cycle=e["tess_cycle"]) for e in ep],
    source="s00b_keyhdr.py, s03_times_barycorr.py")
R["barycentric_correction_check"] = dict(max_abs_header_minus_astropy_kms=float(max(abs(e["barycorr_diff_kms"]) for e in ep)), sign="positive values added to observed velocities; telluric lines sit at +BARYCORR in the delivered spectra, i.e. the shift was applied",
    method="astropy radial_velocity_correction(kind='barycentric') at the header geodetic position, mid-exposure, proper-motion-corrected Gaia position")
R["wavelength_solution_problem"] = dict(
    statement="The archival pipeline dispersion solutions of 2023-12-12 and 2024-01-28 are corrupted (166 and 377 ThAr lines used, rms 0.028 A, against 908 lines and 0.0052 A on 2024-03-30): within every echelle order the wavelength error ramps up to tens of km/s, worst in the blue.",
    error_of_ADP_wavelengths_kms=dict(epoch1_4300_5700A=rng_(err1, 4300, 5700), epoch1_5700_6860A=rng_(err1, 5700, 6860), epoch2_4300_5700A=rng_(err2, 4300, 5700), epoch2_5700_6860A=rng_(err2, 5700, 6860), epoch3_4300_6860A=rng_(err3, 4300, 6860)),
    method="stellar velocity against a PHOENIX template in 25-A chunks of the merged ADP spectra minus the final velocity of the epoch (s08_wavemap.py)",
    recalibration="object-fibre orders in native pixels (DRS stage 5 products from the ESO ancillary archives) were assigned the 2024-03-30 dispersion relation (recovered per order to <= 0.012 pixel by matching extracted and rebinned spectra; s11_dispersion.py, s11b_dispersion_refine.py) shifted by the pixel drift of the simultaneous-lamp spectrum of each night relative to 2024-03-30 (s12_lamp_drift.py)",
    lamp_drift_px=dict(epoch1_median=float(np.median(drift["seg_e1"][drift["good_e1"], 2])), epoch2_median=float(np.median(drift["seg_e2"][drift["good_e2"], 2])), model_resid_sd_px=[float(drift["sd_e1"]), float(drift["sd_e2"])], approx_kms_per_px=2.6),
    validation_telluric_kms=dict(note="telluric velocity of epochs 1, 2 minus epoch 3 in the same band and order after re-calibration (should be 0); joint star+telluric fits against the ESO SkyCalc model (s15_telluric_zero.py)",
        epoch1=rvf["telluric_rel"]["1"], epoch2=rvf["telluric_rel"]["2"],
        before_recalibration=dict(epoch1_O2gamma=tc["e1|pipeline|O2 gamma (order 27)"]["v_t"], epoch1_O2B=tc["e1|pipeline|O2 B (order 30)"]["v_t"], epoch2_O2gamma=tc["e2|pipeline|O2 gamma (order 27)"]["v_t"], epoch2_O2B=tc["e2|pipeline|O2 B (order 30)"]["v_t"])),
    zero_point_reference_epoch_kms=rvf["zero_point_epoch3"])
e_ = rvf["epochs"]
R["radial_velocities"] = dict(method=rvf["method"], units="km/s, barycentric",
    table=[dict(epoch=x["epoch"], date_obs=x["date_obs"], bjd_tdb_mid=x["bjd_tdb_mid"], phase_tess=x["phase_tess"], rv=x["rv_bary"], err_relative_to_epoch3=x["err_rel_to_epoch3"], err_stat=x["err_stat"],
                err_total_incl_zero_point=x["err_total_abs"], telluric_correction_applied=x["telluric_corr"], rv_without_telluric_correction=x["rv_bary_no_telluric_corr"]) for x in e_],
    error_budget=dict(segment_scatter_sem_epoch3=rvf["nominal"]["rv3_sem"], n_segments=rvf["nominal"]["n_abs"], segment_sd_epoch3=rvf["nominal"]["rv3_sd"],
                      relative_weighted_err=[rvf["nominal"]["d1"]["e_wmean"], rvf["nominal"]["d2"]["e_wmean"]], relative_bootstrap=[rvf["nominal"]["d1"]["boot"], rvf["nominal"]["d2"]["boot"]],
                      blue_minus_red_half=[rvf["nominal"]["d1"]["blue_mean"] - rvf["nominal"]["d1"]["red_mean"], rvf["nominal"]["d2"]["blue_mean"] - rvf["nominal"]["d2"]["red_mean"]],
                      telluric_zero_point_err=[rvf["telluric_rel"]["1"]["err"], rvf["telluric_rel"]["2"]["err"]], template_choice_max_shift=rvf["template_abs_shift_max"],
                      absolute_zero_point_systematic_adopted=rvf["sys_abs_adopted"], activity_jitter_allowance_in_orbit_fit=orb["inputs"]["jitter"]),
    quicklook_comparison=dict(quicklook_task=rvf["quicklook"]["task_statement"], quicklook_linefit_A=rvf["quicklook"]["priorart_linefit"], quicklook_linefit_B=rvf["quicklook"]["extend_linefit"], this_minus_quicklook=rvf["this_minus_quicklook_task"],
                              explanation="the quick-look values were measured on the pipeline wavelength scale; their mutual agreement (0.3 km/s) reflected the shared corrupted scale, not accuracy"),
    source="s14_rv_orders.py, s15_telluric_zero.py, s16_rv_final.py")
# ---- independent cross-check: stellar velocity relative to the telluric lines in the same pixels (joint fits in eight bands);
#      differences between epochs are independent of any dispersion relation
bands = sorted({k.split("|")[0] for k in tz if k.endswith("|e3") and tz[k]["R"] > 30000})
st = np.array([[tz[f"{b}|e{e}"]["v_s"] - tz[f"{b}|e{e}"]["v_t"] for e in (1, 2, 3)] for b in bands])
d13 = st[:, 0] - st[:, 2]; d23 = st[:, 1] - st[:, 2]
bcs = [e["barycorr_astropy_kms"] for e in ep]
R["radial_velocities"]["telluric_anchored_crosscheck"] = dict(bands=bands, star_minus_telluric_topo=st.tolist(),
    rv1_minus_rv3_bary=dict(value=float(d13.mean() + bcs[0] - bcs[2]), sem=float(d13.std(ddof=1)/np.sqrt(len(d13))), adopted=e_[0]["rv_bary"] - e_[2]["rv_bary"]),
    rv2_minus_rv3_bary=dict(value=float(d23.mean() + bcs[1] - bcs[2]), sem=float(d23.std(ddof=1)/np.sqrt(len(d23))), adopted=e_[1]["rv_bary"] - e_[2]["rv_bary"]),
    rv3_bary=dict(value=float(st[:, 2].mean() + bcs[2]), sem=float(st[:, 2].std(ddof=1)/np.sqrt(len(bands))), adopted=e_[2]["rv_bary"]),
    note="star and telluric lines fitted jointly in each telluric band (6280-8350 A); fewer stellar lines, hence larger errors, but no dependence on the wavelength calibration")
x = R["radial_velocities"]["telluric_anchored_crosscheck"]
print("telluric-anchored cross-check: RV1-RV3 = %.3f +- %.3f (adopted %.3f); RV2-RV3 = %.3f +- %.3f (adopted %.3f); RV3 = %.3f +- %.3f (adopted %.3f)" % (x["rv1_minus_rv3_bary"]["value"], x["rv1_minus_rv3_bary"]["sem"], x["rv1_minus_rv3_bary"]["adopted"], x["rv2_minus_rv3_bary"]["value"], x["rv2_minus_rv3_bary"]["sem"], x["rv2_minus_rv3_bary"]["adopted"], x["rv3_bary"]["value"], x["rv3_bary"]["sem"], x["rv3_bary"]["adopted"]))
# ---- LaTeX table of the velocities
with open(HERE + "/rv_table.tex", "w") as fo:
    fo.write("% produced by s28_results.py\n\\begin{tabular}{lccc}\n\\hline\nUT date & BJD$_{\\rm TDB}$ (mid) & Phase & RV (km\\,s$^{-1}$) \\\\\n\\hline\n")
    for x_ in e_:
        fo.write("%s & %.5f & %.4f & $%.2f \\pm %.2f$ \\\\\n" % (x_["date_obs"][:10], x_["bjd_tdb_mid"], x_["phase_tess"], x_["rv_bary"], np.hypot(x_["err_stat"], orb["inputs"]["jitter"])))
    fo.write("\\hline\n\\end{tabular}\n% errors: statistical (segment scatter, telluric zero point) plus 0.05 km/s jitter allowance; common zero-point systematic 0.2 km/s not included\n")
R["instrumental_profile"] = dict(lamp_fibre_fwhm_kms_p25={k: {r: v["fwhm_p25"] for r, v in lamp[k]["by_range"].items()} for k in ("epoch1", "epoch2", "epoch3")},
    object_fibre_over_lamp=vs["lsf_scale_indicators"], O2B_R_object_fibre=[tz[f"O2 B|e{i}"]["R"] for i in (1, 2, 3)], sky_lines=sky["lines"], source="s18_lsf_lamp.py, s21a_lsf_skylines.py, s15_telluric_zero.py")
B, A, C, D, O = orb["B_feros_gaia_dt0"], orb["A_feros_only_dt0"], orb["C_feros_gaia_dtfree"], orb["D_feros_only_dtfree"], orb["O_opposite"]
rng = np.random.default_rng(1); N = 200000
K = rng.normal(B["K1"], B["K1_err"], N); h = rng.normal(B["esinw"], B["esinw_err"], N); e2 = h**2 + orb["inputs"]["ecosw"]**2
a1sini = K*P_TESS*86400*np.sqrt(1 - e2)/(2*np.pi*1.495978707e8); fm = 1.0361e-7*K**3*P_TESS*(1 - e2)**1.5
M1 = rng.normal(0.94, 0.07, N); inc = np.radians(rng.normal(91.54, 0.72, N)); M2 = np.full(N, 0.6)
for _ in range(60): M2 = (fm*(M1 + M2)**2)**(1/3)/np.sin(inc)
M1f = np.full(N, 0.94); M2f = np.full(N, 0.6)
for _ in range(60): M2f = (fm*(M1f + M2f)**2)**(1/3)/np.sin(inc)
R["orbit"] = dict(model="Keplerian; P fixed to the TESS value; e cos(omega) = +0.0005 +- 0.0003 (TESS occultation timing); e sin(omega) free with the Gaia prior; (gamma, K1) marginalised analytically",
    adopted=dict(fit="FEROS + Gaia DR3 prior, conjunction (companion in front) fixed to the TESS mid-pulse time", K1=B["K1"], K1_err=B["K1_err"], gamma=B["gamma"], gamma_err_stat=B["gamma_err"], gamma_err_zero_point=rvf["sys_abs_adopted"],
                 esinw=B["esinw"], esinw_err=B["esinw_err"], ecosw_fixed=orb["inputs"]["ecosw"], e_upper_95=float(np.percentile(np.sqrt(e2), 95)), residuals_kms=B["resid"]),
    feros_only_tess_phase=dict(K1=A["K1"], K1_err=A["K1_err"], gamma=A["gamma"], gamma_err=A["gamma_err"], esinw=A["esinw"], esinw_err=A["esinw_err"]),
    feros_only_flat_esinw=dict(K1=orb["E_feros_only_dt0_hflat"]["K1"], K1_err=orb["E_feros_only_dt0_hflat"]["K1_err"], esinw=orb["E_feros_only_dt0_hflat"]["esinw"], esinw_err=orb["E_feros_only_dt0_hflat"]["esinw_err"], note="3 data, 3 parameters: exact solution"),
    conjunction_vs_tess=dict(definition="time of conjunction with the companion in front from the velocities minus the TESS mid-pulse ephemeris", feros_gaia_prior_d=C["dt"], err_d=C["dt_err"], hours=C["dt_hours"], err_hours=C["dt_err_hours"],
                             feros_only_d=D["dt"], feros_only_err_d=D["dt_err"], K1_with_dt_free=C["K1"], K1_err_with_dt_free=C["K1_err"], quantiles_d_0p13_2p3_16_50_84_97p7_99p87=C["dt_quantiles"],
                             tess_ephemeris_uncertainty_at_epochs_d=0.0103, in_phase_units=C["dt"]/P_TESS, err_phase=C["dt_err"]/P_TESS),
    opposite_orientation=dict(statement="companion behind the star at the pulses", chi2_3dof=orb["orientation"]["chi2_behind_3dof"], chi2_front_3dof=orb["orientation"]["chi2_front_3dof"], equivalent_sigma=orb["orientation"]["equivalent_sigma_behind"],
                              ln_bayes_factor=orb["orientation"]["ln_bayes_factor_front_vs_behind"], predicted_front=orb["orientation"]["pred_companion_in_front"], predicted_behind=orb["orientation"]["pred_companion_behind"], observed=orb["orientation"]["obs"],
                              K1_over_sigma_signed=orb["orientation"]["K_signed_over_sigma_feros_only"]),
    gaia_alone=dict(K1=orb["K1_gaia_alone"], gamma=orb["gamma_gaia_alone"], prior_mean_K_gamma_ecosw_esinw=orb["gaia_prior"]["mean"], prior_sd=orb["gaia_prior"]["sd"]),
    K1_improvement=dict(gaia_err=orb["K1_gaia_alone"]["err"], feros_err=A["K1_err"], combined_err=B["K1_err"], factor=orb["K1_gaia_alone"]["err"]/B["K1_err"], feros_minus_gaia=orb["K1_improvement"]["feros_only_minus_gaia"], nsig=orb["K1_improvement"]["nsig"],
                        dK1_d_esinw=orb["dK1_d_esinw"], answer="yes: with the conjunction tied to the TESS pulses the three velocities give K1 four times more precisely than Gaia DR3 and constrain e sin(omega) to +-0.005"),
    gamma_feros_minus_gaia=orb["gamma_feros_minus_gaia"],
    zero_point_caveat="FEROS velocities are on the scale of PHOENIX synthetic line positions (no correction for gravitational redshift, ~+0.66 km/s for this star, or convective blueshift, ~-0.3 km/s); Gaia DR3 RVS velocities are tied to their own templates and standards with a zero point good to ~0.2-0.3 km/s. The +0.35 km/s difference in gamma is within these systematics (0.19 km/s statistical, ~0.4 km/s including both zero points); gamma must not be combined across instruments without a free offset. K1 and the conjunction time do not depend on the zero point.",
    derived=dict(a1sini_AU=float(np.mean(a1sini)), a1sini_err=float(np.std(a1sini)), mass_function_Msun=float(np.mean(fm)), mass_function_err=float(np.std(fm)),
                 M2_for_M1_0p94pm0p07_i_91p54=dict(median=float(np.median(M2)), err=float(np.std(M2))), M2_for_M1_fixed_0p94=dict(median=float(np.median(M2f)), err=float(np.std(M2f))),
                 a0_over_a1_with_gaia_a0_AU_0p16455pm0p0020=dict(value=float(0.16455/np.mean(a1sini)*np.sin(np.radians(91.54))), err=float(np.hypot(0.0020/0.16455, np.std(a1sini)/np.mean(a1sini))*0.16455/np.mean(a1sini)))),
    source="s17_orbit.py")
G = dict(gspphot=dict(teff=5423, logg=4.44, mh=0.20), gspspec=dict(teff=5650, teff_lo=5634, teff_hi=5680, logg=4.64, mh=0.43, alphafe=-0.11), sed=dict(teff=5600, e_teff=120), rvs_template=dict(teff=5500, logg=4.5, feh=0.25), vbroad=dict(value=5.65, err=3.57))
ad = pf["adopted"]
R["stellar_parameters"] = dict(method="PHOENIX-ACES grid fit (Teff 5000-6200, log g 4.0-5.0, [M/H] -0.5..+1.0; spline interpolation) of the three-epoch rest-frame co-add in nine windows between 4990 and 6790 A, calibrated differentially on the Kurucz (2005) solar flux atlas degraded to the FEROS profile; pixels where PHOENIX misses the Sun by > 4 per cent masked",
    teff=ad["teff"], teff_err=ad["e_teff"], teff_err_internal=ad["e_teff_internal"], logg_spec=ad["logg"], logg_err=ad["e_logg"], logg_err_internal=ad["e_logg_internal"], logg_parallax=ad["logg_parallax"],
    mh=ad["mh"], mh_err=ad["e_mh"], mh_err_internal=ad["e_mh_internal"], calibrated_free_logg=pf["calibrated_joint_free"], calibrated_logg_fixed=pf["calibrated_joint_gfix"],
    raw_phoenix_scale_star=dict(teff=pf["star_fit_joint"]["teff"], logg=pf["star_fit_joint"]["logg"], mh=pf["star_fit_joint"]["mh"], redchi=pf["star_fit_joint"]["redchi"]),
    solar_fit=dict(teff=pf["sun_fit_joint"]["teff"], logg=pf["sun_fit_joint"]["logg"], mh=pf["sun_fit_joint"]["mh"], offsets=pf["solar_offsets_joint"]),
    window_scatter_calibrated=dict(sd=pf["per_window_calibrated_free"]["sd"], mean=pf["per_window_calibrated_free"]["mean"], n=9), coadd_snr_per_kms_bin=dict(blue_4400_4800=54, green_5000_5400=81, red_6000_6860=100),
    limits="model line-list mismatch (reduced chi2 ~5; 10-50 per cent of the pixels masked in the blue-green windows), extrapolation of the solar calibration to a cooler, metal-rich star on a grid with 0.5-dex steps in log g and [M/H], continuum placement; photon noise is negligible",
    comparison=G, comparison_text="Teff agrees with the SED value (5600 +- 120) and GSP-Spec (5650) within 1 sigma and is 130 K hotter than GSP-Phot (5423); [M/H] = +0.34 confirms the high GSP-Spec metallicity (+0.43) rather than GSP-Phot (+0.20); spectroscopic log g (4.65) is 1 sigma above the parallax-based 4.50 and equals GSP-Spec (4.64)",
    source="s19_coadd.py, s20_params.py, s26_params_final.py")
R["vsini"] = dict(value=vs["vsini_median"], plus=vs["vsini_p84"] - vs["vsini_median"], minus=vs["vsini_median"] - vs["vsini_p16"], upper_limit_95=vs["vsini_ul95"], upper_limit_99p7=vs["vsini_ul997"], hard_maximum=vs["max_possible"],
    priors=dict(lsf_scale=[vs["lsf_scale_indicators"]["mean"], vs["lsf_scale_indicators"]["adopted_sigma"]], zeta_RT=[vs["zeta_prior"]["mean"], vs["zeta_prior"]["sigma"]]), grid=vs["grid"],
    solar_validation=vs["sun_check"], v_eq_kms=vs["v_eq"], prob_vsini_ge_veq=dict(P14p8=vs["p_ge_veq_14p8"], P7p4=vs["p_ge_veq_7p4"]), sini_needed_for_7p4d_95=vs["sini_7p4"]["ul95"], i_max_deg_for_7p4d=vs["sini_7p4"]["i_max_deg_95"],
    prot_over_sini_lower_limit_95_d=vs["prot_over_sini_min_95_d"], gaia_vbroad=G["vbroad"],
    verdict="v sin i is not resolved: the lines are no broader than instrumental profile plus macroturbulence. 7.4 d (6.2 km/s equator-on) is excluded unless the spin axis is inclined by < 30 deg to the line of sight; 14.8 d (3.1 km/s) sits at the 95 per cent upper limit and is acceptable; the spectra cannot distinguish 14.8 d from any longer period.",
    limits="knowledge of the object-fibre instrumental profile (+-6 per cent) and of the macroturbulence (+-0.7 km/s)", source="s18_lsf_lamp.py, s21_vsini.py, s21a_lsf_skylines.py, s27_vsini_final.py")
R["lithium"] = dict(ew_mA=ln["Li"]["ew_fit_mA"], err_formal_mA=ln["Li"]["e_formal_mA"], err_empirical_mA=ln["Li"]["e_empirical_mA"], upper_limit_3sigma_mA=ln["Li"]["upper_limit_3sigma_mA"], detected=False,
    note="no absorption at 6707.81 A; the 6707.4 A feature is the Fe I + CN blend (present at similar strength in the scaled solar spectrum). The negative fitted EW reflects the imperfect blend model, hence the empirical error.",
    A_Li_upper_limit_approx=1.2, A_Li_note="rough estimate, not recomputed here", age_implication="well below the Hyades sequence (tens of mA at this Teff): older than ~1 Gyr, with the caveat that Li depletion is faster at [M/H] = +0.3",
    source="s23_lines.py")
R["s_process"] = dict(method="equivalent widths in fixed windows, observed / PHOENIX solar-scaled model at the fitted parameters, divided by the same ratio for the Sun (D); Fe II lines as reference of the same ionisation stage",
    D_mean=ln["summary_D"], Ba_Fe=ln["Ba_Fe"], Y_Fe=ln["Y_Fe"], slopes_assumed=ln["slopes_adopted"],
    Ba_lines={k: dict(ew_obs_mA=v["ew_obs_star"], ew_err_mA=v["e_ew_star"], ew_model_mA=v["ew_mod_star"], D=v["D"]) for k, v in ln["lines"].items() if v["species"] in ("BaII", "YII")},
    verdict="no barium or yttrium enhancement: Ba II and Y II lines have the strength expected for solar-scaled abundances at [M/H] = +0.34 to within 5 per cent in equivalent width; [Ba/Fe] = 0.0 +- 0.15, classical or mild barium-star enhancements (> +0.25 dex) are excluded. The quoted [X/Fe] rest on assumed curve-of-growth slopes (no spectrum synthesis was run): a rough statement only.",
    source="s23_lines.py")
R["activity"] = dict(CaHK=dict(usable=False, core_flux_K=[act["CaHK"]["core_flux_K_epoch_mean"], act["CaHK"]["core_flux_K_sem"]], core_flux_H=[act["CaHK"]["core_flux_H_epoch_mean"], act["CaHK"]["core_flux_H_sem"]],
                               per_epoch_K=act["CaHK"]["bands"]["K"]["per_epoch"], per_epoch_H=act["CaHK"]["bands"]["H"]["per_epoch"], photosphere_K_H=[act["CaHK"]["bands"]["K"]["model_photosphere"], act["CaHK"]["bands"]["H"]["model_photosphere"]],
                               verdict="not measurable: S/N ~9 per 0.05 A at 3950 A and < 1 in the cores, and the zero level of the blue orders is wrong by up to ~0.4 of the local pseudo-continuum (negative core fluxes; background over-subtraction / lamp contamination in OBJCAL mode). An earlier impression of emission was a selection artefact of discarding non-positive pixels."),
    Halpha=dict(index_1p6A_star=act["Halpha"]["star_coadd"][0], index_1p6A_sun_degraded=act["Halpha"]["sun_degraded"][0], index_0p6A_star=act["Halpha"]["star_coadd"][1], index_0p6A_sun=act["Halpha"]["sun_degraded"][1],
                core_min_star=act["Halpha"]["star_coadd"][2], core_min_sun=act["Halpha"]["sun_degraded"][2], phoenix_star_minus_sun_1p6A=act["Halpha"]["phoenix_star"][0] - act["Halpha"]["phoenix_sun"][0],
                observed_star_minus_sun_1p6A=act["Halpha"]["star_coadd"][0] - act["Halpha"]["sun_degraded"][0], per_epoch_0p6A=[x[1] for x in act["Halpha"]["per_epoch"]], telluric_depth_max=act["Halpha"]["telluric_depth_max_core"],
                definition=act["Halpha"]["definition"], verdict="H-alpha is a normal absorption line; its core is 0.04 of the continuum shallower than in the Sun observed at the same resolution, which is the difference expected from the lower Teff alone (PHOENIX: +0.05); no measurable chromospheric filling (< ~0.02 of the continuum) and no variation between epochs (0.6-A index constant to 0.002)"),
    source="s24_activity.py")
R["second_spectrum"] = dict(epochs=sl["epochs"], flux_ratio_upper_limit_3sigma=sl["flux_ratio_ul3_epochs12"], template=sl["template_secondary"],
    verdict="no second set of absorption lines: at the velocities a 0.6 Msun main-sequence companion would have at epochs 1 and 2 (43 and 56 km/s from the primary) the flux ratio is 0.002 +- 0.003 and -0.001 +- 0.003; a 5 per cent secondary injected into the data is recovered at 4.5 per cent. 3-sigma limit 1.2 per cent for lines like those of a 5000 K dwarf (a K7-M0 dwarf of 0.6 Msun would contribute ~5-8 per cent in V).",
    white_dwarf_features="none expected and none seen: a 7900 K, ~0.012 Rsun white dwarf contributes ~5e-4 of the optical flux; no broad Balmer wings in excess of the model, no emission lines (H-alpha, H-beta, He I) in any epoch", source="s25_second_lines.py")
R["figure"] = dict(files=[HERE + "/fig_rv_orbit.pdf", HERE + "/fig_rv_orbit.png"], data=HERE + "/data/fig_rv_orbit_data.json", source="s22_fig_rv.py")
R["not_done"] = ["H-alpha wing Teff (line sits within 20-30 A of the ends of orders 28 and 29; continuum not trustworthy)", "Ca II H&K activity index (zero level unusable)", "detailed abundance synthesis for Ba/Y (EW-ratio estimate only)", "Mt-Wilson-calibrated S index"]
json.dump(R, open(HERE + "/spec_results.json", "w"), indent=1, default=float)
print("written", HERE + "/spec_results.json", os.path.getsize(HERE + "/spec_results.json"), "bytes")
print("pipeline-wavelength errors:", json.dumps(R["wavelength_solution_problem"]["error_of_ADP_wavelengths_kms"]))
print("derived:", json.dumps(R["orbit"]["derived"]))
print("e upper 95:", R["orbit"]["adopted"]["e_upper_95"], " dt phase", R["orbit"]["conjunction_vs_tess"]["in_phase_units"], R["orbit"]["conjunction_vs_tess"]["err_phase"])
