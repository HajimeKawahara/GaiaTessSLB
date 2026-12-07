"""Collect every final number into lc_results.json (and two LaTeX tables).  Nothing is computed here that is not already in
the outputs of the other scripts, apart from combining statistical and systematic terms.
Inputs: joint_fit.json, systematics.json, timing.json, significance.json, epochs_table.csv, epoch_products.csv, epoch_quality.csv,
        diffimage.json, dilution.json, ld_prior.json, model_tests.json, ingress.json, s87_epoch.json, predictions.csv
"""
import sys, os, json, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
L = lambda fn: json.load(open(os.path.join(HERE, fn)))
JF, SY, TM, SG, DI, DIL, LD, MT, ING, S87 = (L("joint_fit.json"), L("systematics.json"), L("timing.json"), L("significance.json"), L("diffimage.json"),
                                             L("dilution.json"), L("ld_prior.json"), L("model_tests.json"), L("ingress.json"), L("s87_epoch.json"))
ET = pd.read_csv(os.path.join(HERE, "epochs_table.csv"))
EP = pd.read_csv(os.path.join(HERE, "epoch_products.csv"))
EQ = pd.read_csv(os.path.join(HERE, "epoch_quality.csv"))
PR = pd.read_csv(os.path.join(HERE, "predictions.csv"))
SV = pd.read_csv(os.path.join(HERE, "systematics_variants.csv"))
DIL_SYS = float(DIL["share_sys_adopted"])           # fractional uncertainty of the dilution correction (scene model vs CROWDSAP)
VF = L("verify_independent.json") if os.path.exists(os.path.join(HERE, "verify_independent.json")) else None
from slb_common import scale, ESINW_RV, ESINW_RV_SIG
SC = scale()
LTT = JF["a_free"]["ltt_min_fixed"]

UNITS = dict(T0="BTJD", T_ref="BTJD", P="d", K_ppm="ppm", peak_ppm="ppm", Tch_h="h", T14_ring_h="h", ingress_ring_min="min", b="", aR="", D_ppm="ppm",
             occ_offset_min="min", occ_offset_geo_min="min", ecosw="", esinw="", dur_ratio="", Tch_occ_h="h", T14_occ_h="h", ingress_occ_min="min",
             dens_1pq_solar="rho_sun", dens_1pq_gcc="g cm^-3", u1="", u2="", inc_deg="deg", b_occ="", e="")
METHOD = dict(
    T0="time of mid-pulse (observed, BJD_TDB) at n = 0; joint MCMC of 11 pulses + 6 occultations",
    T_ref="time of mid-pulse at the reference epoch n = 12 (near-zero covariance with P); joint MCMC",
    P="orbital period; joint MCMC",
    K_ppm="amplitude parameter (2 R_E^2 - R_WD^2)/R1^2, dilution corrected; joint MCMC (K = H/S(b))",
    peak_ppm="model pulse height at mid-pulse, dilution corrected; joint MCMC",
    Tch_h="pulse chord duration, limb to limb for the lens centre, 2 tau sqrt(1-b^2); joint MCMC",
    T14_ring_h="first to last contact of the Einstein ring with the limb (model-derived from Tch, b, K)",
    ingress_ring_min="time for the Einstein-ring diameter to cross the limb (model-derived; not resolved by the data)",
    b="impact parameter of the pulse chord; joint MCMC", aR="a/R1; joint MCMC",
    D_ppm="occultation depth F_WD/F_total in the TESS band, dilution corrected; joint MCMC",
    occ_offset_min=f"observed mid-occultation minus (mid-pulse + P/2), includes the +{LTT:.2f} min light-travel term; joint MCMC",
    occ_offset_geo_min=f"same after removing the light-travel delay 2a(M1-M2)/((M1+M2)c) = {LTT:.2f} min (M1 = 1.00, M2 = {SC['M2'][0]:.2f} Msun, a = {SC['a_AU'][0]:.4f} AU)",
    ecosw="e cos(omega) of the visible star from the occultation offset (exact Kepler relation); joint MCMC",
    esinw="e sin(omega) from the occultation/pulse chord ratio and impact parameters; joint MCMC",
    dur_ratio="occultation chord / pulse chord; joint MCMC",
    Tch_occ_h="occultation chord duration; joint MCMC", T14_occ_h="first to fourth contact of the white-dwarf disc (model-derived)",
    ingress_occ_min="white-dwarf disc limb crossing (model-derived, R_WD/R1 = 0.0139 assumed)",
    dens_1pq_solar="rho_1 (1 + M2/M1) = 3 pi (a/R1)^3 / (G P^2) in solar units; joint MCMC",
    u1="quadratic limb darkening (prior-dominated)", u2="quadratic limb darkening (prior-dominated)",
    inc_deg="orbital inclination from b, a/R1, e sin w", b_occ="impact parameter of the occultation chord", e="sqrt(ecosw^2 + esinw^2)")
DILUTED = ("K_ppm", "peak_ppm", "D_ppm")


def entry(cfg, key):
    s = JF[cfg]["summary"][key]
    sysd = SY["systematic_b"].get(key)
    out = dict(value=s["median"], stat_minus=s["minus"], stat_plus=s["plus"], p2_5=s["p2_5"], p97_5=s["p97_5"], p5=s["p5"], p95=s["p95"],
               unit=UNITS.get(key, ""), method=METHOD.get(key, ""), map=JF[cfg]["map_derived"].get(key))
    if sysd is not None:
        parts = dict(products=sysd["products"], baselines=sysd["baselines"], epochs_S27_S88=sysd["epochs"])
        tot2 = sysd["total"] ** 2
        if key in DILUTED:
            parts["dilution"] = DIL_SYS * abs(s["median"]); tot2 += parts["dilution"] ** 2
        out["sys"] = float(np.sqrt(tot2)); out["sys_parts"] = parts
        out["sys_method"] = ("quadrature sum of the rms shifts of the MAP value over alternative products, baseline treatments and "
                             "with/without the S27 and S88 pulses (configuration b_aRprior)" + (f"; plus {100*DIL_SYS:.1f} % dilution calibration" if key in DILUTED else ""))
        out["shift_if_S87_included"] = SY["groups"]["b:s87"][key]["max_abs"]
        out["shift_with_QLP"] = SY["groups"]["b:qlp"][key]["max_abs"]
        out["shift_white_noise_weights"] = SY["groups"]["b:noise"][key]["max_abs"]
        out["jackknife_sigma"] = SY["groups"]["b:leave_one_out"][key]["jackknife_sigma"]
    return out


keys = ["T0", "T_ref", "P", "K_ppm", "peak_ppm", "Tch_h", "T14_ring_h", "ingress_ring_min", "b", "aR", "D_ppm", "occ_offset_min", "occ_offset_geo_min", "ecosw",
        "esinw", "dur_ratio", "Tch_occ_h", "T14_occ_h", "ingress_occ_min", "b_occ", "dens_1pq_solar", "dens_1pq_gcc", "inc_deg", "u1", "u2", "e"]
fits = {}
for cfg in JF:
    f = {k: entry(cfg, k) for k in keys}
    c = JF[cfg]
    f["_convergence"] = dict(rhat_max_ensemble_means=max(c["rhat_ensemble_means"].values()), rhat_max_walkers=max(c["rhat_walkers"].values()),
                             autocorr_max_steps=max(c["autocorr_steps"].values()), n_eff_min=min(c["n_eff"].values()), acceptance=float(np.mean(c["acceptance"])),
                             n_ensembles=c["n_ensembles"], n_walkers=c["n_walkers"], n_steps=c["n_steps"], burn_in=c["burn_in"], n_samples=c["n_samples"])
    f["_ephemeris_covariance"] = dict(cov_T0_P=c["cov_T0_P"], corr_T0_P=c["corr_T0_P"], cov_Tref_P=c["cov_Tref_P"], corr_Tref_P=c["corr_Tref_P"],
                                      N_ref=c["N_ref"], epoch_of_zero_covariance=c["epoch_of_zero_covariance"], units="d^2 (BTJD, d)")
    f["_map"] = dict(parameters=c["map"], chi2_beta_scaled=c["map_chi2"], chi2_white=c["map_chi2_white"], n_data=c["n_data"], n_baseline_parameters=c["n_baseline_par"])
    f["_priors"] = c["description"]
    fits[cfg] = f

a, b = fits["a_free"], fits["b_aRprior"]
dd = fits.get("d_aR_rvk")


def _comb(e):
    """symmetric total error: mean statistical half-interval and systematic term in quadrature"""
    st = 0.5 * (e["stat_minus"] + e["stat_plus"])
    return float(np.hypot(st, e.get("sys", 0.0)))


verification = None
if VF is not None:
    va, vb, vc = VF["a_pulse_model"], VF["b_box_amplitude"], VF["c_occultation"]
    verification = dict(
        script="v01_independent_checks.py", file="verify_independent.json",
        a_pulse_model=dict(b=va["b"], K_ppm=va["K_ppm"], max_abs_diff_table_vs_brute_force_ppm=va["max_abs_diff_table_vs_brute_source_ppm"],
                           max_abs_diff_over_peak=va["max_abs_diff_table_vs_brute_source_over_peak"],
                           max_abs_diff_image_plane_vs_source_plane_ppm=va["max_abs_diff_image_vs_source_ppm"],
                           chord_integral_ratio=va["chord_integral_ratio_table_over_brute"],
                           method="pipeline table model vs (i) scipy adaptive quadrature of the point-lens magnification over the limb-darkened disc and "
                                  "(ii) Cartesian inverse ray shooting of the lens equation, at 8 positions along a b = 0.6 chord"),
        b_box_amplitude=dict(S33_box_ppm=[vb["S33"]["sap_over_crowdsap"]["box_ppm"], vb["S33"]["sap_over_crowdsap"]["err_empirical_ppm"]],
                             S36_box_ppm=[vb["S36"]["sap_over_crowdsap"]["box_ppm"], vb["S36"]["sap_over_crowdsap"]["err_empirical_ppm"]],
                             combined_peak_ppm=[vb["combined"]["peak_ppm"], vb["combined"]["peak_err_ppm"]], combined_K_ppm=[vb["combined"]["K_ppm"], vb["combined"]["K_err_ppm"]],
                             joint_peak_ppm=b["peak_ppm"]["value"], difference_peak_ppm=vb.get("difference_peak_ppm"), difference_sigma=vb.get("difference_peak_sigma"),
                             method="box + quadratic fit to TESS-SPOC SAP/CROWDSAP of S33 and S36 (files read directly); error = scatter of the same fit at "
                                    "event-free positions of the sector (red noise included); converted with the chord-mean limb-darkening profile"),
        c_occultation=dict(depth_ppm=[vc["depth_ppm"], vc["depth_err_ppm"]], depth_jackknife_err_ppm=vc["depth_jackknife_err_ppm"],
                           offset_min=[vc["offset_min"], vc["offset_err_parabola_min"]], offset_jackknife_err_min=vc["offset_jackknife_err_min"],
                           offset_chi2_grid_minimum_min=vc["offset_grid_min"], joint_depth_ppm=a["D_ppm"]["value"], joint_offset_min=a["occ_offset_min"]["value"],
                           method="own quadratic detrending of the 6 epochs, fold, box of fixed width (4.82 h) with free depth and centre; formal errors use the "
                                  "residual rms with an own red-noise factor (1.0-1.2, smaller than the pipeline's 1.16-1.49), so they are lower limits"))

changes = dict(
    note="provisional = values circulated before this run (quick fits and the unconverged chains of 14:42, kept in old_1442/)",
    aR_prior=dict(provisional=[99.56, 3.9], final=list(SC["aR"]), reason="R1 0.905+-0.03 -> 0.903+-0.014 Rsun, M1 0.94 -> 1.00+-0.04 Msun, M2 0.61 -> %.3f, a 0.419 -> %.4f AU" % (SC["M2"][0], SC["a_AU"][0])),
    light_travel_term_min=dict(provisional=1.48, final=LTT),
    rwd_over_r1=dict(provisional=0.0125 / 0.905, final=JF["a_free"]["rwd_over_r1_fixed"]),
    sampler=dict(provisional="K sampled, 7000 steps, R-hat up to 1.16", final="pulse height H sampled (uniform prior in K kept by the Jacobian), 16000 steps, see _convergence"),
    ephemeris=dict(provisional="BTJD 1488.763 + n x 79.6028", final=[a["T0"]["value"], a["P"]["value"]], shift_T0_min=(a["T0"]["value"] - 1488.763) * 1440,
                   shift_P_s=(a["P"]["value"] - 79.6028) * 86400),
    K_ppm=dict(provisional="930-955", final_photometry_only=a["K_ppm"]["value"], final_with_aR_prior=b["K_ppm"]["value"]),
    chord_h=dict(provisional="4.8-5.0", final=a["Tch_h"]["value"]),
    occultation_depth_ppm=dict(provisional="450-550 (500 +- 50 used for the white-dwarf temperature)", final=a["D_ppm"]["value"], final_total_err=_comb(a["D_ppm"])),
    occultation_offset_min=dict(provisional="+30 to +43", final=a["occ_offset_min"]["value"], final_stat=[a["occ_offset_min"]["stat_minus"], a["occ_offset_min"]["stat_plus"]],
                                final_sys=a["occ_offset_min"].get("sys")),
    new_configuration="d_aR_rvk (a/R1 prior + FEROS e sin w = %.4f +- %.4f) added to the four of the provisional run" % (ESINW_RV, ESINW_RV_SIG))
sig_p, sig_o = SG["pulse_main"], SG["occ_main"]
res = dict(
    target=dict(tic=272090787, gaia_dr3="5213080743808714112", ra_deg=115.74719, dec_deg=-77.18865, name="CPD-76 472"),
    generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    time_system="BJD_TDB; BTJD = BJD_TDB - 2457000; times are observed mid-event times (not reduced to the binary barycentre)",
    sample=dict(pulse_epochs=[int(x) for x in ET[ET.kind == "pulse"].epoch], occultation_epochs_main=[float(x) for x in ET[(ET.kind == "occ") & (ET.sector != 87)].epoch],
                occultation_epoch_excluded=dict(epoch=27.5, sector=87, reason="every in-event cadence flagged by QLP; background 6.9x the sector median (scattered light)"),
                compromised_pulses=dict(S27="scattered-light hump under the pulse", S88="data end 6.7 h after mid-pulse, pointing excursions"),
                rules=["cadences with a non-zero SPOC quality word or flagged by QLP are removed from every product",
                       "fit window +-1 d, cut at data gaps > 0.1 d, 0.1 d of settling dropped after a gap or data start",
                       "baseline: polynomial per epoch, order 0-4 by BIC of the joint baseline + template fit",
                       "noise per epoch: residual rms x beta; beta = red-noise factor from event-free windows (per sector and pooled per product, averaged in quadrature)"]),
    primary_products={f"{r.kind}_{r.epoch}": r["product"] for _, r in EP[EP.primary.astype(bool)].iterrows()},
    dilution=dict(method="own apertures: Gaia DR3 scene model with fitted double-Gaussian PRF; SPOC SAP: CROWDSAP; PDCSAP: already corrected; QLP: see qlp notes",
                  validation_scene_minus_crowdsap=DIL.get("validation"), fractional_systematic=DIL_SYS,
                  per_sector={k: dict(own_ap3=v["own"]["ap3"], own_ap5=v["own"]["ap5"], own_ap7=v["own"]["ap7"], spoc_crowdsap=v.get("spoc_crowdsap"),
                                      s2min_crowdsap=v.get("s2min_crowdsap"), qlp_share=v.get("qlp_share_adopted"), qlp_aperture=v.get("qlp_bestap"))
                              for k, v in DIL.items() if isinstance(v, dict) and "own" in v}),
    limb_darkening_prior=dict(u1=LD["u1"], u2=LD["u2"], sigma_u1=LD["sigma_u1"], sigma_u2=LD["sigma_u2"], corr=LD["corr"], source=LD["source"], grid_point=LD["grid_point"]),
    model=dict(description="point lens with opaque disc crossing a limb-darkened star, exact source-plane integration tabulated; total occultation of a small disc; "
                           "common Keplerian geometry (P, T0, a/R1, b, e cos w, e sin w); light-travel term fixed",
               fixed=dict(light_travel_delay_min=JF["a_free"]["ltt_min_fixed"], rwd_over_r1=JF["a_free"]["rwd_over_r1_fixed"], rwd_over_rE=JF["a_free"]["w_fixed"]),
               tests=dict(source_vs_image_plane_max_diff_over_K=MT["source_vs_image_plane"]["max_abs_diff_over_K"],
                          closed_form_max_rel_err=float(max(abs(r["rel_err"]) for r in MT["closed_form"])),
                          table_vs_exact_max_shape_error=MT["table_vs_exact_max_abs_shape_error"],
                          simple_formula_peak_ratio=MT["simple_formula"]["peak_ratio"], simple_formula_integral_ratio=MT["simple_formula"]["integral_ratio"],
                          straight_chord_max_error_R1=MT["straight_chord_max_error_R1"], shape_change_w045=MT.get("shape_change_w0.45"), shape_change_w070=MT.get("shape_change_w0.7"))),
    fits=fits,
    adopted=dict(
        note="geometry-independent quantities are quoted from the photometry-only fit a_free; K, b, a/R1 are given for both a_free and b_aRprior. "
             "sys = systematic term (see sys_parts); statistical intervals are 68 % posterior intervals with red-noise-inflated errors.",
        ephemeris=dict(T0_btjd=a["T0"], T0_bjd_tdb=a["T0"]["value"] + 2457000.0, P_d=a["P"], T_ref_btjd=a["T_ref"], covariance=a["_ephemeris_covariance"],
                       independent_check_linear_fit_of_single_epoch_times=dict(T0=TM["pulse"]["T0"], T0_err=TM["pulse"]["T0_err"], P=TM["pulse"]["P"], P_err=TM["pulse"]["P_err"],
                                                                               chi2=TM["pulse"]["chi2"], dof=TM["pulse"]["dof"])),
        pulse=dict(peak_height_ppm=a["peak_ppm"], K_ppm_photometry_only=a["K_ppm"], K_ppm_with_aR_prior=b["K_ppm"], chord_duration_h=a["Tch_h"],
                   K_ppm_predicted_from_dynamics=dict(value=SC["K_pred_ppm"][0], err=SC["K_pred_ppm"][1], R_E_Rsun=SC["R_E_Rsun"],
                                                      measured_minus_predicted_ppm=b["K_ppm"]["value"] - SC["K_pred_ppm"][0],
                                                      nsigma=(b["K_ppm"]["value"] - SC["K_pred_ppm"][0]) / float(np.hypot(_comb(b["K_ppm"]), SC["K_pred_ppm"][1])),
                                                      method="K expected for M2 from the spectroscopic mass function and M1, a from Kepler III, R1 and R_WD = 0.01256 +- 0.00041 Rsun "
                                                             "(slb_common.system_scale); not used in any fit. Not fully independent of configuration b: both use R1 and a."),
                   T14_einstein_ring_h=b["T14_ring_h"], ingress_model_min=b["ingress_ring_min"],
                   ingress_empirical=dict(best_min=ING["ingress_best_min"], upper_95_min=ING["ingress_upper_95_min"], upper_dchi2_3p84_min=ING["ingress_dchi2_3p84_min"],
                                          dchi2_sharp_edge_vs_best=ING["dchi2_sharp_vs_best"], method=ING["note"])),
        occultation=dict(depth_ppm=a["D_ppm"], offset_from_phase_half_min=a["occ_offset_min"], offset_after_light_travel_min=a["occ_offset_geo_min"],
                         ecosw=a["ecosw"], chord_duration_h=a["Tch_occ_h"], duration_ratio=a["dur_ratio"], esinw_photometry_only=a["esinw"], esinw_with_aR_prior=b["esinw"]),
        geometry=dict(b_photometry_only=a["b"], aR_photometry_only=a["aR"], density_1pq_solar_photometry_only=a["dens_1pq_solar"],
                      b_with_aR_prior=b["b"], aR_prior=JF["b_aRprior"]["description"]["aR_prior"], inc_deg_with_aR_prior=b["inc_deg"],
                      aR_prior_inputs=SC, density_1pq_solar_with_aR_prior=b["dens_1pq_solar"],
                      b_with_aR_prior_and_rv_esinw=(dd["b"] if dd else None), inc_deg_with_aR_prior_and_rv_esinw=(dd["inc_deg"] if dd else None),
                      K_ppm_with_aR_prior_and_rv_esinw=(dd["K_ppm"] if dd else None), rv_esinw_prior=[ESINW_RV, ESINW_RV_SIG],
                      profile_dchi2_vs_b_photometry_only={k.replace("a_dlnp_b", "b="): float(SV[SV.name == "main"][k].iloc[0]) for k in SV.columns if k.startswith("a_dlnp_b")})),
    independent_verification=verification,
    changes_from_provisional=changes,
    caveats=["the occultation-offset likelihood is flat-bottomed (about 15-40 min): MAP values of alternative reductions scatter inside it, so the systematic "
             "term of the offset and of e cos w partly repeats the statistical width; with both terms e cos w differs from zero by about 2 sigma only",
             "K and b are degenerate along constant pulse height; without the a/R1 prior only the pulse height is measured, K is not",
             "e sin w from the photometry alone is unconstrained at the level that matters (sigma about 0.1); the duration ratio is consistent with 1",
             "the S27 and S88 pulses are compromised (scattered light; truncated data) and are kept in the main sample; results without them are in systematics"],
    significance=dict(pulse=sig_p, occultation=sig_o, pulse_without_S27_S88=SG.get("pulse_no_S27_S88"), occultation_with_S87=SG.get("occ_with_S87"),
                      method="fixed-shape template at the ephemeris time; null = same statistic at all event-free trial centres of the same sectors (other phases); "
                             "combined null from 10^6 random combinations of single-epoch null trials; injections of the MAP model at the same trial centres"),
    epochs=json.loads(ET.to_json(orient="records")),
    epoch_quality=json.loads(EQ.to_json(orient="records")),
    timing=TM,
    difference_image_occultation=DI,
    sector87_occultation=S87,
    systematics=dict(groups=SY["groups"], total_b=SY["systematic_b"], variants_file="systematics_variants.csv"),
    predictions=json.loads(PR.to_json(orient="records")),
    files=dict(figures=["fig_pulse_gallery.pdf", "fig_pulse_gallery.png", "fig_folded.pdf", "fig_folded.png", "fig_occ_omc.pdf", "fig_occ_omc.png"],
               tables=["epochs_table.csv", "predictions.csv", "folded_pulse_binned.csv", "folded_occultation_binned.csv", "detrended_points.csv", "epoch_products.csv",
                       "systematics_variants.csv", "tab_epochs.tex", "tab_parameters.tex"],
               chains=[f"chains_{c}.fits" for c in JF]))
json.dump(res, open(os.path.join(HERE, "lc_results.json"), "w"), indent=1)


# ---------------------------------------------------------------- LaTeX tables
def fmt(e, nd, scale=1.0, sys=True):
    s = f"${e['value']*scale:.{nd}f}_{{-{e['stat_minus']*scale:.{nd}f}}}^{{+{e['stat_plus']*scale:.{nd}f}}}"
    if sys and "sys" in e:
        s += f"\\pm{e['sys']*scale:.{nd}f}"
    return s + "$"


rows = [("Mid-pulse time $T_0$ (BJD$_{\\rm TDB}-2457000$)", fmt(a["T0"], 4), fmt(b["T0"], 4)),
        ("Period $P$ (d)", fmt(a["P"], 5), fmt(b["P"], 5)),
        ("Pulse height (ppm)", fmt(a["peak_ppm"], 0), fmt(b["peak_ppm"], 0)),
        ("$K=(2R_{\\rm E}^2-R_{\\rm WD}^2)/R_1^2$ (ppm)", fmt(a["K_ppm"], 0), fmt(b["K_ppm"], 0)),
        ("Pulse chord duration (h)", fmt(a["Tch_h"], 2), fmt(b["Tch_h"], 2)),
        ("Impact parameter $b$", fmt(a["b"], 2, sys=False), fmt(b["b"], 2)),
        ("$a/R_1$", fmt(a["aR"], 0, sys=False), fmt(b["aR"], 1, sys=False) + " (prior)"),
        ("Occultation depth (ppm)", fmt(a["D_ppm"], 0), fmt(b["D_ppm"], 0)),
        ("Occultation offset from phase 0.5 (min)", fmt(a["occ_offset_min"], 1), fmt(b["occ_offset_min"], 1)),
        ("$e\\cos\\omega$ ($10^{-4}$)", fmt(a["ecosw"], 2, 1e4), fmt(b["ecosw"], 2, 1e4)),
        ("$e\\sin\\omega$", fmt(a["esinw"], 2, sys=False), fmt(b["esinw"], 2, sys=False)),
        ("Occultation/pulse chord ratio", fmt(a["dur_ratio"], 2), fmt(b["dur_ratio"], 2)),
        ("$u_1$, $u_2$ (prior-dominated)", fmt(a["u1"], 2, sys=False) + ", " + fmt(a["u2"], 2, sys=False), fmt(b["u1"], 2, sys=False) + ", " + fmt(b["u2"], 2, sys=False))]
with open(os.path.join(HERE, "tab_parameters.tex"), "w") as fh:
    fh.write("% generated by s15_results.py; value_{-stat}^{+stat} \\pm sys\n\\begin{tabular}{lcc}\n\\hline\nParameter & Photometry only & With $a/R_1$ prior \\\\\n\\hline\n")
    for r in rows:
        fh.write(" & ".join(r) + " \\\\\n")
    fh.write("\\hline\n\\end{tabular}\n")
with open(os.path.join(HERE, "tab_epochs.tex"), "w") as fh:
    fh.write("% generated by s15_results.py\n\\begin{tabular}{lrrccclrrr}\n\\hline\nEvent & $n$ & Sector & Cam & CCD & Cadence (s) & Product & Mid-time (BJD$_{\\rm TDB}-2457000$) & Amplitude (ppm) & Duration (h) \\\\\n\\hline\n")
    for r in ET.itertuples():
        tm = f"${r.tmid_btjd:.4f}\\pm{r.tmid_err_d:.4f}$" if not r.time_scan_at_edge else "\\dots"
        flag = "$^a$" if (r.kind == "occ" and r.sector == 87) else ("$^b$" if (r.kind == "pulse" and r.sector in (27, 88)) else "")
        fh.write(f"{'Pulse' if r.kind == 'pulse' else 'Occultation'}{flag} & {r.epoch:g} & {r.sector} & {r.camera} & {r.ccd} & {r.cadence_s} & {r.product} & {tm} & "
                 f"${r.amp_ppm:.0f}\\pm{r.amp_err_ppm:.0f}$ & ${r.duration_h:.2f}\\pm{r.duration_err_h:.2f}$ \\\\\n")
    fh.write("\\hline\n\\end{tabular}\n% a: excluded from the fit (scattered light; all cadences flagged by QLP). b: compromised epoch (see text).\n")

# ---------------------------------------------------------------- console summary
def show(name, e, nd=2, scale=1.0):
    sy = f" +- {e['sys']*scale:.{nd}f} (sys)" if "sys" in e else ""
    print(f"  {name:44s} {e['value']*scale:.{nd}f} -{e['stat_minus']*scale:.{nd}f} +{e['stat_plus']*scale:.{nd}f} (stat){sy}")


for cfg, f in (("a_free (photometry only)", a), ("b_aRprior", b)):
    print(f"\n=== {cfg}: R-hat max {f['_convergence']['rhat_max_ensemble_means']:.3f}, N_eff min {f['_convergence']['n_eff_min']:.0f}")
    show("T0 (BTJD)", f["T0"], 5); show("P (d)", f["P"], 6); show("peak height (ppm)", f["peak_ppm"], 0); show("K (ppm)", f["K_ppm"], 0)
    show("pulse chord (h)", f["Tch_h"], 3); show("b", f["b"], 3); show("a/R1", f["aR"], 1); show("occultation depth (ppm)", f["D_ppm"], 0)
    show("occultation offset (min)", f["occ_offset_min"], 1); show("offset minus light travel (min)", f["occ_offset_geo_min"], 1)
    show("e cos w (1e-4)", f["ecosw"], 2, 1e4); show("e sin w", f["esinw"], 3); show("duration ratio", f["dur_ratio"], 3); show("rho1(1+q) (solar)", f["dens_1pq_solar"], 2)
print(f"\ncorr(T0,P) = {a['_ephemeris_covariance']['corr_T0_P']:.3f}; cov(T0,P) = {a['_ephemeris_covariance']['cov_T0_P']}")
print(f"significance: pulse {sig_p['significance_sigma_empirical']:.1f} sigma (empirical), occultation {sig_o['significance_sigma_empirical']:.1f} sigma")
print("lc_results.json written")
