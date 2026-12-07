"""Compile the machine-readable summary of the validation (all numbers are read from the outputs of v01-v12 in out/).
Output: validation_results.json (in this folder).     Run with python -I."""
import sys, os, json, csv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import frames as F
O = F.OUT
J = lambda n: json.load(open(os.path.join(O, n)))
st, bn, ar, ad, tl, fo, rg, wk = J("standards.json"), J("binaries.json"), J("archive_solution.json"), J("adp_velocities.json"), J("telluric_local_drift.json"), J("final_orbit.json"), J("regression.json"), J("weak_lamp.json")
spec = json.load(open(F.SPEC + "/spec_results.json"))
R = {}
# ---------------- data
dl = list(csv.reader(open(os.path.join(F.DATA, "download_log.csv"))))
R["data"] = dict(source="ESO archive, anonymous TAP (dbo.raw, ivoa.ObsCore) and datalink; Phase-3 FEROS spectra and ANCILLARY.FEROSTAR archives (FEROS-DRS intermediate products)",
                 n_files=len(dl), total_download_MB=float(sum(int(r[3]) for r in dl)/1e6), n_frames=len(set(r[0] for r in dl)),
                 science_frames_per_night={"night1_2023-12-12": 12, "night2_2024-01-28": 18, "night3_2024-03-30": 22},
                 standards_on_target_nights={"night1": "tau Cet (HD 10700), 4 x 30 s, calibration programme 60.A-9700(A), OBJCAL", "night2": "none", "night3": "HD 72673, 2 x 300 s, OBJCAL"},
                 literature_kms=st["literature"], frames={})
for lab in list(F.FRAMES) + list(F.EXTRA):
    fn = os.path.join(O, f"measure_{lab}.json")
    if not os.path.exists(fn): continue
    m = json.load(open(fn)); d = m["drift"] or {}
    R["data"]["frames"][lab] = dict(adp=(dict(F.FRAMES, **F.EXTRA))[lab][0], star=m["star"], date_obs=m["info"]["date_obs"], exptime_s=m["info"]["exptime"], airmass=m["info"]["airmass"], snr_header=m["info"]["snr_header"],
                                    wlc_nlines=m["info"]["wlc_nlines"], wlc_rms_A=m["info"]["wlc_rms_A"], lamp_drift_median_px=d.get("median_px", d.get("adopted_centre_px")), lamp_drift_model_resid_sd_px=d.get("sd_px"),
                                    weak_lamp=lab in F.WEAK_GROUP, drift_taken_from=F.DRIFT_FROM.get(lab), rv_bary_recal=m["templates"]["t5600p00"]["rv_bary"], bc_astropy=m["info"]["bc"], bc_header=m["info"]["bc_header"])
R["regression_test_of_generic_module"] = rg
# ---------------- (c) archive solutions
c = {"nightly_solution_quality": {}, "same_solution_as_target_that_night": {}, "archive_spectrum_minus_recal_kms": {}}
for lab, v in ar.items():
    c["nightly_solution_quality"].setdefault(v["date_obs"][:10], dict(wlc_nlines=v["wlc_nlines"], wlc_rms_A=v["wlc_rms_A"], frames=[]))["frames"].append(lab)
    if "archive_minus_target_archive_same_night_kms" in v and not lab.startswith("target"):
        c["same_solution_as_target_that_night"][lab] = dict(night=v["night"], median_kms=v["archive_minus_target_archive_same_night_kms"]["median"], mad_sigma_kms=v["archive_minus_target_archive_same_night_kms"]["mad_sigma"])
for lab, v in ad.items():
    c["archive_spectrum_minus_recal_kms"][lab] = {k: dict(median=g["median_minus_recal"], min=g["min"], max=g["max"], n_chunks=g["n"], n_possible=g["n_possible"]) for k, g in v["regions"].items()}
def reg(lab, r): return ad[lab]["regions"][r]["median_minus_recal"]
c["night1_red_5700_6860_median"] = {s: float(np.mean([reg(l, "5700_6860") for l in ls])) for s, ls in (("target", ["target_e1"]), ("tauCet", ["tauCet_a", "tauCet_b", "tauCet_c", "tauCet_d"]), ("wd569", ["wd569_n1"]), ("wd661", ["wd661_n1"]))}
c["night1_bluegreen_4300_5700_median"] = {s: float(np.mean([reg(l, "4300_5700") for l in ls])) for s, ls in (("target", ["target_e1"]), ("tauCet", ["tauCet_a", "tauCet_b", "tauCet_c", "tauCet_d"]), ("wd569", ["wd569_n1"]), ("wd661", ["wd661_n1"]))}
c["night2_red_5700_6860_median"] = {s: reg(l, "5700_6860") for s, l in (("target", "target_e2"), ("wd569", "wd569_n2"), ("wd661", "wd661_n2"))}
c["night2_bluegreen_4300_5700_median"] = {s: reg(l, "4300_5700") for s, l in (("target", "target_e2"), ("wd569", "wd569_n2"), ("wd661", "wd661_n2"))}
c["night3_all_4300_6860_median"] = {s: float(np.mean([reg(l, "4300_6860") for l in ls])) for s, ls in (("target", ["target_e3"]), ("hd72673", ["hd72673_a", "hd72673_b"]), ("wd569", ["wd569_n3"]), ("wd661", ["wd661_n3"]))}
c["this_minus_quicklook_target"] = spec["radial_velocities"]["quicklook_comparison"]["this_minus_quicklook"]
c["verdict"] = "the archive solutions of 2023-12-12 and 2024-01-28 are the same faulty nightly solutions for every star observed on those nights; the standard tau Cet shows the same archive-scale error as the target"
R["c_archive_solutions"] = c
# ---------------- (d) archive-scale versus re-calibrated velocities
lit = st["literature"]["soubiran2018"]; d = {}
tau_red = float(np.mean([ad[l]["regions"]["5700_6860"]["median_rv"] for l in ("tauCet_a", "tauCet_b", "tauCet_c", "tauCet_d")])); tau_blue = float(np.mean([ad[l]["regions"]["4300_5700"]["median_rv"] for l in ("tauCet_a", "tauCet_b", "tauCet_c", "tauCet_d")]))
tau_rec = float(np.mean([ad[l]["rv_recal_bary"] for l in ("tauCet_a", "tauCet_b", "tauCet_c", "tauCet_d")]))
hd_all = float(np.mean([ad[l]["regions"]["4300_6860"]["median_rv"] for l in ("hd72673_a", "hd72673_b")])); hd_rec = float(np.mean([ad[l]["rv_recal_bary"] for l in ("hd72673_a", "hd72673_b")]))
d["tauCet_night1"] = dict(catalogue=lit["tauCet"], recal=tau_rec, Z_recal=tau_rec - lit["tauCet"], archive_red=tau_red, Z_archive_red=tau_red - lit["tauCet"], archive_bluegreen=tau_blue, Z_archive_bluegreen=tau_blue - lit["tauCet"])
d["hd72673_night3"] = dict(catalogue=lit["hd72673"], recal=hd_rec, Z_recal=hd_rec - lit["hd72673"], archive_all=hd_all, Z_archive_all=hd_all - lit["hd72673"])
d["per_frame"] = {lab: dict(recal=v["rv_recal_bary"], archive_red_5700_6860=v["regions"].get("5700_6860", {}).get("median_rv"), archive_bluegreen_4300_5700=v["regions"].get("4300_5700", {}).get("median_rv")) for lab, v in ad.items()}
R["d_archive_vs_recalibrated"] = d
# ---------------- (a), (b) standards
S = st["results"]["t5600p00"]; S2 = st["results"]["t5300m05"]
R["standards"] = dict(per_night=[dict(date=r["date"], mjd_night=r["mjd_night"], star=r["star"], weak_lamp=r["weak_lamp"], n_frames=len(r["frames"]), Z_t5600=r["t5600p00"]["Z"], Z_t5300m05=r["t5300m05"]["Z"],
                                      rv_bary_t5600=r["t5600p00"]["Z"] + lit[r["star"]], telluric_all_bands_rel_hd72673_night3=r["tell_all"], telluric_O2B=r["tell_O2B"], lamp_drift_px=r["drift_median_px"]) for r in st["nights"]],
                      within_night1_tauCet=st["results"]["within_night_1_tauCet"],
                      template_5600_target=dict(tauCet_sd=S["scatter_none"]["tauCet"]["sd"], hd72673_sd=S["scatter_none"]["hd72673"]["sd"], n_nights_each=4, pooled_rms_about_star_means=S["scatter_none"]["pooled_rms_about_star_means"],
                                                max_abs_dev=S["scatter_none"]["max_abs_dev"], tie_dZ_tau_minus_hd=S["dZ_tie"], tie_pairs=S["same_night_pairs"], tie_err_from_drift=S["dZ_tie_err_from_drift"],
                                                rms_rel_reference_night=S["scatter_none"]["eps_rms"], eps_rel_reference_night=S["scatter_none"]["eps_rel_night3"],
                                                night1_minus_night3=S["scatter_none"]["night1_minus_night3"], night1_minus_night3_alternative_ties=S["scatter_none"]["night1_minus_night3_alternatives"],
                                                night1_minus_other_tauCet_nights=S["scatter_none"]["night1_minus_other_tauCet_nights"], night3_minus_other_hd72673_nights=S["scatter_none"]["night3_minus_other_hd72673_nights"],
                                                with_all_band_telluric_correction=dict(pooled_rms_about_star_means=S["scatter_tell_all"]["pooled_rms_about_star_means"], rms_rel_reference_night=S["scatter_tell_all"]["eps_rms"], night1_minus_night3=S["scatter_tell_all"]["night1_minus_night3"]),
                                                with_O2B_telluric_correction=dict(pooled_rms_about_star_means=S["scatter_tell_O2B"]["pooled_rms_about_star_means"], rms_rel_reference_night=S["scatter_tell_O2B"]["eps_rms"], night1_minus_night3=S["scatter_tell_O2B"]["night1_minus_night3"]),
                                                corr_stellar_zero_point_vs_telluric=dict(all_bands=S["corr_Z_vs_tell_all"], O2B=S["corr_Z_vs_tell_O2B"])),
                      template_5300_m05=dict(pooled_rms_about_star_means=S2["scatter_none"]["pooled_rms_about_star_means"], rms_rel_reference_night=S2["scatter_none"]["eps_rms"], night1_minus_night3=S2["scatter_none"]["night1_minus_night3"], tie=S2["dZ_tie"]),
                      zero_point_of_template_scale=dict(tauCet_mean_Z=S["scatter_none"]["tauCet"]["mean"], hd72673_mean_Z=S["scatter_none"]["hd72673"]["mean"],
                                                        note="measured minus catalogue (Soubiran et al. 2018); the PHOENIX-template velocities are higher than the catalogue scale by this amount"),
                      weak_lamp_nights=dict(nights=[60326, 60328], lamp_scale=[wk["weak_frames"][k]["lamp_scale"] for k in wk["weak_frames"]], strong_line_bias_px=wk["bias_px"],
                                            note="calibration-lamp flux 12-36 times lower than normal: the target procedure fails; drift from strong lines only, one drift per night; used only for the same-night difference between the standards"))
# ---------------- binaries, tellurics, sky lines, Gaia
R["three_night_binaries"] = {s: dict(rv_bary=[e["rv_bary"] for e in bn[s]["t5600p00"]["epochs"]], e_rel=[e["e_rel"] for e in bn[s]["t5600p00"]["epochs"]], rv3_sem=bn[s]["t5600p00"]["rv3_sem"],
                                     blue_minus_red_of_differences=[e["blue_minus_red"] for e in bn[s]["t5600p00"]["epochs"][:2]], gaia=bn[s]["gaia"]) for s in ("wd569", "wd661")}
R["three_night_binaries"]["target_gaia_prediction_same_test"] = bn["target"]["gaia"]
R["three_night_binaries"]["note"] = "Gaia DR3 AstroSpectroSB1 orbits propagated over 13-37 cycles predict the velocity differences only to 1-5 km/s; no test at the 0.1 km/s level"
fr = tl["frames"]
faint_b = {n: float(np.mean([fr[l]["O2B_smooth"]["v_t"] for l in ls])) for n, ls in ((1, ["target_e1", "wd569_n1", "wd661_n1"]), (2, ["target_e2", "wd569_n2", "wd661_n2"]), (3, ["target_e3", "wd569_n3", "wd661_n3"]))}
bright_b = {1: float(np.mean([fr[l]["O2B_smooth"]["v_t"] for l in ("tauCet_a", "tauCet_b", "tauCet_c", "tauCet_d")])), 3: float(np.mean([fr[l]["O2B_smooth"]["v_t"] for l in ("hd72673_a", "hd72673_b")]))}
R["telluric"] = dict(faint_star_offsets_rel_own_night3={s: {k: dict(all_bands=v["wmean"], err=v["err"], O2=v["O2_wmean"], O2_err=v["O2_err"]) for k, v in bn[s]["telluric_rel_night3"].items()} for s in ("target", "wd569", "wd661")},
                     night_level_from_three_faint_stars=bn["telluric_night_offsets_faint_stars"],
                     bright_standard_night1_minus_night3=dict(all_bands=[r["tell_all"] for r in st["nights"] if r["mjd_night"] == 60289][0], all_bands_err=[r["tell_all_err"] for r in st["nights"] if r["mjd_night"] == 60289][0], O2B=[r["tell_O2B"] for r in st["nights"] if r["mjd_night"] == 60289][0]),
                     faint_minus_bright_O2B_same_night={"night1": faint_b[1] - bright_b[1], "night3": faint_b[3] - bright_b[3]}, O2B_absolute_faint=faint_b, O2B_absolute_bright=bright_b,
                     lamp_drift_model_residuals_px=tl["results"]["lamp_residual_summary_px"], O2B_with_local_order30_drift=dict(faint_night1=tl["results"]["faint_night1"], faint_night2=tl["results"]["faint_night2"], bright_rms_rel_night3=tl["results"]["bright_rms_rel_night3"]),
                     conclusion="telluric lines of nights 1 and 2 are redshifted by 0.07-0.14 km/s relative to night 3 in every star (faint and bright); the standards' stellar lines confirm an offset of the same sign only partly (night 1 - night 3 between -0.04 and +0.07 km/s depending on the tie); an all-band telluric correction does not reduce the night-to-night scatter of the standards")
R["sky_lines"] = dict(OI5577_order22_unblended=bn["skyline_5577_o22_unblended"], night1_minus_night3=bn.get("skyline_5577_night1_minus_night3"), night2_minus_night3=bn.get("skyline_5577_night2_minus_night3"),
                      target_own_night2_minus_night3=dict(diff=bn["skylines"]["target_e2|5577|o22"]["v"] - bn["skylines"]["target_e3|5577|o22"]["v"], err=float(np.hypot(bn["skylines"]["target_e2|5577|o22"]["e_v"], bn["skylines"]["target_e3|5577|o22"]["e_v"]))),
                      target_night1_blended=dict(v=bn["skylines"]["target_e1|5577|o22"]["v"], template_depth_at_line=bn["skylines"]["target_e1|5577|o22"]["template_depth_at_line"], note="sky line sits in the core of the stellar Fe I 5576.09 line at this epoch's velocity; not usable"),
                      note="the three night-2 frames disagree (chi2 8.7 for 2 dof); errors should be inflated by 2.1; low weight")
# ---------------- final
A = fo["variants"]
R["final"] = dict(sigma_cal_adopted_kms=0.05, sigma_cal_basis=dict(standards_rms_per_night_about_star_means=S["scatter_none"]["pooled_rms_about_star_means"], standards_rms_relative_to_reference_night=S["scatter_none"]["eps_rms"],
                                                               same_with_all_band_telluric_correction=S["scatter_tell_all"]["eps_rms"], max_single_night_deviation_rel_reference=float(max(abs(v) for v in S["scatter_none"]["eps_rel_night3"].values())),
                                                               n_standard_nights=8, telluric_treatment_half_spread_K1=fo["adopted"]["treatment_half_spread"]["K1"], telluric_treatment_half_spread_esinw=fo["adopted"]["treatment_half_spread"]["esinw"]),
                  adopted=fo["adopted"], baseline_paper=A["A0_paper_baseline"], variants={k: {q: v[q] for q in ("K1", "K1_err", "esinw", "esinw_err", "e_upper_95", "fm", "fm_err", "M2", "M2_err", "a1sini_au", "a1sini_err", "rv", "sigma_rel")} for k, v in A.items()},
                  treatment_spread=fo["treatment_spread"], sensitivity_per_kms=fo["sensitivity_per_kms"], orientation=fo["orientation"], conjunction_time_vs_tess=fo["conjunction_time_vs_tess"],
                  gamma_on_catalogue_scale=dict(gamma_template_scale=A["A_scal0.05_all3"]["gamma"], minus_Z_tauCet=A["A_scal0.05_all3"]["gamma"] - S["scatter_none"]["tauCet"]["mean"], minus_Z_hd72673=A["A_scal0.05_all3"]["gamma"] - S["scatter_none"]["hd72673"]["mean"],
                                                gaia_gamma=spec["orbit"]["gaia_alone"]["gamma"], caveat="telluric lines in the faint-star spectra are 0.24-0.30 km/s redward of those in bright-star spectra of the same night; if this flux-dependent offset also applies to stellar lines gamma is lower by that amount; common to the three epochs, no effect on K1"))
json.dump(R, open(os.path.join(F.HERE, "validation_results.json"), "w"), indent=1)
f = R["final"]["adopted"]; s = R["standards"]["template_5600_target"]
print("downloads: %d files, %.0f MB, %d frames" % (R["data"]["n_files"], R["data"]["total_download_MB"], R["data"]["n_frames"]))
print("night 1 archive spectrum minus recal, red:", {k: round(v, 2) for k, v in c["night1_red_5700_6860_median"].items()}, " blue-green:", {k: round(v, 1) for k, v in c["night1_bluegreen_4300_5700_median"].items()})
print("night 2 archive spectrum minus recal, red:", {k: round(v, 2) for k, v in c["night2_red_5700_6860_median"].items()}, " blue-green:", {k: round(v, 1) for k, v in c["night2_bluegreen_4300_5700_median"].items()})
print("night 3 archive minus recal (4300-6860):", {k: round(v, 2) for k, v in c["night3_all_4300_6860_median"].items()}, "| target this-minus-quicklook:", np.round(c["this_minus_quicklook_target"], 2))
print("tau Cet night 1:", {k: round(v, 3) for k, v in d["tauCet_night1"].items()}); print("HD 72673 night 3:", {k: round(v, 3) for k, v in d["hd72673_night3"].items()})
print("standards: tau sd %.3f, HD sd %.3f, pooled %.3f, rms rel. ref night %.3f (max %.3f); tie %.3f +- %.3f; n1-n3 %+.3f; alternatives %s" % (s["tauCet_sd"], s["hd72673_sd"], s["pooled_rms_about_star_means"], s["rms_rel_reference_night"], R["final"]["sigma_cal_basis"]["max_single_night_deviation_rel_reference"], s["tie_dZ_tau_minus_hd"], s["tie_err_from_drift"], s["night1_minus_night3"], {k: round(v, 3) for k, v in s["night1_minus_night3_alternative_ties"].items()}))
print("zero point of template scale: tau Cet %+.3f, HD 72673 %+.3f; gamma on catalogue scale %.2f..%.2f (Gaia %.2f)" % (R["standards"]["zero_point_of_template_scale"]["tauCet_mean_Z"], R["standards"]["zero_point_of_template_scale"]["hd72673_mean_Z"], R["final"]["gamma_on_catalogue_scale"]["minus_Z_hd72673"], R["final"]["gamma_on_catalogue_scale"]["minus_Z_tauCet"], R["final"]["gamma_on_catalogue_scale"]["gaia_gamma"]["value"]))
print("faint - bright O2 B same night:", {k: round(v, 3) for k, v in R["telluric"]["faint_minus_bright_O2B_same_night"].items()}, "| sky 5577 target n2-n3: %+.2f +- %.2f" % (R["sky_lines"]["target_own_night2_minus_night3"]["diff"], R["sky_lines"]["target_own_night2_minus_night3"]["err"]))
print("ADOPTED (%s): K1 = %.3f +- %.3f; e sin w = %+.4f +- %.4f; e < %.4f; f(M) = %.5f +- %.5f; a1 sin i = %.5f +- %.5f; M2 = %.4f +- %.4f (K only %.4f); half-spread of telluric treatments: K1 %.3f, e sin w %.4f" % (f["variant"], f["K1"], f["K1_err"], f["esinw"], f["esinw_err"], f["e_upper_95"], f["fm"], f["fm_err"], f["a1sini_au"], f["a1sini_err"], f["M2"], f["M2_err"], f["M2_err_from_K_only"], f["treatment_half_spread"]["K1"], f["treatment_half_spread"]["esinw"]))
