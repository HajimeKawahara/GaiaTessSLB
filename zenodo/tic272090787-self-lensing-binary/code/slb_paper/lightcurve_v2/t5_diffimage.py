"""Part 5 - what the difference images of the occultation support, per epoch and combined, and which catalogued sources could
produce the dip at all.  Inputs (read only): ../lightcurve/diffimage.json, ../lightcurve/lc_results.json
(difference_image_occultation), ../lightcurve/dilution.json, the cached Gaia DR3 list (240 arcsec).
'n sigma' in the files is the Mahalanobis distance of the fitted dip position in two dimensions (covariance from the scatter
of a synthetic target-centred dip added to the null maps); for a Gaussian error the chance probability of a larger distance is
exp(-n^2/2), which is what is quoted here.
Output: t5_diffimage.json
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
import pandas as pd

DI = json.load(open(os.path.join(LC, "diffimage.json")))
LR = json.load(open(os.path.join(LC, "lc_results.json")))["difference_image_occultation"]
same = all(abs(a["nsig_from_target"] - b["nsig_from_target"]) < 1e-9 for a, b in zip(DI["per_epoch"], LR["per_epoch"])) and abs(DI["combined"]["nsig_from_target"] - LR["combined"]["nsig_from_target"]) < 1e-9
print("lc_results.json difference_image_occultation identical to diffimage.json:", same)
out = dict(files_identical=bool(same))
p2 = lambda n: float(np.exp(-0.5 * n * n))
rows = []
for r in DI["per_epoch"]:
    ft = r["target_flux_e_s"]
    nb_corr = r["two_source_nbr_e_s"] - r["two_source_null_bias_nbr"]
    rows.append(dict(sector=r["sector"], epoch=r["epoch"], n_null=r["n_null"], offset_arcsec=float(np.hypot(r["dra_arcsec"], r["ddec_arcsec"])), offset_px=r["dist_px"],
                     nsig_target=r["nsig_from_target"], p_target=p2(r["nsig_from_target"]), nsig_nbr=r["nsig_from_nbr"], p_nbr=p2(r["nsig_from_nbr"]),
                     prefers="target" if r["nsig_from_target"] < r["nsig_from_nbr"] else "neighbour", dchi2_nbr_minus_target=r["nsig_from_nbr"] ** 2 - r["nsig_from_target"] ** 2,
                     dip_ppm=r["dip_ppm_of_target"], two_src_target_ppm=1e6 * r["two_source_target_e_s"] / ft, two_src_target_err_ppm=1e6 * r["two_source_target_err"] / ft,
                     two_src_nbr_ppm=1e6 * r["two_source_nbr_e_s"] / ft, two_src_nbr_err_ppm=1e6 * r["two_source_nbr_err"] / ft, two_src_nbr_bias_ppm=1e6 * r["two_source_null_bias_nbr"] / ft,
                     two_src_target_snr=r["two_source_target_e_s"] / r["two_source_target_err"], two_src_nbr_snr=r["two_source_nbr_e_s"] / r["two_source_nbr_err"],
                     two_src_nbr_snr_bias_corrected=nb_corr / r["two_source_nbr_err"]))
df = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
out["per_epoch"] = rows


def combine(sel):
    W = np.zeros((2, 2)); v = np.zeros(2)
    for r in sel:
        ic = np.linalg.inv(np.array(r["cov_sky_arcsec2"])); W += ic; v += ic @ np.array([r["dra_arcsec"], r["ddec_arcsec"]])
    Cm = np.linalg.inv(W); mean = Cm @ v
    nb = np.mean([r["nbr_sky_offset_arcsec"] for r in sel], axis=0)
    nt = float(np.sqrt(mean @ W @ mean)); nn = float(np.sqrt((mean - nb) @ W @ (mean - nb)))
    # internal consistency of the single-epoch positions about the combined position
    chi_int = float(sum((np.array([r["dra_arcsec"], r["ddec_arcsec"]]) - mean) @ np.linalg.inv(np.array(r["cov_sky_arcsec2"])) @ (np.array([r["dra_arcsec"], r["ddec_arcsec"]]) - mean) for r in sel))
    ft = np.array([r["target_flux_e_s"] for r in sel])
    tt = np.array([r["two_source_target_e_s"] for r in sel]) / ft; te = np.array([r["two_source_target_err"] for r in sel]) / ft
    nn_ = np.array([r["two_source_nbr_e_s"] for r in sel]) / ft; ne = np.array([r["two_source_nbr_err"] for r in sel]) / ft
    nbias = np.array([r["two_source_null_bias_nbr"] for r in sel]) / ft
    mt, et, _ = wmean(tt, te); mn, en, _ = wmean(nn_, ne); mnc, _, _ = wmean(nn_ - nbias, ne)
    return dict(n=len(sel), sectors=[r["sector"] for r in sel], offset_arcsec=[float(mean[0]), float(mean[1])], err_arcsec=[float(np.sqrt(Cm[0, 0])), float(np.sqrt(Cm[1, 1]))],
                dist_arcsec=float(np.hypot(*mean)), nsig_target=nt, p_target=p2(nt), nsig_nbr=nn, p_nbr=p2(nn), chi2_internal=chi_int, dof_internal=2 * len(sel) - 2,
                p_internal_ge=float(stats.chi2.sf(chi_int, 2 * len(sel) - 2)),
                sum_chi2_target=float(sum(r["nsig_from_target"] ** 2 for r in sel)), sum_chi2_nbr=float(sum(r["nsig_from_nbr"] ** 2 for r in sel)), dof_sum=2 * len(sel),
                p_sum_target_ge=float(stats.chi2.sf(sum(r["nsig_from_target"] ** 2 for r in sel), 2 * len(sel))), p_sum_nbr_ge=float(stats.chi2.sf(sum(r["nsig_from_nbr"] ** 2 for r in sel), 2 * len(sel))),
                two_src_target_ppm=1e6 * mt, two_src_target_err_ppm=1e6 * et, two_src_nbr_ppm=1e6 * mn, two_src_nbr_err_ppm=1e6 * en, two_src_nbr_bias_corrected_ppm=1e6 * mnc,
                nbr_2sigma_upper_ppm=1e6 * (max(mn, 0) + 2 * en), nbr_2sigma_upper_fraction_of_513=float(1e6 * (max(mn, 0) + 2 * en) / 513.0))


main = [r for r in DI["per_epoch"] if r["sector"] != 87]
comb = {"six_epochs": combine(main), "without_S93": combine([r for r in main if r["sector"] != 93]), "with_S87": combine(DI["per_epoch"])}
for r0 in main:
    comb[f"without_S{r0['sector']}"] = combine([r for r in main if r is not r0])
for k, c in comb.items():
    print(f"{k:12s}: centroid ({c['offset_arcsec'][0]:+.1f} +- {c['err_arcsec'][0]:.1f}, {c['offset_arcsec'][1]:+.1f} +- {c['err_arcsec'][1]:.1f}) arcsec = {c['dist_arcsec']:.1f} arcsec; {c['nsig_target']:.2f} sigma from the target (p = {c['p_target']:.2g}),"
          f" {c['nsig_nbr']:.2f} sigma from the neighbour (p = {c['p_nbr']:.1e}); internal chi2 {c['chi2_internal']:.1f}/{c['dof_internal']};"
          f" two-source: target {c['two_src_target_ppm']:.0f} +- {c['two_src_target_err_ppm']:.0f} ppm, neighbour {c['two_src_nbr_ppm']:+.0f} +- {c['two_src_nbr_err_ppm']:.0f} ppm (2-sigma upper limit {c['nbr_2sigma_upper_ppm']:.0f} ppm = {100*c['nbr_2sigma_upper_fraction_of_513']:.0f} % of 513)")
out["combined"] = comb
out["check_against_file"] = dict(nsig_target_file=DI["combined"]["nsig_from_target"], nsig_nbr_file=DI["combined"]["nsig_from_neighbour"], dist_arcsec_file=DI["combined"]["dist_arcsec"])
n_pref = int((df[df.sector != 87].prefers == "target").sum())
out["summary"] = dict(n_epochs_prefer_target=n_pref, n_epochs=6, max_nsig_target=float(df[df.sector != 87].nsig_target.max()), min_nsig_nbr=float(df[df.sector != 87].nsig_nbr.min()),
                      max_nsig_nbr=float(df[df.sector != 87].nsig_nbr.max()), n_epochs_nbr_excluded_3sigma=int((df[df.sector != 87].nsig_nbr > 3).sum()),
                      n_null_maps_range=[int(df[df.sector != 87].n_null.min()), int(df[df.sector != 87].n_null.max())])
print("summary:", out["summary"])

# ---- Gaia DR3 sources that could produce a 513 ppm dip
g = pd.read_csv(C.NEIGH_CSV)
def tmag(G, bp, rp):
    """TESS magnitude from Gaia DR3 photometry (Stassun et al. 2019, eq. 1; G - 0.430 without a colour)"""
    c = bp - rp
    T = G - 0.00522555 * c ** 3 + 0.0891337 * c ** 2 - 0.633923 * c + 0.0324473
    return np.where(np.isfinite(c), T, G - 0.430)
g["T"] = tmag(g.phot_g_mean_mag.values, g.phot_bp_mean_mag.values, g.phot_rp_mean_mag.values)
T0 = float(g.loc[g.sep_arcsec < 1, "T"].iloc[0])
g["flux_ratio_T"] = 10 ** (-0.4 * (g["T"] - T0))
DEPTH = 513e-6
g["required_fractional_dimming"] = DEPTH / g.flux_ratio_T              # if all of its light were in the aperture (lower limit otherwise)
g["can_produce_513ppm"] = g.required_fractional_dimming <= 1.0
near = g[(g.sep_arcsec > 1) & (g.sep_arcsec < 40)].sort_values("sep_arcsec")
cols = ["source_id", "sep_arcsec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag", "T", "flux_ratio_T", "required_fractional_dimming", "can_produce_513ppm"]
print(f"\nGaia DR3 sources within 40 arcsec (target T = {T0:.2f}):")
print(near[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
far = g[(g.sep_arcsec >= 40) & (g.sep_arcsec < 120) & g.can_produce_513ppm].sort_values("sep_arcsec")
print("sources at 40-120 arcsec bright enough in principle (flux ratio > 513 ppm; all outside the 5x5-pixel aperture, +-52 arcsec, except for the PRF wings):")
print(far[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
DIL = json.load(open(os.path.join(LC, "dilution.json")))
nbr_gaia = float(np.mean([DIL[str(s)]["scene_fit"]["nbr_ratio_gaia"] for s in (11, 34, 37, 66, 90, 93)]))
nb = near[near.phot_g_mean_mag < 15].iloc[0]
out["gaia"] = dict(target_T=T0, within_40_arcsec=json.loads(near[cols].to_json(orient="records")), brighter_40_120_arcsec=json.loads(far[cols].to_json(orient="records")),
                   n_within_40=int(len(near)), n_within_40_able=int(near.can_produce_513ppm.sum()), neighbour_flux_ratio_T=float(nb.flux_ratio_T), neighbour_flux_ratio_scene_model_gaia=nbr_gaia,
                   neighbour_required_dimming_percent=float(100 * nb.required_fractional_dimming),
                   brightest_other_within_40=dict(G=float(near[near.phot_g_mean_mag > 15].phot_g_mean_mag.min()), flux_ratio=float(near[near.phot_g_mean_mag > 15].flux_ratio_T.max()),
                                                  max_dip_if_fully_eclipsed_ppm=float(1e6 * near[near.phot_g_mean_mag > 15].flux_ratio_T.max())),
                   sum_flux_ratio_all_others_within_40=float(near[near.phot_g_mean_mag > 15].flux_ratio_T.sum()),
                   note="flux ratios in the TESS band from G, BP, RP (Stassun et al. 2019); 'required dimming' assumes all the light of the source in the aperture")
print(f"neighbour: T-band flux ratio {nb.flux_ratio_T:.4f} (scene model of the paper: {nbr_gaia:.4f}); it would have to dim by {100*nb.required_fractional_dimming:.2f} % for 4.8 h at phase 0.5 of the target's orbit;"
      f" brightest other source within 40 arcsec: G = {out['gaia']['brightest_other_within_40']['G']:.2f}, flux ratio {out['gaia']['brightest_other_within_40']['flux_ratio']:.2e} ->"
      f" at most {out['gaia']['brightest_other_within_40']['max_dip_if_fully_eclipsed_ppm']:.0f} ppm if it vanished; all {len(near)-1} of them together {1e6*out['gaia']['sum_flux_ratio_all_others_within_40']:.0f} ppm")
jdump(out, "t5_diffimage.json")
