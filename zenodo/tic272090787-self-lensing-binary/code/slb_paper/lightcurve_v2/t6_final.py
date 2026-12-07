"""Part 6 - statement of the occultation depth, its error budget and the effect on the white-dwarf temperature.
Collects the results of t1-t5 (this folder) and the adopted values of ../lightcurve/lc_results.json; nothing is refitted here.
Temperature sensitivity: dTeff/d(depth) = 283.69 K per 50 ppm = 5.674 K/ppm (star_wd/data/log_s06.txt).
Output: results_v2.json (machine-readable summary of the whole folder)
"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *

L = json.load(open(os.path.join(LC, "lc_results.json")))
ad = L["adopted"]["occultation"]["depth_ppm"]
t1 = json.load(open(os.path.join(HERE, "t1_s87.json"))); t2 = json.load(open(os.path.join(HERE, "t2_s11.json"))); t3 = json.load(open(os.path.join(HERE, "t3_loo.json")))
t4 = json.load(open(os.path.join(HERE, "t4_concordance.json"))); t5 = json.load(open(os.path.join(HERE, "t5_diffimage.json")))
q = lambda *x: float(np.sqrt(np.sum(np.square(x))))

D0, sp, sm = ad["value"], ad["stat_plus"], ad["stat_minus"]
parts = dict(products=ad["sys_parts"]["products"], qlp=ad["shift_with_QLP"], baselines=ad["sys_parts"]["baselines"], dilution=ad["sys_parts"]["dilution"])
sys_sym = q(*parts.values())
cs = t1["C_joint"]["summary"]
s87_emp = abs(cs["standard_rule_empirical_weight"]["shift_fixed_shape_ppm"])          # paper rule (+-1 d, BIC, 5x5), empirical error
s87_emp_map = [abs(cs["standard_rule_empirical_weight"]["shift_map_start_s09_ppm"]), abs(cs["standard_rule_empirical_weight"]["shift_map_start_mcmc_ppm"])]
s87_formal = abs(cs["standard_rule_beta_weight"]["shift_fixed_shape_ppm"])
s87_formal_map = [abs(cs["standard_rule_beta_weight"]["shift_map_start_s09_ppm"]), abs(cs["standard_rule_beta_weight"]["shift_map_start_mcmc_ppm"])]
rec = dict(depth_ppm=D0, stat_plus=sp, stat_minus=sm, sys_symmetric=sys_sym, sys_parts=parts, s87_one_sided_ppm=s87_emp,
           sys_plus=sys_sym, sys_minus=q(sys_sym, s87_emp), total_plus=q(sp, sys_sym), total_minus=q(sm, sys_sym, s87_emp))
alt_none = dict(total_plus=q(sp, sys_sym), total_minus=q(sm, sys_sym))
alt_cons = dict(s87_one_sided_ppm=s87_formal, sys_minus=q(sys_sym, s87_formal), total_plus=q(sp, sys_sym), total_minus=q(sm, sys_sym, s87_formal))
# temperature
log = open("/PROJECT_ROOT/discovery/slb_paper/star_wd/data/log_s06.txt").read()
m = re.search(r"H: Teff (\d+) -(\d+) \+(\d+) K", log)
T0, Tm, Tp = float(m.group(1)), float(m.group(2)), float(m.group(3))
teff = dict(K_per_ppm=K_PER_PPM, Teff_H=T0, err_minus_file=Tm, err_plus_file=Tp,
            depth_only_err_K_now=K_PER_PPM * alt_none["total_minus"], depth_only_plus_K_rec=K_PER_PPM * rec["total_plus"], depth_only_minus_K_rec=K_PER_PPM * rec["total_minus"],
            s87_term_K=K_PER_PPM * s87_emp, s87_term_formal_K=K_PER_PPM * s87_formal,
            err_minus_recommended=q(Tm, K_PER_PPM * s87_emp), err_plus_recommended=Tp, err_minus_conservative=q(Tm, K_PER_PPM * s87_formal),
            shift_if_s87_included_K_range=[K_PER_PPM * cs["shift_fixed_shape_min_ppm"], K_PER_PPM * cs["shift_fixed_shape_max_ppm"]],
            shift_if_s87_included_empirical_weights_K_range=[K_PER_PPM * cs["shift_fixed_shape_empirical_weights_min_ppm"], K_PER_PPM * cs["shift_fixed_shape_empirical_weights_max_ppm"]],
            shift_if_s87_included_paper_rule_empirical_K=-K_PER_PPM * s87_emp, shift_if_s87_included_paper_rule_formal_K=-K_PER_PPM * s87_formal,
            loo_K_range=[K_PER_PPM * t3["summary"]["loo_shift_range_fixed_shape"][0], K_PER_PPM * t3["summary"]["loo_shift_range_fixed_shape"][1]])
print(f"adopted (lc_results.json): {D0:.1f} +{sp:.1f} -{sm:.1f} (stat); systematic parts {parts} -> {sys_sym:.1f} ppm; total +{alt_none['total_plus']:.1f} -{alt_none['total_minus']:.1f}")
print(f"sector 87 included by the paper's rule: shift -{s87_emp:.1f} ppm with the empirical error (MAP refits -{s87_emp_map[0]:.1f}/-{s87_emp_map[1]:.1f}); -{s87_formal:.1f} ppm with the formal error (MAP -{s87_formal_map[0]:.1f}/-{s87_formal_map[1]:.1f});"
      f" all treatments: {cs['shift_fixed_shape_min_ppm']:.1f} .. {cs['shift_fixed_shape_max_ppm']:.1f} ppm (empirical weights: {cs['shift_fixed_shape_empirical_weights_min_ppm']:.1f} .. {cs['shift_fixed_shape_empirical_weights_max_ppm']:.1f}, median {cs['shift_fixed_shape_empirical_weights_median_ppm']:.1f})")
print(f"RECOMMENDED: delta = {D0:.0f} +{sp:.0f} -{sm:.0f} (stat) +{rec['sys_plus']:.0f} -{rec['sys_minus']:.0f} (sys) ppm = {D0:.0f} +{rec['total_plus']:.0f} -{rec['total_minus']:.0f} ppm"
      f"   [exact: stat +{sp:.2f}/-{sm:.2f}; sys +{rec['sys_plus']:.2f}/-{rec['sys_minus']:.2f}; total +{rec['total_plus']:.2f}/-{rec['total_minus']:.2f}]")
print(f"alternatives: sector 87 not folded in: +{alt_none['total_plus']:.1f}/-{alt_none['total_minus']:.1f}; conservative (formal-error shift {s87_formal:.1f} ppm): sys -{alt_cons['sys_minus']:.1f}, total +{alt_cons['total_plus']:.1f}/-{alt_cons['total_minus']:.1f}")
print(f"temperature: {K_PER_PPM:.3f} K/ppm; depth error alone +{teff['depth_only_plus_K_rec']:.0f}/-{teff['depth_only_minus_K_rec']:.0f} K (was +-{teff['depth_only_err_K_now']:.0f} K); sector-87 term {teff['s87_term_K']:.0f} K (formal weight {teff['s87_term_formal_K']:.0f} K)")
print(f"   Teff (H atmosphere, log_s06.txt) {T0:.0f} +{Tp:.0f} -{Tm:.0f} K  ->  {T0:.0f} +{teff['err_plus_recommended']:.0f} -{teff['err_minus_recommended']:.0f} K (recommended);  -{teff['err_minus_conservative']:.0f} K (conservative)")
print(f"   central value if sector 87 were included: {teff['shift_if_s87_included_paper_rule_empirical_K']:.0f} K (paper rule, empirical error), {teff['shift_if_s87_included_paper_rule_formal_K']:.0f} K (formal error); all treatments {teff['shift_if_s87_included_K_range'][0]:.0f} .. {teff['shift_if_s87_included_K_range'][1]:.0f} K")
o0 = [r for r in t4["occ"] if r["variant"] == "bic" and r["errors"] == "E0"][0]
res = dict(
    task1_sector87=dict(two_numbers=dict(s10=t1["A_two_numbers"]["s10_reproduced"], s07=t1["A_two_numbers"]["s07_reproduced"], one_at_a_time=t1["A_two_numbers"]["one_at_a_time"]),
                        grid_summary=t1["B_summary"], grid_file="t1_s87_grid.csv", joint_summary=cs, pooled_other_sectors=t1["B_pooled_other_sectors"]["stats"]),
    task2_sector11=dict(adopted=t2["adopted_configuration"], qlp_flagged_stretch=t2["qlp_flagged_stretch_before_event"], ranges=t2["ranges"], six_epoch_comparison=t2["six_epoch_baseline_comparison"], grid_file="t2_s11_grid.csv"),
    task3_leave_one_out=t3,
    task4_concordance=dict(occ=t4["occ"], pulse=t4["pulse"], all_17=t4["all_17"], per_epoch_noise=t4["per_epoch_noise"], per_epoch_noise_summary=t4["per_epoch_noise_summary"],
                           bic_invariance=t4["bic_invariance_check_S93"], joint_variants=t4["joint_variants"], joint_variants_summary=t4["joint_variants_summary"]),
    task5_difference_images=t5,
    task6_final=dict(recommended=rec, alternative_s87_not_folded=alt_none, alternative_conservative=alt_cons, teff=teff,
                     statement=f"delta = {D0:.0f} +{sp:.0f}/-{sm:.0f} (stat) +{rec['sys_plus']:.0f}/-{rec['sys_minus']:.0f} (sys) ppm = {D0:.0f} +{rec['total_plus']:.0f}/-{rec['total_minus']:.0f} ppm"))
jdump(res, "results_v2.json")
