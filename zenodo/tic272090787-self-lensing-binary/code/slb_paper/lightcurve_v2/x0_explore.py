"""Exploration (not used for numbers): data coverage and background around the sector-87 and sector-11 occultations."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
o = C.load_own(87)
tc = t_pred("occ", 27.5)
print("S87 tc MAP", tc, "tc nominal", C.T0_INI + 27.5 * C.P_INI + F.NOM["occ_off_d"])
s = D.series(87, "own_ap5", qlp_mask=False)
t = s["t"]; g = s["good"]; b = o["bkg0"]
med = np.median(b)
print("n", len(t), "good", g.sum(), "t range", np.nanmin(t), np.nanmax(t), "bkg med", med)
qf = D.qlp_flagged(87, t)
# daily summary
for d0 in np.arange(np.floor(np.nanmin(t)), np.nanmax(t), 0.5):
    m = (t >= d0) & (t < d0 + 0.5)
    if m.sum():
        print(f"{d0:8.1f} n {m.sum():4d} good {g[m].sum():4d} qlpflag {qf[m].mean():.2f} bkg/med {np.median(b[m])/med:5.2f}  {'<-- event' if d0 <= tc < d0+0.5 else ''}")
print()
for prod in ("s2_sap", "spoc_sap", "qlp", "own_ap5"):
    s = D.series(11, prod)
    if s is None: print(prod, None); continue
    tc = t_pred("occ", 1.5)
    t = s["t"]; g = s["good"]; gp = s["good_pipeline"]
    m = np.abs(t - tc) < 1.2
    print(prod, "tc", tc, "exp", s["exp_d"] * 1440, "n", m.sum(), "good", g[m].sum(), "good_pipeline", gp[m].sum())
    tt = t[m & np.isfinite(t)]
    print("   first/last cadence rel tc [h]:", (tt.min() - tc) * 24, (tt.max() - tc) * 24)
    tg = t[m & g]
    print("   first/last GOOD cadence rel tc [h]:", (tg.min() - tc) * 24, (tg.max() - tc) * 24, " gaps>0.1 d at [h]:", [(round((a - tc) * 24, 1), round((bb - tc) * 24, 1)) for a, bb in zip(tg[:-1], tg[1:]) if bb - a > 0.1])
    print("   segment limits +-1 d:", F.segment_limits(t[g], tc, 1.0))
    tgp = t[m & gp]
    print("   first GOOD_PIPELINE rel tc [h]:", (tgp.min() - tc) * 24, " n flagged only by QLP in window:", (m & gp & ~g).sum())
