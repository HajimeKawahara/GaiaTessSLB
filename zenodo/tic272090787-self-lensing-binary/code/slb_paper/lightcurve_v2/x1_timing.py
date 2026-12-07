"""Exploration (not used for numbers): time of one MAP refit; reproduce the main MAP depth of s09 (516.90 ppm)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2_common import *
t0 = time.time()
data = J.build(exclude=MAIN_EXCLUDE)
print("build", time.time() - t0, len(data))
t0 = time.time()
th, d, c2 = map_fit(data)
print("map from start_point", time.time() - t0, d["D_ppm"], c2, d["occ_offset_min"], d["b"])
t0 = time.time()
th2, d2, c22 = map_fit(data, th_start=TH_MAP)
print("map from MCMC MAP", time.time() - t0, d2["D_ppm"], c22, d2["occ_offset_min"], d2["b"])
print("profile err", depth_profile_error(data, th))
for e in data:
    if e.kind == "occ":
        print(e.epoch, e.sector, e.product, e.order, e.lo, e.hi, e.n, e.sw * 1e6, e.beta)
# sector 11 orbit start
s = D.series(11, "s2_sap", qlp_mask=False)
t = s["t"]; g = s["good"]
tc = t_pred("occ", 1.5)
tt = t[g]
i = np.where(np.diff(tt) > 0.1)[0]
print("S11 2-min quality-0 segments rel tc [d]:", (tt.min() - tc), [(tt[k] - tc, tt[k + 1] - tc) for k in i], tt.max() - tc)
q = C.load_qlp(11)
tq = q["t"] + D.QLP_SHIFT_D
ok = np.isfinite(tq)
print("QLP S11: first cadence rel tc [h]", (tq[ok].min() - tc) * 24, "flags in the 30 h before tc:", [(round((a - tc) * 24, 1), int(b)) for a, b in zip(tq[ok], q["q"][ok]) if -30 < (a - tc) * 24 < -5][::4])
print("orbit ids near", sorted(set(q["orbit"][ok & (np.abs(tq - tc) < 2)])))
ob = q["orbit"]; 
for oid in sorted(set(ob[ok])):
    m = ok & (ob == oid)
    print("  orbit", oid, "start rel tc [h]", (tq[m].min() - tc) * 24, "end", (tq[m].max() - tc) * 24, "first unflagged", (tq[m & (q['q'] == 0)].min() - tc) * 24)
o = C.load_own(11)
b = o["bkg0"]; to = o["t"]
m = np.abs(to - tc) < 1.3
print("own bkg around S11 event (rel h, bkg/med):", [(round((a - tc) * 24, 1), round(x / np.median(b), 2)) for a, x in zip(to[m], b[m])][::4])
