"""Inspection: lamp-fibre spectra of the short tau Cet exposures versus the reference (count levels, cross-correlation peaks)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, vcal
ref = vcal.drs.image(3, "1042")[0]
for lab in sys.argv[1:]:
    lamp, hd = vcal.image(lab, "1042"); obj, _ = vcal.image(lab, "1041")
    print(lab, "lamp fibre: median", np.median(lamp[6:32]), "p99", np.percentile(lamp[6:32], 99), "max", lamp.max(), "| ref: median", np.median(ref[6:32]), "p99", np.percentile(ref[6:32], 99), "max", ref.max(),
          "| object fibre median", np.median(obj[6:32]))
    rows = []
    for o in range(1, 39):
        a = vcal.prep(ref[o]); b = vcal.prep(lamp[o])
        for xc in range(256, 4096 - 255, 256):
            sl = slice(xc - 256, xc + 256)
            s, pk = vcal.seg_shift(a[sl], b[sl]); rows.append((o, xc, s, pk))
    r = np.array(rows)
    print("   peak quantiles (5,25,50,75,95):", np.round(np.nanpercentile(r[:, 3], [5, 25, 50, 75, 95]), 3))
    for o in (8, 14, 20, 26, 31):
        m = r[:, 0] == o; print("   order", o, "shifts", np.round(r[m, 2], 2), "peaks", np.round(r[m, 3], 2))
