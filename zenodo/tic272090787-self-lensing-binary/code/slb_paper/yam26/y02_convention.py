"""Which iron abundance is behind the [Ba/Fe] of Yamaguchi et al. (2026)?  Their text defines a barium dwarf by
[Ba/Fe] > 0.25, or [Y/Fe] > 0.35 where Ba is not measured, and their summary by either condition (43 stars of 160; the
online tables have 161 rows).  Result: with either condition and the [Fe/H] of their Table 4 the count is 44; with
Fe I it is 47 and with Fe II 54.  The points of their Figure 5 are reproduced exactly with the Table 4 [Fe/H].
The star of the paper is far below the limits under every convention.
Run:  python -I y02_convention.py <folder with the four CSV files> > y02_convention.log.txt
"""
import sys, os, csv
import numpy as np
D = sys.argv[1]
def rows(n):
    with open(os.path.join(D, "paspae862bsupp%d.csv" % n), newline="") as f:
        return list(csv.DictReader(f))
def fl(x):
    try: return float(x)
    except (TypeError, ValueError): return float("nan")
t5 = rows(4); t4 = {r["dr3_source_id"]: r for r in rows(3)}
fe1 = np.array([fl(r["FeI"]) for r in t5]) - 7.46; fe2 = np.array([fl(r["FeII"]) for r in t5]) - 7.46
feh = np.array([fl(t4[r["dr3_source_id"]]["feh"]) for r in t5])
ba = np.array([fl(r["BaII"]) for r in t5]) - 2.27; y = np.array([fl(r["YII"]) for r in t5]) - 2.21
nba = np.array([fl(r["n_BaII"]) for r in t5]); ny = np.array([fl(r["n_YII"]) for r in t5])
print("stars", len(t5), "Ba measured", np.isfinite(ba).sum(), "Y measured", np.isfinite(y).sum(), "neither", (~np.isfinite(ba) & ~np.isfinite(y)).sum())
for nm, f in (("Fe I", fe1), ("Fe II", fe2), ("[Fe/H] T4", feh), ("mean FeI,FeII", 0.5 * (fe1 + fe2))):
    b = ba - f; yy = y - f
    a = np.nansum(b > 0.25); o = np.sum((b > 0.25) | (yy > 0.35)); e = np.sum(np.where(np.isfinite(b), b > 0.25, yy > 0.35))
    print("%-14s Ba>0.25: %d   Ba>0.25 or Y>0.35: %d   Ba>0.25, else Y>0.35: %d" % (nm, a, o, e))
# shift needed in [Ba/Fe] (Fe I) to reach 43 with the 'else' rule
b = ba - fe1; yy = y - fe1
for s in np.arange(-0.2, 0.21, 0.02):
    print("shift %+.2f -> %d" % (s, np.sum(np.where(np.isfinite(b), b + s > 0.25, yy + s > 0.35))), end=" | ")
print()
i = [k for k, r in enumerate(t5) if r["dr3_source_id"] == "5213080743808714112"][0]
print("star: [Ba/Fe]", round(b[i], 3), "[Y/Fe]", round(yy[i], 3), "rank of [Ba/Fe] from below:", int(np.nansum(b < b[i])) + 1, "of", int(np.isfinite(b).sum()))
print("median [Ba/Fe] of stars with -0.1 < [Fe I/H] and Ba < 0.25:", round(float(np.nanmedian(b[(fe1 > -0.1) & (b < 0.25)])), 3), "n =", int(np.sum((fe1 > -0.1) & (b < 0.25))))
print("[Fe I/H] - [Fe/H](Table 4): median %.3f, star %.3f" % (np.nanmedian(fe1 - feh), fe1[i] - feh[i]))
