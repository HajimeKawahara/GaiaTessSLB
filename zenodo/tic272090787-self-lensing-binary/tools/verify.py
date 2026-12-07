"""Checks of the unpacked archive: file integrity and five quick reproducibility probes.

    python tools/verify.py            (from the archive root; needs numpy, scipy, pandas, astropy, matplotlib)

1. every file listed in MANIFEST.txt exists with the listed size and SHA-256, and no other file is present;
2. a work tree is built in a temporary folder (tools/make_worktree.py) and five scripts of the archive are rerun there,
   reading only files of the archive (no archive data are needed for them):
   A  joint_v4/v08_macros.py     numbers of the adopted solution as LaTeX macros  -> must equal products/.../v08_macros.tex
   B  weighted means of the single-epoch amplitudes of lightcurve/epochs_table.csv (computed here)
                                  -> pulses and occultations against the best-fit model of joint_fit.json and Table 1
   C  spectra/s16_rv_final.py    the three radial velocities from the per-segment velocities -> data/rv_final.json
   D  joint_v4/v09_gaia_m1.py    conditional solution from the posterior samples (v02_samples_C_broad.npz)
                                  -> v09_gaia_m1.json, v09_macros.tex
   E  lightcurve/s14_predictions.py  predicted event times from the light-curve chain -> predictions.csv
Exit status 0 if everything matches.  The temporary folder is removed unless --keep is given.
"""
import os, sys, json, csv, hashlib, shutil, subprocess, tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.dont_write_bytecode = True
ok_all = True


def say(tag, ok, msg):
    global ok_all
    ok_all &= bool(ok)
    print("[%s] %-4s %s" % (tag, "ok" if ok else "FAIL", msg)); sys.stdout.flush()


def sha(fn):
    h = hashlib.sha256()
    with open(fn, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def close(a, b, rtol=1e-9, atol=1e-9, path=""):
    """recursive comparison of JSON-like objects; returns list of differences"""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b: out.append("%s/%s only in one" % (path, k))
            else: out += close(a[k], b[k], rtol, atol, path + "/" + str(k))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): out.append("%s length %d vs %d" % (path, len(a), len(b)))
        else:
            for i, (x, y) in enumerate(zip(a, b)): out += close(x, y, rtol, atol, "%s[%d]" % (path, i))
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b: out.append("%s %r vs %r" % (path, a, b))
    else:
        fa, fb = float(a), float(b)
        if not (fa == fb or abs(fa - fb) <= atol + rtol * max(abs(fa), abs(fb)) or (fa != fa and fb != fb)):
            out.append("%s %r vs %r" % (path, a, b))
    return out


def run(script, cwd, *args):
    r = subprocess.run([sys.executable, "-I", "-B", script] + list(args), cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:]); print(r.stderr[-3000:])
    return r.returncode == 0


# ------------------------------------------------------------------------------------------------ 1. integrity
listed = {}
with open(os.path.join(ROOT, "MANIFEST.txt")) as fh:
    for line in fh:
        if line.startswith("#") or not line.strip(): continue
        h, n, p = line.rstrip("\n").split(None, 2)
        listed[p] = (h, int(n))
present = set()
for dp, dn, fn in os.walk(ROOT):
    for f in fn:
        present.add(os.path.relpath(os.path.join(dp, f), ROOT).replace(os.sep, "/"))
present -= {"MANIFEST.txt", "SHA256SUMS"}
bad = [p for p, (h, n) in listed.items() if p not in present or os.path.getsize(os.path.join(ROOT, p)) != n or sha(os.path.join(ROOT, p)) != h]
extra = sorted(present - set(listed))
say("1", not bad and not extra, "MANIFEST.txt: %d files listed, %d bytes; mismatching or missing %d; files not listed %d"
    % (len(listed), sum(n for h, n in listed.values()), len(bad), len(extra)))
for p in bad[:10] + extra[:10]: print("      ", p)

# ------------------------------------------------------------------------------------------------ 2. probes
import make_worktree                                    # noqa: E402
tmp = tempfile.mkdtemp(prefix="slb_verify_"); W = os.path.join(tmp, "work")
make_worktree.main(["make_worktree.py", W])
SP = os.path.join(W, "discovery", "slb_paper"); PR = os.path.join(ROOT, "products", "slb_paper")

# A
os.remove(os.path.join(SP, "joint_v4", "v08_macros.tex"))
ok = run("v08_macros.py", os.path.join(SP, "joint_v4")) and os.path.exists(os.path.join(SP, "joint_v4", "v08_macros.tex"))
if ok:
    new = open(os.path.join(SP, "joint_v4", "v08_macros.tex")).read(); old = open(os.path.join(PR, "joint_v4", "v08_macros.tex")).read()
    nmac = new.count("\\newcommand"); ok = new == old
    say("A", ok, "v08_macros.py regenerated v08_macros.tex: %d macros, %s" % (nmac, "byte-identical to the archived file" if ok else "DIFFERENT from the archived file"))
    if not ok:
        for a, b in zip(old.split("\n"), new.split("\n")):
            if a != b: print("       archived:", a, "\n       new:     ", b)
else:
    say("A", False, "v08_macros.py did not run")

# B
import numpy as np                                       # noqa: E402
rows = list(csv.DictReader(open(os.path.join(PR, "lightcurve", "epochs_table.csv"))))
jf = json.load(open(os.path.join(PR, "lightcurve", "joint_fit.json")))["b_aRprior"]["map_derived"]
res = {}
for kind, excl in (("pulse", ()), ("occ", ("87",))):
    sel = [r for r in rows if r["kind"] == kind and r["sector"] not in excl]
    a = np.array([float(r["amp_ppm"]) for r in sel]); e = np.array([float(r["amp_err_ppm"]) for r in sel]); w = 1 / e ** 2
    m = float((w * a).sum() / w.sum()); res[kind] = (len(a), m, float(1 / np.sqrt(w.sum())), float((w * (a - m) ** 2).sum()))
p, o = res["pulse"], res["occ"]
# the same means from the table as printed in the paper (rounded entries; products/data_behind_figures/dbf_epochs.csv)
tab = [l for l in open(os.path.join(ROOT, "products", "data_behind_figures", "dbf_epochs.csv")) if not l.startswith("#")]
trow = list(csv.DictReader(tab)); pr = {}
for kind, flags in (("pulse", ("0", "1")), ("occultation", ("0", "1"))):
    sel = [r for r in trow if r["Event"] == kind and r["Flag"] in flags]
    a = np.array([float(r["Amp"]) for r in sel]); e = np.array([float(r["e_Amp"]) for r in sel]); w = 1 / e ** 2
    pr[kind] = (len(a), float((w * a).sum() / w.sum()), float(1 / np.sqrt(w.sum())))
ok = (p[0] == 11 and o[0] == 6 and pr["pulse"][0] == 11 and pr["occultation"][0] == 6 and abs(p[1] - jf["K_ppm"]) < 1.0 and abs(o[1] - jf["D_ppm"]) < 1.0
      and abs(p[1] - 1000) < 1.0 and abs(p[2] - 43.5) < 0.6 and abs(o[1] - 527) < 1.0 and abs(o[2] - 55) < 0.6 and round(p[3], 1) == 9.1 and round(o[3], 1) == 0.5
      and abs(pr["pulse"][1] - p[1]) < 1.0 and abs(pr["occultation"][1] - o[1]) < 1.0)
say("B", ok, "epochs_table.csv: %d pulses, weighted mean K = %.2f +- %.2f ppm, chi2 = %.2f (best-fit model K = %.2f; from the rounded entries of the printed table "
    "%.2f +- %.2f; paper: 1000 +- 43, chi2 9.1 for 10 dof); %d occultations without sector 87, depth = %.2f +- %.2f ppm, chi2 = %.2f (model %.2f; printed table "
    "%.2f +- %.2f; paper: 527 +- 55); agreement required to 1 ppm"
    % (p[0], p[1], p[2], p[3], jf["K_ppm"], pr["pulse"][1], pr["pulse"][2], o[0], o[1], o[2], o[3], jf["D_ppm"], pr["occultation"][1], pr["occultation"][2]))

# C
old = json.load(open(os.path.join(PR, "spectra", "data", "rv_final.json")))
os.remove(os.path.join(SP, "spectra", "data", "rv_final.json"))
ok = run("s16_rv_final.py", os.path.join(SP, "spectra")) and os.path.exists(os.path.join(SP, "spectra", "data", "rv_final.json"))
if ok:
    new = json.load(open(os.path.join(SP, "spectra", "data", "rv_final.json")))
    for d in (old, new):                                 # an optional earlier quick-look file outside the archive
        d.get("quicklook", {}).pop("extend_linefit", None)
    diff = close(old, new)
    v = [e["rv_bary_no_telluric_corr"] for e in new["epochs"]]; s = [new["nominal"]["d1"]["e_wmean"], new["nominal"]["d2"]["e_wmean"], 0.0]
    es = [float(np.hypot(x, new["nominal"]["rv3_sem"])) for x in s]
    say("C", not diff, "s16_rv_final.py from the per-segment velocities: RV = %.3f, %.3f, %.3f km/s, statistical errors %.3f, %.3f, %.3f (paper: 66.579, 27.947, 49.224; "
        "0.042, 0.042, 0.027); %d segments; rv_final.json %s" % (v[0], v[1], v[2], es[0], es[1], es[2], new["nominal"]["n_abs"],
                                                                "equal to the archived file (all numbers to 1e-9)" if not diff else "DIFFERS: " + "; ".join(diff[:5])))
else:
    say("C", False, "s16_rv_final.py did not run")

# D
oldj = json.load(open(os.path.join(PR, "joint_v4", "v09_gaia_m1.json"))); oldt = open(os.path.join(PR, "joint_v4", "v09_macros.tex")).read()
for f in ("v09_gaia_m1.json", "v09_macros.tex"): os.remove(os.path.join(SP, "joint_v4", f))
ok = run("v09_gaia_m1.py", os.path.join(SP, "joint_v4")) and os.path.exists(os.path.join(SP, "joint_v4", "v09_macros.tex"))
if ok:
    newj = json.load(open(os.path.join(SP, "joint_v4", "v09_gaia_m1.json"))); newt = open(os.path.join(SP, "joint_v4", "v09_macros.tex")).read()
    diff = close(oldj, newj, rtol=1e-7, atol=1e-9); c = newj["adopted_prior_check"]
    say("D", not diff and newt == oldt, "v09_gaia_m1.py from v02_samples_C_broad.npz: M_dyn = %.3f -%.3f +%.3f, M_lens = %.3f -%.3f +%.3f, ratio = %.3f -%.3f +%.3f "
        "(paper: 0.615 -0.021 +0.020, 0.613 -0.026 +0.027, 0.998 -0.060 +0.065); json %s; v09_macros.tex %s"
        % (c["M_dyn"]["value"], c["M_dyn"]["minus"], c["M_dyn"]["plus"], c["M_lens"]["value"], c["M_lens"]["minus"], c["M_lens"]["plus"],
           c["ratio"]["value"], c["ratio"]["minus"], c["ratio"]["plus"], "equal" if not diff else "DIFFERS: " + "; ".join(diff[:5]),
           "byte-identical" if newt == oldt else "DIFFERENT"))
else:
    say("D", False, "v09_gaia_m1.py did not run")

# E
oldp = open(os.path.join(PR, "lightcurve", "predictions.csv")).read()
os.remove(os.path.join(SP, "lightcurve", "predictions.csv"))
ok = run("s14_predictions.py", os.path.join(SP, "lightcurve")) and os.path.exists(os.path.join(SP, "lightcurve", "predictions.csv"))
if ok:
    newp = open(os.path.join(SP, "lightcurve", "predictions.csv")).read()
    nrow = len(newp.strip().split("\n")) - 1
    first = [r for r in csv.DictReader(newp.split("\n"))][:2]
    say("E", newp == oldp, "s14_predictions.py from chains_b_aRprior.fits: predictions.csv with %d events, %s; first rows: %s"
        % (nrow, "byte-identical to the archived file" if newp == oldp else "DIFFERENT from the archived file",
           "; ".join("%s BJD_TDB %s" % (r.get("kind", r.get("event", "")), r.get("bjd_tdb", r.get("t_bjd_tdb", ""))) for r in first)))
else:
    say("E", False, "s14_predictions.py did not run")

if "--keep" in sys.argv:
    print("work tree kept:", W)
else:
    shutil.rmtree(tmp, ignore_errors=True)
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
sys.exit(0 if ok_all else 1)
