"""Independent checks of the three quantities the paper rests on, written without the pipeline's model / fit / joint code
for the quantity under test (slb_model, slb_fit, slb_joint are imported ONLY to obtain the pipeline value to compare with;
slb_common / slb_data only to locate files and, in (c), to read the dilution-corrected series).

 (a) pulse model:  pipeline table model  vs  two brute-force integrations for b = 0.6
       a1  source plane: point-lens magnification A(u) = (u^2+2)/(u sqrt(u^2+4)) integrated over the limb-darkened disc with
           scipy adaptive quadrature (inner image removed where it falls behind the opaque white-dwarf disc)
       a2  image plane: inverse ray shooting on a Cartesian grid; only the lens equation beta = theta (1 - rho^2/|theta|^2)
           and the opaque disc are used (no magnification formula)
 (b) pulse amplitude:  box + quadratic fit to the TESS-SPOC FFI light curves (SAP / CROWDSAP and PDCSAP, read directly from
       the FITS files) of two clean epochs (S33, S36); error from the same fit at event-free positions of the same sector
 (c) occultation:  own quadratic detrending of the six main epochs, fold on the pulse ephemeris, plain box of free depth and
       centre; errors from Delta chi2 = 1 with red-noise-inflated weights and from a jackknife over epochs
Output: verify_independent.json
"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy import integrate
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
out = {}
JFN = os.path.join(HERE, "joint_fit.json")
JF = json.load(open(JFN)) if os.path.exists(JFN) else None

# ---------------------------------------------------------------------------------------------------------------- (a)
K0, W, U1, U2, B0 = 980e-6, 0.58, 0.35, 0.247, 0.60
RHO = np.sqrt(K0 / (2 - W * W)); RWD = W * RHO
INORM = 1 - U1 / 3 - U2 / 6


def inten(r2):
    mu = np.sqrt(np.clip(1 - r2, 0, 1))
    return np.where(r2 < 1, 1 - U1 * (1 - mu) - U2 * (1 - mu) ** 2, 0.0)


def brute_source(z):
    """(1/(pi <I>)) Int [A_net(u) - 1] I d^2beta, polar coordinates about the lens, nested adaptive quadrature"""
    uc = 1 / W - W

    def kern(s):                       # (A_net - 1) * s, s in R1
        u = s / RHO
        am1 = (u * u + 2) / (u * np.sqrt(u * u + 4)) - 1 if u > 0 else np.inf
        k = am1 if u < uc else 0.5 * am1
        return k * s if u > 0 else RHO

    def inner(phi):
        c = np.cos(phi); disc = 1 - z * z * (1 - c * c)
        if disc <= 0:
            return 0.0
        s1 = max(-z * c - np.sqrt(disc), 0.0); s2 = max(-z * c + np.sqrt(disc), 0.0)
        if s2 <= s1:
            return 0.0
        f = lambda s: kern(s) * float(inten(z * z + s * s + 2 * z * s * c))
        pts = [p for p in (uc * RHO, 5 * RHO, 30 * RHO) if s1 < p < s2]
        tot = 0.0
        for a, b in zip([s1] + pts, pts + [s2]):
            tot += integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-9, limit=200)[0]
        return tot

    if z < 1:
        v = integrate.quad(inner, 0, 2 * np.pi, epsabs=1e-12, epsrel=1e-8, limit=400, points=[np.pi / 2, np.pi, 1.5 * np.pi])[0]
    else:
        pm = np.arcsin(1 / z)
        v = integrate.quad(inner, np.pi - pm, np.pi + pm, epsabs=1e-12, epsrel=1e-8, limit=400, points=[np.pi])[0]
    return v / (np.pi * INORM)


def brute_image(z, h_coarse=4e-4, h_fine=4e-5, box=0.12, nsub=12):
    """inverse ray shooting: sum of I(beta(theta)) - I(theta) over a Cartesian image-plane grid (star centre at the origin,
    lens at (z, 0)).  A fine grid replaces the coarse one inside a square of half-width `box` around the lens, and coarse
    pixels within 4 h of the limb (of the star or of its lensed image) are sub-sampled nsub x nsub: for a uniform disc the
    whole excess 2 rho^2 is the outward displacement of the limb image, so the limb pixels must be resolved."""
    def diff(X, Y):
        dx = X - z; r2l = dx * dx + Y * Y
        f = 1 - RHO * RHO / r2l
        bx = z + dx * f; by = Y * f
        r2b = bx * bx + by * by; r2t = X * X + Y * Y
        return np.where(r2l > RWD * RWD, inten(r2b), 0.0) - inten(r2t), r2b, r2t

    L = 1.08
    n = int(round(box / h_coarse)); box = n * h_coarse                      # fine box aligned with coarse pixel edges
    zc = round(z / h_coarse) * h_coarse
    nx = int(round(2 * L / h_coarse)); xs = -L + (np.arange(nx) + 0.5) * h_coarse
    tot = 0.0; lx = []; ly = []
    for j0 in range(0, nx, 256):
        Y = xs[j0:j0 + 256][:, None]; X = xs[None, :]
        d, r2b, r2t = diff(X, Y)
        inbox = (np.abs(X - zc) < box) & (np.abs(Y) < box)
        limb = ((np.abs(r2b - 1) < 8 * h_coarse) | (np.abs(r2t - 1) < 8 * h_coarse)) & ~inbox
        d = np.where(inbox | limb, 0.0, d)
        tot += d.sum() * h_coarse ** 2
        jj, ii = np.nonzero(limb)
        lx.append(xs[ii]); ly.append(xs[j0 + jj])
    lx = np.concatenate(lx); ly = np.concatenate(ly)
    so = ((np.arange(nsub) + 0.5) / nsub - 0.5) * h_coarse
    for k0 in range(0, len(lx), 20000):
        X = lx[k0:k0 + 20000][:, None, None] + so[None, :, None]; Y = ly[k0:k0 + 20000][:, None, None] + so[None, None, :]
        tot += diff(X, Y)[0].sum() * (h_coarse / nsub) ** 2
    nf = int(round(2 * box / h_fine)); xf = zc - box + (np.arange(nf) + 0.5) * h_fine; yf = -box + (np.arange(nf) + 0.5) * h_fine
    for j0 in range(0, nf, 256):
        tot += diff(xf[None, :], yf[j0:j0 + 256][:, None])[0].sum() * h_fine ** 2
    return tot / (np.pi * INORM)


def check_a():
    import slb_model as M, slb_fit as F
    xs = np.array([0.0, 0.30, 0.55, 0.70, 0.78, 0.80, 0.82, 0.86])
    zs = np.hypot(xs, B0)
    tab = F.table()
    rows = []
    for x, z in zip(xs, zs):
        t0 = time.time()
        s = brute_source(z); im = brute_image(z)
        p_tab = K0 * float(tab.shape(np.array([z]), K0, U1, U2)[0]); p_ex = float(M.exact_excess(np.array([z]), RHO, RWD, U1, U2)[0])
        rows.append(dict(x=float(x), z=float(z), brute_source_ppm=s * 1e6, brute_image_ppm=im * 1e6, pipeline_table_ppm=p_tab * 1e6,
                         pipeline_exact_ppm=p_ex * 1e6))
        print(f"  x={x:4.2f} z={z:.4f}  brute source {s*1e6:9.3f}  brute image {im*1e6:9.3f}  table {p_tab*1e6:9.3f}  exact {p_ex*1e6:9.3f} ppm  ({time.time()-t0:.0f} s)", flush=True)
    peak = rows[0]["brute_source_ppm"]
    d_tab = max(abs(r["pipeline_table_ppm"] - r["brute_source_ppm"]) for r in rows)
    d_img = max(abs(r["brute_image_ppm"] - r["brute_source_ppm"]) for r in rows)
    # time-integrated pulse along the chord (what an amplitude fit weights): fine sampling, trapezoid
    xf = np.linspace(0, 0.90, 46); zf = np.hypot(xf, B0)
    bs = np.array([brute_source(z) for z in zf]); pt = K0 * tab.shape(zf, K0, U1, U2)
    integ = float(np.trapezoid(pt, xf) / np.trapezoid(bs, xf))
    return dict(K_ppm=K0 * 1e6, rho_E=RHO, rwd=RWD, u1=U1, u2=U2, b=B0, rows=rows, max_abs_diff_table_vs_brute_source_ppm=d_tab,
                max_abs_diff_table_vs_brute_source_over_peak=d_tab / peak, max_abs_diff_image_vs_source_ppm=d_img,
                max_abs_diff_image_vs_source_over_peak=d_img / peak, chord_integral_ratio_table_over_brute=integ,
                max_abs_diff_table_vs_brute_on_chord_ppm=float(np.max(np.abs(pt - bs)) * 1e6),
                agol_small_lens_peak_ppm=K0 * 1e6 * float(inten(np.array(B0 ** 2))) / INORM, brute_peak_ppm=peak,
                note="x = position along the chord [R1], limb crossed at x = 0.80; image-plane grid: 4e-4 R1, 12x12 sub-sampling at the limb, 4e-5 R1 within 0.12 R1 of the lens")


# ---------------------------------------------------------------------------------------------------------------- (b)
EPH_T0, EPH_P = 1488.7584, 79.60306          # pulse ephemeris used to place the box (BTJD, d)
CHORD_H = 4.82


def chord_mean_shape(b, exp_d, chord_d, u1=U1, u2=U2):
    """mean of I(z)/<I> over the box for a chord with impact parameter b, including the exposure smearing (plain numerics)"""
    tau = chord_d / (2 * np.sqrt(1 - b * b))
    t = np.linspace(-0.5 * chord_d, 0.5 * chord_d, 801)
    sub = (np.arange(41) + 0.5) / 41 * exp_d - 0.5 * exp_d
    x = (t[:, None] + sub[None, :]) / tau
    r2 = x * x + b * b
    return float((inten(r2) / (1 - u1 / 3 - u2 / 6)).mean()), float(inten(np.array(b * b)) / (1 - u1 / 3 - u2 / 6))


def box_quad(t, f, tc, half_box, win=1.0):
    m = np.abs(t - tc) < win
    x = t[m] - tc; y = f[m]
    box = (np.abs(x) < half_box).astype(float)
    X = np.column_stack([np.ones_like(x), x, x * x, box])
    keep = np.ones(len(x), bool)
    for _ in range(3):
        co, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        r = y - X @ co
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
        new = np.abs(r) < 5 * s
        if new.sum() == keep.sum():
            break
        keep = new
    n = keep.sum(); s2 = np.sum(r[keep] ** 2) / (n - 4)
    cov = np.linalg.inv(X[keep].T @ X[keep]) * s2
    return float(co[3]), float(np.sqrt(cov[3, 3])), int(n), int(box[keep].sum())


def check_b():
    import slb_common as C
    res = {}
    for sec, n_ep in ((33, 9), (36, 10)):
        fn = C.spoc_ffi_path(sec)
        with fits.open(fn) as h:
            d = h[1].data; crowd = float(h[1].header["CROWDSAP"])
            t = np.array(d["TIME"], float); q = np.array(d["QUALITY"], int)
            sap = np.array(d["SAP_FLUX"], float); pdc = np.array(d["PDCSAP_FLUX"], float)
        tc = EPH_T0 + n_ep * EPH_P
        exp_d = float(np.nanmedian(np.diff(t)))
        half = 0.5 * CHORD_H / 24
        r = dict(file=os.path.basename(fn), crowdsap=crowd, t_box_btjd=tc, cadence_min=exp_d * 1440)
        for name, fl, share in (("sap_over_crowdsap", sap, crowd), ("pdcsap", pdc, 1.0), ("sap_uncorrected", sap, 1.0)):
            g = (q == 0) & np.isfinite(fl) & np.isfinite(t)
            tt = t[g]; ff = 1 + (fl[g] / np.nanmedian(fl[g]) - 1) / share
            A, eA, n, nin = box_quad(tt, ff, tc, half)
            # empirical error: same fit at event-free centres of this sector
            nulls = []
            for c in np.arange(tt.min() + 1.0, tt.max() - 1.0, 0.25):
                if abs(c - tc) < 0.6:
                    continue
                mm = np.abs(tt - c) < 1.0
                if mm.sum() < 0.85 * 2.0 / exp_d or np.max(np.diff(tt[mm])) > 0.12:
                    continue
                nulls.append(box_quad(tt, ff, c, half)[0])
            nulls = np.array(nulls)
            sig_null = float(1.4826 * np.median(np.abs(nulls - np.median(nulls)))) if len(nulls) > 5 else np.nan
            r[name] = dict(box_ppm=A * 1e6, err_white_ppm=eA * 1e6, err_empirical_ppm=sig_null * 1e6, n_null=int(len(nulls)), n_points=n, n_in_box=nin)
        res[f"S{sec}"] = r
    # conversion of the box height into peak height and K: plain limb-darkening chord average (small-lens limit)
    bj = JF["b_aRprior"]["summary"]["b"]["median"] if JF else 0.59
    mean_s, peak_s = chord_mean_shape(bj, 1800.0 / 86400, CHORD_H / 24)
    res["conversion"] = dict(b=bj, chord_mean_shape=mean_s, peak_shape=peak_s, note="box height = K x chord-mean of I(z)/<I> (30-min exposure smearing included)")
    boxes = np.array([res[s]["sap_over_crowdsap"]["box_ppm"] for s in ("S33", "S36")]); errs = np.array([res[s]["sap_over_crowdsap"]["err_empirical_ppm"] for s in ("S33", "S36")])
    wm = float(np.sum(boxes / errs ** 2) / np.sum(1 / errs ** 2)); we = float(1 / np.sqrt(np.sum(1 / errs ** 2)))
    res["combined"] = dict(box_ppm=wm, box_err_ppm=we, K_ppm=wm / mean_s, K_err_ppm=we / mean_s, peak_ppm=wm / mean_s * peak_s, peak_err_ppm=we / mean_s * peak_s,
                           dilution_correction_factor_mean=float(np.mean([1 / res[s]["crowdsap"] for s in ("S33", "S36")])))
    if JF:
        s = JF["b_aRprior"]["summary"]
        res["pipeline_joint_b_aRprior"] = dict(K_ppm=s["K_ppm"]["median"], K_minus=s["K_ppm"]["minus"], K_plus=s["K_ppm"]["plus"], peak_ppm=s["peak_ppm"]["median"],
                                               peak_minus=s["peak_ppm"]["minus"], peak_plus=s["peak_ppm"]["plus"])
        res["difference_peak_ppm"] = res["combined"]["peak_ppm"] - s["peak_ppm"]["median"]
        res["difference_peak_sigma"] = res["difference_peak_ppm"] / np.hypot(res["combined"]["peak_err_ppm"], 0.5 * (s["peak_ppm"]["minus"] + s["peak_ppm"]["plus"]))
    try:
        import pandas as pd
        et = pd.read_csv(os.path.join(HERE, "epochs_table.csv"))
        res["pipeline_single_epoch_K_ppm"] = {f"S{int(r.sector)}": [float(r.amp_ppm), float(r.amp_err_ppm)] for r in et.itertuples() if r.kind == "pulse" and r.sector in (33, 36)}
    except Exception as ex:
        res["pipeline_single_epoch_K_ppm"] = str(ex)
    return res


# ---------------------------------------------------------------------------------------------------------------- (c)
def check_c():
    import slb_data as D, slb_joint as J
    occ = {1.5: 11, 9.5: 34, 10.5: 37, 20.5: 66, 28.5: 90, 29.5: 93}
    pm = J.primary_map()
    half_mask = 0.17
    tt_all, rr_all, sg_all, ep_all, ex_all = [], [], [], [], []
    per = {}
    for n, sec in occ.items():
        s = D.series(sec, pm[("occ", n)])
        g = s["good"]; t = s["t"][g]; f = s["f"][g]
        tc = EPH_T0 + n * EPH_P + 35.0 / 1440            # mask centre only (nominal offset); the box centre is fitted below
        w = np.abs(t - tc) < 0.75
        # keep the continuous segment only
        ts = t[w]; fs = f[w]
        gaps = np.where(np.diff(ts) > 0.1)[0]
        lo, hi = ts.min(), ts.max()
        for i in gaps:
            if ts[i + 1] <= tc: lo = max(lo, ts[i + 1] + 0.1)
            elif ts[i] >= tc: hi = min(hi, ts[i])
        k = (ts >= lo) & (ts <= hi)
        ts, fs = ts[k], fs[k]
        oot = np.abs(ts - tc) > half_mask
        keep = oot.copy()
        for _ in range(3):
            co = np.polyfit(ts[keep] - tc, fs[keep], 2)
            r = fs / np.polyval(co, ts - tc) - 1
            sd = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
            keep = oot & (np.abs(r) < 5 * sd)
        ok = np.abs(r) < 5 * sd
        ts, r = ts[ok], r[ok]
        # red-noise factor: scatter of chord-length means of the out-of-event residuals / white expectation
        cad = np.median(np.diff(ts)); nb = max(2, int(round(CHORD_H / 24 / cad)))
        ro = r[np.abs(ts - tc) > half_mask]
        nseg = len(ro) // nb
        beta = 1.0
        if nseg >= 4:
            means = ro[:nseg * nb].reshape(nseg, nb).mean(axis=1)
            beta = max(1.0, float(np.std(means, ddof=1) / (np.std(ro, ddof=1) / np.sqrt(nb))))
        sig = np.std(ro, ddof=1) * beta
        ph = ts - (EPH_T0 + n * EPH_P)                   # days from phase 0.5 of the pulse ephemeris
        tt_all.append(ph); rr_all.append(r); sg_all.append(np.full(len(r), sig)); ep_all.append(np.full(len(r), n)); ex_all.append(np.full(len(r), s["exp_d"]))
        per[str(n)] = dict(sector=sec, product=pm[("occ", n)], n=int(len(r)), rms_ppm=float(np.std(ro, ddof=1) * 1e6), beta=beta)
    x = np.concatenate(tt_all); y = np.concatenate(rr_all); sg = np.concatenate(sg_all); ep = np.concatenate(ep_all); ex = np.concatenate(ex_all)

    def boxfrac(dx, half, e):
        """fraction of an exposure of length e centred at dx that falls inside the box |t| < half"""
        return np.clip((np.minimum(dx + 0.5 * e, half) - np.maximum(dx - 0.5 * e, -half)) / e, 0.0, 1.0)

    def scan(sel, width_h=CHORD_H):
        offs = np.arange(-60, 121, 1.0) / 1440
        best = None; chi = []; deps = []
        w = 1 / sg[sel] ** 2
        for o in offs:
            bx = boxfrac(x[sel] - o, 0.5 * width_h / 24, ex[sel])
            # depth and a constant level, weighted linear least squares
            Aw = np.array([[np.sum(w), np.sum(w * bx)], [np.sum(w * bx), np.sum(w * bx * bx)]]); bw = np.array([np.sum(w * y[sel]), np.sum(w * bx * y[sel])])
            co = np.linalg.solve(Aw, bw); cov = np.linalg.inv(Aw)
            res = y[sel] - co[0] - co[1] * bx
            chi.append(np.sum(w * res ** 2)); deps.append((-co[1], np.sqrt(cov[1, 1])))
        chi = np.array(chi); i = int(np.argmin(chi))
        # parabola through the chi2 minimum for the centre and its Delta chi2 = 1 interval
        inside = np.where(chi < chi[i] + 1.0)[0]
        # chi2 of a box against noisy data is jagged at the level of Delta chi2 ~ 1 per cadence entering or leaving the box:
        # the centre is taken from a parabola through chi2 over +-50 min (window re-centred once on the vertex)
        cen = offs[i] * 1440; pc = [0, 0, 0]
        for _ in range(3):
            j = np.where(np.abs(offs * 1440 - cen) <= 50)[0]
            pc = np.polyfit(offs[j] * 1440, chi[j], 2)
            if pc[0] <= 0:
                break
            cen = float(np.clip(-pc[1] / (2 * pc[0]), -10, 70))
        return dict(offset_min=float(cen), offset_err_parabola_min=float(1 / np.sqrt(pc[0])) if pc[0] > 0 else np.nan,
                    offset_grid_min=float(offs[i] * 1440), offset_lo_min=float(offs[inside[0]] * 1440), offset_hi_min=float(offs[inside[-1]] * 1440),
                    depth_ppm=float(deps[i][0] * 1e6), depth_err_ppm=float(deps[i][1] * 1e6), chi2_min=float(chi[i]), n=int(sel.sum()),
                    dchi2_vs_no_box=float(np.sum(w * (y[sel] - np.sum(w * y[sel]) / np.sum(w)) ** 2) - chi[i]))
    allsel = np.ones(len(x), bool)
    main = scan(allsel)
    jk = [scan(ep != n) for n in occ]
    ne = len(occ)
    jk_d = np.array([j["depth_ppm"] for j in jk]); jk_o = np.array([j["offset_min"] for j in jk])
    main["depth_jackknife_err_ppm"] = float(np.sqrt((ne - 1) / ne * np.sum((jk_d - jk_d.mean()) ** 2)))
    main["offset_jackknife_err_min"] = float(np.sqrt((ne - 1) / ne * np.sum((jk_o - jk_o.mean()) ** 2)))
    main["offset_err_dchi2_min"] = 0.5 * (main["offset_hi_min"] - main["offset_lo_min"])
    main["leave_one_out"] = {str(n): dict(depth_ppm=j["depth_ppm"], offset_min=j["offset_min"]) for n, j in zip(occ, jk)}
    main["width_free_scan"] = {f"{wh:.1f}h": dict(depth_ppm=(s := scan(allsel, wh))["depth_ppm"], offset_min=s["offset_min"], chi2=s["chi2_min"]) for wh in (4.0, 4.4, 4.8, 5.2, 5.6)}
    main["per_epoch"] = per
    main["box_width_h"] = CHORD_H
    main["note"] = ("offset = box centre minus (pulse ephemeris + P/2), observed (light-travel term included); box of fixed width averaged over each exposure; "
                    "offset and its error from a parabola through chi2 over +-50 min; depth quoted at the grid minimum, error at fixed centre")
    if JF:
        s = JF["a_free"]["summary"]
        main["pipeline_joint_a_free"] = dict(D_ppm=s["D_ppm"]["median"], D_minus=s["D_ppm"]["minus"], D_plus=s["D_ppm"]["plus"], offset_min=s["occ_offset_min"]["median"],
                                             offset_minus=s["occ_offset_min"]["minus"], offset_plus=s["occ_offset_min"]["plus"])
    return main


if __name__ == "__main__":
    which = sys.argv[1:] or ["a", "b", "c"]
    fn = os.path.join(HERE, "verify_independent.json")
    out = json.load(open(fn)) if os.path.exists(fn) else {}
    if "a" in which:
        print("(a) pulse model vs brute force, b = 0.6"); out["a_pulse_model"] = check_a()
        a = out["a_pulse_model"]
        print(f"   max |table - brute(source)| = {a['max_abs_diff_table_vs_brute_source_ppm']:.3f} ppm = {a['max_abs_diff_table_vs_brute_source_over_peak']:.2e} of the peak; "
              f"max |image - source| = {a['max_abs_diff_image_vs_source_ppm']:.2f} ppm; chord integral ratio {a['chord_integral_ratio_table_over_brute']:.5f}")
    if "b" in which:
        print("(b) box + quadratic amplitude, S33 and S36"); out["b_box_amplitude"] = check_b()
        print(json.dumps(out["b_box_amplitude"], indent=1)[:3000])
    if "c" in which:
        print("(c) folded occultation, plain box"); out["c_occultation"] = check_c()
        c = out["c_occultation"]
        print({k: v for k, v in c.items() if k not in ("per_epoch",)})
    json.dump(out, open(fn, "w"), indent=1)
