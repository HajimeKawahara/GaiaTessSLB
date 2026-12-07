"""Frame-generic version of the target's wavelength re-calibration and velocity procedure (validation work; own code).
The algorithms are those of the target analysis (../s12_lamp_drift.py, ../wavecal.py, ../s14_rv_orders.py, ../s16_rv_final.py,
../s15_telluric_zero.py); the functions of the target modules (rvfit, tellfit, templates, drs, wavecal, common) are imported
and used unchanged, and the pieces that exist only as script bodies there (lamp-drift cross-correlation and its 2-D Chebyshev
model, the segment loop, the clipped means) are transcribed here.  v04_regression.py verifies that this module reproduces the
stored target results.  Reference for every frame: the dispersion relation of the target's 2024-03-30 frame (epoch 3) and the
lamp-fibre spectrum of that same frame.
A 'label' is either a key of frames.FRAMES / frames.EXTRA or 'target_e1' | 'target_e2' | 'target_e3'."""
import os, sys, glob, json
import numpy as np
from numpy.polynomial import chebyshev as Ch
HERE = os.path.dirname(os.path.abspath(__file__))
import frames as F
if F.SPEC not in sys.path: sys.path.insert(1, F.SPEC)
from common import C_KMS, HERE as SPEC_HERE                      # target modules (read-only)
import drs, wavecal, rvfit, tellfit, templates as T
from astropy.io import fits

NPX = 4096; X = np.arange(NPX, dtype=float)
ALL = dict(F.FRAMES); ALL.update(F.EXTRA)
_EP = json.load(open(os.path.join(SPEC_HERE, "data", "epochs.json")))
_D = np.load(os.path.join(SPEC_HERE, "data", "dispersion_recovered.npz"))
BC3_HEADER = _EP[2]["barycorr_header_kms"]
GAIN = wavecal.GAIN

def is_target(label): return label.startswith("target_e")
def fpath(label, suffix):
    if is_target(label): return drs.path(int(label[-1]), suffix)
    g = glob.glob(os.path.join(F.frame_dir(label), f"r.FEROS.*.{suffix}.fits"))
    assert len(g) == 1, (label, suffix, g)
    return g[0]
def image(label, suffix):
    with fits.open(fpath(label, suffix)) as h:
        return np.array(h[0].data, float), h[0].header
def adp(label):
    """Phase-3 merged spectrum (wavelengths as delivered: air, barycentric by the pipeline) and primary header."""
    if is_target(label):
        import common
        fn = common.FILES[int(label[-1]) - 1]
    else: fn = F.adp_path(label)
    with fits.open(fn) as h:
        p = h[0].header; d = h[1].data
        return np.array(d["WAVE"][0], float), np.array(d["FLUX"][0], float), p

# ---------------------------------------------------------------- lamp drift (transcribed from ../s12_lamp_drift.py)
def prep(y):
    y = np.clip(y, 0, None)
    return np.log10(1 + y/np.maximum(np.median(y[y > 0]) if np.any(y > 0) else 1.0, 1e-9))
def seg_shift(a, b, smax=6.0, ds=0.1):
    x = np.arange(len(a), dtype=float); inner = slice(8, len(a) - 8)
    sh = np.arange(-smax, smax + ds/2, ds); cc = np.empty(len(sh))
    bb = b[inner] - b[inner].mean()
    for k, s in enumerate(sh):
        aa = np.interp(x[inner] - s, x, a); aa = aa - aa.mean()
        cc[k] = np.sum(aa*bb)/np.sqrt(np.sum(aa*aa)*np.sum(bb*bb))
    i = int(np.argmax(cc))
    if i < 2 or i > len(sh) - 3: return np.nan, cc[i]
    p = np.polyfit(sh[i-2:i+3], cc[i-2:i+3], 2)
    return -p[1]/(2*p[0]), cc[i]
def _vander(x, o):
    xn = 2*np.asarray(x, float)/(NPX - 1) - 1; on = 2*(np.clip(o, 6, 31) - 6)/25 - 1
    return np.stack([Ch.chebval(xn, np.eye(4)[i])*Ch.chebval(on, np.eye(3)[k])*np.ones_like(xn) for i in range(4) for k in range(3)], axis=-1)
_lamp3 = None
def measure_drift(label, ref_lamp=None, pk_min=0.9):
    """Pixel drift of the lamp-fibre spectrum of a frame relative to the reference (target epoch 3 unless ref_lamp is given).
    Returns dict with segment table r = [order, xc, shift, peak], good mask, 2-D model coefficients cf and residual MAD-sigma."""
    global _lamp3
    if ref_lamp is None:
        if _lamp3 is None: _lamp3 = drs.image(3, "1042")[0]
        ref_lamp = _lamp3
    lamp, _ = image(label, "1042")
    rows = []
    for o in range(1, 39):
        a = prep(ref_lamp[o]); b = prep(lamp[o])
        for xc in range(256, NPX - 255, 256):
            sl = slice(xc - 256, xc + 256)
            if np.sum(ref_lamp[o][sl] > 0) < 60 or np.sum(lamp[o][sl] > 0) < 60: continue
            s, pk = seg_shift(a[sl], b[sl])
            rows.append((o, xc, s, pk))
    r = np.array(rows)
    ok = np.isfinite(r[:, 2]) & (r[:, 3] > pk_min) & (r[:, 0] <= 31) & (r[:, 0] >= 6) & (r[:, 1] > 300) & (r[:, 1] < 3800)
    V = _vander(r[:, 1], r[:, 0])
    good = ok.copy(); sd = np.nan
    for _ in range(5):
        cf, *_ = np.linalg.lstsq(V[good], r[good, 2], rcond=None); rr = r[:, 2] - V @ cf
        sd = 1.4826*np.median(np.abs(rr[good])); good = ok & (np.abs(rr) < 4*max(sd, 0.005))
    red = (r[:, 0] > 31) & (r[:, 3] > pk_min) & np.isfinite(r[:, 2])
    return dict(seg=r, good=good, cf=cf, sd=float(sd), resid=rr, n_good=int(good.sum()), n_all=int(len(r)), n_ok=int(ok.sum()),
                median=float(np.median(r[good, 2])), model_min=float(np.min(V[good] @ cf)), model_max=float(np.max(V[good] @ cf)),
                red_median_resid=float(np.median(rr[red])) if red.any() else np.nan, n_red=int(red.sum()),
                median_peak=float(np.median(r[np.isfinite(r[:, 3]), 3])))
_drift = {}
def drift_cf(label):
    """Model coefficients of the lamp drift relative to target epoch 3; cached in out/drift_<label>.npz."""
    if label == "target_e3": return None
    label = getattr(F, "DRIFT_FROM", {}).get(label, label)
    grp = getattr(F, "WEAK_GROUP", {}).get(label)
    if grp is not None:
        if grp not in _drift:
            fn = os.path.join(F.OUT, f"drift_{grp}.npz")
            if not os.path.exists(fn):
                members = [l for l, g in F.WEAK_GROUP.items() if g == grp and os.path.isdir(F.frame_dir(l))]
                ds = [measure_drift_strong(l) for l in members]
                w = np.array([1/d["e_const_px"]**2 for d in ds]); cf = sum(wi*d["cf"] for wi, d in zip(w, ds))/w.sum()
                cf[0] -= F.STRONG_MINUS_NORMAL_PX
                np.savez(fn, cf=cf, members=np.array(members), const_px=np.array([d["const_px"] for d in ds]), e_const_px=np.array([d["e_const_px"] for d in ds]),
                         n_good=np.array([d["n_good"] for d in ds]), sd=np.array([d["sd"] for d in ds]), lamp_scale=np.array([d["lamp_scale"] for d in ds]))
            z = np.load(fn); _drift[grp] = {k: z[k] for k in z.files}
        return _drift[grp]["cf"]
    if label not in _drift:
        fn = os.path.join(F.OUT, f"drift_{label}.npz")
        if not os.path.exists(fn):
            d = measure_drift(label)
            np.savez(fn, **{k: v for k, v in d.items()})
        z = np.load(fn); _drift[label] = {k: z[k] for k in z.files}
    return _drift[label]["cf"]
def drift_info(label):
    drift_cf(label)
    if label in getattr(F, "WEAK_GROUP", {}): return None
    return _drift.get(getattr(F, "DRIFT_FROM", {}).get(label, label))
def drift_px(label, o, x=X):
    cf = drift_cf(label)
    if cf is None: return np.zeros_like(np.asarray(x, float))
    return _vander(x, o) @ cf

# ---------------------------------------------------------------- wavelengths and spectra (as ../wavecal.py)
def wave_topo(label, o, x=X):
    """Re-calibrated wavelengths in the observatory frame (air, Angstrom): epoch-3 dispersion relation shifted by the lamp drift."""
    c3 = _D["coef_e3_f1"][o]
    xx = x - drift_px(label, o, x)
    return Ch.chebval(2*xx/(NPX - 1) - 1, c3)/(1 + BC3_HEADER/C_KMS)
_cache = {}
def order(label, o, variant="1"):
    key = (label, variant)
    if key not in _cache:
        _cache[key] = (image(label, variant + "051")[0], image(label, variant + "041")[0])
    ff, raw = _cache[key]
    f = ff[o].copy(); r = raw[o]
    with np.errstate(divide="ignore", invalid="ignore"):
        var_raw = np.clip(r, 0, None)/GAIN + 9*1.7**2
        sig = np.where(r > 0, f*np.sqrt(var_raw)/np.maximum(r, 1e-9), np.inf)
    sig[~np.isfinite(sig) | (f <= 0)] = np.inf
    return wave_topo(label, o), f, sig

# ---------------------------------------------------------------- segment velocities (as ../s14_rv_orders.py)
SKY = [(l, 0.5) for l in (5577.338, 6300.304, 6363.776, 5889.951, 5895.924)]
SEG = 512
def segment_rvs(label, lgT, fT, v0, wave_func=None, orders=range(7, 31)):
    """Velocity (observatory frame for the re-calibrated wavelengths) per 512-pixel segment of each order.
    wave_func(label, o) -> wavelengths; default: re-calibrated.  Returns list of dict rows."""
    rows = []
    for o in orders:
        w, f, s = order(label, o)
        if wave_func is not None: w = wave_func(label, o)
        for k in range(NPX//SEG):
            sl = slice(k*SEG, (k + 1)*SEG)
            lo, hi = w[sl][0], w[sl][-1] + 1e-6
            if hi > 6957: continue
            r = rvfit.fit_chunk(w[sl], f[sl], lo, hi, lgT, fT, v0, ndeg=3, vwide=30, mask_obs=SKY, mask_rest=[(6707.8, 0.7)], min_pix=250)
            if r is None: continue
            r.update(order=o, seg=k, lam=float(np.mean(w[sl])), rv_topo=r["rv"])
            rows.append(r)
    return rows
def clipped(v, nsig=3.5):
    """Iterative MAD clipping (as in ../s16_rv_final.py)."""
    v = np.asarray(v, float); k = np.isfinite(v)
    for _ in range(10):
        med = np.median(v[k]); mad = 1.4826*np.median(np.abs(v[k] - med)); k2 = np.isfinite(v) & (np.abs(v - med) < nsig*max(mad, 1e-3))
        if np.all(k2 == k): break
        k = k2
    return k
def select(rows):
    """Selection of ../s16_rv_final.py: orders >= 9 (4114-6958 A) and S/N > 8. Returns dict keyed by (order, seg)."""
    return {(r["order"], r["seg"]): r for r in rows if r["order"] >= 9 and r["snr"] > 8}
def absolute(rows):
    """Clipped mean over segments (the estimator used for the target's reference epoch)."""
    d = select(rows); v = np.array([d[k]["rv_topo"] for k in sorted(d)]); lam = np.array([d[k]["lam"] for k in sorted(d)])
    k = clipped(v); vv = v[k]
    blue = lam[k] < 5400
    return dict(n_all=int(len(v)), n=int(k.sum()), mean=float(vv.mean()), sd=float(vv.std(ddof=1)), sem=float(vv.std(ddof=1)/np.sqrt(k.sum())),
                median=float(np.median(vv)), slope_per_1000A=float(np.polyfit(lam[k] - 5500, vv, 1)[0]*1000),
                blue_mean=float(vv[blue].mean()) if blue.any() else np.nan, red_mean=float(vv[~blue].mean()) if (~blue).any() else np.nan,
                n_blue=int(blue.sum()), n_red=int((~blue).sum()))
def relative(rows_e, rows_ref, rng):
    """Weighted mean of segment differences e - ref on identical segments (as the RV_e - RV_3 estimate of ../s16_rv_final.py)."""
    a = select(rows_e); b = select(rows_ref); keys = sorted(set(a) & set(b))
    d = np.array([a[k]["rv_topo"] - b[k]["rv_topo"] for k in keys]); ed = np.array([np.hypot(a[k]["e_formal"], b[k]["e_formal"]) for k in keys])
    lam = np.array([b[k]["lam"] for k in keys]); vref = np.array([b[k]["rv_topo"] for k in keys])
    k = clipped(d) & clipped(vref)
    w = 1/ed[k]**2; wm = np.sum(w*d[k])/np.sum(w); chi2 = np.sum(w*(d[k] - wm)**2); dof = k.sum() - 1
    ewm = np.sqrt(1/np.sum(w))*np.sqrt(max(chi2/dof, 1.0))
    bs = []
    for _ in range(4000):
        j = rng.integers(0, k.sum(), k.sum()); bs.append(np.sum(w[j]*d[k][j])/np.sum(w[j]))
    blue = lam[k] < 5400
    sl = np.polyfit(lam[k] - 5500, d[k], 1, w=np.sqrt(w))
    return dict(n=int(k.sum()), wmean=float(wm), e_wmean=float(ewm), redchi=float(chi2/dof), umean=float(d[k].mean()),
                usem=float(d[k].std(ddof=1)/np.sqrt(k.sum())), sd=float(d[k].std(ddof=1)), median=float(np.median(d[k])), boot=float(np.std(bs)),
                slope_per_1000A=float(sl[0]*1000), blue_mean=float(np.sum(w[blue]*d[k][blue])/np.sum(w[blue])),
                red_mean=float(np.sum(w[~blue]*d[k][~blue])/np.sum(w[~blue])))

# ---------------------------------------------------------------- templates
_tpl = {}
def template(teff=5600, logg=4.5, mh=0.0, vsini=4.0, vmac=3.0):
    key = (teff, logg, mh, vsini, vmac)
    if key not in _tpl: _tpl[key] = T.phx_broadened(teff, logg, mh, R=48000, vmac=vmac, vsini=vsini)
    return _tpl[key]
def template_red():
    """Target template extended to the red, exactly as built in ../s15_telluric_zero.py (for the telluric bands)."""
    if "red" not in _tpl:
        from common import vac_to_air, gauss_kernel_kms, rot_kernel_kms, macro_kernel_kms
        lgB, fB = template()
        wr = vac_to_air(np.load(SPEC_HERE + "/cache/phoenix/wave_vac_red.npy")); fr = np.load(SPEC_HERE + "/cache/phoenix/phxred_5600_4.5_+0.0.npy").astype(float)
        lgR = np.arange(np.log(6945.0), np.log(8940.0), T.DV_FINE/C_KMS); yR = np.interp(lgR, np.log(wr), fr)
        yR = T.conv(T.conv(T.conv(yR, gauss_kernel_kms(C_KMS/48000/2.354820045, T.DV_FINE)), macro_kernel_kms(3.0, T.DV_FINE)), rot_kernel_kms(4.0, T.DV_FINE))
        m = lgB < lgR[0]; _tpl["red"] = (np.concatenate([lgB[m], lgR]), np.concatenate([fB[m]*(yR[0]/fB[m][-1]), yR]))
    return _tpl["red"]

# ---------------------------------------------------------------- telluric bands (as ../s15_telluric_zero.py)
BANDS = [("O2 gamma", 27, 6274.0, 6322.0, True), ("O2 B", 30, 6864.0, 6956.0, True), ("H2O 7200 (o31)", 31, 7160.0, 7200.0, False),
         ("H2O 7200 (o32)", 32, 7166.0, 7340.0, False), ("O2 A (o33)", 33, 7592.0, 7678.0, False), ("O2 A (o34)", 34, 7660.0, 7705.0, False),
         ("H2O 8200 (o35)", 35, 8130.0, 8226.0, False), ("H2O 8200 (o36)", 36, 8228.0, 8350.0, False)]
def telluric_bands(label, vs0, bands=BANDS):
    lgT, fT = template_red(); out = {}
    for name, o, lo, hi, primary in bands:
        w, f, s = order(label, o)
        try:
            r = tellfit.fit(w, f, s, lo, hi, lgT, fT, vs0=vs0, ndeg=4, mask=[(6300.304, 0.5), (6363.776, 0.5)])
            out[name] = {k: float(r[k]) for k in ("v_s", "v_t", "alpha", "R", "e_v_s", "e_v_t", "e_R", "redchi", "depth")}
            out[name]["order"] = o; out[name]["primary"] = primary
        except Exception as ex:
            out[name] = dict(error=repr(ex)[:200], order=o, primary=primary)
    return out

# ---------------------------------------------------------------- times and barycentric corrections (as ../s03_times_barycorr.py)
def star_coord(star):
    """Gaia DR3 astrometry (epoch 2016.0) of the comparison stars from data/cat (v02_query_catalogues.py)."""
    from astropy.table import Table
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    import astropy.units as u
    gid = F.STARS[star]["gaia"]
    for fn in ("gaia_source.csv", "gaia_tauCet.csv", "gaia_HD72673.csv"):
        t = Table.read(os.path.join(F.DATA, "cat", fn), format="ascii.csv")
        m = np.array([int(x) == gid for x in t["source_id"]])
        if m.any():
            r = t[m][0]
            return SkyCoord(float(r["ra"])*u.deg, float(r["dec"])*u.deg, pm_ra_cosdec=float(r["pmra"])*u.mas/u.yr, pm_dec=float(r["pmdec"])*u.mas/u.yr,
                            distance=(1000/float(r["parallax"]))*u.pc, radial_velocity=0*u.km/u.s, obstime=Time(2016.0, format="jyear"))
    raise KeyError(star)
def epoch_info(label):
    """Mid-exposure BJD_TDB and barycentric correction recomputed with astropy from the Phase-3 header (same recipe as for the target)."""
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, EarthLocation
    import astropy.units as u
    from astropy.utils import iers
    iers.conf.auto_download = False; iers.conf.auto_max_age = None
    if is_target(label):
        e = _EP[int(label[-1]) - 1]
        return dict(bjd=e["bjd_tdb_mid"], bc=e["barycorr_astropy_kms"], bc_header=e["barycorr_header_kms"], mjd_mid=e["mjd_mid_utc"], exptime=e["exptime_s"],
                    airmass=e["airmass"], snr_header=e["snr_header"], wlc_nlines=e["wlc_nlines"], wlc_rms_A=e["wlc_rms_A"], wlc_name=e["wlc_name"], date_obs=e["date_obs"])
    w, f, p = adp(label)
    star = ALL[label][2]
    loc = EarthLocation.from_geodetic(lon=p["HIERARCH ESO TEL GEOLON"]*u.deg, lat=p["HIERARCH ESO TEL GEOLAT"]*u.deg, height=p["HIERARCH ESO TEL GEOELEV"]*u.m)
    mjd_mid = p["MJD-OBS"] + 0.5*p["EXPTIME"]/86400.0
    t = Time(mjd_mid, format="mjd", scale="utc", location=loc)
    try:
        c = star_coord(star).apply_space_motion(new_obstime=t); c = SkyCoord(c.ra, c.dec)
    except KeyError:
        c = SkyCoord(p["RA"]*u.deg, p["DEC"]*u.deg)         # telescope pointing (adequate to ~1 m/s per arcsec only if the pointing is on target)
    bjd = (t.tdb + t.light_travel_time(c, kind="barycentric")).jd
    bc = c.radial_velocity_correction(kind="barycentric", obstime=t).to(u.km/u.s).value
    return dict(bjd=float(bjd), bc=float(bc), bc_header=float(p["HIERARCH ESO DRS BARYCORR"]), mjd_mid=float(mjd_mid), exptime=float(p["EXPTIME"]),
                airmass=float(p["AIRMASS"]), snr_header=float(p["SNR"]), wlc_nlines=int(p["HIERARCH ESO PRO REC1 WLC QC FIB1 NLINSEL"]),
                wlc_rms_A=float(p["HIERARCH ESO PRO REC1 WLC QC FIB1 LINE RESIDRMS"]), wlc_name=str(p["HIERARCH ESO PRO REC1 WLC NAME"]), date_obs=str(p["DATE-OBS"]),
                object=str(p["OBJECT"]), tpl=str(p.get("HIERARCH ESO TPL ID")), ra_header=float(p["RA"]), dec_header=float(p["DEC"]))
def to_bary(v_topo, bc): return ((1 + v_topo/C_KMS)*(1 + bc/C_KMS) - 1)*C_KMS

# ---------------------------------------------------------------- weak-lamp frames (NOT the target procedure; see v06_weak_lamp.py)
def prep_strong(y, floor):
    """keep only the flux above a floor (strong lamp lines), log-compressed"""
    return np.log10(1 + np.clip(y - floor, 0, None)/floor)
def measure_drift_strong(label, floor_ref=2000.0, pk_min=0.7):
    """Drift from the strong lamp lines only, for frames whose calibration-lamp flux is too low for measure_drift().
    Reduced model: constant + linear in pixel + linear in order (orders 6-31).  Returns dict as measure_drift (cf padded to
    the 12-term basis so that drift_px() can be used unchanged)."""
    global _lamp3
    if _lamp3 is None: _lamp3 = drs.image(3, "1042")[0]
    ref = _lamp3
    lamp, _ = image(label, "1042"); lamp = np.where(np.abs(lamp) < 1e7, lamp, 0.0)
    sc = np.percentile(lamp[6:32], 99.5)/np.percentile(ref[6:32], 99.5)
    rows = []
    for o in range(6, 32):
        a = prep_strong(ref[o], floor_ref); b = prep_strong(lamp[o], max(floor_ref*sc, 30.0))
        for xc in range(256, NPX - 255, 256):
            sl = slice(xc - 256, xc + 256)
            if np.std(a[sl]) == 0 or np.std(b[sl]) == 0: continue
            s, pk = seg_shift(a[sl], b[sl]); rows.append((o, xc, s, pk))
    r = np.array(rows)
    ok = np.isfinite(r[:, 2]) & (r[:, 3] > pk_min) & (r[:, 1] > 300) & (r[:, 1] < 3800)
    V12 = _vander(r[:, 1], r[:, 0])
    # basis indices in the 4x3 product (i over x-degree, k over order-degree): constant (0,0) -> 0, x (1,0) -> 3, order (0,1) -> 1
    use = [0, 3, 1]; V = V12[:, use]
    good = ok.copy(); sd = np.nan
    for _ in range(6):
        c3, *_ = np.linalg.lstsq(V[good], r[good, 2], rcond=None); rr = r[:, 2] - V @ c3
        sd = 1.4826*np.median(np.abs(rr[good])); good = ok & (np.abs(rr) < 3.5*max(sd, 0.005))
    cf = np.zeros(12); cf[use] = c3
    cov = np.linalg.inv(V[good].T @ V[good])*np.var(rr[good], ddof=3)
    return dict(seg=r, good=good, cf=cf, sd=float(sd), resid=rr, n_good=int(good.sum()), n_all=int(len(r)), n_ok=int(ok.sum()),
                median=float(np.median(r[good, 2])), model_min=float(np.min(V[good] @ c3)), model_max=float(np.max(V[good] @ c3)),
                red_median_resid=np.nan, n_red=0, median_peak=float(np.median(r[np.isfinite(r[:, 3]), 3])), lamp_scale=float(sc),
                e_const_px=float(np.sqrt(cov[0, 0])), const_px=float(c3[0]))
