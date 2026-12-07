"""Uniform access to every photometric product: series(sector, product) returns times on a common system, relative flux
corrected for dilution, a quality mask and the exposure time.
Products: 'qlp' (QLP SAP), 'spoc_sap', 'spoc_pdc' (TESS-SPOC FFI), 's2_sap', 's2_pdc' (SPOC 2-minute),
          'own_ap3', 'own_ap5', 'own_ap7' (own FFI square-aperture photometry).
Time system: BJD_TDB - 2457000 of the target.  SPOC products carry the target-specific barycentric correction.  QLP time stamps
are later by 1.94 s (median over 9 sectors; 3.6 s in S6) and are shifted by -1.94 s.  TESScut time stamps carry the barycentric
correction of the FFI reference pixel and differ from the target times by -36 to +44 s, drifting by several seconds through a
sector; they are mapped onto the SPOC (or shifted QLP) time stamps of the same cadences with a straight-line fit.
"""
import os, json
import numpy as np
from slb_common import *

_DIL = None
_CACHE = {}
QLP_SHIFT_D = -1.94 / 86400.0
PRODUCTS = ["qlp", "spoc_sap", "spoc_pdc", "s2_sap", "s2_pdc", "own_ap3", "own_ap5", "own_ap7"]
LABEL = {"qlp": "QLP SAP", "spoc_sap": "TESS-SPOC SAP", "spoc_pdc": "TESS-SPOC PDCSAP", "s2_sap": "SPOC 2-min SAP",
         "s2_pdc": "SPOC 2-min PDCSAP", "own_ap3": "own FFI 3x3", "own_ap5": "own FFI 5x5", "own_ap7": "own FFI 7x7"}


def dilution():
    global _DIL
    if _DIL is None:
        _DIL = json.load(open(os.path.join(HERE, "dilution.json")))
    return _DIL


def _time_map(t_own, t_ref):
    """straight-line map of TESScut times onto reference times of the same cadences"""
    ok = np.isfinite(t_own)
    tr = t_ref[np.isfinite(t_ref)]
    i = np.searchsorted(tr, t_own[ok]).clip(1, len(tr) - 1)
    near = np.where(np.abs(tr[i] - t_own[ok]) < np.abs(tr[i - 1] - t_own[ok]), tr[i], tr[i - 1])
    d = near - t_own[ok]
    cad = np.nanmedian(np.diff(t_own[ok]))
    m = np.abs(d) < 0.4 * cad
    if m.sum() < 20:
        return t_own, np.nan, 0
    co = np.polyfit(t_own[ok][m] - np.mean(t_own[ok][m]), d[m], 1)
    corr = np.polyval(co, t_own - np.mean(t_own[ok][m]))
    resid = d[m] - np.polyval(co, t_own[ok][m] - np.mean(t_own[ok][m]))
    return t_own + corr, float(np.median(d[m]) * 86400), float(np.std(resid) * 86400)


_QBAD = {}


def qlp_flagged(sector, t):
    """True where a time stamp falls inside a cadence flagged by QLP (quality bit 2^30: pointing / scattered light)."""
    if sector not in _QBAD:
        q = load_qlp(sector)
        if q is None:
            _QBAD[sector] = (np.zeros(0), 0.0)
        else:
            ok = np.isfinite(q["t"])
            _QBAD[sector] = (np.sort(q["t"][ok & (q["q"] != 0)] + QLP_SHIFT_D), 0.5 * cadence_days(q["t"]))
    tb, half = _QBAD[sector]
    out = np.zeros(len(t), bool)
    if len(tb) == 0:
        return out
    tt = np.where(np.isfinite(t), t, -1e9)
    i = np.searchsorted(tb, tt).clip(1, len(tb) - 1)
    d = np.minimum(np.abs(tb[i] - tt), np.abs(tb[i - 1] - tt))
    return d <= half * 1.02


def series(sector, product, qlp_mask=True):
    """dict(t, f, good, exp_d, share, raw) or None.  f = 1 + (flux/median - 1)/share.
    good = finite, pipeline quality word 0, and (qlp_mask) not inside a cadence flagged by QLP: the QLP flags are applied to
    EVERY product as an independent, signal-blind record of pointing excursions and scattered light."""
    key = (sector, product, qlp_mask)
    if key in _CACHE:
        return _CACHE[key]
    D = dilution().get(str(sector), {})
    out = None
    if product == "qlp":
        q = load_qlp(sector)
        if q is not None:
            # QLP flags: bit 2^30 marks cadences rejected by QLP (scattered light / pointing); kept as "bad"
            share = float(D.get("qlp_share_adopted", 1.0) or 1.0)
            out = dict(t=q["t"] + QLP_SHIFT_D, raw=q["f"], good=(q["q"] == 0) & np.isfinite(q["f"]) & np.isfinite(q["t"]),
                       exp_d=cadence_days(q["t"]), share=share, share_known=False, camera=q["camera"], ccd=q["ccd"],
                       note="QLP aperture " + q["bestap"] + f", share {share:.3f}")
    elif product in ("spoc_sap", "spoc_pdc", "s2_sap", "s2_pdc"):
        s = load_spoc_ffi(sector) if product.startswith("spoc") else load_spoc_2min(sector)
        if s is not None:
            col = "sap" if product.endswith("sap") else "pdc"
            share = s["crowdsap"] if col == "sap" else 1.0
            out = dict(t=s["t"], raw=s[col], good=(s["q"] == 0) & np.isfinite(s[col]) & np.isfinite(s["t"]), exp_d=cadence_days(s["t"]),
                       share=share, share_known=True, camera=s["camera"], ccd=s["ccd"],
                       note=f"CROWDSAP {s['crowdsap']:.4f}, {s['npix']} px")
    elif product.startswith("own_"):
        ap = product.split("_")[1]
        o = load_own(sector)
        if o is not None and ("lc_" + ap) in o:
            ref = load_spoc_ffi(sector)
            tref = ref["t"] if ref is not None else None
            if tref is None:
                q = load_qlp(sector)
                tref = q["t"] + QLP_SHIFT_D if q is not None else None
            if tref is not None:
                t, dmed, drms = _time_map(o["t"], tref)
            else:
                t, dmed, drms = o["t"], np.nan, np.nan
            share = D["own"][ap]
            out = dict(t=t, raw=o["lc_" + ap], good=(o["q"] == 0) & np.isfinite(o["lc_" + ap]) & np.isfinite(t), exp_d=cadence_days(o["t"]),
                       share=share, share_known=True, camera=o["meta"]["camera"], ccd=o["meta"]["ccd"],
                       note=f"scene share {share:.3f}; time map {dmed:+.1f} s (rms {drms:.1f} s)", bkg=o["bkg0"], cenx=o["cenx"], ceny=o["ceny"],
                       time_shift_s=dmed)
    if out is not None:
        out["good_pipeline"] = out["good"].copy()
        if qlp_mask and product != "qlp":
            out["good"] = out["good"] & ~qlp_flagged(sector, out["t"])
        g = out["good"]
        if g.sum() < 50:
            out["usable"] = False
            med = np.nanmedian(out["raw"])
        else:
            out["usable"] = True
            med = np.nanmedian(out["raw"][g])
        out["f"] = 1.0 + (out["raw"] / med - 1.0) / out["share"]
        out["sector"] = sector; out["product"] = product
    _CACHE[key] = out
    return out


def available(sector):
    return [p for p in PRODUCTS if series(sector, p) is not None and series(sector, p)["usable"]]
