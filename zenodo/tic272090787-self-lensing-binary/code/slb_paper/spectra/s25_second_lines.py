"""Search for a second set of absorption lines.  For each epoch the primary is modelled (PHOENIX at the fitted parameters,
fixed velocity, Legendre continuum per 512-pixel segment) and the fractional residuals are regressed against a second,
velocity-shifted template (PHOENIX 5000 K, log g 4.5, [M/H] +0.5, the coolest grid model) on a velocity grid:
alpha(v) = flux ratio of a secondary with such lines.  Injection-recovery calibrates the response.  A 0.6 Msun main-sequence
companion would move in antiphase with K2 = K1 M1/M2 and be separated from the primary by ~43 and ~56 km/s at epochs 1, 2.
Output: data/second_lines.json, plots/second_lines.png.     Run with python -I."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json
from numpy.polynomial import legendre as L
from astropy.io import fits
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
import templates as T, specfit as SF, wavecal
raw = json.load(open(HERE + "/data/params_fit_raw.json")); PST = raw["star_joint"]
rv = json.load(open(HERE + "/data/rv_final.json")); R0 = rv["nominal"]; orb = json.load(open(HERE + "/data/orbit_fit.json"))
ep = json.load(open(HERE + "/data/epochs.json"))
VAPP = [R0["rv3_topo"] + R0["d1"]["wmean"], R0["rv3_topo"] + R0["d2"]["wmean"], R0["rv3_topo"]]
lg = T.loggrid(4400, 6940)
def interp_native(p):
    wa = np.log(T.wave_air()); wt = SF._WT(p["teff"]); wg = SF._WG(p["logg"]); wz = SF._WZ(p["mh"]); y = np.zeros(len(wa))
    for a, t in enumerate(SF.TEFF):
        for b, g in enumerate(SF.LOGG):
            for c, z in enumerate(SF.MH):
                w = wt[a]*wg[b]*wz[c]
                if abs(w) > 1e-6: y += w*SF.native(t, g, z)
    return np.interp(lg, wa, y)
kern = np.convolve(gauss_kernel_kms(6.3/2.3548, T.DV_FINE), macro_kernel_kms(2.7, T.DV_FINE))
prim = T.conv(interp_native(PST), np.convolve(kern, rot_kernel_kms(1.5, T.DV_FINE)))
sec = T.conv(interp_native(dict(teff=5000, logg=4.5, mh=0.5)), np.convolve(kern, rot_kernel_kms(2.0, T.DV_FINE)))
# normalised line spectrum of the secondary template: t = T/continuum - 1 (running upper envelope over 3 A)
from scipy.ndimage import maximum_filter1d, uniform_filter1d
n3 = int(3.0/5500*C_KMS/T.DV_FINE); env = uniform_filter1d(maximum_filter1d(sec, n3), n3); tsec = sec/env - 1
_d = fits.getdata(HERE + "/cache/skycalc/skytable_lasilla_am1.5_pwv3.5_air_R300000.fits"); _lam = np.array(_d["lam"], float)*10; _tm = np.array(_d["trans_ma"], float)
_lg = np.arange(np.log(_lam[0]), np.log(_lam[-1]), 0.5/C_KMS); _t = T.conv(np.interp(_lg, np.log(_lam), _tm)**2.5, gauss_kernel_kms(6.4/2.3548, 0.5))
VG = np.arange(-200.0, 300.01, 2.0)            # barycentric velocity grid of the hypothetical secondary
K1 = orb["B_feros_gaia_dt0"]["K1"]; gam = orb["B_feros_gaia_dt0"]["gamma"]
def run(inject=None):
    """inject: (alpha, K2 scale M1/M2) -> add alpha * tsec at the antiphase velocity. Returns alpha(v) per epoch and its error."""
    res = []
    for i in range(3):
        bc = ep[i]["barycorr_astropy_kms"]; num = np.zeros(len(VG)); den = np.zeros(len(VG))
        v1 = rv["epochs"][i]["rv_bary"]
        for o in range(13, 31):
            w, f, s = wavecal.order(i + 1, o)
            for k in range(8):
                sl = slice(k*512 + (80 if k == 0 else 0), (k + 1)*512 - (80 if k == 7 else 0))
                ww, ff, ss = w[sl], f[sl], s[sl]
                if ww[-1] > 6930 or ww[0] < 4420: continue
                ok = np.isfinite(ss) & (ff > 0) & (np.interp(np.log(ww), _lg, _t, left=1, right=1) > 0.985)
                for c0 in (5577.338, 6300.304, 6363.776, 5889.951, 5895.924): ok &= np.abs(ww - c0) > 0.4
                wr = ww/(1 + VAPP[i]/C_KMS); ok &= np.abs(wr - 6707.8) > 0.8
                if ok.sum() < 250: continue
                tp = np.interp(np.log(wr), lg, prim); x = np.linspace(-1, 1, len(ww))
                if inject is not None:
                    v2 = gam - inject[1]*(v1 - gam)
                    ts = np.interp(np.log(ww) - np.log1p((v2 - bc)/C_KMS), lg, tsec)
                    ff = ff*(1 + inject[0]*ts)                  # secondary lines added relative to the (primary-dominated) continuum
                A = np.stack([tp*L.legval(x, np.eye(4)[j]) for j in range(4)], axis=1)
                good = ok.copy()
                for _ in range(3):
                    cf, *_r = np.linalg.lstsq(A[good]/ss[good, None], ff[good]/ss[good], rcond=None); mod = A @ cf
                    r = ff/mod - 1; sr = ss/mod; sc = 1.4826*np.median(np.abs(r[good]/sr[good])); good = ok & (np.abs(r/sr) < 5*sc)
                wgt = np.where(good, 1/(sr*sc)**2, 0.0)
                for j, v in enumerate(VG):
                    ts = np.interp(np.log(ww) - np.log1p((v - bc)/C_KMS), lg, tsec); ts = ts - np.sum(wgt*ts)/np.sum(wgt)
                    num[j] += np.sum(wgt*r*ts); den[j] += np.sum(wgt*ts*ts)
        res.append((num/den, 1/np.sqrt(den)))
    return res
base = run()
out = dict(vgrid=VG.tolist(), template_secondary="PHOENIX 5000 K, log g 4.5, [M/H] +0.5", epochs=[])
M1, M2 = 0.94, 0.60; q = M1/M2
fig, ax = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
inj = run(inject=(0.05, q))
for i in range(3):
    a, e = base[i]; v1 = rv["epochs"][i]["rv_bary"]; v2 = gam - q*(v1 - gam)
    far = np.abs(VG - v1) > 30                                    # away from the primary's own (mismatch) residual peak
    sd = float(1.4826*np.median(np.abs(a[far] - np.median(a[far])))); off = float(np.median(a[far]))
    j2 = int(np.argmin(np.abs(VG - v2))); a2 = float(a[j2] - off)
    rec = float(inj[i][0][j2] - a[j2])                            # recovered amplitude of the 5 per cent injection at v2
    eff = rec/0.05
    out["epochs"].append(dict(epoch=i + 1, v_primary=v1, v_secondary_expected=v2, separation=v2 - v1, alpha_at_v2=a2, sd_alpha=sd, formal=float(np.median(e)),
                              injected=0.05, recovered=rec, response=eff, alpha_at_v2_corrected=a2/eff if eff > 0 else None, ul3_corrected=(max(a2, 0) + 3*sd)/eff if eff > 0 else None,
                              max_abs_alpha_far=float(np.max(np.abs(a[far] - off))), v_at_max_far=float(VG[far][np.argmax(np.abs(a[far] - off))])))
    print(f"epoch {i+1}: v1 = {v1:.1f}, expected v2 (M2 = 0.60 Msun MS star) = {v2:.1f} km/s (separation {v2-v1:+.1f}); alpha(v2) = {a2:+.4f}, scatter of alpha(v) {sd:.4f} (formal {np.median(e):.4f}); injection 0.050 -> recovered {rec:.4f} (response {eff:.2f}); 3-sigma upper limit on the flux ratio {out['epochs'][-1]['ul3_corrected']:.3f}; largest |alpha| elsewhere {out['epochs'][-1]['max_abs_alpha_far']:.4f} at {out['epochs'][-1]['v_at_max_far']:.0f} km/s")
    ax[i].plot(VG, a - off, "k", lw=1, label=f"epoch {i+1}"); ax[i].plot(VG, inj[i][0] - off, "C1", lw=0.8, label="with 5% secondary injected at antiphase velocity")
    ax[i].axvline(v1, color="C0", ls=":"); ax[i].axvline(v2, color="C3", ls="--"); ax[i].axhspan(-3*sd, 3*sd, color="0.85"); ax[i].set_ylabel("alpha (flux ratio)"); ax[i].legend(fontsize=7)
ax[2].set_xlabel("barycentric velocity of a hypothetical secondary [km/s]"); fig.tight_layout(); fig.savefig(HERE + "/plots/second_lines.png", dpi=90)
u = [e_["ul3_corrected"] for e_ in out["epochs"][:2] if e_["ul3_corrected"]]
out["flux_ratio_ul3_epochs12"] = float(np.max(u)) if u else None
# expected flux ratio of a 0.6 Msun main-sequence star (M_V ~ 8.1 K7V vs primary M_V = G - DM ~ 5.2): order-of-magnitude statement only
out["expected_ms_companion_flux_ratio_V"] = "about 0.05-0.08 (K7-M0 dwarf, M_V ~ 8.0-8.5, against M_V ~ 5.2); stronger lines than the 5000 K template"
json.dump(out, open(HERE + "/data/second_lines.json", "w"), indent=1)
