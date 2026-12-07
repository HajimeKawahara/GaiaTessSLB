"""Joint model of all pulse and occultation epochs: data set builder, likelihood with per-epoch polynomial baselines
marginalised analytically, priors, a stretch-move ensemble sampler (Goodman & Weare 2010; own implementation), convergence
diagnostics and derived quantities.

Parameter vector (fit "geom = chord"):  th = [T_ref, P, H, u1, u2, Tch, b, D, h, k]
  T_ref  time of inferior conjunction of the white dwarf (mid-pulse) at epoch N_REF [BTJD]
  P      period [d]
  H      pulse height at mid-pulse, H = K x S(b), dilution corrected [ppm]; sampled instead of the amplitude parameter
         K = (2 R_E^2 - R_WD^2)/R1^2 because H is what the data fix (K and b are degenerate along H = const).
         The prior is kept uniform in K by the Jacobian term -ln S(b) in lnprior.
  u1,u2  quadratic limb darkening of the star in the TESS band
  Tch    pulse chord duration, limb to limb for the lens centre, 2 tau sqrt(1-b^2) [h]
  b      impact parameter of the pulse chord
  D      occultation depth F_WD/F_total [ppm]
  h, k   e cos(omega), e sin(omega) (omega of the visible star)
Fit "geom = aR": Tch is replaced by a/R1.
Baselines: for each epoch the polynomial coefficients are linear; with flat priors their marginalisation is exact and equals
profiling:  chi2_e = |(1 - Q Q^T)(y - m)|^2 / sigma_e^2 with Q an orthonormal basis of the polynomial columns.
Noise: sigma_e = (rms of the residuals of that epoch about the nominal fit) x beta_e, beta_e = red-noise inflation of the same
statistic at event-free positions of the same sector and product (s05_assemble.py).
"""
import os, json
import numpy as np
import pandas as pd
import slb_model as M
import slb_data as D
import slb_fit as F
from slb_common import HERE, T0_INI, P_INI, M1_FIN, R1_FIN, RWD_RSUN_FIN, scale

N_REF = 12                                           # reference epoch (near the weighted centre of the pulse epochs)
# light-travel term with the final values (M1 = 1.00, M2 = 0.62, a = 0.425 AU): +1.66 min, occultation observed later than
# pure geometry (was +1.48 min with the provisional M1 = 0.94, M2 = 0.61, a = 0.419 AU)
LTT_D = M.ltt_delay_days(scale()["a_AU"][0], M1_FIN, scale()["M2"][0])
RWD = RWD_RSUN_FIN / R1_FIN                           # 0.01391 (was 0.0125/0.905 = 0.01381)
NAMES = ["T_ref", "P", "H_ppm", "u1", "u2", "G", "b", "D_ppm", "ecosw", "esinw"]      # G = Tch [h] (geom chord) or a/R1 (geom aR)
HALF_EVT = 0.17                                      # model is evaluated only within this distance of the event centre [d]
_EP = None
_LD = None


def epoch_table():
    global _EP
    if _EP is None:
        _EP = pd.read_csv(os.path.join(HERE, "epoch_products.csv"))
    return _EP


def ld_prior():
    global _LD
    if _LD is None:
        _LD = json.load(open(os.path.join(HERE, "ld_prior.json")))
        _LD["icov"] = np.linalg.inv(np.array(_LD["cov_prior"]))
    return _LD


def primary_map():
    ep = epoch_table()
    return {(r.kind, r.epoch): r["product"] for _, r in ep[ep.primary.astype(bool)].iterrows()}


def beta_of(kind, epoch, product):
    ep = epoch_table()
    r = ep[(ep.kind == kind) & (ep.epoch == epoch) & (ep["product"] == product) & ep.usable.astype(bool)]
    if len(r) and np.isfinite(r.beta.iloc[0]):
        return float(max(r.beta.iloc[0], 1.0))
    return 1.5


class Epoch:
    pass


def build(product_map=None, window=1.0, order="bic", detrend="poly", exclude=(), beta_scale=True, verbose=False, inject=None,
          qlp_mask_exempt=(("occ", 27.5),)):
    """List of Epoch objects.  product_map: {(kind, epoch): product}; missing entries fall back to the primary product.
    order: 'bic' or an integer.  detrend: 'poly' or 'biweight' (wotan biweight, 1-d window, events masked, then order 0).
    inject: optional function(kind, epoch, t, exp_d) -> fractional signal added to the data (injection tests).
    Cadences flagged by QLP are removed from every product, except for the epochs in qlp_mask_exempt (the sector-87
    occultation, entirely flagged, which is not part of the main sample and is only fitted in a labelled variant).
    Windows are restricted to the continuous data segment around the event (slb_fit.segment_limits)."""
    pm = primary_map()
    if product_map:
        pm.update(product_map)
    out = []
    for kind, epn, sec, tc in F.event_list():
        if (kind, epn) in exclude:
            continue
        prod = pm.get((kind, epn))
        qm = (kind, epn) not in qlp_mask_exempt
        s = D.series(sec, prod, qlp_mask=qm) if prod else None
        if s is None or not s["usable"]:
            prod = primary_map()[(kind, epn)]; s = D.series(sec, prod, qlp_mask=qm)       # fall back to the primary product
        g = s["good"]
        t, f = s["t"][g], s["f"][g].copy()
        if inject is not None:
            f = f + inject(kind, epn, t, s["exp_d"])
        if detrend == "biweight":
            from wotan import flatten
            mask = np.zeros(len(t), bool)
            for c in F.all_event_centres():
                mask |= np.abs(t - c) < 0.16
            _, trend = flatten(t[~mask], f[~mask], method="biweight", window_length=1.0, edge_cutoff=0.0, break_tolerance=0.3, return_trend=True)
            ok = np.isfinite(trend)
            tr = np.interp(t, t[~mask][ok], trend[ok])
            f = f / tr
        m = np.abs(t - tc) < window
        if m.sum() < 15 or (np.abs(t - tc) < 0.1).sum() * s["exp_d"] < 0.1:
            continue
        lo, hi = F.segment_limits(t, tc, window)
        tm = np.zeros(len(t)); mm = np.abs(t - tc) < window + 0.02
        tm[mm] = (F.pulse_template if kind == "pulse" else F.occ_template)(t[mm], tc, s["exp_d"])
        sign = 1.0 if kind == "pulse" else -1.0
        fixed = 0 if detrend == "biweight" else (None if order == "bic" else int(order))
        r = F.best_order_fit(t, f, tc, tm, lo, hi, sign=sign, fixed=fixed)
        if r is None:
            continue
        e = Epoch()
        e.kind, e.epoch, e.sector, e.product, e.tc_nom = kind, epn, sec, prod, tc
        e.t = t[r["idx"]]; e.y = f[r["idx"]]; e.exp_d = s["exp_d"]; e.order = r["order"]; e.sw = r["rms"]
        e.beta = beta_of(kind, epn, prod) if beta_scale else 1.0
        e.sig = e.sw * e.beta
        e.camera, e.ccd, e.share = s["camera"], s["ccd"], s["share"]
        X = F.poly_design(e.t - tc, e.order)
        e.Q, _ = np.linalg.qr(X)
        e.yp = e.y - e.Q @ (e.Q.T @ e.y)
        e.yp2 = float(e.yp @ e.yp)
        e.ie = np.where(np.abs(e.t - tc) < HALF_EVT)[0]
        e.Qe = e.Q[e.ie]; e.ype = e.yp[e.ie]; e.te = e.t[e.ie]
        e.off = M.subsample_offsets(e.exp_d)
        e.tsub = (e.te[:, None] + e.off[None, :])
        e.n = len(e.t); e.A_nom = r["A"]; e.eA_nom = r["eA"]; e.lo, e.hi = lo, hi
        out.append(e)
        if verbose:
            print(f"  {kind:5s} n={epn:5.1f} S{sec:<3d} {prod:8s} n={e.n:4d} order {e.order} rms {1e6*e.sw:5.0f} ppm beta {e.beta:.2f} A_nom {1e6*r['A']:6.0f} +- {1e6*r['eA']*e.beta:4.0f}")
    return out


def unpack(th, geom="chord", aR_fixed=None):
    """-> dict of physical quantities used by the model"""
    T_ref, P, H, u1, u2, g, b, Dp, h, k = th
    # amplitude parameter from the pulse height: K = H / S(b); S depends on K only through the limb-crossing width (1e-3)
    S0 = float(M.ld_profile(np.array([b]), u1, u2)[0])
    K = H / max(S0, 1e-6)
    S1 = float(F.table().shape(np.array([b]), K * 1e-6, u1, u2)[0])
    K = H / max(S1, 1e-6)
    e2 = h * h + k * k
    se = np.sqrt(max(1 - e2, 1e-9))
    if geom == "chord":
        tau_p = (g / 24.0) / (2 * np.sqrt(max(1 - b * b, 1e-9)))
        aR = P * se / (2 * np.pi * tau_p * (1 + k))
    else:
        aR = aR_fixed if aR_fixed is not None else g
        tau_p = P * se / (2 * np.pi * aR * (1 + k))
    tau_p, bp, tau_o, bo, dt = M.conj_geometry(P, aR, b, h, k)
    return dict(T_ref=T_ref, P=P, K=K * 1e-6, u1=u1, u2=u2, b=b, D=Dp * 1e-6, h=h, k=k, aR=aR, tau_p=tau_p, tau_o=tau_o, bo=bo,
                dt_oc=dt + LTT_D, S_b=S1, H=H * 1e-6, Tch_h=2 * tau_p * np.sqrt(max(1 - b * b, 0.0)) * 24)


def model_event(e, p, tab):
    if e.kind == "pulse":
        tc = p["T_ref"] + (e.epoch - N_REF) * p["P"]
        x = (e.tsub - tc) / p["tau_p"]
        z = np.sqrt(x * x + p["b"] ** 2)
        return p["K"] * tab.shape(z.ravel(), p["K"], p["u1"], p["u2"]).reshape(z.shape).mean(axis=1)
    tc = p["T_ref"] + (e.epoch - 0.5 - N_REF) * p["P"] + p["dt_oc"]
    x = (e.tsub - tc) / p["tau_o"]
    z = np.sqrt(x * x + p["bo"] ** 2)
    return -p["D"] * M.disc_overlap_fraction(z.ravel(), RWD).reshape(z.shape).mean(axis=1)


def chi2(th, data, geom="chord", aR_fixed=None, per_epoch=False):
    return chi2_p(unpack(th, geom, aR_fixed), data, per_epoch)


def lnprior(th, geom="chord", aR_prior=None, k_prior=None, p=None):
    """Flat in T_ref, P, K, D, e cos w, e sin w, b in [0, 1) and in the chord duration (geom chord) or a/R1 (geom aR);
    Gaussian in (u1, u2); optional Gaussian priors on a/R1 and on e sin w."""
    T_ref, P, H, u1, u2, g, b, Dp, h, k = th
    if not (0.0 <= b < 0.98 and -500 < Dp < 3000 and abs(h) < 0.02 and abs(k) < 0.5 and 100 < H < 3000):
        return -np.inf
    if not (u1 > 0 and u1 + u2 < 1 and u1 + 2 * u2 > 0):
        return -np.inf
    if geom == "chord":
        if not (3.0 < g < 7.0):
            return -np.inf
    else:
        if not (20.0 < g < 400.0):
            return -np.inf
    if abs(T_ref - (T0_INI + N_REF * P_INI)) > 0.2 or abs(P - P_INI) > 0.02:
        return -np.inf
    p = p or unpack(th, geom)
    if not (300e-6 < p["K"] < 1650e-6) or not np.isfinite(p["tau_p"]) or p["tau_p"] <= 0 or p["tau_o"] <= 0:
        return -np.inf
    if geom == "aR" and not (3.0 < p["Tch_h"] < 7.0):
        return -np.inf
    L = ld_prior()
    d = np.array([u1 - L["u1"], u2 - L["u2"]])
    lp = -0.5 * d @ L["icov"] @ d
    lp += -np.log(p["S_b"])                               # Jacobian dK/dH: uniform prior in K
    if aR_prior is not None:
        lp += -0.5 * ((p["aR"] - aR_prior[0]) / aR_prior[1]) ** 2
    if k_prior is not None:
        lp += -0.5 * ((k - k_prior[0]) / k_prior[1]) ** 2
    return lp


def chi2_p(p, data, per_epoch=False):
    tab = F.table()
    tot = 0.0; parts = []
    for e in data:
        m = model_event(e, p, tab)
        qm = e.Qe.T @ m
        c = (e.yp2 - 2.0 * (e.ype @ m) + m @ m - qm @ qm) / e.sig ** 2
        tot += c
        if per_epoch:
            parts.append(c)
    return (tot, np.array(parts)) if per_epoch else tot


def lnprob(th, data, geom="chord", aR_prior=None, k_prior=None, aR_fixed=None):
    T_ref, P, H, u1, u2, g, b, Dp, h, k = th
    if not (0.0 <= b < 0.98 and u1 > 0 and u1 + u2 < 1 and u1 + 2 * u2 > 0 and abs(k) < 0.5 and abs(h) < 0.02 and 100 < H < 3000 and g > 0):
        return -np.inf
    p = unpack(th, geom, aR_fixed)
    lp = lnprior(th, geom, aR_prior, k_prior, p)
    if not np.isfinite(lp):
        return -np.inf
    return lp - 0.5 * chi2_p(p, data)


# ----------------------------------------------------------------------------------------------------------------------
def ensemble(lnp, p0, nsteps, rng, a=2.0, thin=1, progress=None):
    """Affine-invariant stretch-move ensemble sampler (Goodman & Weare 2010), two half-ensembles updated in turn.
    p0: (nwalkers, ndim).  Returns chain (nsteps//thin, nwalkers, ndim), lnp chain, acceptance fraction."""
    nw, nd = p0.shape
    assert nw % 2 == 0 and nw >= 2 * nd
    x = p0.copy()
    lp = np.array([lnp(v) for v in x])
    chain = np.zeros((nsteps // thin, nw, nd)); lchain = np.zeros((nsteps // thin, nw))
    nacc = 0
    half = nw // 2
    for it in range(nsteps):
        for s in (0, 1):
            ia = np.arange(half) + s * half; ib = np.arange(half) + (1 - s) * half
            zz = ((a - 1.0) * rng.random(half) + 1.0) ** 2 / a
            partners = x[rng.choice(ib, half)]
            prop = partners + zz[:, None] * (x[ia] - partners)
            for j, i in enumerate(ia):
                lpn = lnp(prop[j])
                if np.isfinite(lpn) and np.log(rng.random()) < (nd - 1) * np.log(zz[j]) + lpn - lp[i]:
                    x[i] = prop[j]; lp[i] = lpn; nacc += 1
        if (it + 1) % thin == 0:
            chain[it // thin] = x; lchain[it // thin] = lp
        if progress and (it + 1) % progress == 0:
            print(f"      step {it+1}/{nsteps}  acc {nacc/((it+1)*nw):.2f}  max lnp {lp.max():.2f}", flush=True)
    return chain, lchain, nacc / (nsteps * nw)


def autocorr_time(x, c=5.0):
    """integrated autocorrelation time of a 1-D series (Sokal window)"""
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n]
    if acf[0] <= 0:
        return np.nan
    acf /= acf[0]
    tau = 2 * np.cumsum(acf) - 1
    w = np.arange(n) < c * tau
    i = np.argmin(w) if not w.all() else n - 1
    return float(tau[i])


def gelman_rubin(chains):
    """chains: (m, n, ndim) -> R-hat per parameter (split chains)"""
    m, n, d = chains.shape
    hlf = n // 2
    ch = np.concatenate([chains[:, :hlf], chains[:, hlf:2 * hlf]], axis=0)
    mm, nn = ch.shape[0], ch.shape[1]
    means = ch.mean(axis=1); W = ch.var(axis=1, ddof=1).mean(axis=0); B = nn * means.var(axis=0, ddof=1)
    var = (nn - 1) / nn * W + B / nn
    return np.sqrt(var / W)


def derived(th, geom="chord", aR_fixed=None):
    p = unpack(th, geom, aR_fixed)
    T_ref, P, H, u1, u2, g, b, Dp, h, k = th
    K = p["K"] * 1e6
    rho = np.sqrt(p["K"] / (2 - F.W_NOM ** 2))
    tab = F.table()
    peak = p["K"] * float(tab.shape(np.array([b]), p["K"], u1, u2)[0])
    tch_p = 2 * p["tau_p"] * np.sqrt(max(1 - b * b, 0)) * 24
    bo = p["bo"]
    tch_o = 2 * p["tau_o"] * np.sqrt(max(1 - bo * bo, 0)) * 24
    dt_geo = p["dt_oc"] - LTT_D - 0.5 * P
    G = 6.674300e-11; day = 86400.0
    dens = 3 * np.pi * p["aR"] ** 3 / (G * (P * day) ** 2)          # = rho_1 (1 + M2/M1) [kg m^-3]
    return dict(T0=T_ref - N_REF * P, T_ref=T_ref, P=P, K_ppm=K, u1=u1, u2=u2, b=b, aR=p["aR"], D_ppm=Dp, ecosw=h, esinw=k,
                peak_ppm=peak * 1e6, Tch_h=tch_p, T14_ring_h=M.t14_hours(p["tau_p"], b, rho), ingress_ring_min=M.ingress_hours(p["tau_p"], b, rho) * 60,
                rho_E=rho, occ_offset_min=(p["dt_oc"] - 0.5 * P) * 1440, occ_offset_geo_min=dt_geo * 1440, b_occ=bo, Tch_occ_h=tch_o,
                T14_occ_h=M.t14_hours(p["tau_o"], bo, RWD), ingress_occ_min=M.ingress_hours(p["tau_o"], bo, RWD) * 60,
                dur_ratio=tch_o / tch_p if tch_p > 0 else np.nan, dens_1pq_gcc=dens / 1000.0, dens_1pq_solar=dens / 1410.0,
                inc_deg=np.degrees(np.arccos(min(1.0, b / p["aR"] * (1 + k) / max(1 - h * h - k * k, 1e-9)))),
                tau_p_h=p["tau_p"] * 24, e=np.hypot(h, k))


def start_point(geom="chord"):
    return np.array([T0_INI + N_REF * P_INI, P_INI, 1060.0, 0.35, 0.247, 4.85 if geom == "chord" else 99.6, 0.55 if geom == "chord" else 0.6,
                     480.0, 0.00046, 0.0])
