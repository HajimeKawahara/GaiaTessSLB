"""Independent Monte Carlo of the Gaia DR3 AstroSpectroSB1 solution of Gaia DR3 5213080743808714112.
Conventions (Gaia DR3 documentation sect. 7.2.5 eq. 7.12-7.14, sect. 7.7.3 eq. 7.48-7.54; data model nss_two_body_orbit):
  xi (East)  = B X + G Y ,  eta (North) = A X + F Y   [mas, photocentre about barycentre]
  X = cos E - e ,  Y = sqrt(1-e^2) sin E ,  E - e sin E = 2 pi (t - T0)/P
  A = a0( cos w cos W - sin w sin W cos i)   B = a0( cos w sin W + sin w cos W cos i)
  F = -a0( sin w cos W + cos w sin W cos i)  G = -a0( sin w sin W - cos w cos W cos i)
  C = a1 sin w sin i ,  H = a1 cos w sin i   [AU, primary about barycentre]
  RV1 - gamma = C X' + H Y' = d/dt (C X + H Y)  =>  z(t) = C X + H Y = r1 sin i sin(v + w)
  is the line-of-sight coordinate of the PRIMARY, positive AWAY from the observer (RV>0 = receding).
  t_periastron: days from gaia_source.ref_epoch = J2016.0 = JD 2457389.0 (TCB).
Companion in front of the primary  <=>  primary farthest from us  <=>  z maximal  <=>  v + w = +pi/2,
  where RV1 - gamma crosses zero going from positive (receding) to negative (approaching).
corr_vec: column-major upper triangle; parameter order for AstroSpectroSB1 (bit_index 65535):
  ra, dec, parallax, pmra, pmdec, A, B, F, G, C, H, gamma, e, P, T0.
"""
import numpy as np, pandas as pd, json, os
from scipy import optimize, stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(20261115)
NDRAW = 400_000
JD_J2016 = 2457389.0
BTJD0 = 2457000.0
KAPPA = 10879.0            # 2 pi AU/day in km/s  (documented value)
AU_RSUN = 215.032
GM_SUN = 1.32712440018e20; C_LIGHT = 299792458.0; AU_M = 1.495978707e11; RSUN_M = 6.957e8; DAY = 86400.0
YEAR = 365.25
# TESS ephemeris of the pulses (from the candidate file, BJD_TDB - 2457000)
T_TESS, ET_TESS = 1488.7629741991007, 0.005731609136710876
P_TESS, EP_TESS = 79.60280087214021, 0.00036744553942778314

row = pd.read_csv(os.path.join(HERE, "data/nss_two_body_orbit.csv")).iloc[0]
names = ["ra","dec","parallax","pmra","pmdec","a_thiele_innes","b_thiele_innes","f_thiele_innes","g_thiele_innes",
         "c_thiele_innes","h_thiele_innes","center_of_mass_velocity","eccentricity","period","t_periastron"]
mu = np.array([row[n] for n in names], float)
sig = np.array([row[n + "_error"] for n in names], float)
cv = np.array([float(x) for x in row["corr_vec"].strip("{}()[]").split(",")])
n = len(names)
assert len(cv) == n*(n-1)//2, (len(cv), n)
assert int(row["bit_index"]) == 65535
R = np.eye(n)
k = 0
for j in range(1, n):          # column-major upper triangle: (0,1),(0,2),(1,2),(0,3),...
    for i in range(j):
        R[i, j] = R[j, i] = cv[k]; k += 1
eig = np.linalg.eigvalsh(R)
print("corr matrix eigenvalues min/max:", eig.min(), eig.max())
lab = ["ra","dec","plx","pmra","pmdec","A","B","F","G","C","H","gam","e","P","T0"]
print(pd.DataFrame(R, index=lab, columns=lab).round(3).to_string())
# sanity of the ordering: d(A,F)/d(omega) and d(C,H)/d(omega) predict rho(A,F) ~ sign(F*(-A)), rho(C,H) ~ sign(H*(-C))
print("rho(A,F) =", R[5,7], " expected sign", np.sign(mu[7]*(-mu[5])), "| rho(C,H) =", R[9,10], " expected sign", np.sign(mu[10]*(-mu[9])))
print("rho(P,T0) =", R[13,14], " rho(C,T0) =", R[9,14], " rho(H,T0) =", R[10,14], " rho(e,T0) =", R[12,14])
COV = R*np.outer(sig, sig)
# tiny jitter if needed for PSD
w, V = np.linalg.eigh(COV); w = np.clip(w, 0, None); COV = (V*w) @ V.T
S = rng.multivariate_normal(mu, COV, size=NDRAW, method="eigh")

def derive(S, ref=None):
    plx = S[:, 2]; A, B, F, G, C, H = (S[:, i] for i in range(5, 11))
    gam, e, P, T0 = S[:, 11], S[:, 12].copy(), S[:, 13], S[:, 14].copy()
    A, B, F, G, C, H = A.copy(), B.copy(), F.copy(), G.copy(), C.copy(), H.copy()
    # e<0 draws: (e, T0, TI) == (|e|, T0 + P/2, -TI)  [exact identity of the linear model]
    neg = e < 0
    e[neg] *= -1; T0[neg] += 0.5*P[neg]
    for arr in (A, B, F, G, C, H): arr[neg] *= -1
    u = 0.5*(A*A + B*B + F*F + G*G); v = A*G - B*F
    a0_mas = np.sqrt(u + np.sqrt(np.clip(u*u - v*v, 0, None)))
    cosi = v/a0_mas**2
    inc = np.degrees(np.arccos(np.clip(cosi, -1, 1)))
    wpO = np.arctan2(B - F, A + G); wmO = np.arctan2(-B - F, A - G)
    w_astro = 0.5*(wpO + wmO); Om = 0.5*(wpO - wmO)          # defined mod pi (jointly)
    w_spec = np.arctan2(C, H)                                # absolute (a1 sin i > 0)
    # put the astrometric omega on the branch closest to the spectroscopic one
    dw = (w_astro - w_spec + np.pi/2) % np.pi - np.pi/2
    w_astro_b = w_spec + dw
    Om_b = np.where(np.cos(w_astro - w_astro_b) > 0, Om, Om + np.pi) % (2*np.pi)
    a0_au = a0_mas/plx
    a1sini = np.hypot(C, H)
    sini = np.sqrt(1 - cosi**2)
    a1_au = a1sini/sini
    K1 = KAPPA*a1sini/P/np.sqrt(1 - e**2)
    def tconj(w, front=True):
        vv = (np.pi/2 if front else 3*np.pi/2) - w
        E = 2*np.arctan2(np.sqrt(1 - e)*np.sin(vv/2), np.sqrt(1 + e)*np.cos(vv/2))
        M = E - e*np.sin(E)
        return T0 + P*M/(2*np.pi), vv
    tf, vf = tconj(w_spec, True); tb, vb = tconj(w_spec, False)
    tfa, _ = tconj(w_astro_b, True); tba, _ = tconj(w_astro_b, False)
    if ref is not None:      # remove whole-cycle branch jumps relative to the nominal solution
        tf = ref["t_front"] + (tf - ref["t_front"] + 0.5*P) % P - 0.5*P
        tb = ref["t_back"] + (tb - ref["t_back"] + 0.5*P) % P - 0.5*P
        tfa = ref["t_front_astro"] + (tfa - ref["t_front_astro"] + 0.5*P) % P - 0.5*P
        tba = ref["t_back_astro"] + (tba - ref["t_back_astro"] + 0.5*P) % P - 0.5*P
        T0 = ref["T0"] + (T0 - ref["T0"] + 0.5*P) % P - 0.5*P
    return dict(plx=plx, P=P, e=e, T0=T0, gam=gam, a0_mas=a0_mas, a0_au=a0_au, a1sini=a1sini, a1_au=a1_au, cosi=cosi, inc=inc,
                w_spec=np.degrees(w_spec) % 360, w_astro=np.degrees(w_astro_b) % 360, dw=np.degrees(dw), Om=np.degrees(Om_b),
                K1=K1, t_front=tf, t_back=tb, t_front_astro=tfa, t_back_astro=tba, v_front=vf, C=C, H=H, A=A, B=B, F=F, G=G, neg=neg)

D0 = derive(mu[None, :])
REF = {kk: float(D0[kk][0]) for kk in ("t_front", "t_back", "t_front_astro", "t_back_astro", "T0")}
D_TI = derive(S, REF)          # naive Gaussian draws in Thiele-Innes space

# ---- better-behaved parametrisation.  With e = 0.027 +- 0.014 the (omega, T0) degeneracy is a CIRCLE in the (A,F) and (C,H)
# planes; a Gaussian in TI space follows the tangent line and biases a0, a1 high.  Transform the covariance (delta method)
# to y = [plx, a0, cos i, Omega, omega_a - omega_s, a1 sin i, gamma, P, k = e cos w, h = e sin w, lambda0 = w - 2 pi T0 / P]
# and draw Gaussians there.
def to_y(p):
    d = derive(p[None, :])
    ws = np.radians(d["w_spec"][0]); e = d["e"][0]
    lam0 = ws - 2*np.pi*d["T0"][0]/d["P"][0]
    return np.array([d["plx"][0], d["a0_mas"][0], d["cosi"][0], np.radians(d["Om"][0]), np.radians(d["dw"][0]), d["a1sini"][0],
                     d["gam"][0], d["P"][0], e*np.cos(ws), e*np.sin(ws), lam0])
y0 = to_y(mu)
Jy = np.zeros((len(y0), n))
for i in range(n):
    hstep = 1e-4*sig[i]
    pp = mu.copy(); pm = mu.copy(); pp[i] += hstep; pm[i] -= hstep
    dy = to_y(pp) - to_y(pm)
    dy[[3, 4, 10]] = (dy[[3, 4, 10]] + np.pi) % (2*np.pi) - np.pi
    Jy[:, i] = dy/(2*hstep)
COVY = Jy @ COV @ Jy.T
ylab = ["plx","a0_mas","cosi","Om","dw","a1sini","gam","P","k","h","lam0"]
sy = np.sqrt(np.diag(COVY))
print("\n=== delta-method (linearised) 1-sigma in Campbell-like variables ===")
for l, v0, s0 in zip(ylab, y0, sy):
    print(f"  {l:8s} {v0:+.6f} +- {s0:.6f}")
print("  => sigma(i) = %.3f deg, sigma(Omega) = %.2f deg, sigma(omega_a-omega_s) = %.2f deg, sigma(e cos w) = %.4f, sigma(e sin w) = %.4f" %
      (np.degrees(sy[2])/np.sqrt(1 - y0[2]**2), np.degrees(sy[3]), np.degrees(sy[4]), sy[8], sy[9]))
print(pd.DataFrame(COVY/np.outer(sy, sy), index=ylab, columns=ylab).round(3).to_string())
Y = rng.multivariate_normal(y0, COVY, size=NDRAW, method="eigh")
def from_y(Y, ref):
    plx, a0, cosi, Om, dw, a1sini, gam, P, k, h, lam0 = Y.T
    e = np.hypot(k, h); ws = np.arctan2(h, k); wa = ws + dw
    T0 = (ws - lam0)*P/(2*np.pi)
    T0 = ref["T0"] + (T0 - ref["T0"] + 0.5*P) % P - 0.5*P
    def tconj(w, front, r):
        vv = (np.pi/2 if front else 3*np.pi/2) - w
        E = 2*np.arctan2(np.sqrt(1 - e)*np.sin(vv/2), np.sqrt(1 + e)*np.cos(vv/2))
        t = T0 + P*(E - e*np.sin(E))/(2*np.pi)
        return r + (t - r + 0.5*P) % P - 0.5*P
    sini = np.sqrt(1 - cosi**2)
    return dict(plx=plx, P=P, e=e, T0=T0, gam=gam, a0_mas=a0, a0_au=a0/plx, a1sini=a1sini, a1_au=a1sini/sini, cosi=cosi,
                inc=np.degrees(np.arccos(np.clip(cosi, -1, 1))), w_spec=np.degrees(ws) % 360, w_astro=np.degrees(wa) % 360, dw=np.degrees(dw),
                Om=np.degrees(Om) % 360, K1=KAPPA*a1sini/P/np.sqrt(1 - e**2),
                t_front=tconj(ws, True, ref["t_front"]), t_back=tconj(ws, False, ref["t_back"]),
                t_front_astro=tconj(wa, True, ref["t_front_astro"]), t_back_astro=tconj(wa, False, ref["t_back_astro"]),
                neg=np.zeros(len(P), bool))
D_Y = from_y(Y, REF)
print("\n##### NAIVE Monte Carlo in Thiele-Innes space (biased in a0, a1, K1 by the curved omega-T0 degeneracy) #####")
for kk, nm, fm in [("a0_mas","a0 [mas]","%.4f"),("a1sini","a1 sin i [AU]","%.5f"),("inc","i [deg]","%.3f"),("t_front","t_front [d]","%.3f"),("t_back","t_back [d]","%.3f"),("e","e","%.4f")]:
    lo, med, hi = np.percentile(D_TI[kk], [15.865, 50, 84.135])
    print(("  %-16s median " + fm + " (+" + fm + " -" + fm + ") sd " + fm) % (nm, med, hi - med, med - lo, D_TI[kk].std()))
print("\n##### ADOPTED Monte Carlo: Gaussian in (a0, cos i, Omega, a1 sin i, e cos w, e sin w, lambda0, P, ...) #####")
D = D_Y
def q(x, name, unit="", fmt="%.4f", circ=None):
    x = np.asarray(x)
    if circ:   # centre circular quantity on nominal
        c0 = np.median(x); x = (x - c0 + circ/2) % circ - circ/2 + c0
    lo, med, hi = np.percentile(x, [15.865, 50, 84.135])
    s = (f"{name:28s} median {fmt} (+{fmt} -{fmt}) mean {fmt} sd {fmt} {unit}") % (med, hi - med, med - lo, x.mean(), x.std())
    print(s); return dict(median=float(med), plus=float(hi - med), minus=float(med - lo), mean=float(x.mean()), sd=float(x.std()))

out = {}
print("\nfraction of draws with e<0 (remapped):", D["neg"].mean())
print("\n=== nominal (best-fit) values ===")
for kk in ["P","e","w_spec","w_astro","inc","a0_mas","a0_au","a1sini","a1_au","K1","Om","t_front","t_back","t_front_astro","t_back_astro"]:
    print(f"  {kk:10s} {float(D0[kk][0]):.5f}")
print("\n=== Monte Carlo distributions (N=%d) ===" % NDRAW)
out["P"] = q(D["P"], "P", "d"); out["e"] = q(D["e"], "e")
out["w_spec"] = q(D["w_spec"], "omega (C,H)", "deg", "%.2f", circ=360)
out["w_astro"] = q(D["w_astro"], "omega (ABFG, branch)", "deg", "%.2f", circ=360)
out["dw"] = q(D["dw"], "omega_astro - omega_spec", "deg", "%.2f")
out["inc"] = q(D["inc"], "i", "deg", "%.3f"); out["cosi"] = q(D["cosi"], "cos i", "", "%.5f")
out["Om"] = q(D["Om"], "Omega", "deg", "%.2f", circ=360)
out["a0_mas"] = q(D["a0_mas"], "a0", "mas"); out["a0_au"] = q(D["a0_au"], "a0", "AU", "%.5f")
out["a1sini"] = q(D["a1sini"], "a1 sin i (C,H)", "AU", "%.5f"); out["a1_au"] = q(D["a1_au"], "a1", "AU", "%.5f")
ratio = D["a0_au"]/D["a1_au"]
out["a0_over_a1"] = q(ratio, "a0/a1", "", "%.4f")
out["K1"] = q(D["K1"], "K1", "km/s", "%.3f")
out["gamma"] = q(D["gam"], "gamma", "km/s", "%.3f")
out["T0"] = q(D["T0"], "T0 (d from J2016.0)", "d", "%.3f")
out["t_front_k0"] = q(D["t_front"], "t_conj companion in FRONT", "d from J2016.0", "%.3f")
out["t_back_k0"] = q(D["t_back"], "t_conj companion BEHIND", "d from J2016.0", "%.3f")
out["t_front_astro_k0"] = q(D["t_front_astro"], "t_conj front (omega ABFG)", "d from J2016.0", "%.3f")
out["t_back_astro_k0"] = q(D["t_back_astro"], "t_conj behind (omega ABFG)", "d from J2016.0", "%.3f")
dtas = D["t_front_astro"] - D["t_front"]
out["t_astro_minus_spec"] = q(dtas, "t_conj(astro) - t_conj(spec)", "d", "%.3f")
print("  correlation(t_front, P) =", np.corrcoef(D["t_front"], D["P"])[0, 1], "  corr(t_front, T0) =", np.corrcoef(D["t_front"], D["T0"])[0, 1])

# ---- linearised cross-check of sigma(t_front) through a numerical Jacobian
def tfront_of(p):
    return derive(p[None, :])["t_front"][0]
J = np.zeros(n)
for i in range(n):
    h = 1e-4*sig[i] if sig[i] > 0 else 1e-8
    pp = mu.copy(); pm = mu.copy(); pp[i] += h; pm[i] -= h
    J[i] = (tfront_of(pp) - tfront_of(pm))/(2*h)
print("  linearised sigma(t_front) = %.4f d   (MC sd %.4f)" % (np.sqrt(J @ COV @ J), D["t_front"].std()))

# ---- direct numerical check of the conjunction from z(t) and RV(t) for the nominal solution
def kepler_E(M, e):
    E = M + e*np.sin(M)
    for _ in range(50):
        E = E - (E - e*np.sin(E) - M)/(1 - e*np.cos(E))
    return E
def nominal_curves(t, p):
    A, B, F, G, C, H, gam, e, P, T0 = p[5:15]
    E = kepler_E(2*np.pi*(t - T0)/P, e)
    X = np.cos(E) - e; Y = np.sqrt(1 - e*e)*np.sin(E)
    Xp = -KAPPA*np.sin(E)/(P*(1 - e*np.cos(E))); Yp = KAPPA*np.cos(E)*np.sqrt(1 - e*e)/(P*(1 - e*np.cos(E)))
    return dict(xi=B*X + G*Y, eta=A*X + F*Y, z=C*X + H*Y, rv=gam + C*Xp + H*Yp)
tt = np.linspace(mu[14], mu[14] + mu[13], 200001)
cur = nominal_curves(tt, mu)
i_zmax = np.argmax(cur["z"]); i_zmin = np.argmin(cur["z"])
rho = np.hypot(cur["xi"], cur["eta"])
# minima of projected photocentre-barycentre separation
loc = np.where((rho[1:-1] < rho[:-2]) & (rho[1:-1] < rho[2:]))[0] + 1
print("\n=== direct numerical check on the nominal solution (one orbit starting at T0) ===")
print("  z_primary max (primary farthest => COMPANION IN FRONT) at t = %.3f d ; z = %+.4f AU ; RV-gamma = %+.3f km/s" % (tt[i_zmax], cur["z"][i_zmax], cur["rv"][i_zmax] - mu[11]))
print("  z_primary min (primary nearest  => companion behind)   at t = %.3f d ; z = %+.4f AU ; RV-gamma = %+.3f km/s" % (tt[i_zmin], cur["z"][i_zmin], cur["rv"][i_zmin] - mu[11]))
for l in loc:
    print("  min projected photocentre offset at t = %.3f d : rho = %.4f mas, z_primary = %+.4f AU, RV-gamma = %+.3f" % (tt[l], rho[l], cur["z"][l], cur["rv"][l] - mu[11]))
# RV sign change: + -> - is where the primary stops receding
s = np.sign(cur["rv"] - mu[11]); ch = np.where(s[:-1]*s[1:] < 0)[0]
for c in ch:
    print("  RV-gamma changes sign %s at t = %.3f d (z = %+.4f AU)" % ("+ -> -" if s[c] > 0 else "- -> +", tt[c], cur["z"][c]))
print("  Campbell formula: t_front = %.3f, t_back = %.3f (mod P = %.3f)" % (D0["t_front"][0], D0["t_back"][0], mu[13]))
out["nominal"] = dict(t_front=float(D0["t_front"][0]), t_back=float(D0["t_back"][0]), t_zmax=float(tt[i_zmax]), t_zmin=float(tt[i_zmin]),
                      rv_at_front=float(cur["rv"][i_zmax]), rv_at_back=float(cur["rv"][i_zmin]),
                      rv_max=float(cur["rv"].max()), rv_min=float(cur["rv"].min()), rv_mean_time=float(cur["rv"].mean()),
                      rv_median_time=float(np.median(cur["rv"])), rv_std_time=float(cur["rv"].std()))

# ---- comparison with the TESS ephemeris
print("\n=== comparison with the TESS pulse ephemeris ===")
g0 = JD_J2016 - BTJD0       # BTJD of J2016.0 = 389.0
res = []
tess_draw_T = rng.normal(T_TESS, ET_TESS, NDRAW); tess_draw_P = rng.normal(P_TESS, EP_TESS, NDRAW)
for kcyc in range(-10, 16):
    tfk = g0 + D["t_front"] + kcyc*D["P"]; tbk = g0 + D["t_back"] + kcyc*D["P"]
    # TESS epoch number n nearest to the Gaia companion-in-front conjunction
    nf = int(np.round((np.median(tfk) - T_TESS)/P_TESS))
    tt_f = tess_draw_T + nf*tess_draw_P
    df = tfk - tt_f
    db = tbk - tt_f                     # companion-behind conjunction minus the SAME TESS pulse (about +P/2)
    db2 = tbk - (tt_f + tess_draw_P)    # ... minus the NEXT TESS pulse (about -P/2)
    db = np.where(np.abs(np.median(db)) < np.abs(np.median(db2)), db, db2)
    dfa = g0 + D["t_front_astro"] + kcyc*D["P"] - tt_f
    dfTI = g0 + D_TI["t_front"] + kcyc*D_TI["P"] - tt_f
    rs = lambda x: 0.5*(np.percentile(x, 84.135) - np.percentile(x, 15.865))
    res.append(dict(k=kcyc, n_tess=nf, gaia_front_btjd=np.median(tfk), sd_front=tfk.std(), tess_btjd=T_TESS + nf*P_TESS,
                    sd_tess=np.hypot(ET_TESS, nf*EP_TESS), d_front=np.median(df), sd_d_front=df.std(),
                    nsig_front=np.median(df)/df.std(), d_back=np.median(db), sd_d_back=db.std(), nsig_back=np.median(db)/db.std(),
                    d_front_astro=np.median(dfa), sd_d_front_astro=dfa.std(), d_front_TI=np.median(dfTI), rs_d_front_TI=rs(dfTI),
                    p_front_later=np.mean(df > 0)))
res = pd.DataFrame(res)
pd.set_option("display.width", 250)
print(res.round(4).to_string(index=False))
res.to_csv(os.path.join(HERE, "data/conjunction_vs_tess_by_epoch.csv"), index=False)
ib = res["sd_d_front"].idxmin(); best = res.loc[ib]
print("\n(b) best-determined Gaia epoch: k=%d (BTJD %.3f = JD %.3f), n_TESS=%d" % (best.k, best.gaia_front_btjd, best.gaia_front_btjd + BTJD0, best.n_tess))
print("    Gaia companion-in-front conj = BTJD %.3f +- %.3f ; TESS back-propagated = %.4f +- %.4f" % (best.gaia_front_btjd, best.sd_front, best.tess_btjd, best.sd_tess))
print("    offset (Gaia - TESS): front %+.3f +- %.3f d (%.2f sigma) ; other conjunction %+.3f +- %.3f d (%.1f sigma)" %
      (best.d_front, best.sd_d_front, best.nsig_front, best.d_back, best.sd_d_back, best.nsig_back))
r14 = res[res["n_tess"] == 0].iloc[0]
print("(a) Gaia propagated to the first TESS pulse (n=0, k=%d): Gaia front conj = BTJD %.3f +- %.3f vs pulse %.4f +- %.4f" % (r14.k, r14.gaia_front_btjd, r14.sd_front, T_TESS, ET_TESS))
print("    offset front %+.3f +- %.3f d (%.2f sigma); other conjunction %+.3f +- %.3f d (%.1f sigma)" % (r14.d_front, r14.sd_d_front, r14.nsig_front, r14.d_back, r14.sd_d_back, r14.nsig_back))
# random-phase probability
p_obs = 2*abs(best.d_front)/P_TESS
p_2sig = 2*2*best.sd_d_front/P_TESS; p_3sig = 2*3*best.sd_d_front/P_TESS
print("    P(random phase within |offset| of the companion-in-front conjunction) = %.4f ; within +-2 sigma window = %.4f ; +-3 sigma = %.4f" % (p_obs, p_2sig, p_3sig))
print("    same for EITHER conjunction: %.4f / %.4f / %.4f" % (2*p_obs, 2*p_2sig, 2*p_3sig))
out["best_epoch"] = {kk: float(best[kk]) for kk in best.index}
out["first_pulse"] = {kk: float(r14[kk]) for kk in r14.index}
out["p_random_phase"] = dict(within_obs=float(p_obs), within_2sig=float(p_2sig), within_3sig=float(p_3sig))
# also: TESS period fixed (exact) variant: phase of Gaia conj in TESS ephemeris
ph = ((g0 + D["t_front"] - T_TESS)/P_TESS + 0.5) % 1 - 0.5
print("    TESS-ephemeris phase of the Gaia companion-in-front conj at k=0: %.4f +- %.4f cycles" % (np.median(ph), ph.std()))

# ---- period consistency
dP = P_TESS - mu[13]
print("\n=== period ===")
print("  P_TESS - P_Gaia = %+.4f d = %.2f sigma (sigma = %.4f)" % (dP, dP/np.hypot(sig[13], EP_TESS), np.hypot(sig[13], EP_TESS)))
print("  chance that an unrelated period (log-uniform prior 1-1000 d) falls within |dP|: %.2e ; within +-2 sigma_P: %.2e" %
      (2*abs(dP)/P_TESS/np.log(1000), 4*sig[13]/P_TESS/np.log(1000)))
out["period"] = dict(dP=float(dP), nsig=float(dP/np.hypot(sig[13], EP_TESS)))

from astropy.table import Table
Table({kk: (vv.astype(np.float32) if kk not in ('t_front','t_back','P','T0') else vv) for kk, vv in D.items() if kk != 'neg'}).write(os.path.join(HERE, 'data/mc_draws.fits'), overwrite=True)
json.dump(out, open(os.path.join(HERE, "data/orbit_mc_summary.json"), "w"), indent=1)

# ---- figure
fig, ax = plt.subplots(2, 3, figsize=(16, 9))
tplot = np.linspace(mu[14] - 5, mu[14] + mu[13] + 5, 2000); c2 = nominal_curves(tplot, mu)
ax[0,0].plot(tplot + g0, c2["rv"], "C0"); ax[0,0].axhline(mu[11], c="k", lw=0.5)
ax0b = ax[0,0].twinx(); ax0b.plot(tplot + g0, c2["z"], "C1"); ax0b.set_ylabel("z primary [AU] (+ = away)", color="C1")
for kk in (0, 1):
    ax[0,0].axvline(g0 + D0["t_front"][0] + kk*mu[13], c="g", ls="--"); ax[0,0].axvline(g0 + D0["t_back"][0] + kk*mu[13], c="r", ls=":")
for nn in (-15, -14, -13):
    ax[0,0].axvline(T_TESS + nn*P_TESS, c="m", lw=2, alpha=0.4)
ax[0,0].set_xlim(tplot[0] + g0, tplot[-1] + g0); ax[0,0].set_xlabel("BTJD"); ax[0,0].set_ylabel("RV primary [km/s]", color="C0")
ax[0,0].set_title("green: companion in front; red: behind; magenta: TESS ephemeris back-propagated")
ax[0,1].plot(c2["xi"], c2["eta"], "C0"); ax[0,1].plot(0, 0, "k+")
cf = nominal_curves(np.array([D0["t_front"][0], D0["t_back"][0]]), mu)
ax[0,1].plot(cf["xi"][0], cf["eta"][0], "go", label="companion in front"); ax[0,1].plot(cf["xi"][1], cf["eta"][1], "rs", label="companion behind")
ax[0,1].set_aspect("equal"); ax[0,1].invert_xaxis(); ax[0,1].set_xlabel("xi East [mas]"); ax[0,1].set_ylabel("eta North [mas]"); ax[0,1].legend(); ax[0,1].set_title("photocentre orbit (nominal)")
dfb = (g0 + D["t_front"] + best.k*D["P"]) - (T_TESS + best.n_tess*P_TESS)
dbb = ((g0 + D["t_back"] + best.k*D["P"]) - (T_TESS + best.n_tess*P_TESS) + 0.5*P_TESS) % P_TESS - 0.5*P_TESS
ax[0,2].hist(dfb, bins=200, color="g", alpha=0.6, density=True, label="front conj - TESS"); ax[0,2].hist(dbb, bins=200, color="r", alpha=0.6, density=True, label="behind conj - TESS")
ax[0,2].axvline(0, c="m", lw=2); ax[0,2].set_xlabel("Gaia conjunction - TESS pulse ephemeris [d]"); ax[0,2].legend(); ax[0,2].set_title("at best Gaia epoch (k=%d)" % best.k)
ax[1,0].hist(dfb, bins=200, color="g", density=True); ax[1,0].axvline(0, c="m", lw=2); ax[1,0].set_xlabel("front conj - TESS [d]")
ax[1,0].set_title("offset %+.3f +- %.3f d" % (best.d_front, best.sd_d_front))
ax[1,1].errorbar(res["gaia_front_btjd"], res["d_front"], yerr=res["sd_d_front"], fmt="o"); ax[1,1].axhline(0, c="m")
ax[1,1].set_xlabel("epoch BTJD"); ax[1,1].set_ylabel("Gaia front conj - TESS [d]"); ax[1,1].set_title("offset vs epoch (Gaia period error grows)")
ax[1,2].hist(D["inc"], bins=200, color="C0", density=True); ax[1,2].axvline(90, c="k"); ax[1,2].set_xlabel("inclination [deg]"); ax[1,2].set_title("Gaia inclination")
plt.tight_layout(); plt.savefig(os.path.join(HERE, "fig_orbit_mc.png"), dpi=110)
