"""Quadratic limb-darkening prior in the TESS band from Claret (2017, A&A 600, A30; VizieR J/A+A/600/A30).
table25: ATLAS models (Z = -5..+1, xi), columns aLSM bLSM (least squares) and aPCM bPCM (flux conservation).
tableab: PHOENIX models (solar metallicity only).
Prior = Monte-Carlo over Teff = 5600 +- 120 K, log g = 4.5 +- 0.1, [M/H] uniform in [0, 0.4], tri-linear interpolation
in the ATLAS grid, for both fitting methods; the PHOENIX-ATLAS difference at solar metallicity is added as a model term.
Output: ld_prior.json (mean u1, u2, covariance; also in Kipping q1, q2).  VizieR is reached through the CfA mirror
(the Strasbourg server did not answer on 2026-11-15).
"""
import os, io, json, time
import numpy as np
import pandas as pd
import requests
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, "cache", "ld")
os.makedirs(C, exist_ok=True)
BASE = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"


def fetch(table, fn):
    dst = os.path.join(C, fn)
    if not (os.path.exists(dst) and os.path.getsize(dst) > 2000):
        par = {"-source": table, "-out.max": "unlimited", "-out.all": "1", "Teff": "4750..6500", "logg": "3.5..5.0"}
        for attempt in range(3):
            try:
                r = requests.get(BASE, params=par, timeout=300)
                if r.status_code == 200 and len(r.text) > 2000:
                    open(dst, "w").write(r.text); break
            except Exception as e:  # noqa
                print("retry", repr(e)[:100])
            time.sleep(10)
    lines = [l for l in open(dst).read().splitlines() if l and not l.startswith("#")]
    hdr = lines[0].split("\t")
    rows = [l.split("\t") for l in lines[3:] if len(l.split("\t")) == len(hdr)]
    df = pd.DataFrame(rows, columns=hdr)
    for c in df.columns:
        if c not in ("Mod", "Type"):
            df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    return df


at = fetch("J/A+A/600/A30/table25", "claret2017_table25_atlas_quad.tsv")
ph = fetch("J/A+A/600/A30/tableab", "claret2017_tableab_phoenix_quad.tsv")
print("ATLAS rows", len(at), "Z values", sorted(at.Z.unique()), "xi", sorted(at.xi.unique()))
print("PHOENIX rows", len(ph), ph.Type.unique() if "Type" in ph else "", ph.Mod.unique())
at = at[np.isclose(at.xi, 2.0)]


def interp(df, cols, zdim=True):
    T = np.sort(df.Teff.unique()); G = np.sort(df.logg.unique())
    Z = np.sort(df.Z.unique()) if zdim else np.array([0.0])
    out = {}
    for c in cols:
        A = np.full((len(T), len(G), len(Z)), np.nan)
        for _, r in df.iterrows():
            i = np.searchsorted(T, r.Teff); j = np.searchsorted(G, r.logg)
            k = np.searchsorted(Z, r.Z) if zdim else 0
            A[i, j, k] = r[c]
        if zdim:
            out[c] = RegularGridInterpolator((T, G, Z), A, bounds_error=False, fill_value=np.nan)
        else:
            out[c] = RegularGridInterpolator((T, G), A[:, :, 0], bounds_error=False, fill_value=np.nan)
    return out


ia = interp(at, ["aLSM", "bLSM", "aPCM", "bPCM"])
rng = np.random.default_rng(20261115)
N = 20000
Te = rng.normal(5600, 120, N); lg = rng.normal(4.5, 0.1, N).clip(4.01, 4.99); mh = rng.uniform(0.0, 0.4, N)
pts = np.column_stack([Te, lg, mh])
u = {}
for meth in ("LSM", "PCM"):
    u[meth] = np.column_stack([ia["a" + meth](pts), ia["b" + meth](pts)])
    print(f"ATLAS {meth}: u1 = {np.nanmean(u[meth][:,0]):.4f} +- {np.nanstd(u[meth][:,0]):.4f}, u2 = {np.nanmean(u[meth][:,1]):.4f} +- {np.nanstd(u[meth][:,1]):.4f}")
# PHOENIX (solar only): difference to ATLAS at [M/H]=0 at the central point
res_ph = {}
for typ in sorted(ph.Type.dropna().unique()) if "Type" in ph else [None]:
    for mod in sorted(ph.Mod.dropna().unique()):
        sub = ph[(ph.Type == typ) & (ph.Mod == mod)] if typ is not None else ph[ph.Mod == mod]
        sub = sub.dropna(subset=["aLSM"])
        if len(sub) < 8:
            continue
        try:
            ip = interp(sub, ["aLSM", "bLSM", "aPCM", "bPCM"], zdim=False)
            v = [float(ip[c]([[5600, 4.5]])[0]) for c in ("aLSM", "bLSM", "aPCM", "bPCM")]
            res_ph[f"{mod}-{typ}"] = v
            print(f"PHOENIX {mod} type {typ} at 5600/4.5/0.0: LSM ({v[0]:.4f}, {v[1]:.4f})  PCM ({v[2]:.4f}, {v[3]:.4f})")
        except Exception as e:  # noqa
            print("PHOENIX", mod, typ, "skip", repr(e)[:80])
a0 = [float(ia[c]([[5600, 4.5, 0.0]])[0]) for c in ("aLSM", "bLSM", "aPCM", "bPCM")]
print("ATLAS at 5600/4.5/0.0: LSM (%.4f, %.4f) PCM (%.4f, %.4f)" % tuple(a0))

allu = np.vstack([u["LSM"], u["PCM"]])
allu = allu[np.isfinite(allu).all(axis=1)]
mean = allu.mean(axis=0); cov = np.cov(allu.T)
# model-family term: rms PHOENIX-ATLAS difference at solar metallicity (same method), added in quadrature (uncorrelated)
d = []
for k, v in res_ph.items():
    # only the least-squares (LSM) PHOENIX coefficients are used: the flux-conservation values of the spherical PHOENIX
    # models (0.26, 0.47) are distorted by the steep intensity drop at the model limb and are not comparable
    d.append([v[0] - a0[0], v[1] - a0[1]])
d = np.array(d) if d else np.zeros((1, 2))
sys_u = np.sqrt(np.mean(d ** 2, axis=0))
cov_tot = cov + np.diag(sys_u ** 2)
# never tighter than 0.05 per coefficient (tables vs. empirical LD: e.g. Mueller et al. 2013; Espinoza & Jordan 2015)
floor = 0.05
sd = np.sqrt(np.diag(cov_tot))
scale = np.maximum(floor / sd, 1.0)
cov_tot = cov_tot * np.outer(scale, scale)
q1 = (allu[:, 0] + allu[:, 1]) ** 2; q2 = allu[:, 0] / (2 * (allu[:, 0] + allu[:, 1]))
out = dict(source="Claret 2017 (A&A 600, A30), VizieR J/A+A/600/A30 table25 (ATLAS, xi=2) and tableab (PHOENIX)",
           grid_point="Teff 5600+-120 K, logg 4.5+-0.1, [M/H] U(0,0.4); LSM and flux-conservation methods pooled",
           u1=float(mean[0]), u2=float(mean[1]), cov_tables=cov.tolist(), phoenix_minus_atlas_rms=sys_u.tolist(),
           cov_prior=cov_tot.tolist(), sigma_u1=float(np.sqrt(cov_tot[0, 0])), sigma_u2=float(np.sqrt(cov_tot[1, 1])),
           corr=float(cov_tot[0, 1] / np.sqrt(cov_tot[0, 0] * cov_tot[1, 1])),
           q1=float(q1.mean()), q2=float(q2.mean()), atlas_solar_central=a0, phoenix_solar_central=res_ph,
           atlas_LSM=[float(np.nanmean(u["LSM"][:, 0])), float(np.nanmean(u["LSM"][:, 1]))],
           atlas_PCM=[float(np.nanmean(u["PCM"][:, 0])), float(np.nanmean(u["PCM"][:, 1]))])
json.dump(out, open(os.path.join(HERE, "ld_prior.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
