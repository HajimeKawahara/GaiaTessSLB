"""Stage 1: load the NSS two-body-orbit table, derive geometry, build the loose edge-on pool.

Inputs : NSS chunks (cfg.NSS_GLOB) = nss_two_body_orbit JOIN gaia_source
Outputs: cache/<rel>_pool.fits   (loose pool with derived columns and a preliminary rank)
         cache/<rel>_pool_sectors.npz (tess-point sectors for the pool)
No network access.
"""
import glob, os, sys, time
import numpy as np
from astropy.table import Table, vstack
import config as cfg, orbits as ob

t00 = time.time()
files = sorted(glob.glob(cfg.NSS_GLOB))
print('NSS chunks:', len(files))
parts = []
for fn in files:
    t = Table.read(fn)
    st = np.array([str(x).strip() for x in t['nss_solution_type']])
    keep = np.isin(st, cfg.ASTRO_TYPES)
    t = t[keep]
    t['nss_solution_type'] = st[keep]
    for c in t.colnames:                       # drop masks -> NaN
        if hasattr(t[c], 'filled') and t[c].dtype.kind == 'f':
            t[c] = np.asarray(t[c].filled(np.nan), float)
    parts.append(t)
    print(os.path.basename(fn), len(st), '->', len(t), flush=True)
nss = vstack(parts, metadata_conflicts='silent')
_, iu = np.unique(nss['source_id'], return_index=True)     # (a source can have 2 solutions; keep first)
print('astrometric-type rows:', len(nss), ' unique sources:', len(iu))
N_ASTRO = len(nss)

P = np.asarray(nss['period'], float)
A, B, F, G = (np.asarray(nss[k + '_thiele_innes'], float) for k in 'abfg')
eA, eB, eF, eG = (np.asarray(nss[k + '_thiele_innes_error'], float) for k in 'abfg')
a0, cosi, w, Om = ob.ti_to_campbell(A, B, F, G)
is_sb1 = nss['nss_solution_type'] == 'AstroSpectroSB1'
H = np.asarray(nss['h_thiele_innes'], float)
w2, Om2 = ob.orient_with_H(w, Om, np.where(np.isfinite(H), H, 1.0))
w = np.where(is_sb1, w2, w); Om = np.where(is_sb1, Om2, Om)

# uncorrelated MC for sigma(cos i) (the correlated version is done in stage 3 for the short list)
rng = np.random.default_rng(12345)
NS = 200
sig_ci = np.zeros(len(nss))
for a in range(0, len(nss), 20000):
    sl = slice(a, a + 20000)
    n = len(A[sl])
    dr = rng.standard_normal((4, n, NS))
    _, ci, _, _ = ob.ti_to_campbell(A[sl, None] + dr[0] * eA[sl, None], B[sl, None] + dr[1] * eB[sl, None],
                                    F[sl, None] + dr[2] * eF[sl, None], G[sl, None] + dr[3] * eG[sl, None])
    sig_ci[sl] = 0.7413 * (np.percentile(ci, 75, axis=1) - np.percentile(ci, 25, axis=1))

Gm = np.asarray(nss['phot_g_mean_mag'], float)
bprp = np.asarray(nss['bp_rp'], float)
plx = np.asarray(nss['parallax'], float)
Test = ob.tess_mag(Gm, bprp)
teff, R1, M1, evol, dMS = ob.stellar_params(Gm, bprp, plx, nss['teff_gspphot'] if 'teff_gspphot' in nss.colnames else None)

# Shahaf+2023 (MNRAS 518, 2991) table 1: M1, AMRF and class probabilities for their clean MS sample
sh_M1 = np.full(len(nss), np.nan); sh_PII = np.full(len(nss), np.nan); sh_PIII = np.full(len(nss), np.nan)
shf = os.path.join(cfg.AUX, 'shahaf2023_table1.tsv')
if os.path.exists(shf) and cfg.RELEASE == 'dr3':
    rows = []
    for line in open(shf):
        if line.startswith('#') or not line.strip():
            continue
        p = line.rstrip('\n').split('\t')
        try:
            rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[5]), float(p[6])))
        except ValueError:
            continue
    sh = np.array(rows, dtype=[('sid', 'i8'), ('M1', 'f8'), ('A', 'f8'), ('PII', 'f8'), ('PIII', 'f8')])
    order = np.argsort(sh['sid'])
    sh = sh[order]
    j = np.searchsorted(sh['sid'], np.asarray(nss['source_id'], np.int64))
    j = np.clip(j, 0, len(sh) - 1)
    hit = sh['sid'][j] == np.asarray(nss['source_id'], np.int64)
    sh_M1[hit] = sh['M1'][j][hit]; sh_PII[hit] = sh['PII'][j][hit]; sh_PIII[hit] = sh['PIII'][j][hit]
    print('Shahaf+2023 table rows:', len(sh), ' matched:', hit.sum())
M1_use = np.where(np.isfinite(sh_M1) & (evol == 0), sh_M1, M1)

P_yr = P / 365.25
a0_au = a0 / plx
M2 = ob.solve_m2_dark(a0_au, P_yr, M1_use)
Mtot = M1_use + M2
a_au = np.cbrt(Mtot * P_yr ** 2)
ecc = np.clip(np.nan_to_num(np.asarray(nss['eccentricity'], float)), 0, 0.98)
phA, rA, phB, rB = ob.conjunction_phase(w, ecc)
vA, vB = ob.conj_speed_factor(w, ecc)
amrf = ob.amrf(a0, plx, P, M1_use)
A_ms, A_tr = ob.amrf_limits(M1_use)
cls = np.where(amrf > A_tr, 3, np.where(amrf > A_ms, 2, 1))
cls = np.where(evol > 0, 0, cls)                     # AMRF classes only meaningful for MS primaries
# heuristic prior that the companion is a dark compact object (used ONLY to order the downloads):
# own AMRF class, or the Shahaf+2023 class probabilities where available
p_wd = np.select([cls == 3, cls == 2, cls == 1], [0.8, 0.5, 0.1], default=0.1)
has_sh = np.isfinite(sh_PII) & (evol == 0)
p_wd = np.where(has_sh, np.clip(0.1 + 0.4 * np.nan_to_num(sh_PII) + 0.3 * np.nan_to_num(sh_PIII), 0.1, 0.8), p_wd)

# transit probability with the (pessimistic) uncorrelated sigma; refined in stage 3
from scipy.special import erf
def ptr(mu, sig, xc):
    s = np.maximum(sig, 1e-4) * np.sqrt(2)
    return 0.5 * (erf((xc - mu) / s) - erf((-xc - mu) / s))
xcA = R1 * ob.RSUN_AU / (a_au * rA); xcB = R1 * ob.RSUN_AU / (a_au * rB)
ptrA = ptr(cosi, sig_ci, xcA); ptrB = ptr(cosi, sig_ci, xcB)
ampA = ob.sl_amplitude(M2, a_au * rA, R1); ampB = ob.sl_amplitude(M2, a_au * rB, R1)
durA = ob.sl_duration_h(R1, a_au, Mtot, vA) * np.pi / 4      # mean chord
durB = ob.sl_duration_h(R1, a_au, Mtot, vB) * np.pi / 4
sig1h = ob.tess_noise_1h_ppm(Test) * 1e-6
snrA = ampA / (sig1h / np.sqrt(np.clip(durA, 0.5, None))) / 1.22
snrB = ampB / (sig1h / np.sqrt(np.clip(durB, 0.5, None))) / 1.22
pdet = lambda s: 0.5 * (1 + erf((s - 7.5) / (1.5 * np.sqrt(2))))
wA = np.where(is_sb1, 1.0, 0.5); wB = np.where(is_sb1, 0.0, 0.5)

sel_type = np.ones(len(nss), bool)
sel_P = (P >= cfg.P_MIN) & (P <= cfg.P_MAX)
sel_T = Test <= cfg.TMAG_MAX
sel_i_strict = (np.abs(cosi) < cfg.COSI_ABS) | (np.abs(cosi) < cfg.COSI_NSIG * sig_ci)   # (uncorrelated sigma)
sel_i_loose = np.abs(cosi) < np.maximum(cfg.COSI_ABS, cfg.COSI_NSIG * sig_ci)
pool = sel_P & sel_T & sel_i_loose & np.isfinite(R1) & np.isfinite(a_au)
print(f'counts: astrometric orbits {N_ASTRO}; P in [{cfg.P_MIN:.0f},{cfg.P_MAX:.0f}] d: {sel_P.sum()}; '
      f'& T<={cfg.TMAG_MAX}: {(sel_P & sel_T).sum()}; & edge-on-consistent (loose, uncorrelated sigma): {pool.sum()}')
print(f'   of which |cos i|<{cfg.COSI_ABS}: {(sel_P & sel_T & (np.abs(cosi) < cfg.COSI_ABS)).sum()}')

t = nss[pool]
def put(name, arr, fmt=None):
    t[name] = np.asarray(arr)[pool]
for name, arr in [('a0_mas', a0), ('cosi', cosi), ('sig_cosi_nc', sig_ci), ('omega', np.degrees(w)), ('Omega', np.degrees(Om)),
                  ('T_est', Test), ('teff', teff), ('R1', R1), ('M1', M1_use), ('evol', evol), ('dMS', dMS),
                  ('M2_dark', M2), ('a_au', a_au), ('amrf', amrf), ('A_ms', A_ms), ('A_tr', A_tr), ('amrf_class', cls),
                  ('p_wd', p_wd), ('sh_PII', sh_PII), ('sh_PIII', sh_PIII),
                  ('ptrA_nc', ptrA), ('ptrB_nc', ptrB), ('ampA', ampA), ('ampB', ampB), ('durA_h', durA), ('durB_h', durB),
                  ('snrA', snrA), ('snrB', snrB), ('wA', wA), ('wB', wB)]:
    put(name, arr)

# TESS coverage with tess-point (CPU only)
secfile = cfg.out('pool_sectors.npz')
ids = np.asarray(t['source_id'], np.int64)
if os.path.exists(secfile) and np.array_equal(np.load(secfile)['ids'], ids):
    z = np.load(secfile); sid_o, sec_o, cam_o, ccd_o = z['sid'], z['sec'], z['cam'], z['ccd']
else:
    from tess_stars2px import tess_stars2px_function_entry as s2p
    idx = np.arange(len(t))
    t0 = time.time()
    r = s2p(idx, np.asarray(t['ra'], float), np.asarray(t['dec'], float))
    sid_o, sec_o, cam_o, ccd_o = np.asarray(r[0]), np.asarray(r[3]), np.asarray(r[4]), np.asarray(r[5])
    ok = (sec_o > 0) & (sec_o <= cfg.QLP_MAX_SECTOR)
    sid_o, sec_o, cam_o, ccd_o = sid_o[ok], sec_o[ok], cam_o[ok], ccd_o[ok]
    np.savez(secfile, ids=ids, sid=sid_o, sec=sec_o, cam=cam_o, ccd=ccd_o)
    print('tess-point done in %.0f s' % (time.time() - t0))
nsec = np.bincount(sid_o, minlength=len(t))
t['n_sectors'] = nsec
cov = np.clip(nsec * 25.0 / np.asarray(t['period'], float), 0, 1)
val = np.asarray(t['p_wd']) * cov * (np.asarray(t['wA']) * np.asarray(t['ptrA_nc']) * pdet(np.asarray(t['snrA'])) +
                                      np.asarray(t['wB']) * np.asarray(t['ptrB_nc']) * pdet(np.asarray(t['snrB'])))
t['prelim_value'] = val
t = t[np.argsort(-val)]
t.write(cfg.out('pool.fits'), overwrite=True)
print('pool written:', cfg.out('pool.fits'), len(t), ' with >=1 TESS sector:', int((t['n_sectors'] > 0).sum()))
print('prelim sum of value (expected detectable SL systems, heuristic priors): %.3f; top-600: %.3f; top-1500: %.3f; top-4000: %.3f'
      % (val.sum(), np.sort(val)[::-1][:600].sum(), np.sort(val)[::-1][:1500].sum(), np.sort(val)[::-1][:4000].sum()))
import collections
print('solution types in pool:', collections.Counter(t['nss_solution_type']))
print('AMRF class in pool (0 = evolved, n/a):', collections.Counter(np.asarray(t['amrf_class']).tolist()))
print('done in %.0f s' % (time.time() - t00))
