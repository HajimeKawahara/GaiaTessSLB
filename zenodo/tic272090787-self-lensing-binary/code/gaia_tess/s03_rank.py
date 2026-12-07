"""Stage 3: covariance-aware Monte Carlo of every pool system that has a corr_vec, conjunction
windows propagated to every TESS sector on which the star fell, final ranking.

Outputs: cache/<rel>_ranked.fits        one row per system (all with corr_vec), sorted by value
         cache/<rel>_tsec.fits          one row per (system, sector) with conjunction probabilities
Usage: python -u s03_rank.py
"""
import os, sys, glob, csv, time
import numpy as np
from scipy.special import erf
from astropy.table import Table
import config as cfg, orbits as ob

csv.field_size_limit(10 ** 8)
NS = 400
rng = np.random.default_rng(2026)
pool = Table.read(cfg.out('pool.fits'))
z = np.load(cfg.out('pool_sectors.npz'))
assert True
# pool was sorted after tess-point: map tess-point index -> source_id
ids_tp = z['ids']                      # source ids in the order used by tess-point
sec_by_sid = {}
for i, s, c, d in zip(z['sid'], z['sec'], z['cam'], z['ccd']):
    sec_by_sid.setdefault(int(ids_tp[i]), []).append((int(s), int(c), int(d)))

# sector time windows (BTJD)
st = np.genfromtxt(os.path.join(cfg.AUX, 'sector_times_mast.csv'), delimiter=',', names=True)
SEC_T = {int(r['sector']): (r['tmin_mjd'] - 56999.5, r['tmax_mjd'] - 56999.5) for r in st if r['sector'] < 1000}

# corr_vec cache
corr = {}
for fn in sorted(glob.glob(os.path.join(cfg.out('corr'), 'chunk_*.csv'))):
    with open(fn) as f:
        rd = csv.reader(f)
        hdr = next(rd)
        for row in rd:
            if not row:
                continue
            d = dict(zip(hdr, row))
            cv = np.array([float(x) for x in d['corr_vec'].strip('{}').split(',') if x not in ('', 'NaN', 'null')])
            fl = lambda k: float(d[k]) if d.get(k, '') not in ('', 'null', 'NaN') else np.nan
            corr[int(d['source_id'])] = dict(corr_vec=cv, bit_index=int(float(d['bit_index'])) if d['bit_index'] else -1,
                                             c_err=fl('c_thiele_innes_error'), h_err=fl('h_thiele_innes_error'),
                                             gamma_err=fl('center_of_mass_velocity_error'),
                                             n_obs=fl('astrometric_n_good_obs_al'), efficiency=fl('efficiency'))
print('corr_vec available for', len(corr), 'systems', flush=True)

pdet = lambda s: 0.5 * (1 + erf((s - 7.5) / (1.5 * np.sqrt(2))))
def ptr(mu, sig, xc):
    s = max(sig, 1e-4) * np.sqrt(2)
    return 0.5 * (erf((xc - mu) / s) - erf((-xc - mu) / s))

def size_kb(sec):
    return 80 if sec <= 26 else (210 if sec <= 55 else 700)

rows = []; ts_rows = []
names = pool.colnames
t0 = time.time()
for ir in range(len(pool)):
    sid = int(pool['source_id'][ir])
    if sid not in corr:
        continue
    r = {k: pool[k][ir] for k in names}
    c = corr[sid]
    row = dict(r)
    row['nss_solution_type'] = str(r['nss_solution_type']).strip()
    row['corr_vec'] = c['corr_vec']
    row['c_thiele_innes_error'] = c['c_err']; row['h_thiele_innes_error'] = c['h_err']
    row['center_of_mass_velocity_error'] = c['gamma_err']
    for k in ('ra', 'dec', 'pmra', 'pmdec'):
        row[k + '_error'] = 1.0                     # only used to mark these as fitted parameters
    M1 = float(r['M1']); R1 = float(r['R1'])
    mc = ob.system_mc(row, M1, R1, NS, rng, ref_epoch=cfg.REF_EPOCH)
    ci = mc['cosi']
    mu = float(np.median(ci)); sig = float(0.7413 * (np.percentile(ci, 75) - np.percentile(ci, 25)))
    a_au = float(np.median(mc['a_au'])); M2 = float(np.median(mc['M2']))
    rA = float(np.median(mc['rA'])); rB = float(np.median(mc['rB']))
    xcA = R1 * ob.RSUN_AU / (a_au * rA); xcB = R1 * ob.RSUN_AU / (a_au * rB)
    pA = ptr(mu, sig, xcA); pB = ptr(mu, sig, xcB)
    ampA = ob.sl_amplitude(M2, a_au * rA, R1); ampB = ob.sl_amplitude(M2, a_au * rB, R1)
    vA = float(np.median(mc['vA'])); vB = float(np.median(mc['vB']))
    durA = ob.sl_duration_h(R1, a_au, M1 + M2, vA); durB = ob.sl_duration_h(R1, a_au, M1 + M2, vB)   # central chord
    s1h = float(ob.tess_noise_1h_ppm(r['T_est'])) * 1e-6
    # empirical QLP-SAP noise of the matched filter (first 650 light curves): white term x 1.22 filter
    # penalty x red-noise growth (1 + D/20 h), plus a ~120 ppm floor for bright stars
    def nz(D):
        D = max(D * np.pi / 4, 0.5)
        return np.hypot(s1h / np.sqrt(D) * 1.22 * (1 + D / 20.0), 120e-6)
    snrA = ampA / nz(durA)
    snrB = ampB / nz(durB)
    is_sb1 = row['nss_solution_type'] == 'AstroSpectroSB1'
    wA, wB = (1.0, 0.0) if is_sb1 else (0.5, 0.5)
    p_wd = float(r['p_wd'])
    # timing precision of the conjunctions at a mid-TESS epoch (BTJD 2800)
    def sig_at(tc, tref):
        d = ob.nearest_conj_offset(tc, mc['P'], tref + 0 * tc) - ob.nearest_conj_offset(tc[:1], mc['P'][:1], tref)
        d = np.mod(d + 0.5 * mc['P'], mc['P']) - 0.5 * mc['P']
        return float(0.7413 * (np.percentile(d, 75) - np.percentile(d, 25)))
    sigA_1500 = sig_at(mc['tA'], 1500.0); sigA_3500 = sig_at(mc['tA'], 3500.0)
    val_sl = 0.0; val_ecl = 0.0; nsec = 0; ncovA = 0.0; ncovB = 0.0
    for (sec, cam, ccd) in sorted(sec_by_sid.get(sid, [])):
        if sec not in SEC_T or sec > cfg.QLP_MAX_SECTOR:
            continue
        t1, t2 = SEC_T[sec]
        qA = ob.prob_conj_in_window(mc['tA'], mc['P'], t1, t2)
        qB = ob.prob_conj_in_window(mc['tB'], mc['P'], t1, t2)
        v_sl = p_wd * (wA * pA * pdet(snrA) * qA + wB * pB * pdet(snrB) * qB)
        v_ecl = pA * qA + pB * qB
        ts_rows.append((sid, sec, cam, ccd, qA, qB, v_sl, v_ecl, size_kb(sec)))
        val_sl += v_sl; val_ecl += v_ecl; nsec += 1; ncovA += qA; ncovB += qB
    edge_strict = (abs(mu) < cfg.COSI_ABS) or (abs(mu) < cfg.COSI_NSIG * sig)
    rows.append((sid, mu, sig, float(np.degrees(np.arccos(np.clip(ci[0], -1, 1)))),
                 float(np.degrees(0.7413 * (np.percentile(np.arccos(np.clip(ci, -1, 1)), 75) - np.percentile(np.arccos(np.clip(ci, -1, 1)), 25)))),
                 M2, float(np.std(mc['M2'])), a_au, pA, pB, ampA, ampB, durA, durB, snrA, snrB, wA, wB,
                 sigA_1500, sigA_3500, nsec, ncovA, ncovB, val_sl, val_ecl, bool(mc['corr_used']), edge_strict,
                 float(np.degrees(mc['omega'][0])), float(mc['tA'][0]), float(mc['tB'][0])))
    if len(rows) % 1000 == 0:
        print(len(rows), 'systems, %.0f s' % (time.time() - t0), flush=True)

cols = ['source_id', 'cosi_mc', 'sig_cosi', 'incl_deg', 'sig_incl_deg', 'M2_mc', 'sig_M2', 'a_au_mc', 'ptrA', 'ptrB',
        'ampA_sl', 'ampB_sl', 'durA0_h', 'durB0_h', 'snrA_exp', 'snrB_exp', 'wA_sl', 'wB_sl', 'sig_tconj_1500',
        'sig_tconj_3500', 'n_sec_qlp', 'ncovA', 'ncovB', 'value_sl', 'value_ecl', 'corr_used', 'edge_strict',
        'omega_nom', 'tA_nom', 'tB_nom']
R = Table(rows=rows, names=cols)
# join with pool columns
idx = {int(s): i for i, s in enumerate(pool['source_id'])}
sub = pool[[idx[int(s)] for s in R['source_id']]]
for c in cols[1:]:
    sub[c] = R[c]
sub['value'] = sub['value_sl'] + 0.1 * sub['value_ecl'] * 0.05     # eclipse term: small tie-breaker
sub = sub[np.argsort(-np.asarray(sub['value']))]
_, first = np.unique(np.asarray(sub['source_id']), return_index=True)      # a source can have two astrometric rows
sub = sub[np.sort(first)]
sub['rank'] = np.arange(len(sub))
sub.write(cfg.out('ranked.fits'), overwrite=True)
TS = Table(rows=ts_rows, names=['source_id', 'sector', 'camera', 'ccd', 'qA', 'qB', 'v_sl', 'v_ecl', 'size_kb'])
_, first = np.unique(np.asarray(TS['source_id']).astype(np.int64) * 1000 + np.asarray(TS['sector']), return_index=True)
TS = TS[np.sort(first)]
TS.write(cfg.out('tsec.fits'), overwrite=True)
strict = np.asarray(sub['edge_strict'])
print(f'ranked {len(sub)} systems; edge-on-consistent with correlated sigma: {strict.sum()}')
v = np.asarray(sub['value_sl'])
for n in (300, 600, 1000, 1500, 3000, len(sub)):
    print(f'  top {n}: sum value_sl = {v[:n].sum():.3f}  sum value_ecl = {np.asarray(sub["value_ecl"])[:n].sum():.2f}')
print('median sigma(cos i) correlated vs uncorrelated: %.4f vs %.4f' % (np.median(sub['sig_cosi']), np.median(sub['sig_cosi_nc'])))
print('median sigma(t_conj) at BTJD 1500 / 3500: %.1f / %.1f d' % (np.median(sub['sig_tconj_1500']), np.median(sub['sig_tconj_3500'])))
