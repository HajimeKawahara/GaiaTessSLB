"""Helpers tying the ranked Gaia table, corr_vec cache and orbit Monte Carlo together."""
import os, glob, csv
import numpy as np
from astropy.table import Table
import config as cfg, orbits as ob

csv.field_size_limit(10 ** 8)
_corr = None
_rk = None
_idx = None


def load_corr():
    global _corr
    if _corr is not None:
        return _corr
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
                sid = int(d['source_id'])
                # a source can have two NSS rows (e.g. Orbital + SB1): keep the astrometric one (longest corr_vec)
                if sid in corr and len(corr[sid]['corr_vec']) >= len(cv):
                    continue
                corr[sid] = dict(corr_vec=cv, bit_index=int(float(d['bit_index'])) if d['bit_index'] else -1,
                                 c_err=fl('c_thiele_innes_error'), h_err=fl('h_thiele_innes_error'),
                                 gamma_err=fl('center_of_mass_velocity_error'),
                                 n_obs=fl('astrometric_n_good_obs_al'), efficiency=fl('efficiency'))
    _corr = corr
    return corr


def ranked():
    global _rk, _idx
    if _rk is None:
        _rk = Table.read(cfg.out('ranked.fits'))
        _idx = {int(s): i for i, s in enumerate(_rk['source_id'])}
    return _rk, _idx


def mc_row(r, corr):
    """Build the dict consumed by orbits.system_mc from a pool/ranked table row."""
    row = {k: r[k] for k in r.colnames}
    row['nss_solution_type'] = str(r['nss_solution_type']).strip()
    c = corr.get(int(r['source_id']))
    if c is not None:
        row['corr_vec'] = c['corr_vec']
        row['c_thiele_innes_error'] = c['c_err']; row['h_thiele_innes_error'] = c['h_err']
        row['center_of_mass_velocity_error'] = c['gamma_err']
    for k in ('ra', 'dec', 'pmra', 'pmdec'):
        row[k + '_error'] = 1.0          # marks these as fitted parameters (their values are unused)
    return row


def system(sid, nsamp=2000, seed=1):
    rk, idx = ranked()
    r = rk[idx[int(sid)]]
    mc = ob.system_mc(mc_row(r, load_corr()), float(r['M1']), float(r['R1']), nsamp,
                      np.random.default_rng(seed + int(sid) % 100000), ref_epoch=cfg.REF_EPOCH)
    return r, mc


def conj_offsets(mc, t):
    """Offset of time t from the nearest predicted conjunction A and B.

    Returns dict: dA/dB (nominal offset, days), sA/sB (robust 1-sigma of the prediction at that epoch),
    nA/nB (|offset|/sigma), and wrap flags (sigma > P/4: prediction uninformative)."""
    out = {}
    for c in ('A', 'B'):
        tc = mc['t' + c]; P = mc['P']
        d = ob.nearest_conj_offset(tc, P, t)
        d0 = d[0]
        # distribution of predicted conjunction time near t, relative to the nominal prediction
        rel = np.mod((d0 - d) + 0.5 * P, P) - 0.5 * P
        s = 0.7413 * (np.percentile(rel, 75) - np.percentile(rel, 25))
        out['d' + c] = float(d0); out['s' + c] = float(s)
        out['n' + c] = float(abs(d0) / s) if s > 0 else np.nan
        out['wrap' + c] = bool(s > 0.25 * P[0])
        # two-sided MC p-value: fraction of samples whose predicted conjunction is farther from the
        # nominal one than the event is
        out['p' + c] = float(np.mean(np.abs(rel) >= abs(d0)))
    out['P'] = float(mc['P'][0])
    return out
