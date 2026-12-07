"""Empirical null distribution of the stacked statistic for one target (look-elsewhere included).

The stack of s12_stack.py is the maximum of Z over ~1e5-5e6 trial ephemerides inside the Gaia posterior, so
its significance cannot be read from a Gaussian table.  Null used here: every light curve keeps its own
matched-filter series S_k(t) and masks, but is rolled by an independent random circular time shift.  This
keeps each light curve's noise distribution, red noise and artefacts, and destroys only the phase coherence
between epochs.  The search (same grid of tau, P and durations, same conjunction and sign, same code path as
s12_stack.one, copied below) is repeated on N scrambled realisations.

Output: stack_null_<TIC>_<conj>.json with the observed (z, z_loo), the scrambled maxima, and the fraction of
scrambles with z >= observed and with (z >= observed and z_loo >= observed z_loo).
Usage: python -I d1_stack_null.py TIC CONJ [N=40] [NPROC=4] [EXCLUDED_SECTORS, comma separated]
With excluded sectors the light curves of those sectors are left out of both the observed and the scrambled
stacks (used to ask whether a stack survives without its background-affected epochs); output gets a suffix.
"""
import sys, os, json, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.dirname(HERE)
TIC = int(sys.argv[1]); CONJ = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 40
NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 4
# (sys.argv is left untouched: spawned pool workers re-read it)
EXCL = [int(x) for x in sys.argv[5].split(',')] if len(sys.argv) > 5 else []
sys.path.append(PIPE)
import numpy as np
from multiprocessing import Pool
from astropy.table import Table
import config as cfg, qlp, vet, gaia

DG = np.array(cfg.DUR_GRID_H); MAX_TRIALS = 800000
G = {}


def build(tic):
    L = Table.read(cfg.out('lcsum.fits')); L = L[(L['tic'] == tic) & (L['n'] > 0)]
    sid = int(L['source_id'][0])
    gaia.load_corr()
    g, mc = gaia.system(sid, nsamp=2000, seed=5)
    maps = []
    for sec in sorted(int(s) for s in L['sector']):
        if sec in EXCL:
            continue
        pp = vet.load(qlp.lc_path(tic, sec))
        if pp is None:
            continue
        ev, mp = vet.process(pp, thresh=5.0)
        if mp is None:
            continue
        tg = mp['t']
        mk = {+1: np.zeros(len(tg), bool), -1: np.zeros(len(tg), bool)}
        for e in ev:
            foot = (0.5 * e['dur_h'] + e['w_h'] + e['dur_h']) / 24.0
            core = np.abs(tg - e['t0']) < e['dur_h'] / 24.0
            near = np.abs(tg - e['t0']) < foot
            for sg in (+1, -1):
                if e['sign'] == sg and e['flags'] != 'ok':
                    mk[sg] |= core
                if e['sign'] == -sg and not e['sidelobe'] and e['snr'] >= 7.0:
                    mk[sg] |= near
        maps.append((sec, tg, np.array(mp['S']), np.array(mp['noise']), float(pp['dt']), mk))
    return g, mc, maps


def best_stack(maps, g, mc, c, sign):
    """Copy of the inner loop of s12_stack.one for one conjunction and sign."""
    tmid = np.array([0.5 * (m[1][0] + m[1][-1]) for m in maps])
    tref = float(np.median(tmid))
    span = float(max(m[1][-1] for m in maps) - min(m[1][0] for m in maps))
    P_mc = mc['P']; tc = mc['t' + c]
    k0 = np.round((tref - tc[0]) / P_mc[0])
    tnom = tc[0] + k0 * P_mc[0]
    d = np.mod((tc + np.round((tref - tc) / P_mc) * P_mc) - tnom + 0.5 * P_mc, P_mc) - 0.5 * P_mc
    tau_lo, tau_hi = np.percentile(d, [0.2, 99.8])
    P_lo, P_hi = np.percentile(P_mc, [0.2, 99.8])
    if (tau_hi - tau_lo) > 0.9 * P_mc[0]:
        tau_lo, tau_hi = -0.5 * P_mc[0], 0.5 * P_mc[0]
    D0 = float(g['dur%s0_h' % c])
    js = [j for j, D in enumerate(DG) if 0.2 * D0 <= D <= 1.5 * D0] or [int(np.argmin(np.abs(DG - D0)))]
    best = None
    for j in js:
        D = DG[j] / 24.0
        dtau = D / 4.0
        dP = max(D / 4.0 / max(span / P_mc[0], 1.0), 1e-5)
        ntau = int(np.ceil((tau_hi - tau_lo) / dtau)) + 1
        nP = int(np.ceil((P_hi - P_lo) / dP)) + 1
        if ntau * nP > MAX_TRIALS:
            nP = max(1, MAX_TRIALS // ntau)
        taus = np.linspace(tau_lo, tau_hi, ntau); Ps = np.linspace(P_lo, P_hi, nP)
        TT, PP = np.meshgrid(taus, Ps, indexing='ij')
        num = np.zeros(TT.shape); den = np.zeros(TT.shape); nep = np.zeros(TT.shape, int)
        zmax1 = np.full(TT.shape, -np.inf)
        for (sec, tg, S, nz, dt, mk) in maps:
            if not np.isfinite(nz[j]) or nz[j] <= 0:
                continue
            tmid_lc = 0.5 * (tg[0] + tg[-1])
            m_ = np.round((tmid_lc - (tnom + TT)) / PP)
            te = tnom + TT + m_ * PP
            idx = np.clip(np.searchsorted(tg, te), 1, len(tg) - 1)
            idx = np.where(np.abs(tg[idx - 1] - te) < np.abs(tg[idx] - te), idx - 1, idx)
            ok = (np.abs(tg[idx] - te) < 1.01 * dt) & ~mk[sign][idx]
            s = np.where(ok, S[j][idx], np.nan)
            ok &= np.isfinite(s)
            z = np.where(ok, sign * s / nz[j], 0.0)
            num += np.where(ok, sign * s / nz[j] ** 2, 0.0)
            den += np.where(ok, 1.0 / nz[j] ** 2, 0.0)
            nep += ok
            zmax1 = np.maximum(zmax1, np.where(ok, z, -np.inf))
        with np.errstate(invalid='ignore', divide='ignore'):
            Z = np.where(nep >= 2, num / np.sqrt(den), -np.inf)
        i = np.unravel_index(np.argmax(Z), Z.shape)
        if np.isfinite(Z[i]) and (best is None or Z[i] > best['z']):
            K = nep[i]
            loo = (Z[i] * np.sqrt(K) - zmax1[i]) / np.sqrt(max(K - 1, 1))
            best = dict(z=float(Z[i]), loo=float(loo), nep=int(K), D=float(DG[j]), P=float(PP[i]), tau=float(TT[i]),
                        tau_range=float(tau_hi - tau_lo))
    return best


def init():
    G['g'], G['mc'], G['maps'] = build(TIC)


def scramble(seed):
    rng = np.random.default_rng(1000 + seed)
    maps = []
    for (sec, tg, S, nz, dt, mk) in G['maps']:
        k = int(rng.integers(0, len(tg)))
        maps.append((sec, tg, np.roll(S, k, axis=1), nz, dt, {s: np.roll(m, k) for s, m in mk.items()}))
    b = best_stack(maps, G['g'], G['mc'], CONJ, +1)
    return (b['z'], b['loo'], b['nep']) if b else (np.nan, np.nan, 0)


if __name__ == '__main__':
    init()
    obs = best_stack(G['maps'], G['g'], G['mc'], CONJ, +1)
    print('observed', obs, flush=True)
    if N <= 0:
        json.dump(dict(tic=TIC, conj=CONJ, excluded=EXCL, n_lc=len(G['maps']), observed=obs),
                  open(os.path.join(HERE, f'stack_obs_{TIC}_{CONJ}_excl{"_".join(map(str, EXCL))}.json'), 'w'), indent=1)
        sys.exit(0)
    with Pool(NPROC, initializer=init) as pool:
        res = pool.map(scramble, range(N), chunksize=1)
    z = np.array([r[0] for r in res]); loo = np.array([r[1] for r in res])
    out = dict(tic=TIC, conj=CONJ, excluded=EXCL, n_lc=len(G['maps']), observed=obs, n_scr=N, z_scr=[float(x) for x in z], loo_scr=[float(x) for x in loo],
               z_scr_pct_16_50_84=[float(x) for x in np.nanpercentile(z, [16, 50, 84])], z_scr_max=float(np.nanmax(z)),
               frac_z_ge_obs=float(np.mean(z >= obs['z'])),
               frac_z_and_loo_ge_obs=float(np.mean((z >= obs['z']) & (loo >= obs['loo']))),
               frac_pass_cut=float(np.mean((z >= 7) & (loo >= 4.5))))
    json.dump(out, open(os.path.join(HERE, f'stack_null_{TIC}_{CONJ}' + ('_excl' + '_'.join(map(str, EXCL)) if EXCL else '') + '.json'), 'w'), indent=1)
    print({k: v for k, v in out.items() if k not in ('z_scr', 'loo_scr')})
