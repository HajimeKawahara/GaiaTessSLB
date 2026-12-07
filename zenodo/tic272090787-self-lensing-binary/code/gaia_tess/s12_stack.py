"""Stage 12: multi-epoch (stacked) search along the Gaia ephemeris.

For every target with >= 2 light curves, scan a grid of ephemerides (conjunction time at a
reference epoch, period) spanning the Gaia Monte-Carlo posterior (0.2-99.8 percentiles) and
co-add the single-epoch matched-filter statistics S_k (flux units, noise sigma_k per light
curve and duration) at the implied epochs:

    Z(tau, P, D) = sum_k S_k / sigma_k^2  /  sqrt( sum_k 1 / sigma_k^2 )

for pulses (Z > 0) and dips (Z < 0), per conjunction (A, B) and per trial duration.  Pulses of a
self-lensing binary that are individually below threshold add coherently.  Recorded per target:
the best Z, its ephemeris, number of epochs, number of trials, and the leave-one-out Z (best Z
without its strongest epoch), which guards against single-epoch artefacts.

Output: cache/<rel>_stack.fits     Usage: python -u s12_stack.py [N_TOP] [NPROC]
"""
import os, sys, json, time, collections
import numpy as np
from multiprocessing import Pool
from astropy.table import Table
import config as cfg, qlp, vet, gaia, orbits as ob, search as sr

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 6
MAX_TRIALS = 800000
DG = np.array(cfg.DUR_GRID_H)


def one(job):
    sid, ticid, sectors = job
    out = []
    try:
        g, mc = gaia.system(sid, nsamp=2000, seed=5)
        maps = []
        for sec in sectors:
            pp = vet.load(qlp.lc_path(ticid, sec))
            if pp is None:
                continue
            ev, mp = vet.process(pp, thresh=5.0)
            if mp is None:
                continue
            # masks: for the pulse stack drop the footprint of every event that is not a clean pulse
            # (flagged artefacts, and dips whose flanks mimic pulses); vice versa for the dip stack
            tg = mp['t']
            mk = {+1: np.zeros(len(tg), bool), -1: np.zeros(len(tg), bool)}
            for e in ev:
                foot = (0.5 * e['dur_h'] + e['w_h'] + e['dur_h']) / 24.0
                core = np.abs(tg - e['t0']) < e['dur_h'] / 24.0
                near = np.abs(tg - e['t0']) < foot
                for sg in (+1, -1):
                    if e['sign'] == sg and e['flags'] != 'ok':
                        mk[sg] |= core            # flagged artefact of the same sign
                    if e['sign'] == -sg and not e['sidelobe'] and e['snr'] >= 7.0:
                        mk[sg] |= near            # flanks of a strong opposite-sign event
            maps.append((sec, tg, mp['S'], mp['noise'], float(pp['dt']), mk))
        if len(maps) < 2:
            return out
        tmid = np.array([0.5 * (m[1][0] + m[1][-1]) for m in maps])
        tref = float(np.median(tmid))
        span = float(max(m[1][-1] for m in maps) - min(m[1][0] for m in maps))
        for c in ('A', 'B'):
            P_mc = mc['P']; tc = mc['t' + c]
            # conjunction nearest tref for each sample, relative to the nominal one
            k0 = np.round((tref - tc[0]) / P_mc[0])
            tnom = tc[0] + k0 * P_mc[0]
            d = np.mod((tc + np.round((tref - tc) / P_mc) * P_mc) - tnom + 0.5 * P_mc, P_mc) - 0.5 * P_mc
            tau_lo, tau_hi = np.percentile(d, [0.2, 99.8])
            P_lo, P_hi = np.percentile(P_mc, [0.2, 99.8])
            if (tau_hi - tau_lo) > 0.9 * P_mc[0]:
                tau_lo, tau_hi = -0.5 * P_mc[0], 0.5 * P_mc[0]
            D0 = float(g['dur%s0_h' % c])
            js = [j for j, D in enumerate(DG) if 0.2 * D0 <= D <= 1.5 * D0] or [int(np.argmin(np.abs(DG - D0)))]
            for sign in (+1, -1):
                best = None; ntr_tot = 0
                for j in js:
                    D = DG[j] / 24.0
                    dtau = D / 4.0
                    dP = max(D / 4.0 / max(span / P_mc[0], 1.0), 1e-5)
                    ntau = int(np.ceil((tau_hi - tau_lo) / dtau)) + 1
                    nP = int(np.ceil((P_hi - P_lo) / dP)) + 1
                    if ntau * nP > MAX_TRIALS:            # coarsen the period grid (flagged via n_trials)
                        nP = max(1, MAX_TRIALS // ntau)
                    taus = np.linspace(tau_lo, tau_hi, ntau); Ps = np.linspace(P_lo, P_hi, nP)
                    TT, PP = np.meshgrid(taus, Ps, indexing='ij')
                    num = np.zeros(TT.shape); den = np.zeros(TT.shape); nep = np.zeros(TT.shape, int)
                    zmax1 = np.full(TT.shape, -np.inf)
                    for (sec, tg, S, nz, dt, mk) in maps:
                        if not np.isfinite(nz[j]) or nz[j] <= 0:
                            continue
                        tmid_lc = 0.5 * (tg[0] + tg[-1])
                        # epochs are counted from the reference conjunction: t = tnom + tau + m * P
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
                    ntr_tot += Z.size
                    i = np.unravel_index(np.argmax(Z), Z.shape)
                    if np.isfinite(Z[i]) and (best is None or Z[i] > best['z']):
                        # leave-one-out: remove the strongest epoch (approximate, equal-weight form)
                        K = nep[i]
                        zsum = num[i] / np.sqrt(den[i])
                        loo = (zsum * np.sqrt(K) - zmax1[i]) / np.sqrt(max(K - 1, 1))
                        best = dict(z=float(Z[i]), tau=float(TT[i]), P=float(PP[i]), D=float(DG[j]), nep=int(K), loo=float(loo),
                                    zmax1=float(zmax1[i]), amp=float(sign * num[i] / den[i]))
                if best:
                    out.append((sid, ticid, c, sign, best['z'], best['loo'], best['zmax1'], best['nep'], best['amp'], best['D'],
                                tnom + best['tau'], best['P'], best['tau'], float(tau_hi - tau_lo), float(P_hi - P_lo), ntr_tot,
                                len(maps), float(g['amp%s_sl' % c]), D0, float(g['ptr' + c]), float(g['period'])))
    except Exception as ex:
        out.append((sid, ticid, 'E', 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    return out


if __name__ == '__main__':
    rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
    ts = Table.read(cfg.out('tsec.fits'))
    tic = json.load(open(cfg.out('tic.json')))
    gaia.load_corr()
    secs = collections.defaultdict(list)
    for r in ts:
        secs[int(r['source_id'])].append(int(r['sector']))
    jobs = []
    for r in rk:
        sid = int(r['source_id'])
        m = tic.get(str(sid), {}).get('match')
        if not m:
            continue
        have = [s for s in sorted(secs.get(sid, [])) if os.path.exists(qlp.lc_path(int(m['ID']), s))]
        if len(have) >= 2:
            jobs.append((sid, int(m['ID']), have))
    print(f'{len(jobs)} targets with >= 2 light curves', flush=True)
    t0 = time.time(); rows = []
    with Pool(NPROC) as pool:
        for k, res in enumerate(pool.imap_unordered(one, jobs, chunksize=1)):
            rows.extend(res)
            if (k + 1) % 50 == 0:
                print(k + 1, 'targets, %.0f s' % (time.time() - t0), flush=True)
    names = ['source_id', 'tic', 'conj', 'sign', 'z', 'z_loo', 'z_max1', 'n_ep', 'amp', 'dur_h', 't_ref', 'P_best', 'tau',
             'tau_range', 'P_range', 'n_trials', 'n_lc', 'amp_exp', 'dur_exp', 'ptr', 'P_gaia']
    T = Table(rows=rows, names=names)
    T = T[T['conj'] != 'E']
    T.write(cfg.out('stack.fits'), overwrite=True)
    print(f'{len(T)} rows, {time.time()-t0:.0f} s', flush=True)
    for sg, nm in ((1, 'pulses'), (-1, 'dips')):
        m = T['sign'] == sg
        zz = np.sort(np.asarray(T['z'][m]))[::-1]
        print(f'  {nm}: top stacked Z: {np.round(zz[:12], 1)};  Z>=7 & loo>=4.5: {int(((T["z"]>=7)&(T["z_loo"]>=4.5)&m).sum())}')
