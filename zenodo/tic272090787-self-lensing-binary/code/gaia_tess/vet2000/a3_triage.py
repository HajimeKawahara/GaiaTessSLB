"""Automatic triage of the candidates in candidates.csv with fixed, stated criteria.

Every epoch of every candidate is re-measured from the QLP light curve with the pipeline's own filters
(vet.load / vet.process / search.aux_z, imported read-only from the parent folder).

Epoch-level flags (an epoch is "bad" if any is set):
  e_coinc : >= 2 other targets on the same sector+camera have a same-sign |S/N| >= 5 event within +-0.3 d
            AND the Poisson probability of that many chance coincidences is < 0.05
            (chance rate from the same-sign event rate of that sector+camera)
  e_edge  : epoch closer than 1.0 d to a segment edge (orbit start/end or data gap > 0.25 d)
  e_dump  : a cadence with SPOC quality bit 32 (reaction-wheel desaturation) within D/2 + 0.25 d
  e_aux   : the same matched filter applied to the background or x/y centroid series gives |z| > 5
Candidate-level criteria (True = fails):
  c_epoch : single: the epoch is bad.  stack: after dropping bad epochs fewer than 2 remain, or the
            re-stacked z_clean < 7, or its leave-one-out value < 4.5
  c_amp   : amplitude / white-dwarf (dark companion) expectation > 3 or < 1/3
  c_dur   : duration / expected central chord > 1.5 or < 0.25
  c_dom   : stack only: z_loo < 0.5 z sqrt((n-1)/n) (one epoch carries it), or the per-epoch amplitudes are
            inconsistent with a common value (chi2 probability < 1e-3)
  c_var   : star variable in the light curve itself: eclipsing (a vetted dip with S/N >= 7 and depth >= 2 ppt
            on the target, or a dip stack with z >= 7, z_loo >= 4.5 and depth >= 2 ppt; the depth floor keeps
            white-dwarf occultations and the negative filter side lobes of a real pulse, both seen in
            TIC 272090787 at 0.5 ppt, from counting as eclipses), or busy (median number of |S/N| >= 7 events
            per light curve >= 2), or (stack) the dip stack at the same conjunction reaches >= 0.8 of the pulse z
  c_det   : QLP detrended flux (KSPSAP/DET) does not show it: combined z_det < 3 or amplitude ratio < 1/3
            (applied for D <= 9 h only; the QLP high-pass filter removes longer signals)
  c_uninf : single only: Gaia prediction uninformative (sigma > P/4, or chance probability of landing within
            the acceptance window p_chance > 0.5)
survive = no criterion fails.

Writes triage.csv (one row per candidate, one column per criterion), triage_epochs.csv and triage_summary.json.
Usage: python -I a3_triage.py [NPROC]
"""
import sys, os, json, collections, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.dirname(HERE)
NPROC = int(sys.argv[1]) if len(sys.argv) > 1 else 4
sys.argv = [sys.argv[0]]
sys.path.append(PIPE)
import numpy as np
from multiprocessing import Pool
from scipy import stats
from astropy.table import Table
from astropy.io import fits
import config as cfg, qlp, vet, search as sr

DG = np.array(cfg.DUR_GRID_H)
EDGE_D, DUMP_D, AUX_Z, COINC_DT = 1.0, 0.25, 5.0, 0.3
ECL_DEPTH = 2e-3


def lc_job(job):
    """job = (tic, sector, [(key, te, D, sign, use_mask), ...]) -> {key: dict}"""
    tic, sec, reqs = job
    out = {}
    path = qlp.lc_path(tic, sec)
    try:
        pp = vet.load(path)
        if pp is None:
            return out
        ev, mp = vet.process(pp, thresh=5.0)
        if mp is None:
            return out
        with fits.open(path, memmap=False) as f:
            d = f[1].data
            tq = np.array(d['TIME'], float); q = np.array(d['QUALITY'], np.int64)
        tdump = tq[(q & 32) > 0]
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
        for (key, te, D, sign, use_mask) in reqs:
            j = int(np.argmin(np.abs(DG - D)))
            nz = mp['noise'][j]
            idx = int(np.clip(np.searchsorted(tg, te), 1, len(tg) - 1))
            if abs(tg[idx - 1] - te) < abs(tg[idx] - te):
                idx -= 1
            covered = abs(tg[idx] - te) < 1.01 * pp['dt']
            s = mp['S'][j][idx] if covered else np.nan
            masked = bool(mk[sign][idx]) if covered else False
            seg = mp['segs'][int(mp['seg'][idx])]['t']
            r = dict(tic=tic, sector=sec, camera=int(pp['camera']), ccd=int(pp['ccd']), te=te, D=float(DG[j]), sign=sign,
                     covered=bool(covered and np.isfinite(s) and np.isfinite(nz) and nz > 0), masked=masked,
                     S=float(s) if covered else np.nan, sig=float(nz),
                     d_edge=float(min(te - seg[0], seg[-1] - te)) if covered else np.nan,
                     d_dump=float(np.min(np.abs(tdump - te))) if len(tdump) else np.nan)
            for k in ('bkg', 'x', 'y'):
                r['z_' + k] = sr.aux_z(pp, k, te, DG[j], norm=False)[1]
            a, z = sr.aux_z(pp, 'det', te, DG[j], norm=False)
            r['amp_det'] = a; r['z_det'] = z
            out[key] = r
    except Exception as ex:
        out['_error_%d_%d' % (tic, sec)] = repr(ex)
    return out


if __name__ == '__main__':
    C = Table.read(os.path.join(HERE, 'candidates.csv'))
    E = Table.read(cfg.out('events.fits')); V = Table.read(cfg.out('vetted.fits'))
    L = Table.read(cfg.out('lcsum.fits')); L = L[L['n'] > 0]
    S = Table.read(cfg.out('stack.fits'))
    Eflags = np.array([str(f).strip() for f in E['flags']])

    # ---- epochs of every candidate ---------------------------------------------------------
    jobs = collections.defaultdict(list); ep_keys = collections.defaultdict(list)
    for c in C:
        cid = str(c['cid']); tic = int(c['tic'])
        if c['kind'] == 'single':
            key = (cid, int(c['sector']))
            jobs[(tic, int(c['sector']))].append((key, float(c['t_ref']), float(c['search_dur_h']), 1, False))
            ep_keys[cid].append(key)
        else:
            for r in L[L['tic'] == tic]:
                tmid = 0.5 * (r['tmin'] + r['tmax'])
                te = float(c['t_ref'] + np.round((tmid - c['t_ref']) / c['P_best']) * c['P_best'])
                if r['tmin'] - 0.5 <= te <= r['tmax'] + 0.5:
                    key = (cid, int(r['sector']))
                    jobs[(tic, int(r['sector']))].append((key, te, float(c['dur_h']), 1, True))
                    ep_keys[cid].append(key)
    joblist = [(t, s, rq) for (t, s), rq in jobs.items()]
    print(len(C), 'candidates,', len(joblist), 'light curves to re-measure', flush=True)
    res = {}
    with Pool(NPROC) as pool:
        for k, o in enumerate(pool.imap_unordered(lc_job, joblist, chunksize=4)):
            res.update(o)
    errs = {k: v for k, v in res.items() if isinstance(k, str)}
    if errs:
        print('errors:', errs)

    # ---- coincidences ------------------------------------------------------------------------
    good = (E['snr'] >= 5.0) & (E['sidelobe'] == 0)
    idx_sc = collections.defaultdict(list)
    for i in np.where(good)[0]:
        idx_sc[(int(E['sector'][i]), int(E['camera'][i]), int(np.sign(E['sign'][i])))].append((float(E['t0'][i]), int(E['tic'][i])))
    nlc_sc = collections.Counter(zip(L['sector'].tolist(), L['camera'].tolist()))
    span_sc = {k: float(np.median(L['span_valid'][(L['sector'] == k[0]) & (L['camera'] == k[1])])) for k in nlc_sc}

    def coinc(r):
        lst = [(t, tc) for (t, tc) in idx_sc.get((r['sector'], r['camera'], r['sign']), []) if tc != r['tic']]
        n_same = len(set(tc for (t, tc) in lst if abs(t - r['te']) < COINC_DT))
        span = max(span_sc.get((r['sector'], r['camera']), 20.0), 5.0)
        mu = len(lst) * 2 * COINC_DT / span
        p = float(stats.poisson.sf(n_same - 1, mu)) if n_same > 0 else 1.0
        return n_same, mu, p, nlc_sc.get((r['sector'], r['camera']), 0)

    # ---- target-level variability --------------------------------------------------------------
    def target_var(tic, conj, zpulse):
        v = V[(V['tic'] == tic) & (V['sign'] < 0) & (V['snr'] >= 7) & (np.abs(V['fit_amp']) >= ECL_DEPTH)]
        sd = S[(S['tic'] == tic) & (S['sign'] < 0)]
        ecl = len(v) > 0 or bool(np.any((sd['z'] >= 7) & (sd['z_loo'] >= 4.5) & (np.abs(sd['amp']) >= ECL_DEPTH)))
        e = E[(E['tic'] == tic) & (E['snr'] >= 7) & (E['sidelobe'] == 0)]
        secs = L['sector'][L['tic'] == tic].tolist()
        cnt = collections.Counter(e['sector'].tolist())
        med_ev = float(np.median([cnt.get(s, 0) for s in secs])) if secs else 0.0
        zd = sd['z'][sd['conj'] == conj]
        zdip = float(zd.max()) if len(zd) else np.nan
        return ecl, med_ev, zdip

    rows = []; eprows = []
    for c in C:
        cid = str(c['cid']); tic = int(c['tic']); kind = str(c['kind'])
        eps = [res[k] for k in ep_keys[cid] if k in res]
        for r in eps:
            n_same, mu, pco, nlc = coinc(r)
            r['n_coinc_same'] = n_same; r['coinc_mu'] = mu; r['coinc_p'] = pco; r['n_lc_cam'] = nlc
            r['e_coinc'] = bool(n_same >= 2 and pco < 0.05)
            r['e_edge'] = bool(np.isfinite(r['d_edge']) and r['d_edge'] < EDGE_D)
            r['e_dump'] = bool(np.isfinite(r['d_dump']) and r['d_dump'] < 0.5 * r['D'] / 24.0 + DUMP_D)
            r['e_aux'] = bool(max(abs(np.nan_to_num(r['z_bkg'])), abs(np.nan_to_num(r['z_x'])), abs(np.nan_to_num(r['z_y']))) > AUX_Z)
            r['bad'] = r['e_coinc'] or r['e_edge'] or r['e_dump'] or r['e_aux']
            r['z'] = r['S'] / r['sig'] if r['covered'] else np.nan
        use = [r for r in eps if r['covered'] and not r['masked']]
        for r in eps:
            eprows.append(dict(cid=cid, in_stack=bool(r['covered'] and not r['masked']), **r))

        def stack(lst):
            if not lst:
                return np.nan, np.nan, np.nan, np.nan
            s = np.array([r['S'] for r in lst]); sg = np.array([r['sig'] for r in lst])
            w = 1 / sg ** 2
            z = float(np.sum(s * w) / np.sqrt(np.sum(w))); amp = float(np.sum(s * w) / np.sum(w))
            zk = s / sg; K = len(lst)
            loo = float((z * np.sqrt(K) - zk.max()) / np.sqrt(max(K - 1, 1))) if K > 1 else np.nan
            chi2 = float(np.sum((s - amp) ** 2 * w))
            return z, loo, amp, chi2

        z_re, loo_re, amp_re, chi2 = stack(use)
        clean = [r for r in use if not r['bad']]
        z_cl, loo_cl, amp_cl, _ = stack(clean)
        ecl, med_ev, zdip = target_var(tic, str(c['conj']), float(c['stat']))
        n_use = len(use)
        o = dict(cid=cid, kind=kind, tic=tic, conj=str(c['conj']), stat=float(c['stat']), z_loo=float(c['z_loo']), n_ep=int(c['n_ep']),
                 amp=float(c['amp']), dur_h=float(c['dur_h']), amp_exp=float(c['amp_exp']), dur_exp=float(c['dur_exp']),
                 P_gaia=float(c['P_gaia']), P_best=float(c['P_best']), t_ref=float(c['t_ref']),
                 n_ep_re=n_use, z_re=z_re, loo_re=loo_re, amp_re=amp_re, chi2_ep=chi2,
                 n_bad=int(sum(r['bad'] for r in use)), n_coinc=int(sum(r['e_coinc'] for r in use)),
                 n_edge=int(sum(r['e_edge'] for r in use)), n_dump=int(sum(r['e_dump'] for r in use)),
                 n_aux=int(sum(r['e_aux'] for r in use)), n_clean=len(clean), z_clean=z_cl, loo_clean=loo_cl,
                 amp_ratio=float(c['amp'] / c['amp_exp']) if c['amp_exp'] > 0 else np.nan,
                 dur_ratio=float(c['dur_h'] / c['dur_exp']) if c['dur_exp'] > 0 else np.nan,
                 eclipsing=bool(ecl), med_ev7_per_lc=med_ev, z_dip_same_conj=zdip)
        zdet = np.array([r['z_det'] for r in use], float); adet = np.array([r['amp_det'] for r in use], float)
        fin = np.isfinite(zdet)
        o['z_det_comb'] = float(np.sum(zdet[fin]) / np.sqrt(fin.sum())) if fin.any() else np.nan
        sw = np.array([1 / r['sig'] ** 2 for r in use]) if use else np.array([])
        o['amp_det_ratio'] = float(np.sum(adet[fin] * sw[fin]) / np.sum(sw[fin]) / amp_re) if fin.any() and amp_re else np.nan
        # ---- criteria
        if kind == 'single':
            o['c_epoch'] = bool(n_use == 0 or use[0]['bad'])
            o['c_dom'] = False
            o['c_uninf'] = (str(c['wrap']).strip() == 'True') or bool(c['p_chance'] > 0.5)
        else:
            o['c_epoch'] = bool(len(clean) < 2 or not (z_cl >= 7) or not (loo_cl >= 4.5))
            K = max(int(c['n_ep']), 2)
            pchi = float(stats.chi2.sf(chi2, n_use - 1)) if n_use > 1 and np.isfinite(chi2) else 1.0
            o['p_chi2_ep'] = pchi
            o['c_dom'] = bool(c['z_loo'] < 0.5 * c['stat'] * np.sqrt((K - 1) / K) or pchi < 1e-3)
            o['c_uninf'] = False
        o['c_amp'] = bool(not (1 / 3 <= o['amp_ratio'] <= 3))
        o['c_dur'] = bool(not (0.25 <= o['dur_ratio'] <= 1.5))
        o['c_var'] = bool(ecl or med_ev >= 2 or (kind == 'stack' and np.isfinite(zdip) and zdip >= 0.8 * c['stat']))
        dsearch = float(c['search_dur_h']) if kind == 'single' else float(c['dur_h'])
        o['det_applicable'] = bool(dsearch <= 9.0)
        o['c_det'] = bool(o['det_applicable'] and (not (o['z_det_comb'] >= 3) or not (o['amp_det_ratio'] >= 1 / 3)))
        crit = ['c_epoch', 'c_amp', 'c_dur', 'c_dom', 'c_var', 'c_det', 'c_uninf']
        o['n_fail'] = int(sum(o[k] for k in crit)); o['survive'] = o['n_fail'] == 0
        o['fails'] = ','.join(k[2:] for k in crit if o[k])
        o['prior'] = (str(c['prior_exact']) or str(c['prior_target']) or str(c['prior_weak']))[:160] if (c['prior_exact'] or c['prior_target'] or c['prior_weak']) else ''
        rows.append(o)
    keys = list(rows[0].keys()) + ['p_chi2_ep']
    T = Table(rows=[{k: r.get(k, np.nan) for k in dict.fromkeys(keys)} for r in rows])
    T.write(os.path.join(HERE, 'triage.csv'), overwrite=True)
    EP = Table(rows=eprows); EP.write(os.path.join(HERE, 'triage_epochs.csv'), overwrite=True)

    crit = ['c_epoch', 'c_amp', 'c_dur', 'c_dom', 'c_var', 'c_det', 'c_uninf']
    summ = dict(n_candidates=len(T), n_targets=len(set(T['tic'].tolist())), n_lc_remeasured=len(joblist), n_errors=len(errs))
    for kind in ('stack', 'single'):
        m = T['kind'] == kind
        summ[kind] = dict(n=int(m.sum()), n_survive=int((m & T['survive']).sum()),
                          fail_counts={k: int((m & T[k]).sum()) for k in crit},
                          fail_only={k: int((m & T[k] & (T['n_fail'] == 1)).sum()) for k in crit},
                          survivors=[str(x) for x in T['cid'][m & T['survive']]])
    st = T[T['kind'] == 'stack']
    summ['stack_z_recomputed_max_abs_diff'] = float(np.nanmax(np.abs(st['z_re'] - st['stat'])))
    summ['stack_z_recomputed_n_within_0p5'] = int(np.sum(np.abs(st['z_re'] - st['stat']) < 0.5))
    json.dump(summ, open(os.path.join(HERE, 'triage_summary.json'), 'w'), indent=1)
    print(json.dumps(summ, indent=1))
