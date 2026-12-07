"""Stage 6: run the pulse/dip search on every downloaded QLP light curve of the ranked targets.

Outputs: cache/<rel>_events.fits   all events with |S/N| >= 5 and their vetting metrics
         cache/<rel>_lcsum.fits    one row per light curve (noise per trial duration, coverage ...)
Usage: python -u s06_search.py [N_TOP] [NPROC]
"""
import os, sys, json, time
import numpy as np
from multiprocessing import Pool
from astropy.table import Table
import config as cfg, qlp, vet

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 6
ND = len(cfg.DUR_GRID_H)
EKEYS = ['t0', 'dur_h', 'dur_eff_h', 'snr', 'sign', 'amp', 'noise', 'white', 'p', 'd_edge', 'z_bkg', 'z_x', 'z_y', 'd_x', 'd_y', 'd_bkg', 'rb', 'sidelobe', 'w_h', 'ver',
         'amp_det', 'z_det', 'fit_t0', 'fit_dur_h', 'fit_amp', 'fit_amp_err', 'fit_dchi2', 'fit_rms', 'fit_asym',
         'fit_peaked', 'fit_snr_trim', 'fit_n_in', 'n_big', 'n_all', 'snr_glob', 'noise_loc', 'bkg_rough',
         'fit_step_dchi', 'fit_flank_dev', 'fit_flank_sig', 'fit_slope_r', 'fit_curv_r']


def one(job):
    sid, tic, sec = job
    p = qlp.lc_path(tic, sec)
    try:
        pp = vet.load(p)
        if pp is None:
            return job, None, []
        ev, mp = vet.process(pp, thresh=5.0)
        if mp is None:
            return job, None, []
        segs = mp['segs']
        summ = dict(n=len(pp['t']), dt=pp['dt'], tmin=float(pp['t'][0]), tmax=float(pp['t'][-1]),
                    span_valid=float(sum(s['t'][-1] - s['t'][0] for s in segs)), nseg=len(segs),
                    sig_pt=float(np.nanmedian(mp['sig_pt'])), noise=mp['noise'].tolist(), white=mp['white'].tolist(),
                    p=mp['p'].tolist(), ver=mp['ver'].tolist(), camera=pp['camera'], ccd=pp['ccd'], tmag=pp['tmag'],
                    cov=[float(np.isfinite(mp['z'][j]).sum() * pp['dt']) for j in range(ND)])
        return job, summ, ev
    except Exception as ex:
        return job, dict(error=str(ex)[:200]), []


if __name__ == '__main__':
    rk = Table.read(cfg.out('ranked.fits'))[:NTOP]
    ts = Table.read(cfg.out('tsec.fits'))
    tic = json.load(open(cfg.out('tic.json')))
    rank = {int(s): i for i, s in enumerate(rk['source_id'])}
    jobs = []
    for r in ts:
        sid = int(r['source_id'])
        m = tic.get(str(sid), {}).get('match') if sid in rank else None
        if m and os.path.exists(qlp.lc_path(int(m['ID']), int(r['sector']))):
            jobs.append((sid, int(m['ID']), int(r['sector'])))
    print(f'{len(jobs)} light curves to search ({len(set(j[0] for j in jobs))} targets)', flush=True)
    t0 = time.time()
    erows = []; lrows = []
    with Pool(NPROC) as pool:
        for k, (job, summ, ev) in enumerate(pool.imap_unordered(one, jobs, chunksize=8)):
            sid, ticid, sec = job
            if summ is None or 'error' in summ:
                lrows.append((sid, ticid, sec, 0, np.nan, np.nan, np.nan, 0.0, 0, np.nan, [np.nan] * ND, [np.nan] * ND,
                              [0] * ND, 0, 0, np.nan, [0.0] * ND, (summ or {}).get('error', 'empty')))
                continue
            lrows.append((sid, ticid, sec, summ['n'], summ['dt'], summ['tmin'], summ['tmax'], summ['span_valid'],
                          summ['nseg'], summ['sig_pt'], summ['noise'], summ['white'], summ['p'], summ['camera'] or 0,
                          summ['ccd'] or 0, summ['tmag'] if summ['tmag'] is not None else np.nan, summ['cov'], ''))
            for e in ev:
                erows.append((sid, ticid, sec, summ['camera'] or 0, summ['ccd'] or 0) +
                             tuple(float(e.get(kk, np.nan)) for kk in EKEYS) + (e['flags'],))
            if (k + 1) % 500 == 0:
                print(k + 1, 'done, %.0f s, %d events' % (time.time() - t0, len(erows)), flush=True)
    L = Table(rows=lrows, names=['source_id', 'tic', 'sector', 'n', 'dt', 'tmin', 'tmax', 'span_valid', 'nseg', 'sig_pt',
                                 'noise', 'white', 'p', 'camera', 'ccd', 'tmag', 'cov', 'error'])
    L.write(cfg.out('lcsum.fits'), overwrite=True)
    E = Table(rows=erows, names=['source_id', 'tic', 'sector', 'camera', 'ccd'] + EKEYS + ['flags']) if erows else Table()
    E.write(cfg.out('events.fits'), overwrite=True)
    print(f'searched {len(L)} light curves in {time.time()-t0:.0f} s; events |S/N|>=5: {len(E)}', flush=True)
    if len(E):
        for thr in (5, 6, 7, 8, 10):
            m = E['snr'] >= thr
            clean = m & (np.array([str(f).strip() == 'ok' for f in E['flags']]))
            print(f'  S/N>={thr}: {m.sum()} events ({(m & (E["sign"]>0)).sum()} pulses, {(m & (E["sign"]<0)).sum()} dips); '
                  f'passing automated cuts: {clean.sum()} ({(clean & (E["sign"]>0)).sum()} pulses, {(clean & (E["sign"]<0)).sum()} dips)')
