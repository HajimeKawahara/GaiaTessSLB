"""Diagnostic plots for events."""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config as cfg, qlp, vet, search as sr


def binned(t, f, bw):
    bi = np.floor((t - t.min()) / bw).astype(int)
    ub, inv, cnt = np.unique(bi, return_inverse=True, return_counts=True)
    tb = np.bincount(inv, t) / cnt; fb = np.bincount(inv, f) / cnt
    return tb[cnt >= 2], fb[cnt >= 2]


def event_panel(axs, pp, t0, dur_h, title='', pred=None, fit=None, expect=None):
    """axs: 5 axes (full LC, zoom SAP, zoom DET, bkg, centroid)."""
    t = pp['t']; f = pp['f']
    ax = axs[0]
    ax.plot(t, (f - 1) * 1e3, '.', ms=1.5, color='0.55')
    if pp['dt'] < 0.015:
        tb, fb = binned(t, f, 1.0 / 24)
        ax.plot(tb, (fb - 1) * 1e3, 'k.', ms=2)
    ax.axvline(t0, color='r', lw=0.8, alpha=0.7)
    if pred:
        for (tc, sg, lab, col) in pred:
            if t.min() - 5 < tc < t.max() + 5:
                ax.axvspan(tc - sg, tc + sg, color=col, alpha=0.12)
                ax.axvline(tc, color=col, lw=0.8, ls=':')
    lo, hi = np.nanpercentile((f - 1) * 1e3, [0.3, 99.7])
    ax.set_ylim(lo - 0.3 * (hi - lo), hi + 0.3 * (hi - lo))
    ax.set_title(title, fontsize=8); ax.set_ylabel('SAP [ppt]', fontsize=7)
    half = max(3.0 * dur_h / 24.0, 1.0)
    w = np.abs(t - t0) < half
    ax = axs[1]
    ax.plot(t[w] - t0, (f[w] - 1) * 1e3, '.', ms=2.5, color='0.5')
    if w.sum() > 20 and pp['dt'] < 0.015:
        tb, fb = binned(t[w], f[w], max(dur_h / 8.0, 0.5) / 24)
        ax.plot(tb - t0, (fb - 1) * 1e3, 'ko', ms=3)
    ax.axvspan(-dur_h / 48, dur_h / 48, color='orange', alpha=0.15)
    if fit and np.isfinite(fit.get('fit_amp', np.nan)):
        ax.set_title(f"fit: {fit['fit_amp']*1e6:+.0f}±{fit['fit_amp_err']*1e6:.0f} ppm, {fit['fit_dur_h']:.1f} h, "
                     f"asym {fit['fit_asym']:+.2f} peak {fit['fit_peaked']:+.2f}", fontsize=7)
    if expect:
        ax.text(0.02, 0.03, expect, transform=ax.transAxes, fontsize=6.5, color='b')
    ax.set_ylabel('SAP [ppt]', fontsize=7)
    ax = axs[2]
    d = pp['det']; okd = np.isfinite(d) & w
    if okd.sum():
        ax.plot(t[okd] - t0, (d[okd] / np.nanmedian(d[np.isfinite(d)]) - 1) * 1e3, '.', ms=2.5, color='C0')
    s = pp['sysrm']; oks = np.isfinite(s) & w
    if oks.sum():
        ax.plot(t[oks] - t0, (s[oks] / np.nanmedian(s[np.isfinite(s)]) - 1) * 1e3, '.', ms=2, color='C2', alpha=0.6)
    ax.axvspan(-dur_h / 48, dur_h / 48, color='orange', alpha=0.15)
    ax.set_ylabel('QLP det (blue) / sysrm (green) [ppt]', fontsize=6)
    ax = axs[3]
    ax.plot(t[w] - t0, pp['bkg'][w], '.', ms=2.5, color='C3')
    ax.axvspan(-dur_h / 48, dur_h / 48, color='orange', alpha=0.15)
    ax.set_ylabel('SAP_BKG', fontsize=7)
    ax = axs[4]
    ax.plot(t[w] - t0, pp['x'][w] - np.nanmedian(pp['x'][w]), '.', ms=2.5, color='C4', label='x')
    ax.plot(t[w] - t0, pp['y'][w] - np.nanmedian(pp['y'][w]), '.', ms=2.5, color='C5', label='y')
    ax.axvspan(-dur_h / 48, dur_h / 48, color='orange', alpha=0.15)
    ax.set_ylabel('centroid [pix]', fontsize=7); ax.legend(fontsize=6)
    for a in axs:
        a.tick_params(labelsize=6)


def contact_sheet(rows, fn, ncol=1, pred_fn=None, expect_fn=None):
    """rows: list of dict(tic, sector, t0, dur_h, title, + fit keys). One row of 5 panels per event."""
    n = len(rows)
    fig, axes = plt.subplots(n, 5, figsize=(22, 2.6 * n), squeeze=False,
                             gridspec_kw=dict(width_ratios=[2.2, 1.4, 1.2, 1, 1]))
    for i, r in enumerate(rows):
        p = qlp.lc_path(r['tic'], r['sector'])
        try:
            pp = vet.load(p)
            event_panel(axes[i], pp, r['t0'], r['dur_h'], title=r.get('title', ''), fit=r,
                        pred=pred_fn(r) if pred_fn else None, expect=expect_fn(r) if expect_fn else None)
        except Exception as ex:
            axes[i][0].set_title('ERR ' + str(ex)[:80], fontsize=7)
    plt.tight_layout()
    plt.savefig(fn, dpi=75)
    plt.close(fig)


def gaia_pred(sid, tmid, span=20.0):
    """Predicted conjunctions near tmid: list of (t, sigma, label, colour)."""
    import gaia
    g, mc = gaia.system(int(sid), nsamp=800)
    out = []
    for c, col in (('A', 'red'), ('B', 'blue')):
        P = mc['P'][0]; tc = mc['t' + c][0]
        k0 = np.round((tmid - tc) / P)
        for k in (k0 - 1, k0, k0 + 1):
            t = tc + k * P
            if abs(t - tmid) < span + 30:
                o = gaia.conj_offsets(mc, t)
                out.append((t, o['s' + c], c, col))
    return out


def sheet_from_table(V, fn, maxrows=12):
    import gaia
    rows = []
    for r in V[:maxrows]:
        g, _ = gaia.system(int(r['source_id']), nsamp=200)
        exp = (f"Gaia {str(g['nss_solution_type']).strip()} P={g['period']:.1f}d e={g['eccentricity']:.2f} "
               f"cos i={g['cosi_mc']:+.3f}±{g['sig_cosi']:.3f} T={g['T_est']:.1f} R1={g['R1']:.2f} M2dark={g['M2_mc']:.2f}\n"
               f"SL expect A: {g['ampA_sl']*1e6:.0f} ppm x {g['durA0_h']:.0f} h (Ptr {g['ptrA']:.2f});  "
               f"B: {g['ampB_sl']*1e6:.0f} ppm x {g['durB0_h']:.0f} h (Ptr {g['ptrB']:.2f})")
        rows.append(dict(tic=int(r['tic']), sector=int(r['sector']), t0=float(r['t0']), dur_h=float(r['dur_h']),
                         sid=int(r['source_id']), expect=exp,
                         title=(f"TIC {r['tic']} S{r['sector']} t0={r['t0']:.2f} D={r['dur_h']:.0f}h S/N={r['sign']*r['snr']:+.1f} "
                                f"amp={r['amp']*1e6:+.0f}ppm  dA={r['dA']:+.1f}±{r['sA']:.1f}d dB={r['dB']:+.1f}±{r['sB']:.1f}d"),
                         **{k: float(r[k]) for k in ['fit_amp', 'fit_amp_err', 'fit_dur_h', 'fit_asym', 'fit_peaked']}))
    contact_sheet(rows, fn, pred_fn=lambda r: gaia_pred(r['sid'], r['t0']), expect_fn=lambda r: r['expect'])
