"""Quick look: QLP flux (SAP and detrended), background and centroid around candidate epochs.

Usage: python -I b1_epochs.py OUT.png  CID[:SECTOR] [CID[:SECTOR] ...]
Epoch times and durations are taken from triage_epochs.csv (so the plotted epochs are exactly the triaged ones).
"""
import sys, os, warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); PIPE = os.path.dirname(HERE)
sys.path.append(PIPE)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from astropy.table import Table
import qlp

out = sys.argv[1]; want = sys.argv[2:]
EP = Table.read(os.path.join(HERE, 'triage_epochs.csv'))
for _c in ('covered', 'in_stack'):      # booleans come back from CSV as strings
    EP[_c] = np.array([str(x).strip() == 'True' for x in EP[_c]])
cells = []
for w in want:
    cid, _, sec = w.partition(':')
    m = (EP['cid'] == cid) & EP['covered']
    if sec:
        m &= EP['sector'] == int(sec)
    else:
        m &= EP['in_stack']
    for r in EP[m]:
        cells.append(r)
n = len(cells); ncol = min(5, n); nrow = int(np.ceil(n / ncol))
fig = plt.figure(figsize=(3.6 * ncol, 4.3 * nrow))
gs = fig.add_gridspec(nrow * 4, ncol, hspace=0.0, wspace=0.28)
for k, r in enumerate(cells):
    i, j = divmod(k, ncol)
    lc = qlp.read_lc(qlp.lc_path(int(r['tic']), int(r['sector'])))
    t = lc['time']; te = float(r['te']); D = float(r['D']) / 24.0
    half = max(1.5, 6 * D)
    m = np.abs(t - te) < half
    axs = [fig.add_subplot(gs[i * 4 + q, j]) for q in range(4)]
    def binned(y, nb=3):
        tt = t[m]; yy = y[m]
        k_ = len(tt) // nb
        if lc['dt'] > 0.01 or k_ < 5:
            return tt, yy
        nb = max(1, int(round(0.0208 / lc['dt'])))
        k_ = len(tt) // nb
        return tt[:k_ * nb].reshape(k_, nb).mean(1), np.nanmean(yy[:k_ * nb].reshape(k_, nb), 1)
    for ax, (y, lab, col) in zip(axs[:2], ((lc['sap'], 'SAP', 'k'), (lc['det'], 'KSPSAP', 'C0'))):
        tb, yb = binned(y)
        med = np.nanmedian(yb)
        ax.plot(tb - te, (yb / med - 1) * 1e3, '.', ms=2.5, color=col)
        ax.set_ylabel(lab + ' [ppt]', fontsize=7)
        lo, hi = np.nanpercentile((yb / med - 1) * 1e3, [1, 99]); pad = 0.25 * (hi - lo + 1e-3)
        ax.set_ylim(lo - pad, hi + pad)
    tb, bb = binned(lc['bkg']); axs[2].plot(tb - te, bb, '.', ms=2.5, color='C3'); axs[2].set_ylabel('bkg', fontsize=7)
    tb, xb = binned(lc['x']); tb, yb = binned(lc['y'])
    axs[3].plot(tb - te, (xb - np.nanmedian(xb)) * 1e3, '.', ms=2.5, color='C2', label='x')
    axs[3].plot(tb - te, (yb - np.nanmedian(yb)) * 1e3, '.', ms=2.5, color='C4', label='y')
    axs[3].set_ylabel('cen [mpx]', fontsize=7)
    lo, hi = np.nanpercentile(np.r_[(xb - np.nanmedian(xb)) * 1e3, (yb - np.nanmedian(yb)) * 1e3], [1, 99]); pad = 0.25 * (hi - lo + 1e-3)
    axs[3].set_ylim(lo - pad, hi + pad)
    for ax in axs:
        ax.axvspan(-D / 2, D / 2, color='gold', alpha=0.35, lw=0)
        ax.set_xlim(-half, half); ax.tick_params(labelsize=6)
    for ax in axs[:3]:
        ax.set_xticklabels([])
    axs[0].set_title(f"{str(r['cid']).replace('single_', 's_').replace('stack_', 'st_')[:26]}\nS{int(r['sector'])} c{int(r['camera'])}  t={te:.2f}  D={r['D']:.1f}h  z={r['z']:.1f}", fontsize=7)
    axs[3].set_xlabel('t - t_epoch [d]', fontsize=7)
fig.savefig(os.path.join(HERE, out), dpi=70, bbox_inches='tight')
print('wrote', out, n, 'panels')
