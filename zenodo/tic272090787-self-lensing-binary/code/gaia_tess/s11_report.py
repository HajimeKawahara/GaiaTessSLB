"""Stage 11: figures and markdown tables of the search (reads the cache products only).

Usage: python -u s11_report.py [N_TOP]
Writes fig_*.png in the project directory and cache/<rel>_report_tables.md, cache/<rel>_summary.json
"""
import os, sys, json, collections
import numpy as np
from astropy.table import Table
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config as cfg, gaia, plots, qlp, vet, orbits as ob

NTOP = int(sys.argv[1]) if len(sys.argv) > 1 else cfg.N_TARGETS
S = {}
md = []
pool = Table.read(cfg.out('pool.fits'))
rk_all = Table.read(cfg.out('ranked.fits'))
rk = rk_all[:NTOP]
L = Table.read(cfg.out('lcsum.fits')); L = L[L['n'] > 0]
E = Table.read(cfg.out('events.fits')); E['flags'] = [str(f).strip() for f in E['flags']]
V = Table.read(cfg.out('vetted.fits'))
A = Table.read(cfg.out('audit.fits'))
tic = json.load(open(cfg.out('tic.json')))
searched = sorted(set(int(s) for s in L['source_id']))
in_top = set(int(s) for s in rk['source_id'])
searched = [s for s in searched if s in in_top]
Lm = L[np.isin(L['source_id'], searched)]
S['n_pool'] = len(pool); S['n_ranked'] = len(rk_all); S['n_edge_strict'] = int(np.sum(rk_all['edge_strict']))
S['n_top'] = len(rk); S['n_targets_searched'] = len(searched); S['n_lc'] = len(Lm)
S['lc_days'] = float(np.sum(Lm['span_valid'])); S['sectors'] = [int(Lm['sector'].min()), int(Lm['sector'].max())]
S['n_lc_by_era'] = [int(np.sum(Lm['sector'] <= 26)), int(np.sum((Lm['sector'] > 26) & (Lm['sector'] <= 55))), int(np.sum(Lm['sector'] > 55))]
rks = rk[np.isin(rk['source_id'], searched)]
S['T_pct'] = [float(x) for x in np.percentile(rks['T_est'], [5, 50, 95])]
S['n_T_gt_10p5'] = int(np.sum(rks['T_est'] > 10.5)); S['P_pct'] = [float(x) for x in np.percentile(rks['period'], [5, 50, 95])]
S['types'] = dict(collections.Counter(str(x).strip() for x in rks['nss_solution_type']))
S['value_sl_total'] = float(np.sum(rk_all['value_sl'])); S['value_sl_searched'] = float(np.sum(rks['value_sl']))
ev_m = E[np.isin(E['source_id'], searched)]
for thr in (5.5, 7.0):
    m = ev_m['snr'] >= thr
    S[f'n_events_{thr}'] = int(m.sum()); S[f'n_events_ok_{thr}'] = int((m & (ev_m['flags'] == 'ok')).sum())
    S[f'n_pulses_ok_{thr}'] = int((m & (ev_m['flags'] == 'ok') & (ev_m['sign'] > 0)).sum())
    S[f'n_dips_ok_{thr}'] = int((m & (ev_m['flags'] == 'ok') & (ev_m['sign'] < 0)).sum())

# ---------------------------------------------------------------- fig: sample
fig, ax = plt.subplots(1, 4, figsize=(19, 4.4))
ax[0].plot(pool['period'], pool['T_est'], '.', ms=1, color='0.8', label=f'loose edge-on pool ({len(pool)})')
sc = ax[0].scatter(rks['period'], rks['T_est'], c=np.log10(np.clip(rks['value_sl'], 1e-6, None)), s=7, cmap='viridis', label=f'searched ({len(rks)})')
ax[0].set_xscale('log'); ax[0].invert_yaxis(); ax[0].set_xlabel('Gaia period [d]'); ax[0].set_ylabel('TESS magnitude (est.)')
ax[0].axhline(10.5, color='r', lw=0.8, ls='--'); ax[0].text(52, 10.4, 'Yamaguchi+24 limit', color='r', fontsize=7)
plt.colorbar(sc, ax=ax[0], label='log10 value (ranking metric)'); ax[0].legend(fontsize=7, loc='lower right')
ax[1].errorbar(rks['cosi_mc'], rks['ptrA'], xerr=rks['sig_cosi'], fmt='.', ms=3, lw=0.3, color='C0')
ax[1].set_xlabel('cos i (Gaia, correlated MC)'); ax[1].set_ylabel('transit probability at conjunction A'); ax[1].set_xlim(-0.2, 0.2)
amp = np.where(rks['wA_sl'] > 0, rks['ampA_sl'], rks['ampB_sl']); dur = rks['durA0_h']
sc = ax[2].scatter(dur, amp * 1e6, c=rks['T_est'], s=7, cmap='plasma_r')
ax[2].set_xscale('log'); ax[2].set_yscale('log'); ax[2].set_xlabel('expected central-chord duration [h]')
ax[2].set_ylabel('expected self-lensing amplitude if companion dark [ppm]'); plt.colorbar(sc, ax=ax[2], label='T mag')
v = np.sort(np.asarray(rk_all['value_sl']))[::-1]
ax[3].plot(np.arange(1, len(v) + 1), np.cumsum(v) / v.sum()); ax[3].set_xscale('log'); ax[3].axvline(NTOP, color='r', ls='--', lw=0.8)
ax[3].set_xlabel('rank'); ax[3].set_ylabel('cumulative fraction of ranking value'); ax[3].set_title('value is concentrated: top targets dominate', fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(cfg.BASE, 'fig_sample.png'), dpi=95); plt.close(fig)

# ---------------------------------------------------------------- eclipses at Gaia conjunctions
Vm = V[np.isin(V['source_id'], searched)]
dips = Vm[(Vm['sign'] < 0) & (Vm['snr'] >= 7.0)]
ecl_rows = []
gal = []
for sid in sorted(set(int(s) for s in dips['source_id'])):
    d = dips[dips['source_id'] == sid]
    atc = d[d['at_conj'] != '-']
    sp = float(d['short_period'][0]) if np.isfinite(d['short_period'][0]) else None
    g = rk[rk['source_id'] == sid][0]
    nA = int((atc['at_conj'] == 'A').sum()); nB = int((atc['at_conj'] == 'B').sum())
    dA = float(np.min(atc['fit_amp'][atc['at_conj'] == 'A'])) if nA else 0.0
    dB = float(np.min(atc['fit_amp'][atc['at_conj'] == 'B'])) if nB else 0.0
    best = d[np.argmin(d['fit_amp'])]
    nsig = [float(r['nA'] if r['at_conj'] == 'A' else r['nB']) for r in atc]
    ecl_rows.append(dict(sid=sid, tic=int(d['tic'][0]), type=str(g['nss_solution_type']).strip(), P=float(g['period']), e=float(g['eccentricity']),
                         T=float(g['T_est']), nA=nA, nB=nB, dA=dA, dB=dB, n_off=int(len(d) - len(atc)), short_P=sp,
                         nsig=nsig, M2=float(g['M2_mc']), cls=int(g['amrf_class']), ptrA=float(g['ptrA']), ptrB=float(g['ptrB']),
                         dur=float(best['fit_dur_h']), offs=[(float(r['dA'] if r['at_conj'] == 'A' else r['dB']), float(r['sA'] if r['at_conj'] == 'A' else r['sB'])) for r in atc]))
    if len(atc):
        b = atc[np.argmin(atc['fit_amp'])]
        gal.append(b)
ecl_conj = [r for r in ecl_rows if (r['nA'] + r['nB']) > 0 and not (r['short_P'] and r['short_P'] < 45)]
ecl_short = [r for r in ecl_rows if r['short_P'] and r['short_P'] < 45]
ecl_off = [r for r in ecl_rows if (r['nA'] + r['nB']) == 0 and not (r['short_P'] and r['short_P'] < 45)]
S['n_targets_dips'] = len(ecl_rows); S['n_ecl_conj'] = len(ecl_conj); S['n_ecl_short'] = len(ecl_short); S['n_dip_offconj'] = len(ecl_off)
S['n_dip_events'] = int(len(dips)); S['n_dip_events_conj'] = int((dips['at_conj'] != '-').sum())
allsig = np.array([x for r in ecl_conj for x in r['nsig']])
alloff = np.array([o for r in ecl_conj for o in r['offs']])
if len(allsig):
    S['conj_offset_rms_sigma'] = float(np.sqrt(np.mean((alloff[:, 0] / np.maximum(alloff[:, 1], 1e-3)) ** 2)))
    S['conj_offset_med_abs_days'] = float(np.median(np.abs(alloff[:, 0])))
    S['conj_offset_frac_within2'] = float(np.mean(allsig < 2))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    z = alloff[:, 0] / np.maximum(alloff[:, 1], 1e-3)
    ax[0].hist(np.clip(z, -6, 6), bins=np.arange(-6, 6.01, 0.5), color='C0', alpha=0.8)
    xx = np.linspace(-6, 6, 200); ax[0].plot(xx, len(z) * 0.5 * np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), 'k-', lw=1, label='N(0,1)')
    ax[0].set_xlabel('(observed eclipse time − Gaia-predicted conjunction) / σ_pred'); ax[0].set_ylabel('eclipses'); ax[0].legend()
    ax[0].set_title(f'{len(z)} eclipses on {len(ecl_conj)} systems: rms = {S["conj_offset_rms_sigma"]:.2f} σ', fontsize=9)
    ax[1].plot(alloff[:, 1], np.abs(alloff[:, 0]), 'o', ms=4); ax[1].plot([0.1, 100], [0.1, 100], 'k--', lw=0.8); ax[1].plot([0.1, 100], [0.3, 300], 'k:', lw=0.8)
    ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('predicted 1σ uncertainty of the conjunction [d]'); ax[1].set_ylabel('|observed − predicted| [d]')
    ax[1].set_title('dashed: 1σ, dotted: 3σ', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(cfg.BASE, 'fig_conj_validation.png'), dpi=95); plt.close(fig)
# gallery
if gal:
    gal = sorted(gal, key=lambda r: r['fit_amp'])[:30]
    n = len(gal); nc = 6; nr = int(np.ceil(n / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(3.3 * nc, 2.5 * nr), squeeze=False)
    for k, r in enumerate(gal):
        ax = axes[k // nc][k % nc]
        try:
            pp = vet.load(qlp.lc_path(int(r['tic']), int(r['sector'])))
            t0 = float(r['fit_t0']); half = max(2.5 * float(r['fit_dur_h']) / 24, 0.6)
            w = np.abs(pp['t'] - t0) < half
            ax.plot((pp['t'][w] - t0) * 24, (pp['f'][w] - np.median(pp['f'][w & (np.abs(pp['t'] - t0) > 0.6 * half)])) * 100, 'k.', ms=2)
            ax.set_title(f"TIC {r['tic']} S{r['sector']} conj {r['at_conj']}\nP={r['g_period']:.0f} d, Δ={(r['dA'] if r['at_conj']=='A' else r['dB']):+.1f}±{(r['sA'] if r['at_conj']=='A' else r['sB']):.1f} d", fontsize=7)
        except Exception as ex:
            ax.set_title('err', fontsize=7)
        ax.tick_params(labelsize=6)
    for k in range(n, nr * nc):
        axes[k // nc][k % nc].axis('off')
    fig.supxlabel('hours from eclipse centre', fontsize=9); fig.supylabel('SAP flux change [%]', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(cfg.BASE, 'fig_eclipses.png'), dpi=90); plt.close(fig)

md.append('### Eclipses at Gaia-predicted conjunctions\n')
md.append('| Gaia DR3 | TIC | type | P [d] | e | T | dips at A / B | depth A / B [%] | dur [h] | offsets (obs−pred)/σ | M2,dark | note |')
md.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in sorted(ecl_conj, key=lambda r: min(r['dA'], r['dB'])):
    note = ''
    if r['n_off']:
        note = f"{r['n_off']} dip(s) off-conjunction"
    md.append(f"| {r['sid']} | {r['tic']} | {r['type'][:10]} | {r['P']:.2f} | {r['e']:.2f} | {r['T']:.1f} | {r['nA']} / {r['nB']} | "
              f"{(f"{-r['dA']*100:.2f}" if r['nA'] else '–')} / {(f"{-r['dB']*100:.2f}" if r['nB'] else '–')} | {r['dur']:.1f} | {', '.join(f'{o[0]/max(o[1],1e-3):+.1f}' for o in r['offs'][:5])} | {r['M2']:.2f} | {note} |")
md.append('\n### Short-period eclipsing binaries (inner or contaminating; period from dip spacing)\n')
md.append('| Gaia DR3 | TIC | Gaia P [d] | dip spacing P [d] | n dips | max depth [%] |')
md.append('|---|---|---|---|---|---|')
for r in ecl_short:
    md.append(f"| {r['sid']} | {r['tic']} | {r['P']:.2f} | {r['short_P']:.3f} | {r['nA']+r['nB']+r['n_off']} | {-min(r['dA'], r['dB'], 0)*100:.2f} |")
md.append('\n### Dips not at a predicted conjunction (single events; not vetted further)\n')
md.append('| Gaia DR3 | TIC | Gaia P [d] | n dips |')
md.append('|---|---|---|---|')
for r in ecl_off:
    md.append(f"| {r['sid']} | {r['tic']} | {r['P']:.2f} | {r['n_off']} |")

# ---------------------------------------------------------------- pulse candidates
pul = Vm[(Vm['sign'] > 0)]
pul = pul[np.argsort(-pul['snr'])]
lens_ok = np.array([(r['at_conj'] == 'A') or (r['at_conj'] == 'B' and r['g_wA_sl'] < 1) for r in pul])
dexp = np.where(pul['at_conj'] == 'B', pul['g_durB0_h'], pul['g_durA0_h'])
aexp = np.where(pul['at_conj'] == 'B', pul['g_ampB_sl'], pul['g_ampA_sl'])
dur_ok = (pul['fit_dur_h'] >= 0.25 * dexp) & (pul['fit_dur_h'] <= 1.6 * dexp)
amp_ok = (pul['fit_amp'] >= 0.3 * aexp) & (pul['fit_amp'] <= 3.0 * aexp)
pul['lens_ok'] = lens_ok; pul['dur_ok'] = dur_ok; pul['amp_ok'] = amp_ok; pul['dur_exp'] = dexp; pul['amp_exp'] = aexp
pul['sl_consistent'] = lens_ok & dur_ok & amp_ok
pul.write(cfg.out('pulses.fits'), overwrite=True)
mv = json.load(open(os.path.join(cfg.BASE, 'manual_vetting.json'))) if os.path.exists(os.path.join(cfg.BASE, 'manual_vetting.json')) else {}
def status(r):
    return mv.get(f"{int(r['tic'])}_{int(r['sector'])}", mv.get(str(int(r['tic'])), 'NOT YET INSPECTED'))
sel = pul[(pul['snr'] >= 7) | pul['sl_consistent']]
md.append('\n### Pulse events surviving the automated cuts (S/N >= 7, or S/N >= 5.5 and consistent with the predicted self-lensing signal)\n')
md.append('| Gaia DR3 | TIC | sector | t0 [BTJD] | amp [ppm] | dur [h] | S/N | nearest conj. | offset [d] (σ) | expected amp [ppm] / dur [h] | SL-consistent | vetting status |')
md.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
for r in sel:
    c = r['at_conj']
    off = (r['dA'], r['sA'], r['nA']) if (c == 'A' or (c == '-' and r['nA'] < r['nB'])) else (r['dB'], r['sB'], r['nB'])
    md.append(f"| {r['source_id']} | {r['tic']} | {r['sector']} | {r['fit_t0']:.2f} | {r['fit_amp']*1e6:.0f} | {r['fit_dur_h']:.1f} | {r['snr']:.1f} | "
              f"{c if c != '-' else 'none'} | {off[0]:+.1f}±{off[1]:.1f} ({off[2]:.1f}σ) | {r['amp_exp']*1e6:.0f} / {r['dur_exp']:.1f} | "
              f"{'yes' if r['sl_consistent'] else 'no'} | {status(r)} |")
S['n_pulse_sel'] = int(len(sel)); S['n_pulse_sel_targets'] = len(set(int(x) for x in sel['source_id']))
S['n_pulse_sel_uninspected'] = int(sum(status(r) == 'NOT YET INSPECTED' for r in sel))
S['pulse_sel_uninspected'] = [f"{int(r['tic'])}_{int(r['sector'])}" for r in sel if status(r) == 'NOT YET INSPECTED']
if len(sel):
    for k in range(0, len(sel), 10):
        plots.sheet_from_table(sel[k:k + 10], os.path.join(cfg.BASE, f'fig_pulse_events_{k // 10 + 1}.png'), 10)
if os.path.exists(cfg.out('stack.fits')):
    ST = Table.read(cfg.out('stack.fits'))
    ST = ST[np.isin(ST['source_id'], searched)]
    sp = ST[(ST['sign'] > 0)]
    S['stack_n_targets'] = len(set(int(x) for x in ST['source_id']))
    S['stack_pulse_z_pct'] = [float(x) for x in np.percentile(sp['z'], [50, 90, 99])]
    c3 = sp[(sp['n_ep'] >= 3) & (sp['z'] >= 7) & (sp['z_loo'] >= 4.5)]
    c3 = c3[np.argsort(-c3['z'])]
    S['stack_n_cand'] = int(len(c3))
    md.append('\n### Stacked (multi-epoch) pulse search: Z >= 7, leave-one-out Z >= 4.5, >= 3 epochs\n')
    md.append('| Gaia DR3 | TIC | conj | Z | Z (leave-one-out) | epochs | amp [ppm] | dur [h] | P_best [d] | P_Gaia [d] | trials | expected amp [ppm] | status |')
    md.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    unin = []
    for r in c3:
        stt = mv.get(f"stack_{int(r['tic'])}_{str(r['conj']).strip()}", 'NOT YET INSPECTED')
        if stt == 'NOT YET INSPECTED':
            unin.append(f"{int(r['tic'])}_{str(r['conj']).strip()}")
        md.append(f"| {r['source_id']} | {r['tic']} | {r['conj']} | {r['z']:.1f} | {r['z_loo']:.1f} | {r['n_ep']} | {r['amp']*1e6:.0f} | {r['dur_h']:.1f} | "
                  f"{r['P_best']:.3f} | {r['P_gaia']:.3f} | {r['n_trials']:.1e} | {r['amp_exp']*1e6:.0f} | {stt} |")
    S['stack_uninspected'] = unin
    c2 = sp[(sp['n_ep'] == 2) & (sp['z'] >= 8) & (sp['z_loo'] >= 5)]
    S['stack_n_2epoch'] = int(len(c2))
S['n_pulses_5p5'] = int(len(pul)); S['n_pulses_7'] = int((pul['snr'] >= 7).sum())
S['n_pulses_conj'] = int(lens_ok.sum()); S['n_pulses_sl_consistent'] = int(pul['sl_consistent'].sum())
S['n_targets_pulse_sl_consistent'] = len(set(int(s) for s in pul['source_id'][pul['sl_consistent']]))

# ---------------------------------------------------------------- conjunction audit summary
Am = A[np.isin(A['source_id'], searched)]
cov = Am[(Am['q'] >= 0.5) & (Am['fcov'] >= 0.5)]
S['n_conj_covered'] = int(len(cov)); S['n_targets_conj_covered'] = len(set(int(s) for s in cov['source_id']))
S['n_conj_covered_A'] = int((cov['conj'] == 'A').sum()); S['n_conj_covered_B'] = int((cov['conj'] == 'B').sum())
S['n_conj_dip'] = int((cov['n_dip'] > 0).sum()); S['n_conj_pulse'] = int((cov['n_pulse'] > 0).sum())
# calibration of the Gaia transit probabilities: unique (target, conjunction) pairs that were covered
key = collections.OrderedDict()
for r in cov:
    k = (int(r['source_id']), str(r['conj']).strip())
    d = key.setdefault(k, dict(ptr=float(r['ptr']), dip=0, deep=0, q=0.0))
    d['dip'] += int(r['n_dip'] > 0); d['deep'] += int(r['scan_depth'] < -0.01)
    d['q'] = max(d['q'], float(r['q']) * float(r['fcov']))
ptr_u = np.array([d['ptr'] for d in key.values()]); dip_u = np.array([d['dip'] > 0 for d in key.values()])
deep_u = np.array([d['deep'] > 0 for d in key.values()]); q_u = np.array([d['q'] for d in key.values()])
S['calib_n_pairs'] = int(len(key)); S['calib_expected_transiting'] = float(np.sum(ptr_u * q_u))
S['calib_observed_dips'] = int(dip_u.sum()); S['calib_observed_dip_or_deep'] = int((dip_u | deep_u).sum())
S['calib_bins'] = [(lo, hi, int(((ptr_u >= lo) & (ptr_u < hi)).sum()), float(np.sum((ptr_u * q_u)[(ptr_u >= lo) & (ptr_u < hi)])),
                    int(dip_u[(ptr_u >= lo) & (ptr_u < hi)].sum())) for lo, hi in [(0, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 1.01)]]
lens = cov[cov['lens_ok'] > 0]
S['n_lens_conj_covered'] = int(len(lens)); S['n_lens_conj_targets'] = len(set(int(s) for s in lens['source_id']))
snr_e = lens['amp_exp'] / lens['noise_exp']
S['n_lens_conj_snr7'] = int((snr_e >= 7).sum()); S['n_lens_conj_snr7_ptr'] = float(np.sum(lens['ptr'][snr_e >= 7]))

# ---------------------------------------------------------------- sensitivity
if os.path.exists(cfg.out('inject.fits')):
    I = Table.read(cfg.out('inject.fits')); kind = np.array([str(k).strip() for k in I['kind']])
    g = kind == 'grid'
    amp = np.asarray(I['amp'][g]); dur = np.asarray(I['dur_h'][g]); tm = np.asarray(I['tmag'][g]); ok7 = np.asarray(I['snr_ok'][g]) >= 7
    any7 = np.asarray(I['snr_any'][g]) >= 7
    S['inj_n_grid'] = int(g.sum())
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ab = np.logspace(-4, np.log10(2e-2), 12); ac = np.sqrt(ab[:-1] * ab[1:])
    for (lo, hi), col in zip([(2, 5), (5, 10), (10, 20), (20, 40)], ['C0', 'C1', 'C2', 'C3']):
        m = (dur >= lo) & (dur < hi)
        eff = [ok7[m & (amp >= a1) & (amp < a2)].mean() if (m & (amp >= a1) & (amp < a2)).sum() > 10 else np.nan for a1, a2 in zip(ab[:-1], ab[1:])]
        ax[0].plot(ac * 1e6, eff, 'o-', color=col, label=f'{lo}-{hi} h')
    eff_all = [any7[(amp >= a1) & (amp < a2)].mean() for a1, a2 in zip(ab[:-1], ab[1:])]
    ax[0].plot(ac * 1e6, eff_all, 'k:', label='all durations, before automated cuts')
    ax[0].set_xscale('log'); ax[0].set_xlabel('injected pulse amplitude 2(R_E/R1)² [ppm]'); ax[0].set_ylabel('recovery fraction (S/N ≥ 7, passing cuts)')
    ax[0].legend(fontsize=8, title='central-chord duration'); ax[0].set_ylim(0, 1); ax[0].grid(alpha=0.3)
    for (lo, hi), col in zip([(6, 9), (9, 10.5), (10.5, 12), (12, 14)], ['C0', 'C1', 'C2', 'C3']):
        m = (tm >= lo) & (tm < hi)
        eff = [ok7[m & (amp >= a1) & (amp < a2)].mean() if (m & (amp >= a1) & (amp < a2)).sum() > 10 else np.nan for a1, a2 in zip(ab[:-1], ab[1:])]
        ax[1].plot(ac * 1e6, eff, 'o-', color=col, label=f'T = {lo}-{hi}  (n={m.sum()})')
        e = np.array(eff, float)
        # amplitude at which the efficiency first exceeds half of its plateau
        pl = np.nanmax(e) if np.isfinite(e).any() else np.nan
        i50 = np.where(e >= 0.5 * pl)[0]
        S[f'amp50_T{lo}_{hi}'] = float(ac[i50[0]] * 1e6) if len(i50) else None
        S[f'plateau_T{lo}_{hi}'] = float(pl) if np.isfinite(pl) else None
    ax[1].set_xscale('log'); ax[1].set_xlabel('injected pulse amplitude [ppm]'); ax[1].set_ylabel('recovery fraction'); ax[1].legend(fontsize=8); ax[1].set_ylim(0, 1); ax[1].grid(alpha=0.3)
    db = np.logspace(np.log10(2), np.log10(40), 8)
    H = np.full((len(db) - 1, len(ab) - 1), np.nan)
    for i in range(len(db) - 1):
        for j in range(len(ab) - 1):
            m = (dur >= db[i]) & (dur < db[i + 1]) & (amp >= ab[j]) & (amp < ab[j + 1])
            if m.sum() >= 8:
                H[i, j] = ok7[m].mean()
    im = ax[2].pcolormesh(ab * 1e6, db, H, vmin=0, vmax=1, cmap='viridis'); ax[2].set_xscale('log'); ax[2].set_yscale('log')
    ax[2].set_xlabel('amplitude [ppm]'); ax[2].set_ylabel('central-chord duration [h]'); plt.colorbar(im, ax=ax[2], label='recovery fraction')
    # known SLBs and the candidate for orientation
    for nm, a_, d_ in (('KIC 12254688', 467, 27), ('KOI-3278', 1000, 5), ('TIC 272090787', 950, 6.5)):
        ax[2].plot(a_, d_, '*', color='r' if 'TIC' in nm else 'w', mec='k', ms=12); ax[2].text(a_ * 1.15, d_, nm, color='w', fontsize=7)
    fig.suptitle(f'Injection-recovery of limb-darkened self-lensing pulses on {len(set(zip(I["tic"][g], I["sector"][g])))} real QLP light curves ({g.sum()} injections; random epoch within the sector, b ~ U(0, 0.95))', fontsize=10)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(os.path.join(cfg.BASE, 'fig_sensitivity.png'), dpi=95); plt.close(fig)
    S['inj_plateau'] = float(np.mean(ok7[amp > 5e-3])); S['inj_plateau_any'] = float(np.mean(any7[amp > 5e-3]))
    dpm = kind == 'dip'
    S['inj_dip_plateau'] = float(np.mean(np.asarray(I['snr_ok'][dpm])[np.asarray(I['amp'][dpm]) > 5e-3] >= 7)) if dpm.sum() else None

# ---------------------------------------------------------------- yield
if os.path.exists(cfg.out('yield.fits')):
    Y = Table.read(cfg.out('yield.fits'))
    idx = {int(s): i for i, s in enumerate(rk['source_id'])}
    wA = np.array([float(rk['wA_sl'][idx[int(s)]]) for s in Y['source_id']]); wB = 1 - wA
    pwd = np.array([float(rk['p_wd'][idx[int(s)]]) for s in Y['source_id']])
    cls = np.array([int(rk['amrf_class'][idx[int(s)]]) for s in Y['source_id']])
    tm = np.array([float(rk['T_est'][idx[int(s)]]) for s in Y['source_id']])
    f = lambda k: wA * np.nan_to_num(Y[k + '_A']) + wB * np.nan_to_num(Y[k + '_B'])
    S['yield_n_targets'] = int(len(Y))
    for k in ('ptr', 'pcov', 'pdet55d', 'pdet7d', 'pdet7', 'pstack', 'pany'):
        S['yield_sum_' + k] = float(np.sum(f(k)))
        S['yield_sum_pwd_' + k] = float(np.sum(pwd * f(k)))
    for c in (0, 1, 2, 3):
        S[f'yield_cls{c}_n'] = int((cls == c).sum()); S[f'yield_cls{c}_pany'] = float(np.sum(f('pany')[cls == c]))
    S['yield_pany_T_le_10p5'] = float(np.sum(f('pany')[tm <= 10.5])); S['yield_pany_T_gt_10p5'] = float(np.sum(f('pany')[tm > 10.5]))
    ecl_sids = set(r['sid'] for r in ecl_conj + ecl_short)
    noecl = np.array([int(s) not in ecl_sids for s in Y['source_id']])
    S['yield_n_noecl'] = int(noecl.sum())
    for k in ('ptr', 'pcov', 'pany', 'pdet7d', 'pstack'):
        S['yield_noecl_sum_' + k] = float(np.sum(f(k)[noecl]))
    S['yield_noecl_sum_pwd_pany'] = float(np.sum((pwd * f('pany'))[noecl]))
    for c in (0, 1, 2, 3):
        S[f'yield_noecl_cls{c}_n'] = int(((cls == c) & noecl).sum()); S[f'yield_noecl_cls{c}_pany'] = float(np.sum(f('pany')[(cls == c) & noecl]))
    cand = np.array([int(s) == 5213080743808714112 for s in Y['source_id']])
    if cand.any():
        S['yield_candidate'] = {k: float(f(k)[cand][0]) for k in ('ptr', 'pcov', 'pdet7d', 'pstack', 'pany')}
    # sample-level limit on the dark-companion fraction if N detections: f < N_up / sum p
    S['yield_top20_pany'] = [(int(Y['source_id'][i]), int(Y['tic'][i]), float(f('pany')[i])) for i in np.argsort(-f('pany'))[:20]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    o = np.argsort(-f('pany'))
    ax[0].plot(np.arange(1, len(o) + 1), np.cumsum(f('ptr')[o]), label='transits (|b|<1) at the lensing conjunction')
    ax[0].plot(np.arange(1, len(o) + 1), np.cumsum(f('pcov')[o]), label='… and ≥1 such conjunction inside a searched light curve')
    ax[0].plot(np.arange(1, len(o) + 1), np.cumsum(f('pany')[o]), label='… and detected (single pulse S/N≥7 or stack Z≥8)')
    ax[0].plot(np.arange(1, len(o) + 1), np.cumsum((pwd * f('pany'))[o]), 'k--', label='… × heuristic P(dark companion)')
    ax[0].set_xlabel('targets (sorted by detection probability)'); ax[0].set_ylabel('cumulative expected number of systems'); ax[0].legend(fontsize=7); ax[0].set_xscale('log')
    ax[1].scatter(tm, f('pany'), c=cls, s=10, cmap='tab10'); ax[1].set_yscale('log'); ax[1].set_ylim(1e-4, 1)
    ax[1].set_xlabel('TESS magnitude'); ax[1].set_ylabel('P(detect self-lensing | companion dark)'); ax[1].set_title('colour: AMRF class (0 evolved, 1, 2, 3)', fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(cfg.BASE, 'fig_yield.png'), dpi=95); plt.close(fig)

json.dump(S, open(cfg.out('summary.json'), 'w'), indent=1, default=float)
open(cfg.out('report_tables.md'), 'w').write('\n'.join(md) + '\n')
for k, v in S.items():
    print(f'{k}: {v}')
