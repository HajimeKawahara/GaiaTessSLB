"""Search summary of the extended (top-2000) run, from the final pipeline tables only.

Reads  ../cache/dr3_{events,vetted,lcsum,audit,stack,ranked,tsec}.fits
Writes summary.json (the summary numbers of the search and of the dip stacks).
Usage: python -I a1_summary.py
"""
import os, json
import numpy as np
from astropy.table import Table

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.join(HERE, '..', 'cache')
rd = lambda n: Table.read(os.path.join(C, f'dr3_{n}.fits'))
E, V, L, A, S, R, TS = (rd(n) for n in ('events', 'vetted', 'lcsum', 'audit', 'stack', 'ranked', 'tsec'))
NTOP = 2000
top = R[:NTOP]
out = {}

# ---- sample / light curves ------------------------------------------------------------------
Lg = L[L['n'] > 0]
in_top = np.isin(Lg['source_id'], top['source_id'])
out['n_top'] = NTOP
out['n_targets_with_lc'] = int(len(set(Lg['source_id'][in_top])))
out['n_lc'] = int(in_top.sum())
out['n_lc_empty'] = int((L['n'] <= 0).sum())
out['n_lc_outside_top'] = int((~in_top).sum())
out['sector_min'] = int(Lg['sector'].min()); out['sector_max'] = int(Lg['sector'].max())
out['n_distinct_sectors'] = int(len(set(Lg['sector'])))
out['lc_days'] = float(np.sum(Lg['span_valid']))
out['n_targets_ge2_lc'] = int(sum(1 for s in set(Lg['source_id']) if (Lg['source_id'] == s).sum() >= 2)) if False else \
    int((np.unique(Lg['source_id'], return_counts=True)[1] >= 2).sum())

# ---- expected-yield coverage -------------------------------------------------------------------
tot = float(np.sum(R['value_sl']))
have_t = np.isin(R['source_id'], Lg['source_id'])
out['yield_frac_top2000_of_ranked'] = float(np.sum(top['value_sl']) / tot)
out['yield_frac_targets_with_lc'] = float(np.sum(R['value_sl'][have_t]) / tot)
# pair level: (target, sector) pairs with a light curve, weighted by the per-pair value v_sl of s03/s05
have_pairs = set(zip(Lg['source_id'].tolist(), Lg['sector'].tolist()))
hp = np.array([(int(s), int(k)) in have_pairs for s, k in zip(TS['source_id'], TS['sector'])])
vs = np.asarray(TS['v_sl'], float)
out['yield_frac_pairs_with_lc'] = float(vs[hp].sum() / vs.sum())
intop_ts = np.isin(TS['source_id'], top['source_id'])
out['yield_frac_pairs_with_lc_within_top2000'] = float(vs[hp & intop_ts].sum() / vs[intop_ts].sum())
out['n_pairs_top2000'] = int(intop_ts.sum()); out['n_pairs_top2000_with_lc'] = int((hp & intop_ts).sum())

# ---- conjunction audit ---------------------------------------------------------------------
cov = A[(A['q'] >= 0.5) & (A['fcov'] >= 0.5)]
out['n_conj_well_covered'] = int(len(cov)); out['n_targets_conj_well_covered'] = int(len(set(cov['source_id'])))
out['n_conj_well_covered_A'] = int((cov['conj'] == 'A').sum()); out['n_conj_well_covered_B'] = int((cov['conj'] == 'B').sum())
out['n_conj_with_vetted_pulse'] = int((cov['n_pulse'] > 0).sum()); out['n_conj_with_vetted_dip'] = int((cov['n_dip'] > 0).sum())
lens = cov[cov['lens_ok'] > 0]
out['n_lens_conj_well_covered'] = int(len(lens))
snr_e = np.asarray(lens['amp_exp'] / lens['noise_exp'], float)
out['n_lens_conj_expected_snr_ge7'] = int((snr_e >= 7).sum())

# ---- events -------------------------------------------------------------------------------
fl = np.array([str(f).strip() for f in E['flags']])
for thr in (5.0, 5.5, 7.0):
    m = E['snr'] >= thr
    k = str(thr)
    out[f'n_events_{k}'] = int(m.sum())
    out[f'n_events_ok_{k}'] = int((m & (fl == 'ok')).sum())
    out[f'n_pulses_ok_{k}'] = int((m & (fl == 'ok') & (E['sign'] > 0)).sum())
    out[f'n_dips_ok_{k}'] = int((m & (fl == 'ok') & (E['sign'] < 0)).sum())
out['n_vetted'] = int(len(V)); out['n_vetted_targets'] = int(len(set(V['source_id'])))
p7 = V[(V['sign'] > 0) & (V['snr'] >= 7)]
in3 = (np.abs(p7['dA']) <= 3 * p7['sA']) | (np.abs(p7['dB']) <= 3 * p7['sB'])
out['n_vetted_pulses_snr7'] = int(len(p7)); out['n_vetted_pulses_snr7_within3sig'] = int(in3.sum())
out['n_vetted_pulses_snr7_within3sig_targets'] = int(len(set(p7['tic'][in3])))

# ---- stacks -------------------------------------------------------------------------------
out['n_stack_targets'] = int(len(set(S['tic']))); out['n_stack_rows'] = int(len(S))
sp = S[S['sign'] > 0]; sd = S[S['sign'] < 0]
cp = sp[(sp['z'] >= 7) & (sp['z_loo'] >= 4.5)]
out['n_pulse_stack_cand_rows'] = int(len(cp)); out['n_pulse_stack_cand_targets'] = int(len(set(cp['tic'])))
out['n_pulse_stack_cand_nep_ge3'] = int((cp['n_ep'] >= 3).sum())
out['n_pulse_stack_z_ge7_rows'] = int((sp['z'] >= 7).sum()); out['n_pulse_stack_z_ge7_targets'] = int(len(set(sp['tic'][sp['z'] >= 7])))
# best pulse-stack z per target: the null level of the statistic (millions of trial ephemerides per target)
bz = np.array([sp['z'][sp['tic'] == t].max() for t in set(sp['tic'])])
out['pulse_stack_bestz_pct_5_50_95'] = [float(x) for x in np.percentile(bz, [5, 50, 95])]
out['median_n_trials'] = float(np.median(sp['n_trials']))
# TIC 272090787
r = sp[(sp['tic'] == 272090787) & (sp['conj'] == 'A')][0]
out['slb_z'] = float(r['z']); out['slb_z_loo'] = float(r['z_loo']); out['slb_n_ep'] = int(r['n_ep'])
out['slb_amp_ppm'] = float(r['amp'] * 1e6); out['slb_dur_h'] = float(r['dur_h']); out['slb_P_best'] = float(r['P_best'])
out['slb_t_ref'] = float(r['t_ref']); out['slb_n_lc'] = int(r['n_lc'])
out['slb_rank_z_all_pulse_stacks'] = int((sp['z'] > r['z']).sum() + 1)
out['slb_rank_zloo_all_pulse_stacks'] = int((sp['z_loo'] > r['z_loo']).sum() + 1)
out['slb_rank_z_among_cand'] = int((cp['z'] > r['z']).sum() + 1)
out['slb_rank_zloo_among_cand'] = int((cp['z_loo'] > r['z_loo']).sum() + 1)
m3 = sp['n_ep'] >= 3
out['slb_rank_z_among_nep_ge3'] = int((sp['z'][m3] > r['z']).sum() + 1)
out['n_pulse_stacks_nep_ge3'] = int(m3.sum())
# single-epoch recovery of the confirmed system
e272 = E[(E['tic'] == 272090787) & (E['sign'] > 0)]
f272 = np.array([str(f).strip() for f in e272['flags']])
out['slb_single_pulse_events_snr5'] = int(len(e272)); out['slb_single_pulse_events_ok'] = int((f272 == 'ok').sum())
out['slb_single_pulse_events_ok_snr7'] = int(((f272 == 'ok') & (e272['snr'] >= 7)).sum())

# ---- dip stacks (by-product count) -------------------------------------------------
d7 = sd[sd['z'] >= 7]
out['n_dip_stack_z_ge7_rows'] = int(len(d7)); out['n_dip_stack_z_ge7_targets'] = int(len(set(d7['tic'])))
d7l = d7[d7['z_loo'] >= 4.5]
out['n_dip_stack_z_ge7_loo_ge4p5_rows'] = int(len(d7l)); out['n_dip_stack_z_ge7_loo_ge4p5_targets'] = int(len(set(d7l['tic'])))
ac = np.array([str(x).strip() for x in V['at_conj']])
dv = (V['sign'] < 0) & (V['snr'] >= 7) & (ac != '-')
out['n_vetted_dips_snr7_at_conj'] = int(dv.sum()); out['n_vetted_dips_snr7_at_conj_targets'] = int(len(set(V['tic'][dv])))
# stricter: dip stack and at least one vetted single dip at a conjunction
both = set(d7['tic'].tolist()) & set(V['tic'][dv].tolist())
out['n_targets_dip_stack_and_vetted_dip_at_conj'] = int(len(both))

json.dump(out, open(os.path.join(HERE, 'summary.json'), 'w'), indent=1)
for k, v in out.items():
    print(f'{k}: {v}')
