"""Sector census + epoch-by-epoch coverage table for TIC 272090787.
Inputs (all downloaded/cached in dl/ and data/): HEASARC sector page, MIT orbit times, tess-point (installed),
MAST product list (data/mast_obs.csv), light-curve coverage (data/lc_coverage.json), measurements (data/pulse_measurements.csv).
Outputs: data/sector_census.csv, epoch_coverage.csv (top of folder)."""
import numpy as np, re, html, json, sys, warnings; warnings.filterwarnings('ignore')
sys.path.insert(0, 'scripts'); import pulse_tools as pt
import pandas as pd, tess_stars2px as tsp
from astropy.time import Time
from astropy.table import Table
RA, DEC = 115.74719, -77.18865
# --- HEASARC table
s = open('dl/heasarc_sector.html.txt', encoding='utf-8', errors='replace').read()
hrows = {}
for r in re.findall(r'<tr[^>]*>(.*?)</tr>', s, flags=re.S):
    c = [re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', x))).strip() for x in re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', r, flags=re.S)]
    if c and re.match(r's\d+$', c[0]):
        sec = int(c[0][1:])
        try:
            st = Time.strptime(c[4], '%Y %b %d'); en = Time.strptime(c[5], '%Y %b %d')
        except Exception: continue
        if sec in hrows:   # sector 99 is listed twice (split by the 3I/ATLAS pointing): merge
            hrows[sec]['start'] = min(hrows[sec]['start'], st); hrows[sec]['stop'] = max(hrows[sec]['stop'], en); continue
        hrows[sec] = dict(pointing=c[1], sc_radec=c[2], sc_roll=c[3], start=st, stop=en)
print('HEASARC sectors parsed:', len(hrows), 'max', max(hrows))
# --- MIT orbit times (precise)
ot = pd.read_csv('dl/TESS_orbit_times.csv', comment='#'); ot.columns = ['sector', 'orbit', 'start', 'end']
ot = ot[pd.to_numeric(ot.sector, errors='coerce').notna()]; ot['sector'] = ot.sector.astype(int)
mit = ot.groupby('sector').agg(start=('start', 'min'), end=('end', 'max'), orbits=('orbit', lambda x: '-'.join(str(int(v)) for v in sorted(set(x))[::max(len(set(x)) - 1, 1)])))
# --- tess-point
sc = tsp.TESS_Spacecraft_Pointing_Data()
res = tsp.tess_stars2px_function_entry(272090787, RA, DEC, scInfo=sc, aberrate=True)
on = {int(a): (int(b), int(c), float(d), float(e)) for a, b, c, d, e in zip(res[3], res[4], res[5], res[6], res[7])}
raw = json.load(open('data/tesspoint_raw.json'))
near = {}
for r in raw:
    if r['aberrate'] and r['sector'] not in on:
        dc = max(45 - r['col'], r['col'] - 2092, 0); dr = max(1 - r['row'], r['row'] - 2048, 0)
        if max(dc, dr) < 150: near[r['sector']] = (r['cam'], r['ccd'], r['col'], r['row'], max(dc, dr))
# cross-check published pointings vs tess-point table
mism = []
for i, sec in enumerate(sc.sectors):
    if int(sec) in hrows:
        ra_h, dec_h = [float(x) for x in hrows[int(sec)]['sc_radec'].split(',')]; roll_h = float(hrows[int(sec)]['sc_roll'])
        if abs(ra_h - sc.ras[i]) > 0.02 or abs(dec_h - sc.decs[i]) > 0.02 or abs(roll_h - sc.rolls[i]) > 0.02: mism.append((int(sec), ra_h, dec_h, roll_h, sc.ras[i], sc.decs[i], sc.rolls[i]))
print('sectors where HEASARC pointing differs from tess-point table by >0.02 deg:', mism)
for fn, lab in (('data/mit_year8_rows.json', 'MIT Y8'), ('data/mit_year9_rows.json', 'MIT Y9')):
    for c in json.load(open(fn)):
        if re.match(r'\d+$', c[0]):
            sec = int(c[0]); i = list(sc.sectors).index(sec); a, b, d = [float(x) for x in c[2].split(',')]
            if abs(a - sc.ras[i]) > 0.02 or abs(b - sc.decs[i]) > 0.02 or abs(d - sc.rolls[i]) > 0.02: print('MISMATCH', lab, sec, c[2], sc.ras[i], sc.decs[i], sc.rolls[i])
print('MIT Year 8/9 spacecraft pointings (sectors 97-121) compared with the tess-point table: done (mismatches printed above, if any)')
# --- MAST products
mo = Table.read('data/mast_obs.csv').to_pandas()
def has(sec, prov, exp=None):
    m = (mo.sequence_number == sec) & (mo.provenance_name == prov) & ~mo.obs_id.str.contains('s0001-s0013')
    if exp is not None: m &= (np.abs(mo.t_exptime - exp) < 1)
    return bool(m.any())
rows = []
for sec in range(1, 135):
    st = Time(mit.loc[sec, 'start']) if sec in mit.index else hrows[sec]['start']
    en = Time(mit.loc[sec, 'end']) if sec in mit.index else hrows[sec]['stop']
    cad = '30 min' if sec <= 26 else ('10 min' if sec <= 55 else '200 s')
    cyc = 1 if sec <= 13 else 2 if sec <= 26 else 3 if sec <= 39 else 4 if sec <= 55 else 5 if sec <= 69 else 6 if sec <= 83 else 7 if sec <= 96 else 8 if sec <= 107 else 9 if sec <= 121 else 10
    d = dict(sector=sec, cycle=cyc, start_utc=st.iso[:16], end_utc=en.iso[:16], btjd_start=round(st.jd - 2457000, 3), btjd_end=round(en.jd - 2457000, 3),
             dates_source='MIT TESS_orbit_times.csv' if sec in mit.index else 'HEASARC sector page (day precision, provisional)',
             orbits=mit.loc[sec, 'orbits'] if sec in mit.index else '', pointing=hrows.get(sec, {}).get('pointing', ''),
             on_silicon=sec in on, camera=on.get(sec, (None,)*4)[0], ccd=on.get(sec, (None,)*4)[1], col=round(on[sec][2], 1) if sec in on else None, row=round(on[sec][3], 1) if sec in on else None,
             ffi_cadence=cad if sec in on else '', qlp=has(sec, 'QLP'), tess_spoc_ffi=has(sec, 'TESS-SPOC'), spoc_2min=has(sec, 'SPOC', 120), spoc_20s=has(sec, 'SPOC', 20),
             tars=has(sec, 'TARS'), other_hlsp=','.join(sorted(set(mo[(mo.sequence_number == sec) & mo.provenance_name.isin(['TGLC', 'T16', 'TASOC', 'GSFC-ELEANOR-LITE', 'TEQUILA'])].provenance_name))),
             note='')
    if sec in near: d['note'] = f'near miss: cam {near[sec][0]} ccd {near[sec][1]}, {near[sec][4]:.0f} px outside science pixels'
    if sec > 110: d['note'] = (d['note'] + '; ' if d['note'] else '') + 'future / not yet observed'
    rows.append(d)
cen = pd.DataFrame(rows); cen.to_csv('data/sector_census.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_rows', 300); pd.set_option('display.max_columns', 40)
print(cen[cen.on_silicon | (cen.note.str.contains('near'))][['sector', 'cycle', 'start_utc', 'end_utc', 'btjd_start', 'btjd_end', 'camera', 'ccd', 'col', 'row', 'ffi_cadence', 'qlp', 'tess_spoc_ffi', 'spoc_2min', 'spoc_20s', 'tars', 'other_hlsp', 'note']].to_string(index=False))
# --- epoch table
cover = json.load(open('data/lc_coverage.json')); meas = pd.read_csv('data/pulse_measurements.csv')
examined = {0, 2, 7, 8, 9, 10, 11, 20, 28, 30, 31}
erows = []
for n in range(-2, 47):
    tc = pt.t_pred(n); T = Time(tc + 2457000, format='jd', scale='tdb')
    secs = cen[(cen.btjd_start <= tc) & (cen.btjd_end >= tc)]
    sec = int(secs.sector.iloc[0]) if len(secs) else None
    ons = bool(secs.on_silicon.iloc[0]) if len(secs) else False
    cov = cover.get(str(n), {})
    best = max((v['frac_in'] for v in cov.values()), default=0.0)
    m = meas[(meas.n == n)]
    def g(prod):
        x = m[m['product'] == prod]
        return (f"{x.A0_ppm.iloc[0]:.0f}+-{x.emp_err_ppm.iloc[0]:.0f}") if len(x) else ''
    status = 'future' if tc > Time('2026-11-15').jd - 2457000 else ''
    erows.append(dict(n=n, t_pred_btjd=round(tc, 4), t_err_d=round(pt.t_err(n), 4), utc=T.utc.iso[:16], in_sector=sec if sec else '', star_on_silicon=ons,
                      in_data=bool(best > 0.5), frac_of_pulse_with_data=round(best, 2), products_with_data=';'.join(sorted(k for k, v in cov.items() if v['n_in'] >= 3)),
                      examined_before=n in examined, note=(secs.note.iloc[0] if len(secs) else '') or status,
                      A0_QLP_SAP_ppm=g('QLP SAP'), A0_TESSSPOC_SAP_ppm=g('TESS-SPOC SAP'), A0_TESSSPOC_PDCSAP_ppm=g('TESS-SPOC PDCSAP'), A0_SPOC2min_SAP_ppm=g('SPOC 2-min SAP'), A0_SPOC2min_PDCSAP_ppm=g('SPOC 2-min PDCSAP'), A0_TARS_ppm=g('TARS')))
ep = pd.DataFrame(erows)
# n = -1: flagged (QUALITY=128) data exist; own TPF photometry result inserted by hand from t1_s3_fit.py
i = ep.index[ep.n == -1][0]
ep.loc[i, 'in_data'] = True; ep.loc[i, 'frac_of_pulse_with_data'] = 1.0
ep.loc[i, 'products_with_data'] = 'SPOC 2-min SAP s3 (QUALITY=128);TESS-SPOC SAP s3 (QUALITY=128);TARS s3;TGLC s3;eleanor-lite s3;TASOC s3'
ep.loc[i, 'note'] = 'non-nominal pointing tail of sector 3 with scattered-light ramp; own 2-min TPF photometry: A0 = 480 +- 400 ppm (stat+sys) -> inconclusive; data end 5.3 h after mid-pulse'
ep.loc[ep.n == 28, 'note'] = 'light curve ends about 6.7 h after mid-pulse'
ep.to_csv('epoch_coverage.csv', index=False)
print(ep[['n', 't_pred_btjd', 't_err_d', 'utc', 'in_sector', 'star_on_silicon', 'in_data', 'frac_of_pulse_with_data', 'examined_before', 'A0_QLP_SAP_ppm', 'A0_TESSSPOC_SAP_ppm', 'A0_SPOC2min_SAP_ppm', 'A0_TARS_ppm', 'note']].to_string(index=False))
