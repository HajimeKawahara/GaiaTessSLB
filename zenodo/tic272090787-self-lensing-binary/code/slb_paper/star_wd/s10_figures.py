"""s10_figures.py -- paper figures for the star / white-dwarf section.
fig/fig_sed_wd.{pdf,png}   single column: SED of the primary and of the white dwarf; predicted occultation depth vs wavelength
fig/fig_ages.{pdf,png}     single column: the age indicators side by side
(fig/fig_rotation.* is produced by s05_rotation.py)
Run: python -I s10_figures.py

Optional switches (environment variables; without them the script writes exactly the files named above):
 SLB_STYLE=apj   AAS graphics rules for fig_sed_wd: figure at its printed size (3.35 in), no text below 6 pt (tick and axis
                 labels 9 pt so that exponents and subscripts are 6.3 pt), no stroke below 0.5 pt (marker edges and caps
                 0.6 pt), "Gaia" and the micro sign upright.  Writes f4.pdf/.png (200 dpi) to ms/slb_apj/figs_apj; fig_ages
                 (not a figure of the paper) is not made.  No plotted number differs from the default style.
 SLB_OUT=<dir>   every file of this run goes to <dir> instead (no fig/ subfolder).
"""
import os, sys, json, csv
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import phot as P
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8.5, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7.5,
                     'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'axes.linewidth': 0.6, 'xtick.direction': 'in',
                     'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True})
SLB_STYLE, SLB_OUT = os.environ.get('SLB_STYLE', 'aa'), os.environ.get('SLB_OUT', '')
if SLB_STYLE not in ('aa', 'apj'):
    raise SystemExit("SLB_STYLE must be 'aa' (default) or 'apj'")
SLB_APJ = SLB_STYLE == 'apj'
SLB_FIGDIR = SLB_OUT or ('/PROJECT_ROOT/ms/slb_apj/figs_apj' if SLB_APJ else os.path.join(HERE, 'fig'))
os.makedirs(SLB_FIGDIR, exist_ok=True)
if SLB_APJ:      # exponents of the logarithmic tick labels and the scripts of the axis label are set at 0.7 of these sizes: 6.3 pt
    plt.rcParams.update({'axes.labelsize': 9, 'xtick.labelsize': 9, 'ytick.labelsize': 9})


def sty(aa, apj):
    """value for the default (A&A) style or for the ApJ style"""
    return apj if SLB_APJ else aa


MEW3, MEW4 = sty(0.3, 0.6), sty(0.4, 0.6)       # marker-edge and cap widths (ApJ: no stroke below 0.5 pt)
CB = dict(blue='#0072B2', orange='#D55E00', green='#009E73', pink='#CC79A7', yellow='#E69F00', sky='#56B4E9', black='#000000')
prim = json.load(open(os.path.join(HERE, 'data/primary.json')))
wd = json.load(open(os.path.join(HERE, 'data/wd.json')))
gy = json.load(open(os.path.join(HERE, 'data/gyro.json')))
ma = json.load(open(os.path.join(HERE, 'data/mass_age.json')))
EBV = prim['mc']['ebv']['median']
sed = np.loadtxt(os.path.join(HERE, 'data/primary_sed_composite_dereddened.csv'), delimiter=',')
W1, F1 = sed[:, 0], sed[:, 1]
da = np.loadtxt(os.path.join(HERE, 'data/wd_spectrum_DA_earth_dereddened.csv'), delimiter=',')
he = np.loadtxt(os.path.join(HERE, 'data/wd_spectrum_DB_He_earth_dereddened.csv'), delimiter=',')


def smooth(w, f, n=9):
    k = np.ones(n) / n
    return w, np.convolve(f, k, mode='same')


fig, (ax, bx) = plt.subplots(2, 1, figsize=sty((3.5, 4.6), (3.35, 4.40)), sharex=True, gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.05,
                                                                                   left=sty(0.165, 0.197), right=0.975, top=0.985, bottom=0.095))     # ApJ: room for the 9 pt tick labels
um = lambda w: w / 1e4
mx = (W1 >= 3360) & (W1 <= 10200)
ax.plot(um(W1[~mx & (W1 < 3360)]), (W1 * F1)[~mx & (W1 < 3360)], color='0.55', lw=0.6)
ax.plot(um(W1[W1 > 10200]), (W1 * F1)[W1 > 10200], color='0.55', lw=0.6, label='model through photometry')
ax.plot(um(W1[mx]), (W1 * F1)[mx], color=CB['black'], lw=0.9, label=sty(r'primary, $Gaia$ XP spectrum', 'primary, Gaia XP spectrum'))
# photometry (dereddened)
PH = prim['inputs']['photometry']; K = prim['inputs']['k_ext']
for b in ['J', 'H', 'Ks', 'W1', 'W2']:
    fl = P.FLAM0[b] * 10 ** (-0.4 * (PH[b][0] - K[b] * EBV))
    ax.errorbar(um(P.pivot(b)), P.pivot(b) * fl, yerr=P.pivot(b) * fl * 0.921 * PH[b][1], fmt='s', ms=3.2, color=CB['orange'], mec='k', mew=MEW3, zorder=5)
fn = 10 ** (-0.4 * (PH['NUV'][0] - K['NUV'] * EBV + 48.6)); pv = P.pivot('NUV')
ax.plot(um(pv), fn * P.C_A / pv, 's', ms=3.5, color=CB['orange'], mec='k', mew=MEW3, zorder=5, label='2MASS, WISE, GALEX')
pvf = P.pivot('FUV'); ful = 10 ** (-0.4 * (21.33 - 8.0 * EBV + 48.6)) * P.C_A / pvf
ax.errorbar(um(pvf), ful, yerr=0.45 * ful, uplims=True, fmt='s', ms=3.5, color=CB['orange'], mec='k', mew=MEW3, zorder=5)
w_, f_ = smooth(da[:, 0], da[:, 0] * da[:, 1])
ax.plot(um(w_), f_, color=CB['blue'], lw=0.9, label='white dwarf, pure H, %d K' % (round(wd['DA']['teff']['median'], -1)))
w_, f_ = smooth(he[:, 0], he[:, 0] * he[:, 1])
ax.plot(um(w_), f_, color=CB['pink'], lw=0.9, ls='--', label='white dwarf, pure He, %d K' % (round(wd['DB_He']['teff']['median'], -1)))
tw, tt = P.filt('TESS')
ax.fill_between(um(tw), 1e-20, 1.5e-16 * (tt / tt.max()) ** 1 * 0 + 1e-20, alpha=0)
ax.fill_between(um(tw), 2e-15 * 10 ** (-1.2 * (1 - tt / tt.max())) * (tt > 0.01 * tt.max()), 1.1e-15 * 0 + 1e-18, color=CB['yellow'], alpha=0.0)
ax.axvspan(0.6, 1.0, color=CB['yellow'], alpha=0.18, lw=0)
ax.text(0.775, 2.1e-9, 'TESS', ha='center', va='bottom', fontsize=7, color='0.25')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(1.5e-15, 6e-9); ax.set_xlim(0.13, 5.5)
ax.set_ylabel(r'$\lambda F_\lambda$ (erg s$^{-1}$ cm$^{-2}$)')
ax.legend(loc='center right', bbox_to_anchor=(0.985, 0.535), frameon=False, handlelength=1.4, borderaxespad=0.1, labelspacing=0.2, fontsize=6.5)
# bottom: depth vs wavelength
for arr, col, ls, lab in ((da, CB['blue'], '-', 'pure H'), (he, CB['pink'], '--', 'pure He')):
    wg = np.exp(np.arange(np.log(1700.0), np.log(54000.0), 0.01))
    f1g = np.interp(wg, W1, F1); f2g = np.interp(wg, arr[:, 0], arr[:, 1])
    k = np.ones(15) / 15
    dep = np.convolve(f2g, k, mode='same') / np.convolve(f1g + f2g, k, mode='same')
    bx.plot(um(wg[10:-10]), dep[10:-10] * 100, color=col, ls=ls, lw=0.9, label=lab)
NAMES = {'NUV': 'NUV', 'uvm2': 'uvm2', 'uvw1': 'uvw1', 'U': r'$U$', 'B': r'$B$', 'V': r'$V$'}
for b, nm in NAMES.items():
    d = wd['DA']['depth_' + b]
    x = um(P.pivot(b))
    bx.errorbar(x, d['median'] * 100, yerr=[[d['minus'] * 100], [d['plus'] * 100]], fmt='o', ms=3, color=CB['blue'], mec='k', mew=MEW3, capsize=1.5, lw=0.7, zorder=5)
    bx.annotate(nm, (x, d['median'] * 100), textcoords='offset points', xytext={'uvm2': (5, 4), 'NUV': (6, -8)}.get(b, (4, 3)), fontsize=6.8)
bx.errorbar(um(P.pivot('TESS')), wd['inputs']['delta_ppm'][0] * 1e-4, yerr=[[wd['inputs']['delta_ppm_plus_minus'][1] * 1e-4], [wd['inputs']['delta_ppm_plus_minus'][0] * 1e-4]], fmt='D', ms=3.6, color=CB['yellow'], mec='k', mew=MEW4, capsize=1.5, lw=0.7, zorder=6)
bx.annotate('TESS (measured)', (um(P.pivot('TESS')), wd['inputs']['delta_ppm'][0] * 1e-4), textcoords='offset points', xytext=(5, 4), fontsize=6.8)
bx.set_yscale('log'); bx.set_ylim(0.012, 60); bx.set_xscale('log'); bx.set_xlim(0.13, 5.5)
bx.set_xticks([0.2, 0.3, 0.5, 1, 2, 5]); bx.set_xticklabels(['0.2', '0.3', '0.5', '1', '2', '5'])
bx.set_xlabel(sty(r'Wavelength ($\mu$m)', 'Wavelength (\u00b5m)')); bx.set_ylabel('Occultation depth (%)')
bx.legend(loc='upper right', frameon=False, handlelength=1.6)
_stem = os.path.join(SLB_FIGDIR, sty('fig_sed_wd', 'f4'))
fig.savefig(_stem + '.pdf'); fig.savefig(_stem + '.png', dpi=sty(300, 200))
plt.close(fig)
if SLB_APJ:
    print('ApJ-style f4 written'); raise SystemExit(0)

# ------------------------------------------------------------------ ages
pg = wd['progenitor']
tc = wd['DA']['age']
rows = [
    ('White-dwarf cooling (pure H)', tc['median'] / 1e9, tc['minus'] / 1e9, tc['plus'] / 1e9, CB['blue']),
    ('Rotation, 14.8 d (cluster sequences)', gy['age_cluster_interp_Gyr']['median'], gy['age_cluster_interp_Gyr']['minus'], gy['age_cluster_interp_Gyr']['plus'], CB['green']),
    ('Primary, MIST tracks', ma['mist_Teff_L']['age_Gyr']['median'], ma['mist_Teff_L']['age_Gyr']['minus'], ma['mist_Teff_L']['age_Gyr']['plus'], CB['black']),
    ('Cooling + progenitor (IFMR)', pg['t_total_Gyr']['median'], pg['t_total_Gyr']['minus'], pg['t_total_Gyr']['plus'], CB['orange']),
]
fig, ax = plt.subplots(1, 1, figsize=(3.5, 1.9))
fig.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.22)
for i, (lab, md, lo, hi, col) in enumerate(rows):
    y = len(rows) - 1 - i
    ax.errorbar(md, y, xerr=[[lo], [hi]], fmt='o', ms=4, color=col, capsize=2.5, lw=1.2)
    ax.text(0.15, y + 0.3, lab, fontsize=7.5, va='center', ha='left')
lo_b = pg['total_age_bracket_truncated_AGB_Gyr'][0]
ax.axvline(lo_b, color=CB['orange'], lw=0.8, ls=':')
ax.set_ylim(-0.5, len(rows) - 0.25); ax.set_xlim(0, 9.5); ax.set_yticks([]); ax.set_xlabel('Age (Gyr)')
fig.savefig(os.path.join(SLB_FIGDIR, 'fig_ages.pdf')); fig.savefig(os.path.join(SLB_FIGDIR, 'fig_ages.png'), dpi=300)
print('figures written')
