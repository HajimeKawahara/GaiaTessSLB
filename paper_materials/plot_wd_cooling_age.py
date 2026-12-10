"""Render the archived WD temperature--cooling-age panel without refitting."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=ROOT / 'generated')
    args = parser.parse_args()
    source, out = ROOT / 'old_figures', args.outdir.resolve()
    auxiliary = source if out == ROOT / 'figures' else out
    out.mkdir(parents=True, exist_ok=True)
    packet_path = source / 'wd_cooling_age_summary.json'
    packet = json.loads(packet_path.read_text())
    assert packet['validation']['passed']
    sample_path = source / 'wd_cooling_age_samples.npz'
    curve_path = source / 'wd_cooling_curves.csv'
    assert sha(sample_path) == packet['products_sha256']['cooling_age_samples.npz']
    assert sha(curve_path) == packet['products_sha256']['cooling_curves.csv']
    curves = np.genfromtxt(curve_path, delimiter=',', names=True)
    plt.rcParams.update({'font.size': 12, 'axes.labelsize': 13,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'figure.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(6.8, 4.96), layout='constrained')
    rng = np.random.default_rng(20261209)
    with np.load(sample_path) as samples:
        for label, color, marker in [('SLB5', '#2563eb', 'o'), ('SLB6', '#d97706', 's')]:
            item = packet['targets'][label]
            mass = item['mass_msun']['median']
            ax.plot(curves[label+'_age_yr'], curves['temperature_K'], color=color, lw=1.8,
                    label=rf'{label}: $M_2={mass:.2f}\,M_\odot$')
            age, temp = samples[label+'_age_yr'], samples[label+'_temperature_K']
            index = rng.choice(len(age), min(1500, len(age)), replace=False)
            ax.scatter(age[index], temp[index], color=color, s=4, alpha=.08,
                       edgecolors='none', rasterized=True, zorder=1)
            aq, tq = item['cooling_age_yr'], item['temperature_K']
            ax.errorbar(aq['median'], tq['median'],
                        xerr=[[aq['median']-aq['p16']], [aq['p84']-aq['median']]],
                        yerr=[[tq['median']-tq['p16']], [tq['p84']-tq['median']]],
                        fmt=marker, mfc='white', mec=color, color=color,
                        ms=7, capsize=3, elinewidth=1.4, zorder=4)
    ax.set(xscale='log', xlim=(1e7, 1e10), ylim=(5000, 40000),
           xlabel='WD cooling age (yr)', ylabel=r'$T_2$ (K)', title='White-dwarf cooling')
    ax.set_yticks([5000, 10000, 20000, 30000, 40000])
    ax.legend(frameon=False, loc='upper right', fontsize=11)
    fig.savefig(out / 'wd_cooling_age.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(auxiliary / 'wd_cooling_age.png', dpi=220)
    plt.close(fig)
    receipt = dict(upstream=packet['upstream'],
        display='Median-mass cooling curves; 1500 joint draws per system; marginal posterior medians and 16--84% error bars.',
        input_sha256={str(p.relative_to(ROOT)):sha(p) for p in [packet_path, sample_path, curve_path]},
        renderer_sha256=sha(Path(__file__)),
        outputs_sha256={p.name:sha(p) for p in [out/'wd_cooling_age.pdf',auxiliary/'wd_cooling_age.png']})
    (auxiliary/'wd_cooling_age_provenance.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(out/'wd_cooling_age.pdf')


if __name__ == '__main__':
    main()
