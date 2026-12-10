"""Compare WD cooling ages with available isochrone ages; do not refit."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=ROOT / 'generated')
    args = parser.parse_args()
    out = args.outdir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    auxiliary = ROOT / 'old_figures' if out == ROOT / 'figures' else out
    data_path = ROOT / 'old_figures/age_comparison_data.json'
    data = json.loads(data_path.read_text())
    cooling_path = ROOT / data['cooling_summary']
    assert sha(cooling_path) == data['cooling_summary_sha256']
    cooling = json.loads(cooling_path.read_text())
    assert cooling['validation']['passed']
    inputs = [data_path, cooling_path]
    comparison_path = ROOT / data['basti_comparison']['path']
    assert sha(comparison_path) == data['basti_comparison']['sha256']
    comparison = json.loads(comparison_path.read_text())
    inputs.append(comparison_path)
    plt.rcParams.update({'font.size': 11, 'axes.labelsize': 12,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'figure.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(4.8, 4.5), layout='constrained')
    handles = []
    displayed = {}
    for target, color, marker in [('SLB6', '#d97706', 'o'),
                                  ('SLB5', '#2563eb', 's')]:
        item = data['targets'][target]
        age = cooling['targets'][target]['cooling_age_Gyr']
        source = ROOT / item['posterior_summary']
        assert sha(source) == item['posterior_summary_sha256']
        summary = json.loads(source.read_text())
        assert summary['model_kwargs']['linear_age']
        iso = summary['posterior']['age']
        inputs.append(source)
        assert 0 < age['p16'] < age['median'] < age['p84']
        assert 0 < iso['p16'] < iso['median'] < iso['p84']
        handle = ax.errorbar(iso['median'], age['median'],
            xerr=[[iso['median']-iso['p16']], [iso['p84']-iso['median']]],
            yerr=[[age['median']-age['p16']], [age['p84']-age['median']]],
            fmt=marker, mfc='white', color=color, ms=7, capsize=4,
            elinewidth=1.5, label=item['label'], zorder=3)
        handles.append(handle)
        displayed[target] = dict(cooling_age_Gyr=age, isochrone_age_Gyr=iso,
                                 isochrone_status=item['isochrone_status'])
        alternative = comparison['targets'][target]['cooling_age_Gyr']
        assert 0 < alternative['p16'] < alternative['median'] < alternative['p84']
        errorbar = ax.errorbar(iso['median'], alternative['median'],
            yerr=[[alternative['median']-alternative['p16']],
                  [alternative['p84']-alternative['median']]],
            fmt='x', ms=8, mew=1.6, color=color, ecolor='.3',
            elinewidth=1.1, capsize=2, zorder=4)
        for bars in errorbar[2]:
            bars.set_linestyle('--')
    handles.append(Line2D([], [], marker='x', ms=7, mew=1.6, ls='--',
                          color='.3', label='BaSTI (with extrapolation)'))
    lower_limit = 0.03
    limit = 10 ** math.ceil(math.log10(1.1 * max(
        item[key]['p84'] for item in displayed.values()
        for key in ('cooling_age_Gyr', 'isochrone_age_Gyr'))))
    reference = data['literature_reference']
    lower, upper = reference['stellar_age_range_Gyr']
    cooling_age = reference['approximate_cooling_age_Gyr']
    assert lower_limit < lower < upper < limit and lower_limit < cooling_age < limit
    # No central age or statistical uncertainty is supplied for this reference.
    reference_handle, = ax.plot([lower, upper], [cooling_age, cooling_age],
        color='.35', lw=2, marker='|', ms=4, mew=1.5,
        label=reference['label'], zorder=4)
    handles.append(reference_handle)
    equality, = ax.plot([lower_limit, limit], [lower_limit, limit], '--', color='.4', lw=1.1,
                       label=r'$y=x$', zorder=1)
    ax.set(xscale='log', yscale='log',
           xlim=(lower_limit, limit), ylim=(lower_limit, limit), aspect='equal',
           xlabel='Isochrone age (Gyr)', ylabel='WD cooling age (Gyr)')
    ax.legend(handles=handles+[equality], frameon=False, fontsize=9, loc='upper left')
    pdf, png = out/'age_comparison.pdf', auxiliary/'age_comparison.png'
    fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(png, dpi=220)
    plt.close(fig)
    receipt = dict(displayed=displayed, cooling_upstream=cooling['upstream'],
        isochrone_upstream=data['isochrone_upstream'],
        basti_comparison=comparison,
        literature_reference=reference,
        axes=dict(x='isochrone_age_Gyr', y='cooling_age_Gyr',
                  xscale='log', yscale='log', limits_Gyr=[lower_limit, limit]),
        interpretation='SLB5 and SLB6 show posterior medians and marginal 16--84% intervals: horizontal bars are isochrone ages and vertical bars are WD cooling ages. Isochrone ages use the saved jaxstar/MIST v1.2 posteriors supplied by Kento Masuda, GALAH DR4 for SLB6, Gaia DR4 RVS with a weak metallicity constraint for SLB5, corrected Gaia DR4 binary parallaxes, and a uniform linear-age parameter prior from 0.01 to 13.8 Gyr. SLB5 is weakly age-constrained. BaSTI crosses and dashed vertical bars propagate the same correlated mass-temperature posterior through the alternative grid, including local extrapolation. These intervals condition on that extrapolation and the original Montreal-radius binary fits; theoretical systematics are not calibrated. IK Peg is a separate literature range at an approximate cooling age; no central age or statistical uncertainty is assigned. The SLB bars are not joint credible contours; correlations between the two age estimates are not propagated.',
        inputs_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        renderer_sha256=sha(Path(__file__)),
        outputs_sha256={p.name:sha(p) for p in [pdf, png]})
    (auxiliary/'age_comparison_provenance.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(pdf)


if __name__ == '__main__':
    main()
