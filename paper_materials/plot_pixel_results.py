#!/usr/bin/env python3
"""Plot saved pixel-localization summaries; do not refit or synthesize images."""
import argparse
import json
from pathlib import Path


def write_table(path, caption, label, columns, headings, rows, note):
    lines = [r'\begin{table}[htbp]', r'\centering\small',
             r'\caption{' + caption + '}', r'\label{' + label + '}',
             r'\begin{tabular}{' + columns + '}', r'\toprule',
             ' & '.join(headings) + r' \\', r'\midrule']
    lines += [' & '.join(row) + r' \\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabular}', r'\par\smallskip',
              r'\begin{minipage}{0.96\textwidth}\footnotesize ' + note
              + r'\end{minipage}', r'\end{table}', '']
    path.write_text('\n'.join(lines))


def create_assets(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    root = Path(root)
    prf = json.loads((root/'evidence/prf_assessment.json').read_text())
    secondary = json.loads((root/'evidence/secondary_assessment.json').read_text())
    groups = [('Blind pulses (4 epochs)', 'Blind (4)',
               prf['blind_primary_comparison'], '#0072B2'),
              ('All pulses (10 epochs)', 'All (10)',
               prf['all_primary_comparison'], '#009E73')]
    (root/'old_figures').mkdir(exist_ok=True)
    (root/'tables').mkdir(exist_ok=True)

    with plt.rc_context({'font.size': 11, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False}):
        fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.3))
        ax = axes[0]
        neighbour = prf['nearby_bright_star']
        east, north = neighbour['east_arcsec'], neighbour['north_arcsec']
        ax.scatter(0, 0, marker='*', s=145, color='black', zorder=4)
        ax.scatter(east, north, s=85, facecolors='none',
                   edgecolors='#D55E00', linewidths=1.8, zorder=4)
        ax.annotate('TIC 272090787', (0, 0), xytext=(-30, 14),
                    textcoords='offset points', fontsize=9)
        ax.annotate('TIC 272090791\n26.66 arcsec', (east, north),
                    xytext=(-20, -32), textcoords='offset points',
                    fontsize=9, color='#A94300')
        ax.set(xlim=(-12, 24), ylim=(-6, 30),
               title='Catalogue positions',
               xlabel='East from target (arcsec)',
               ylabel='North from target (arcsec)')
        ax.set_xticks([-10, 0, 10, 20])
        ax.set_yticks([0, 10, 20, 30])

        for ax, (title, _, result, color) in zip(axes[1:], groups):
            mx, my = result['mock_mean_median_arcsec']
            sx, sy = result['mock_mean_std_arcsec']
            ex, ey = result['mean_offset_arcsec']
            ax.errorbar(mx, my, xerr=sx, yerr=sy, fmt='o', color=color,
                        markerfacecolor='white', markersize=7, capsize=4,
                        linewidth=1.4, zorder=3)
            ax.scatter(ex, ey, s=68, color=color, zorder=5)
            ax.scatter(0, 0, marker='+', s=110, linewidths=1.7,
                       color='black', zorder=4)
            ax.set(xlim=(-8.5, 8.5), ylim=(-8.5, 8.5), title=title,
                   xlabel='East from reference (arcsec)',
                   ylabel='North from reference (arcsec)')
            ax.set_xticks([-8, -4, 0, 4, 8])
            ax.set_yticks([-8, -4, 0, 4, 8])
        for ax in axes:
            ax.set_aspect('equal')
            ax.axhline(0, color='0.85', linewidth=0.7, zorder=0)
            ax.axvline(0, color='0.85', linewidth=0.7, zorder=0)
            ax.tick_params(labelsize=9)
        handles = [Line2D([], [], marker='+', color='black', linestyle='none',
                          markersize=9, label='Sector-mean reference'),
                   Line2D([], [], marker='o', color='0.3', linestyle='none',
                          markersize=7, label='Observed group mean'),
                   Line2D([], [], marker='o', markerfacecolor='white',
                          color='0.3', markersize=7,
                          label='Injected median; bars = 1 s.d.')]
        fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
                   fontsize=10, bbox_to_anchor=(0.5, 0.005))
        fig.subplots_adjust(left=0.06, right=0.99, bottom=0.22, top=0.89, wspace=0.4)
        figure = root/'old_figures/pixel_localization_summary.pdf'
        fig.savefig(figure, bbox_inches='tight',
                    metadata={'Title': 'Saved TESS pixel-localization results',
                              'Creator': 'plot_pixel_results.py',
                              'CreationDate': None, 'ModDate': None})
        plt.close(fig)

    def pair(values, signed=False):
        fmt = '+.2f' if signed else '.2f'
        return '$(' + ','.join(format(x, fmt) for x in values) + ')$'

    rows = [[name, pair(g['mean_offset_arcsec'], True),
             pair(g['mock_mean_median_arcsec'], True),
             pair(g['mock_mean_std_arcsec']),
             f"${g['mock_mean_radius95_arcsec']:.2f}$"]
            for _, name, g, _ in groups]
    write_table(root/'tables/pixel_localization.tex',
                'Saved primary-pulse localization statistics', 'tab:pixels',
                'lllll', ['Primary events', 'Observed mean', 'Injected median',
                         'Injection s.d.', '$r_{95}$'], rows,
                r'All positions and radii are in arcsec; ordered pairs are '
                r'(east, north) relative to each sector-mean reference. '
                r'The last column is the saved 95th-percentile radius of mock '
                r'group means, not a calibrated source-exclusion radius. '
                r'The ten-event group contains the four blind events. '
                r'Injection scatter is not an independent astrometric error budget.')

    # Condensed descriptions preserve the saved per-sector manual assessments;
    # they are not new image inspections. No centroid is inferred for a failed fit.
    descriptions = {
        '11': r'Weak core fading in both halves; adjacent positive residual and '
              r'aperture dependence. PRF offset $0.20$ pixel.',
        '34': r'Core-centred fading in both halves, approximately 500 ppm for '
              r'1.6- and 2.2-pixel aperture radii. PRF offset $0.35$ pixel; '
              r'clearest pixel support for the secondary.',
        '37': r'Weak decrement, opposite-sign core structure, changing baseline. '
              r'PRF fit reaches a position bound; localization invalid.',
        '66': r'Strong opposite-sign core lobes, aperture dependence, and '
              r'changing background; image systematics evident.',
        '87': r'Strong dipole and variable background. Independent aperture '
              r'depth is about 600 ppm versus 2187 ppm in TARS. '
              r'PRF fit reaches a position bound; localization invalid.',
        '90': r'Modest dip in an independent aperture, no decrement in TARS; '
              r'weak core fading plus opposite-sign structure. Pipeline dependent.',
        '93': r'Opposite-sign core lobes, aperture dependence, and a nearby '
              r'discontinuity; inconclusive individually.',
    }
    assert set(descriptions) == set(secondary['manual_image_assessments'])
    write_table(root/'tables/secondary_pixels.tex',
                'Saved secondary-event pixel assessments', 'tab:secondarypixels',
                r'lp{0.83\textwidth}', ['Sector', 'Image and aperture result'],
                [[sector, descriptions[sector]] for sector in descriptions],
                r'Summaries of the original manual 9$\times$9-pixel checks '
                r'and PRF assessment, performed before the production joint fit. '
                r'The two halves refer to early/late subsets of the event. '
                r'Alternative reductions share exposures and are not independent '
                r'detections. Missing individual offsets are not set to zero.')
    return figure


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-root', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    print(create_assets(args.report_root))
