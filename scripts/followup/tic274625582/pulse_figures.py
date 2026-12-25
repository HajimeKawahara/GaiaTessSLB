"""Render catalog figures from the frozen 12 pulse stamps and 17 light curves.

Run with PYTHONPATH=docs. No survey checkout or network is needed.
"""
import csv
from collections import defaultdict

import numpy as np
from matplotlib import patheffects
from matplotlib import pyplot as plt

import charts
from measure import CAT, PERIOD, T0, WIDTH, inputs, load_curve, measure, write

DEST = CAT / 'pulse'
PRODUCTS = {'PRF4':'TESS pixel fit', 'QLP_SAP':'QLP SAP', 'TESS-SPOC_SAP':'TESS-SPOC SAP'}


def field():
    with (DEST/'positions.csv').open() as f:
        rows = list(csv.DictReader(f))
    obj = dict(tic_id='274625582', centroids=[])
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.8), layout='constrained')
    with np.load(DEST/'positions.npz', allow_pickle=False) as data:
        for i, (r, ax) in enumerate(zip(rows, axes.flat, strict=True)):
            off = [float(r[k+'_arcsec']) for k in ('east','north')]
            obj['centroids'].append(dict(offset=off))
            image = data[f'difference{i}']
            peak = np.abs(image).max()
            ax.grid(False)
            ax.imshow(image, cmap='RdBu_r', vmin=-peak, vmax=peak, origin='lower')
            ax.set(xticks=[], yticks=[])
            for k, marker, color in [('reference_xy','+','black'), ('excess_xy','o','#ffc536')]:
                point, = ax.plot(*data[k+str(i)], marker, mec=color, mfc='none', mew=1.8, ms=11,
                                 clip_on=False)
                point.set_path_effects([patheffects.withStroke(linewidth=3.3,
                                        foreground='white' if color=='black' else '#24384c')])
            ax.set_title(f"Sector {r['sector']}    {float(r['radius_arcsec']):.1f}″", fontsize=10)
        charts.sky(obj, data)
    charts.save(fig, 'stamps')


def profiles(data):
    """Remove only the nuisance terms from the archived local light-curve fits."""
    rear = data['rear'][48]
    result = []
    phase = []
    for product in PRODUCTS:
        sectors = []
        for s in data['sectors']:
            lc = load_curve(data, s, product)
            if product != 'PRF4':
                t, y = lc.t[lc.ok], lc.y[lc.ok]
                x = t-t.mean()
                y = y - np.polyval(np.polyfit(x, y, 1), x)
                sectors.append(np.column_stack((((t-T0)/PERIOD+.5)%1-.5, y)))
            for q in measure(lc, rear):
                name = q.row['event']
                if name not in ('pulse','rear'):
                    continue
                m = q.model
                y = lc.y[m.ii]
                beta = np.linalg.lstsq(m.X, y, rcond=None)[0]
                k = m.signals.shape[1]
                residual = y-m.X[:, k:]@beta[k:]
                bins = np.floor(m.dt*24).astype(int)
                for hour in range(-12,12):
                    take = bins == hour
                    if take.any():
                        result.append(dict(product=product, center=name, sector=s, hours=hour+.5,
                                           n=int(take.sum()), ppm=residual[take].mean()))
        if sectors:
            x, y = np.vstack(sectors).T
            ix = np.floor((x+.5)*220).astype(int)
            for j in np.unique(ix):
                pick = ix == j
                phase.append(dict(product=product, bin=j, phase=x[pick].mean(),
                                  ppm=y[pick].mean(), n=int(pick.sum())))
    write(DEST, 'profiles', result)
    write(DEST, 'sap_phase', phase)
    return result, phase


def conjunctions(data, rows):
    fig, axes = plt.subplots(3, 2, figsize=(11,7.6), sharex=True, layout='constrained')
    for col, (name, title, bounds, color) in enumerate([
        ('pulse', 'Pulse', [-12*WIDTH, 12*WIDTH], charts.BLUE),
        ('rear', 'Predicted secondary eclipse', data['rear'][48,[6,9]]*24, charts.TEAL)
    ]):
        for i, (product, label) in enumerate(PRODUCTS.items()):
            ax = axes[i,col]
            entries = [r for r in rows if r['center']==name and r['product']==product]
            n = len({r['sector'] for r in entries})
            ax.axvspan(*bounds, color=color, alpha=.10, lw=0)
            ax.axhline(0, lw=.75, color='#879cac')
            ax.axvline(0, lw=.85, ls='--', color=color)
            by_time = defaultdict(list)
            for r in entries:
                by_time[r['hours']].append(r['ppm'])
            ax.scatter([r['hours'] for r in entries], [r['ppm'] for r in entries],
                       s=8, lw=0, c='#7795a8', alpha=.4)
            for x, y in by_time.items():
                if len(y) > 1:
                    ax.errorbar(x, np.mean(y), np.std(y, ddof=1)/np.sqrt(len(y)),
                                fmt='o', color=charts.INK, ms=3.8, lw=1, capsize=2)
            if not i:
                ax.set_title(title, fontsize=12)
            ax.set_ylabel('Flux (ppm)')
            ax.set_xticks(np.arange(-12,13,4))
            ax.set_xlim(-12,12)
            ax.text(.02,.94,f'{label}   ·   {n} sectors', transform=ax.transAxes,
                    va='top', color=color, weight='bold',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=.88, pad=1.5))
        axes[-1,col].set_xlabel('Hours from '+('pulse center' if not col else 'predicted eclipse center'))
    # One vertical scale per reduction, including every sector mean and error bar.
    for pair in axes:
        lower = min(a.dataLim.ymin for a in pair)
        upper = max(a.dataLim.ymax for a in pair)
        for a in pair:
            a.set_ylim(lower-.05*(upper-lower), upper+.20*(upper-lower))
    charts.save(fig, 'conjunctions')


def full_phase(phase):
    fig, axes = plt.subplots(2, 1, figsize=(10.7,4.4), sharex=True, layout='constrained')
    for ax, product, color in zip(axes, ('QLP_SAP', 'TESS-SPOC_SAP'), (charts.BLUE, charts.TEAL)):
        sample = [r for r in phase if r['product']==product]
        ax.scatter([r['phase'] for r in sample], [r['ppm'] for r in sample], color=color, s=9, lw=0)
        ax.axvline(0, color=charts.GREY, ls='--', lw=.8)
        ax.set(title=PRODUCTS[product], ylabel='Mean flux (ppm)', xlim=(-.51,.51))
        ax.set_xticks(np.linspace(-.5,.5,11))
        ax.xaxis.set_major_formatter(charts.StrMethodFormatter('{x:.1f}'))
    axes[-1].set_xlabel('Orbital phase from pulse center')
    charts.save(fig, 'sap_phase')


if __name__ == '__main__':
    charts.DEST = DEST
    field()
    data = inputs()
    folded, phase = profiles(data)
    conjunctions(data, folded)
    full_phase(phase)
