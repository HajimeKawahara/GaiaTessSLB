"""Show the NSS-free moving-source overlap and three comparison cases."""
import argparse
from datetime import datetime, timezone

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from . import CAT, OUT, ROOT, dump, load, sha
from .epoch_checks import pin
from .overview import text, line, FONT, INK, SEA, CLAY, MUTED, BLUE, GRID, TEXT
from .roster import records

GOLD = '#ffe47d'
AQUA = '#5ff6de'
CAMERA = LinearSegmentedColormap.from_list('camera', ['#174967','#132339','#245866','#89b99a','#fff5ce'])
CASES = (('8919204', '15283'), ('15829646', '12211'), ('285052160', '93978'), ('5675311', '67662'))


def load_cases(smoke, approximate, pins):
    table = OUT/'smoke/swept_tracks' if approximate else CAT
    where = OUT/('smoke/swept_tracks' if approximate else 'swept_tracks')
    manifest = where/'checks.json'
    source = table/'swept_pulses.csv'
    pin(pins, manifest)
    files = load(manifest)['files']
    pin(pins, source, files[source.name])
    cases = []
    rows = list(records(source))
    for tic, body in CASES:
        r, = [r for r in rows if r['tic_id']==tic and r['event_id'].startswith('tic')]
        assert r['track_model']==('linear' if approximate else 'Horizons')
        detail = where/r['file']
        pin(pins, detail, files[r['file']])
        obj = load(detail)
        assert obj['row']['event_id']==r['event_id']
        match = next(x for x in obj['tracks'] if x['number']==body)
        i = obj['tracks'].index(match)
        panels = obj['display']['stamps'][i]
        assert obj['row']['status']=='measured' and len(panels)==3
        cases.append((obj['row'],match,obj['display'],panels))
    repeat, = [r for r in rows if r['tic_id']=='8919204' and r['event_id'].endswith('_stack_all')]
    pin(pins,CAT/'repeated.csv')
    sel, = [r for r in records(CAT/'repeated.csv') if r['event_id']==repeat['event_id']]
    assert sel['no_nss_solution']=='True'
    return cases, repeat, sel


def page(i, title, subtitle, approximate):
    fig = plt.figure(figsize=(8.27,11.69), facecolor='white')
    text(fig,.068,.952,'SELECTION  6    /    TESS   +   JPL',9,SEA,bold=True,jp=False)
    text(fig,.934,.952,f'Moving sources      •      0{i} / 02',9,MUTED,'right',jp=False)
    line(fig,.935,color=INK,lw=1)
    text(fig,.067,.898,title,19)
    text(fig,.067,.860,subtitle,9.6,TEXT)
    line(fig,.058)
    text(fig,.067,.036,'TESS / MAST     •     JPL SB Identification + Horizons    /    Observer  −95',7.8,MUTED,jp=False)
    text(fig,.934,.036,'暫定直線軌道' if approximate else 'TESS 視点の予測軌道',8,CLAY if approximate else MUTED,'right')
    return fig


def photo(fig, rect, panel, target, vmax, small=False):
    ax = fig.add_axes(rect)
    a = np.array(panel['image'])
    assert a.shape==(9,9)
    ax.imshow(a, origin='lower', cmap=CAMERA, interpolation='nearest', vmin=-.36*vmax, vmax=vmax)
    ax.scatter(*target, marker='+',s=78 if small else 142,color=AQUA,lw=1.3)
    ax.scatter(*panel['xy'], s=115 if small else 243, facecolors='none',edgecolors=GOLD,lw=1.25)
    ax.set(xlim=(-.5,8.5),ylim=(-.5,8.5))
    ax.set_axis_off()


def curve(fig, rect, row, view, residual=False, half=6., compact=False):
    ax = fig.add_axes(rect)
    c = row['center_btjd']
    t = (np.array(view['time'])-c)*24.
    use = abs(t)<=half
    y = np.array(view['residual' if residual else 'original'])*.001
    z = np.array(view['modeled'])*.001
    ax.axvspan(-12.*row['duration_days'],12.*row['duration_days'],color='#edf3f6',zorder=-3)
    ax.axhline(0,c='#b2c5ce',lw=.8,zorder=-1)
    ax.axvline(0,c='#98abb4',lw=.75,ls=':',zorder=-1)
    ax.scatter(t[use],y[use],s=8 if compact else 10,c=SEA if residual else INK,alpha=.85,edgecolor='none')
    if not residual:
        ax.plot(t[use],z[use],c=CLAY,lw=1.35,alpha=.95)
    if compact:
        ax.plot(t[use],np.array(view['residual'])[use]*.001,c=SEA,lw=.85,alpha=.86)
    ax.set_xlim(-half,half)
    ax.set_xticks(np.arange(-6,7,3) if half==6 else np.arange(-4,5,2))
    ax.set_ylabel('ppt',labelpad=5,color=MUTED,fontsize=8.)
    ax.tick_params(labelsize=7.3 if compact else 8,pad=3)
    ax.yaxis.grid(color=GRID,alpha=.5,lw=.45)
    ax.set_axisbelow(True)
    return ax


def first(case, repeat, selected, approximate):
    row, body, view, panels = case
    f = page(1,'反復候補に重なった小惑星（15283）',
             'TIC 8919204   /   Sector 42      予測経路をたどる光を取り除くと、強い増光は残らない。',approximate)
    text(f,.067,.816,'01    小惑星の予測位置と TESS 差分像',11.5,SEA)
    text(f,.934,.815,'十字は標的、円は予測位置。各画像は 9 × 9 画素。',8.7,MUTED,'right')
    top = max(np.max(p['image']) for p in panels)*.95
    for x,p in zip([.207,.500,.793],panels):
        photo(f,[x-.134,.606,.268,.190],p,view['target'],top)
        stamp = f"{p['relative_hours']:+.2f} h" if abs(p['relative_hours'])>.005 else '0.00 h'
        text(f,x,.590,stamp,9,INK,'center',bold=True,jp=False)
        text(f,x,.572,f"BTJD  {p['time']:.5f}",8.1,MUTED,'center',jp=False)
    text(f,.067,.541,'02    標的位置で測った光量',11.5,SEA)
    text(f,.934,.540,'点は差分測光、橙線は移動天体の寄与。淡色は単発探索の時間幅。',8.3,MUTED,'right')
    curve(f,[.153,.395,.761,.115],row,view)
    text(f,.916,.498,f"補正前   S/N  {row['raw_snr']:.2f}",9,INK,'right')
    curve(f,[.153,.264,.761,.089],row,view,True)
    text(f,.916,.365,f"差引後   S/N  {row['constant_snr']:.2f}",9,SEA,'right')
    text(f,.536,.226,f"単発増光の中心（BTJD {row['center_btjd']:.5f}）からの時間差  [h]",8.8,MUTED,'center')
    line(f,.206)
    text(f,.067,.183,'03    なぜ中心時刻だけの照合で漏れたか',11.3,SEA)
    minutes = abs(float(repeat['center_btjd'])-row['center_btjd'])*1440.
    text(f,.067,.155,f"DR4 の NSS 解が見つからなかったこの天体には、約{float(selected['period_days']):.2f}日周期の候補がある。",9.15)
    text(f,.067,.135,f"反復窓の中心での離角は{float(body['query_separation']):.2f}秒角で、照合半径42秒角の外。単発増光は約{minutes:.0f}分早い。",9.15)
    text(f,.067,.115,f"最接近時の距離は{body['distance_pixels']:.2f}画素。反復窓での S/N も{float(repeat['raw_snr']):.2f}から{float(repeat['constant_snr']):.2f}に下がる。",9.15)
    text(f,.067,.082,'図の時系列は局所的な傾向を除去。1 ppt は 1,000 ppm。上段の画像は最接近時刻を基準に表示。',8.2,MUTED)
    return f


def second(cases, approximate):
    f = page(2,'別の増光時刻を同じ方法で検査',
             '最接近付近の差分像と標的位置での差分測光。灰色の範囲は測光したパルスの時間幅。',approximate)
    text(f,.067,.822,'＋ 標的位置     ○ 小惑星の予測位置',8.9,INK)
    text(f,.488,.822,'●  観測値',8.9,INK)
    text(f,.645,.822,'─  移動天体モデル',8.9,CLAY)
    text(f,.934,.822,'─  残差',8.9,SEA,'right')
    for j,(row,body,view,panels) in enumerate(cases):
        top = .796-j*.212
        line(f,top)
        text(f,.067,top-.022,f"TIC {row['tic_id']}     /    S{row['sector']}    /    ({body['number']})",10.7,INK,bold=True,jp=False)
        text(f,.934,top-.022,f"単発 S/N    {row['raw_snr']:.2f}  →  {row['constant_snr']:.2f}",9.4,SEA,'right')
        panel = panels[1]
        photo(f,[.068,top-.166,.177,.124],panel,view['target'],np.max(panel['image'])*.96,True)
        curve(f,[.341,top-.157,.574,.112],row,view,False,4.,True)
        text(f,.157,top-.183,f"BTJD  {panel['time']:.4f}",7.7,MUTED,'center',jp=False)
        text(f,.631,top-.193,'単発増光の中心からの時間差  [h]',8.1,MUTED,'center')
    line(f,.156)
    text(f,.067,.133,'読み方',10.2,SEA)
    text(f,.067,.111,'1枚の画像からの判定は避け、前後の時系列で既知天体の移動と合う光を推定した。',9)
    text(f,.067,.092,'定光量の移動天体を仮定した図。負の残差は、近接した天体や背景のモデルにも依存する。',9)
    text(f,.067,.073,'S/N は同じ画像から作った時刻ずらし対照に基づく。全変動の起源や未知天体の寄与は確定できない。',8.5,MUTED)
    return f


def run(smoke,approximate):
    assert not approximate or smoke
    dest = OUT/('smoke/moving_report' if smoke else 'moving_report')
    dest.mkdir(parents=True,exist_ok=True)
    root = dest if smoke else CAT
    pins = {}
    cases, repeat, selected = load_cases(smoke,approximate,pins)
    path = root/'asteroid_15283.pdf'
    info = dict(CreationDate=datetime(2026,12,23,tzinfo=timezone.utc),Title='Selection 6  |  Minor planet (15283)')
    with PdfPages(path,metadata=info) as pdf:
        for f in [first(cases[0],repeat,selected,approximate),second(cases[1:],approximate)]:
            pdf.savefig(f)
            plt.close(f)
    stats = dict(pages=2, cases=len(cases), approximate=approximate)
    dump(dest/'checks.json',dict(inputs=pins,files={path.name:sha(path)},summary=stats,font=sha(FONT)))
    print(path)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--approximate',action='store_true')
    run(**vars(cli.parse_args()))
