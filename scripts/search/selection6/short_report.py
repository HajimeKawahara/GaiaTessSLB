"""Show the two faint events with selected clocks and moving bodies."""
import argparse
from datetime import datetime, timezone

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

from . import load, dump, sha
from .extension_singles import configure
from .overview import text, line, rows, FONT, INK, SEA, CLAY, MUTED, BLUE, GRID, TEXT


def figure(visits, curves, grid, stats):
    f = plt.figure(figsize=(8.27,11.69))
    text(f,.065,.954,'SELECTION  6    /    TESS     +     OPENORBIT',9,SEA,bold=True,jp=False)
    text(f,.935,.954,'TIC  293339885      /      PULSE CHECK',8.6,MUTED,'right',jp=False)
    line(f,.939)
    text(f,.065,.901,'幅40分で検出した増光は1回だけ',20)
    p = float(visits[0]['period_days'])
    dt = float(visits[0]['duration_days'])*1440
    assert np.isclose(dt,40.)
    text(f,.065,.869,f'OpenOrbit の周期 {p:.6f} 日で予測した、観測可能な4回の合。時刻は検出回を基準にした。',10,TEXT)
    amp = stats['discovery_ppm']/1.e4
    err = float(visits[1]['pc4_error'])/1.e4
    text(f,.065,.823,f'{amp:.2f} ± {err:.2f} %',17,CLAY,bold=True,jp=False)
    text(f,.367,.823,f"{stats['fixed_ppm']/1.e4:.2f} ± {stats['fixed_error']/1.e4:.2f} %",17,INK,bold=True,jp=False)
    text(f,.705,.823,f"{stats['max_other']:.2f}",17,INK,bold=True,jp=False)
    for x,s in [(.065,'検出時の振幅'),(.367,'残り3回の加重平均'),(.705,'時刻と周期を動かした最大 S/N')]:
        text(f,x,.797,s,8.7,MUTED)
    line(f,.773)
    text(f,.065,.749,'画像からの差分測光',11,SEA)
    text(f,.935,.749,'縦軸は参照光量に対する変化率（%）　点線は検出時と同じ振幅のモデル',8,MUTED,'right')
    for j,v in enumerate(visits):
        n = int(v['cycle'])
        left = .098+.456*(j%2)
        bottom = .562-.213*(j//2)
        r = [q for q in curves if q['cycle']==v['cycle']]
        t = np.array([float(q['days']) for q in r])*1440.
        y = np.array([float(q['ppm']) for q in r])/1.e4
        h = np.array([float(q['h']) for q in r])
        ax = f.add_axes([left,bottom,.371,.133])
        ax.axvspan(-dt/2,dt/2,color='#eef3f4',zorder=-2)
        ax.axhline(0,lw=.7,color=GRID)
        ax.plot(t,h*amp,color=CLAY,lw=1.3,dashes=(2.5,2.5))
        col = CLAY if n==0 else BLUE
        ax.scatter(t,y,color=col,s=8 if j<2 else 5,alpha=.89,zorder=2,lw=0)
        ax.set(xticks=[-120,-60,0,60,120],yticks=[-4,-2,0,2,4],xlim=(-132,132),ylim=(-5.3,5.8))
        ax.grid(axis='y',color=GRID,lw=.5)
        text(f,left,bottom+.15,f"S{v['sector']}    /    {n:+d}",9,col,bold=True,jp=False)
        text(f,left+.371,bottom+.15,f"S/N   {float(v['pc4_snr']):.2f}",9,col,'right',jp=False)
        text(f,left+.185,bottom-.036,f"BTJD  {float(v['center_btjd']):.5f}",8,MUTED,'center',jp=False)
    text(f,.50,.286,'予測時刻からの時間差（分）　　＋0 が検出回。曲線は背景の二次項と4主成分を同時に補正。',8.5,MUTED,'center')
    line(f,.266)
    text(f,.065,.244,'3回を同じ軌道にそろえた場合',10.5,SEA)
    ax = f.add_axes([.097,.105,.385,.106])
    x = np.array([float(r['period_days']) for r in grid]).reshape(9,-1)
    y = np.array([float(r['other_snr']) for r in grid]).reshape(9,-1)
    x = (x[0]-p)*1440.
    ax.fill_between(x,y.min(0),y.max(0),color='#c7e2ec',lw=0)
    ax.plot(x,y[4],lw=1.1,color=BLUE)
    ax.axvline(0,color=INK,lw=.7,dashes=(3,3))
    ax.axhline(0,color=GRID,lw=.6)
    ax.set(xlim=(x[0],x[-1]),ylim=(-2.5,3.25),yticks=(-2,0,2),xticks=[-10,-5,0,5,10])
    text(f,.098,.22,'S/N',8,MUTED,jp=False)
    text(f,.29,.069,'公表周期からのずれ（分）',8.4,MUTED,'center')
    text(f,.52,.211,'青線は検出時刻を固定。帯は ±10分の範囲。',8.8,TEXT)
    text(f,.52,.19,'幅と振幅を検出時に合わせて対照窓に加えると、',8.8,TEXT)
    low = min(float(r['recovered_at_peak']) for r in visits if int(r['cycle']))
    text(f,.52,.169,f'{low*100:.1f}% 以上が局所 S/N 5 を超える。',8.8,TEXT)
    text(f,.52,.137,'S70 は厳しい画像安定性の条件を満たさない。',8.8,TEXT)
    text(f,.52,.116,'S42 は2回とも中心部の4枚がすべて安定。',8.8,TEXT)
    text(f,.52,.095,f"Gaia の近接対（{stats['separation_arcsec']:.2f} 秒角）は分離困難。",8.8,TEXT)
    text(f,.52,.074,'次頁で小惑星（69322）の寄与を検査する。',8.8,MUTED)
    line(f,.046)
    text(f,.065,.029,'Gaia DR4    2743862985449315072   /   2743862985448756608',7.8,MUTED,jp=False)
    text(f,.935,.029,'S42  +  S70      •      4,329 clocks',7.8,MUTED,'right',jp=False)
    return f


def fetch_track(tic, body, inputs):
    from . import CAT, OUT
    from .epoch_checks import pin
    root = OUT/'swept_tracks'
    pin(inputs,root/'checks.json')
    files = load(root/'checks.json')['files']
    path = CAT/'swept_pulses.csv'
    pin(inputs,path,files[path.name])
    key = '6193036111447842304_periodic' if tic=='101774986' else 'tic'+tic+'_'
    r, = [v for v in rows(path) if v['event_id'].startswith(key)]
    pin(inputs,root/r['file'],files[r['file']])
    result = load(root/r['file'])
    row = result['row']
    assert row['event_id']==r['event_id'] and row['track_model']=='Horizons'
    tracks = result['tracks']
    i, = [j for j,h in enumerate(tracks) if h['number']==body]
    view = result['display']
    assert len(view['stamps'][i])==3
    return row, tracks[i], view, view['stamps'][i]


def trajectory(data):
    from .moving_report import photo,curve
    row,body,view,panels=data
    tic=row['tic_id']
    name=body['number']
    f = plt.figure(figsize=(8.27,11.69))
    text(f,.065,.954,'SELECTION  6    /    TESS     +     JPL',9,SEA,bold=True,jp=False)
    text(f,.935,.954,f'TIC  {tic}      /      S{row["sector"]}',8.6,MUTED,'right',jp=False)
    line(f,.939)
    text(f,.065,.899,f'増光の時刻に小惑星（{name}）が通過',19.0)
    text(f,.065,.868,'水色の十字が標的、黄色の円が TESS から見た小惑星の予測位置。各画像は 9 × 9 画素。',9.6,TEXT)
    vmax=max(np.max(q['image']) for q in panels)*.95
    for mid,q in zip([.208,.50,.792],panels):
        photo(f,[mid-.13,.65,.26,.184],q,view['target'],vmax)
        text(f,mid,.63,f"{q['relative_hours']:+.2f} h    /    {q['time']:.5f}",8.3,INK,'center',jp=False)
    text(f,.5,.606,'最接近からの時間差と BTJD　　すべて同じ表示スケール',8.3,MUTED,'center')
    line(f,.588)
    text(f,.065,.563,'標的に重なる移動天体の光',11,SEA)
    text(f,.935,.563,'点は画像測光、橙線は移動天体からの寄与、薄い帯は採用した時間幅。',8.4,MUTED,'right')
    curve(f,[.15,.432,.768,.102],row,view)
    curve(f,[.15,.284,.768,.102],row,view,True)
    text(f,.153,.54,'補正前',8.7,INK)
    text(f,.153,.391,'定光量の移動天体を差し引いた後',8.7,SEA)
    text(f,.53,.248,f"探索時刻（BTJD  {row['center_btjd']:.5f}）からの時間差  [h]",8.7,MUTED,'center')
    line(f,.224)
    for x,key,s in [(.066,'raw_snr','補正前'),(.364,'constant_snr','定光量モデルを除去'),(.66,'variable_snr','各露光で光量を解いて除去')]:
        text(f,x,.191,f"S/N  {row[key]:.2f}",15.5,CLAY if key=='raw_snr' else SEA,bold=True,jp=False)
        text(f,x,.167,s,8.9,TEXT)
    text(f,.066,.13,f"最接近は {body['distance_pixels']:.2f} 画素。予測方向の移動成分は S/N {body['moving_snr']:.1f}、逆向きとの差は {body['direction_snr']:.1f}。",9.1,TEXT)
    if tic=='293339885':
        text(f,.066,.107,'（592884）も同時にフィットした。移動成分は S/N 0.69 で、主な寄与は（69322）から来る。',8.9,TEXT)
    else:
        text(f,.066,.107,'同じ通過は幅 0.12 日でも検出された。2種類の時間幅による検出を、別々の増光とは数えない。',8.9,TEXT)
    text(f,.066,.078,'1 ppt は 1,000 ppm。S/N は同じセクターで時刻をずらした対照窓から計算。',8.4,MUTED)
    line(f,.051)
    text(f,.065,.031,'JPL Horizons     /     observer −95     •     TESS difference images',7.9,MUTED,jp=False)
    text(f,.935,.031,'Gaia DR4   '+row['source_id'],8,MUTED,'right',jp=False)
    return f


def repeat(inputs):
    from . import CAT,OUT
    from .epoch_checks import pin
    root = OUT/'six_visits'
    pin(inputs,root/'checks.json')
    data = load(root/'checks.json')
    info=data['summary']
    def fetch(name):
        path=CAT/name
        pin(inputs,path,data['files'][name])
        return list(rows(path))
    signals=fetch('six_visits.csv')
    contrasts=fetch('six_contrasts.csv')
    rolls=fetch('six_scrambles.csv.gz')
    grid=info['grid']
    null=np.array([float(q['best']) for q in rolls if q['best']])
    assert len(null)==grid['trials'] and np.sum(null>=grid['max_snr'])==grid['above_max']
    cycles=sorted({int(r['cycle']) for r in signals})
    assert len(cycles)==6
    def by_width(label):
        return [next(q for q in signals if q['scale']==label and int(q['cycle'])==c) for c in cycles]
    def secondary(label):
        return next(q for q in contrasts if q['method']=='pc4' and q['scale']==label and q['subset']=='without_peak')
    a,b=secondary('periodic'),secondary('isolated')
    assert int(a['n'])==int(b['n'])==5
    f = plt.figure(figsize=(8.27,11.69))
    text(f,.065,.954,'SELECTION  6    /    TESS     +     OPENORBIT',9,SEA,bold=True,jp=False)
    text(f,.935,.954,'TIC  101774986      /      S10, S37, S64',8.6,MUTED,'right',jp=False)
    line(f,.939)
    text(f,.065,.9,'小惑星の通過を除いた5回を調べる',19)
    text(f,.065,.867,f"探索で得た周期 {info['period']:.7f} 日。S10 の30分露光も、積分したモデルで測り直した。",9.6,TEXT)
    text(f,.065,.809,f"{float(a['ppm']):,.0f} ± {float(a['err']):.0f} ppm",15.8,INK,bold=True,jp=False)
    text(f,.442,.809,f"S/N  {float(b['snr']):.2f}",15.8,INK,bold=True,jp=False)
    text(f,.713,.809,f"{grid['above_max']:,} / {len(null):,}",15.8,CLAY,bold=True,jp=False)
    for x,label in [(.065,'最強回を除く平均（幅 46.9 分）'),(.442,'幅を 0.12 日に拡大'),(.713,'同等以上の対照試行')]:
        text(f,x,.784,label,8.6,MUTED)
    line(f,.751)
    text(f,.065,.724,'6回の画像測光',11.2,SEA)
    text(f,.934,.724,'点は4主成分補正後の振幅、縦棒は対照から求めた 1σ。',8.6,MUTED,'right')
    ax=f.add_axes([.149,.492,.765,.192])
    amp=by_width('periodic')
    ax.axvspan(4.53,5.47,color='#ffefe4')
    ax.axhline(0,color=GRID,lw=1)
    for x in [1.5,3.5]:
        ax.axvline(x,color=GRID,lw=.6)
    for label,dx,color in [('periodic',-.10,BLUE),('isolated',.10,CLAY)]:
        rr=by_width(label)
        ax.errorbar(np.arange(6)+dx,[float(v['pc4_ppm'])/1000 for v in rr],
                    [float(v['pc4_error'])/1000 for v in rr],fmt='o',ms=4.8,lw=1.1,capsize=2.5,c=color)
    ax.set(xlim=(-.53,5.53),xticks=range(6),xticklabels=[f"S{r['sector']}  /  {r['cycle']}" for r in amp],
           ylabel='ppt',ylim=(-3.5,12.5))
    ax.grid(axis='y',color=GRID,lw=.5)
    ax.text(5,11.4,'(45232)',color=CLAY,ha='center',va='center',fontsize=8.1)
    text(f,.15,.446,'●　46.9 分',9,BLUE)
    text(f,.343,.446,'●　0.12 日',9,CLAY)
    text(f,.913,.446,'横軸はセクターと周期番号。右端だけが小惑星と重なる。',8.5,MUTED,'right')
    line(f,.419)
    text(f,.065,.39,'セクター間の周期の一致を検査',11.2,SEA)
    ax=f.add_axes([.13,.17,.392,.173])
    ax.hist(null,bins=36,color='#8fbac7',edgecolor='white',lw=.25)
    ax.axvline(grid['max_snr'],color=CLAY,lw=1.7)
    ax.set(ylabel='Trials',xlabel='Maximum S/N')
    text(f,.57,.327,f"5回の合を使い、{grid['points']:,} 周期を試した。",9.3,TEXT)
    text(f,.57,.303,f"最大 S/N は {grid['max_snr']:.2f}（橙線）。",9.3,TEXT)
    text(f,.57,.258,'S10 と S37 の周期別の統計量を',9.3,TEXT)
    text(f,.57,.235,'別々に循環させ、再び最大値を求めた。',9.3,TEXT)
    text(f,.57,.192,f"{grid['above_max']/len(null):.1%} が実測以上となる。",9.3,TEXT)
    text(f,.57,.169,'全探査での誤検出率は求めていない。',8.7,MUTED)
    text(f,.065,.085,f"約 {info['separation_arcsec']:.1f} 秒角先に標的より明るい近傍星もある。残る変動を SLB の信号とは特定できない。",9,TEXT)
    line(f,.055)
    text(f,.065,.033,'Gaia DR4    '+info['source_id'],8,MUTED,jp=False)
    text(f,.935,.033,'TESS  /  1 ppt = 1,000 ppm',8,MUTED,'right',jp=False)
    return f


def run(smoke, preview):
    assert smoke or not preview
    configure('faint')
    from . import CAT,OUT
    from .epoch_checks import pin
    prior = OUT/('smoke/short_single' if preview else 'short_single')
    base = prior if preview else CAT
    dest = OUT/('smoke/short_report' if smoke else 'short_report')
    dest.mkdir(exist_ok=True,parents=True)
    path = (dest if smoke else CAT)/'tic293339885.pdf'
    inputs = {}
    pin(inputs,prior/'checks.json')
    info = load(prior/'checks.json')
    tables = []
    for name in ('short_single.csv','short_profiles.csv','short_clocks.csv.gz'):
        pin(inputs,base/name,info['files'][name])
        tables.append(list(rows(base/name)))
    assert [int(v['cycle']) for v in tables[0]]==[-1,0,55,56]
    assert len(tables[2])==info['summary']['grid']==4329
    opts = dict(CreationDate=datetime(2026,12,24,tzinfo=timezone.utc),Title='Selection 6  |  TIC 293339885')
    with PdfPages(path,metadata=opts) as pdf:
        for fig in [figure(*tables,info['summary']),trajectory(fetch_track('293339885','69322',inputs))]:
            pdf.savefig(fig)
            plt.close(fig)
    second = path.with_name('tic101774986.pdf')
    opts.update(Title='Selection 6  |  TIC 101774986')
    with PdfPages(second,metadata=opts) as pdf:
        for fig in [trajectory(fetch_track('101774986','45232',inputs)),repeat(inputs)]:
            pdf.savefig(fig)
            plt.close(fig)
    files={p.name:sha(p) for p in (path,second)}
    dump(dest/'checks.json',dict(inputs=inputs,files=files,font=sha(FONT),summary=dict(pages=4)))
    print(path,second,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--preview',action='store_true')
    run(**vars(parser.parse_args()))
