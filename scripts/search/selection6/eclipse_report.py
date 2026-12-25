"""Two-page inspection of the recurrent NSS-free flags in the first two samples."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone

import numpy as np
from . import CAT, OUT, load, dump, sha
from .overview import page, rows, line, text, plt, PdfPages, FONT, CLAY, SEA, INK, GRID, MUTED, TEXT
from .deep_eclipses import series, CHANNELS, MASKS, WINDOWS
from .roster import index


def fold(ax,data,clock,half,low,high):
    for s,d in data.items():
        t = d['time']
        u = (t-clock[0]+.5*clock[1])%clock[1]-.5*clock[1]
        cycle = np.rint((t-clock[0])/clock[1])
        for i in np.unique(cycle[np.abs(u)<half]):
            j = cycle==i
            m = j&(np.abs(u)<half)
            ref = j&(abs(u)>.68*half)&(abs(u)<1.3*half)
            if ref.sum()<5 or m.sum()<5:
                continue
            x,y = u[m],(d['sap'][m]-np.median(d['sap'][ref]))*100.
            ax.scatter(x,y,color=INK if s%2 else SEA,alpha=.32,s=4,lw=0,zorder=3)
    ax.set_xlim(-half,half)
    ax.set_ylim(low,high)
    ax.grid(axis='y',color=GRID,lw=.65)
    ax.axhline(0.,color=MUTED,lw=.65)
    ax.tick_params(labelsize=7.7)


def first(stars,visits,clocks,data,summary,raw,smoke):
    f = page(1,'食の直後に現れた3種類の増光候補','TIC 398879802    /    主食と副食の周期を独立に測り、食の裾まで除いて増光を再検査した。',smoke)
    for i,k in enumerate(('primary','secondary')):
        c,p = clocks[k]
        x = .109+i*.444
        label = ('主食   約13%','副食   約7%')[i]
        text(f,x,.796,label,10,INK)
        text(f,x+.362,.796,f'{p:.6f} d',9,SEA,'right',jp=False,bold=True)
        a = f.add_axes([x,.621,.365,.147])
        fold(a,data,(c,p),1.,-15,2)
        if not i:
            a.axvspan(-.36,.36,color='#efdcd0',zorder=-2)
            for j,r in enumerate(stars):
                points = np.array([float(q['center_btjd']) for q in visits[r['event_id']]])
                delays = (points-c+.5*p)%p-.5*p
                a.scatter(delays,np.repeat(-6.8-2*j,len(points)),s=13,marker='|',lw=1.2,c=CLAY,zorder=5)
        a.set_xticks([-1.,-.5,0,.5,1.])
    text(f,.52,.574,'横軸は食の中心からの日数。縦軸は食の前後を基準にした開口測光の変化率 ［%］',8.6,MUTED,'center')
    text(f,.067,.536,'左の帯が前後0.36日の除外範囲。右脇の縦線は下表の順で並べた増光の検査時刻。',9.3,TEXT)
    line(f,.507)
    text(f,.067,.474,'基準光度の推定から食を除いたときの画像 S/N',12.3,INK)
    for x,label in zip([.067,.345,.465,.607,.752,.923],['検出法','使用回数','除外前','除外後','最大値','除外後 ［ppm］']):
        text(f,x,.427,label,8.6,MUTED,'left' if x==.067 else 'right')
    line(f,.406)
    for i,(r,label) in enumerate(zip(stars,['BLS','軌道スタック','予測窓'])):
        k = r['event_id']
        y = .371-i*.048
        a = float(raw[k]['pc4_snr'])
        results = [e for e in summary if e['event_id']==k and e['estimator']=='pc4']
        assert len(results)==len(MASKS)*len(WINDOWS)
        q, = [e for e in results if float(e['mask'])==.36 and float(e['half'])==1.2]
        b = float(q['snr'])
        high = max(float(e['snr']) for e in results)
        text(f,.067,y,label,9.6,INK)
        for x,val,color in [(.345,q['n']+' / '+q['attempted'],TEXT),(.465,f'{a:+.2f}',CLAY),
                            (.607,f'{b:+.2f}',SEA),(.752,f'{high:+.2f}',TEXT),
                            (.923,'{:+.0f} ± {:.0f}'.format(float(q['ppm']),float(q['err'])),TEXT)]:
            text(f,x,y,val,9.2,color,'right',jp=False)
    line(f,.247)
    text(f,.067,.215,'どの時刻でも、食を除くと正のパルスを支持する信号は残らない。',11,SEA)
    text(f,.067,.176,'除外前は探査後の画像測光。除外後は同じ時刻と幅を使い、前後1.2日に局所2次式と画像の4主成分を当てた。',8.4,TEXT)
    text(f,.067,.150,'最大値は除外幅を片側0.32、0.36、0.40日、局所区間を片側1.2、1.7日として比較した6通りの最大 S/N。',8.45,TEXT)
    text(f,.067,.122,'有効な波形の二乗和が90%に満たない場合などは計算から除外。対照時刻でも同じ範囲を外して誤差を求めた。',8.4,TEXT)
    text(f,.067,.091,'3種類とも同じ9回の観測に基づく。食とレンズ効果が同居する可能性を一般に排除する検査ではない。',8.4,MUTED)
    return f


def second(events,visits,clocks,data,raw,smoke):
    f = page(2,'NSS 解のない天体での反復検査','主サンプルのうち、反復信号の画像検査まで進んだ4天体の残り3天体。暗い追加標本は別集計。',smoke)
    c,p = clocks['deep']
    text(f,.067,.795,'TIC 157250996     /   開口測光の減光',11,INK)
    text(f,.935,.795,f'減光の周期   {p:.5f} 日',10,SEA,'right')
    a = f.add_axes([.111,.618,.815,.148])
    fold(a,data,(c,p),1.8,-18,7)
    text(f,.512,.572,'減光中心からの日数。縦軸は前後の光度に対する変化率 ［%］',8.6,MUTED,'center')
    text(f,.067,.534,'OpenOrbit の周期は46.67日。16.74日周期の減光を示す星が同じ視野にあり、増光と同一天体かは未確定。',9,TEXT)
    line(f,.508)
    text(f,.067,.477,'同じ時刻を画像から再測光',12,INK)
    text(f,.934,.477,'点は各回の S/N。緑は正、茶は負の値',8.6,MUTED,'right')
    for x,h in zip([.067,.331,.479,.755,.925],['TIC','検査周期 ［日］','各回の測光','合計','最強の回を除外']):
        text(f,x,.433,h,8.5,MUTED,'left' if x==.067 else 'center' if x==.479 else 'right')
    line(f,.412)
    for j,tic in enumerate(('157250996','8919204','63021164')):
        r, = [q for q in events.values() if q['tic_id']==tic]
        key = r['event_id']
        vr = [q for q in visits[key] if q['pc4_snr']]
        t = raw[key]
        y = .379-.058*j
        vals = np.array([float(q['pc4_snr']) for q in vr])
        text(f,.067,y,tic,9.2,INK,jp=False,bold=True)
        text(f,.326,y,'%.4f'%float(r['period_days']),9.2,TEXT,'right',jp=False)
        ax = f.add_axes([.377,y-.022,.250,.045])
        ax.set_ylim(-1,1)
        ax.set_xlim(-5,12)
        ax.set_xticks([-5,0,5,10] if j==2 else [])
        ax.set_yticks([])
        ax.tick_params(labelsize=7)
        for x in (-5.,0.,5.,10.):
            ax.axvline(x,color=GRID if x else MUTED,lw=.7)
        ax.scatter(vals,np.linspace(-.5,.5,len(vals)),c=np.where(vals<0,CLAY,SEA),s=12,alpha=.84,lw=0,zorder=3)
        for x,k in [(.755,'pc4_snr'),(.915,'pc4_other_snr')]:
            text(f,x,y,'%.2f'%float(t[k]),9.6,INK,'right',jp=False)
    line(f,.208)
    text(f,.067,.177,'TIC 8919204 は S42 だけが突出した。残る S29 と S70 の合計は S/N 1.06。',9.3,TEXT)
    text(f,.067,.144,'TIC 63021164 は27回を合わせても S/N 2.19。OpenOrbit の品質フラグも立っている。',9.3,TEXT)
    text(f,.067,.112,'検査時刻は探査データで選んだ。どの S/N も探索全体での検出有意度には換算していない。',8.6,MUTED)
    text(f,.067,.085,'NSS 解なしは照合した Gaia DR4 の解テーブルに登録がないことを指す。多重星フラグの有無は別に記録。',8.55,MUTED)
    return f


def run(smoke):
    place = OUT/'deep_eclipses'
    pins = {}
    events = {r['event_id']:r for r in rows(CAT/'repeated.csv') if r['no_nss_solution']=='True'}
    assert len(events)==6 and len({r['source_id'] for r in events.values()})==4
    visits = defaultdict(list)
    for q in rows(CAT/'image_visits.csv.gz'):
        if q['event_id'] in events:
            visits[q['event_id']].append(q)
    raw = index(CAT/'repeat_images.csv','event_id')
    report = load(place/'checks.json')
    for fn,h in report['files'].items():
        assert sha(CAT/fn)==h
    clocks = {r['kind']:(float(r['t0_btjd']),float(r['period_days'])) for r in rows(CAT/'deep_eclipses.csv')}
    totals = list(rows(CAT/'eclipse_wings.csv'))
    selected = [next(r for r in events.values() if r['tic_id']=='398879802' and r['kind']==n)
                for n in ['periodic','stack','window']]
    other, = [r for r in events.values() if r['tic_id']=='157250996']
    a = series(selected[0],pins)
    b = series(other,pins)
    for key,h in pins.items():
        assert report['inputs'][key]==h
    file = (OUT/'smoke/deep_eclipses' if smoke else CAT)/'nss_repeats.pdf'
    meta = dict(CreationDate=datetime(2026,12,23,tzinfo=timezone.utc),Title='Selection 6  |  Recurrent signals outside NSS')
    with PdfPages(file,metadata=meta) as pdf:
        for fig in [first(selected,visits,clocks,a,totals,raw,smoke),second(events,visits,clocks,b,raw,smoke)]:
            pdf.savefig(fig)
            plt.close(fig)
    dest = file.parent if smoke else place
    dump(dest/'figures.json',dict(inputs=pins,events=sorted(events),font=sha(FONT),
                                  source=sha(place/'checks.json'),pdf=sha(file),pages=2))
    print(file)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
