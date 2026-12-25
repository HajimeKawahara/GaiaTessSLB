"""Three Japanese figures for the polarity and neighboring eclipse checks."""
import argparse
from datetime import datetime,timezone

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from . import CAT,OUT,load,dump,sha
from .census import source
from .epoch_checks import pin
from .overview import text,line,plt,INK,SEA,CLAY,BLUE,SLATE,TEXT,MUTED,GRID,FONT

PALE='#ebf4f4'
WARM='#faf0e8'


def head(page,title,details,group='ECLIPSES',pages=3):
    f=plt.figure(figsize=(8.27,11.69))
    text(f,.066,.958,'SELECTION  6     /     TESS    +    GAIA  DR4',9,SEA,bold=True,jp=False)
    text(f,.934,.958,f'{group}          {page:02d} / {pages:02d}',8.4,MUTED,'right',jp=False)
    line(f,.941)
    text(f,.066,.902,title,18.5,INK)
    text(f,.066,.864,details,9.4,TEXT)
    line(f,.053)
    text(f,.066,.032,'GaiaTessSLB     /     OpenOrbit  v2.4',8,MUTED,jp=False)
    text(f,.934,.032,'追加検証　　S/N は各検査の局所的な指標',8.1,MUTED,'right')
    return f


def section(f,y,label,right=''):
    text(f,.066,y,label,11.2,SEA)
    if right:
        text(f,.934,y,right,8.3,MUTED,'right')


def note(f,y,lines):
    for i,s in enumerate(lines):
        text(f,.066,y-.026*i,s,8.9,TEXT)


def axes(f,x,y,w,h,xlabel,zero=True):
    a=f.add_axes((x,y,w,h))
    a.grid(axis='y',color=GRID,lw=.65)
    a.set_axisbelow(True)
    if zero:
        a.axhline(0.,color=SLATE,lw=.75,zorder=0)
    a.tick_params(axis='both',pad=3)
    a.set_xlabel(xlabel,color=MUTED,fontsize=8,labelpad=4)
    return a


def vector(rows,k):
    return np.array([float(r[k]) for r in rows])


def signs(read,pins):
    first=read('aperture_levels.csv.gz')
    added=read('field_levels.csv')
    inverted=read('polarity.csv')
    injections=read('pixel_injections.csv')
    measured=[q for q in injections if q['status']=='measured']
    meta=OUT.parent/'selection6_faint_20261223/inverted/checks.json'
    pin(pins,meta)
    q=load(meta)['summary']
    total=len(first)+len(added)
    n=sum(r['negative']=='True' for r in first+added)
    assert n==sum(len(v['flipped'].split()) for v in inverted)
    s=q['tic']
    images=read('faint/inverted_images.csv')
    visits=read('faint/inverted_visits.csv')
    neighbor=read('faint/inverted_neighbors.csv')[0]
    levels=[v for v in first if v['tic_id']==s]
    assert len(levels)==len(images)==7 and max(vector(levels,'reference'))<0.
    assert len(visits)==q['negative']==q['measured'] and max(vector(visits,'eps'))<0.
    f=head(1,'増光と減光を、画素に戻って区別する',
           '背景を引いた後の基準光量が負だと、割り算で減光が増光に見える。この影響を調べた。')
    section(f,.811,'開口測光の符号を確認','全標本の開口測光に使った TESScut')
    for j,(number,label) in enumerate([(total,'再計算した天体・セクター組'),(n,'基準光量が負だった組'),(len(inverted),'再探索した天体（SAP も含む）')]):
        x=.066+j*.302
        text(f,x,.765,f'{number:,}',16,CLAY if j==1 else INK,bold=True,jp=False)
        text(f,x,.731,label,8.7,MUTED)
    test=len(measured)
    ok=[sum(float(r[k])>0 for r in measured) for k in ('flux_ratio','pc4_ratio')]
    note(f,.685,[
        f"実画像に正負の模擬パルスを加えた {len(injections)} 試行のうち {test} 試行を測定。符号が正しかったのは、",
        f"補正後の開口測光で {ok[0]} 例、星像を当てはめた差分測光で {ok[1]} 例。後者を使って再点検した。"])
    line(f,.62)
    section(f,.59,'TIC 394400967　　7セクターで基準光量が負','OpenOrbit 周期 %.4f 日'%q['openorbit_days'])
    text(f,.066,.549,'基準光量（電子 / 秒）',8.7,MUTED)
    text(f,.51,.549,'減光した位置の光量変化（電子 / 秒）',8.7,MUTED)
    a=axes(f,.143,.358,.31,.159,'TESS sector')
    b=axes(f,.572,.358,.355,.159,'TESS sector')
    order={v['sector']:i for i,v in enumerate(levels)}
    assert list(order)==sorted(order,key=int)
    a.bar(range(len(levels)),vector(levels,'reference'),color=CLAY,width=.64)
    a.set_ylim(-2050,60)
    for ax in (a,b):
        ax.set_xticks(range(len(order)),list(order))
        ax.set_xlim(-.6,len(order)-.4)
    for sec,j in order.items():
        ys=vector([v for v in visits if v['sector']==sec],'eps')
        b.scatter(j+np.linspace(-.22,.22,len(ys)),ys,s=19,color=BLUE,alpha=.88)
    b.set_ylim(min(-38,min(vector(visits,'eps'))-2),3.)
    note(f,.29,[
        f"4.85835 日周期で調べると、測れた {len(visits)} 回が全て減光。位置は標的から東に {q['east']:.0f} 秒角、南に {-q['north']:.0f} 秒角。",
        f"Gaia DR4 {neighbor['member']} の位置から {float(neighbor['residual_arcsec']):.2f} 秒角。Gaia の食連星解の周期は",
        f"{float(neighbor['orbital_period']):.7f} 日で、TESS の周期との差は約 {q['period_difference_seconds']:.1f} 秒。標的の増光には数えない。"])
    tests=read('inverted_masks.csv')
    def value(kind,exclusion):
        v,=[r for r in tests if r['model']==kind and r['both']=='False' and float(r['exclusion'])==exclusion]
        return float(v['pc4_snr'])
    section(f,.17,'別の 16.36 日周期の増光も点検')
    note(f,.132,[
        f"標的のみを当てはめた S/N は {value('single',0.):.2f}。近傍の食連星も同時に測ると {value('catalog',0.):.2f} に下がる。",
        f"食の前後 0.22 日を外すと、標的だけの S/N も {value('single',.22):.2f}。除外幅を変えた結果は inverted_masks.csv に収録。"])
    return f


def curves(ax,rows):
    x=vector(rows,'hours')
    for col,color in [('neighbor_eps',CLAY),('joint_eps',SEA)]:
        y=vector(rows,col)
        ok=np.isfinite(y)
        ax.scatter(x[ok],y[ok],color=color,s=2,alpha=.12,rasterized=True)
        dots=[]
        for t in np.arange(-6.75,7.,.5):
            w=(abs(x-t)<.25)&ok
            if w.any():
                dots.append([t,np.median(y[w])])
        ax.plot(*np.array(dots).T,color=color,lw=1.45,marker='.',ms=3.)
    ax.set_xlim(-7.,7.)
    ax.set_xticks([-6,-3,0,3,6])


def pairs(read):
    tests=read('paired_eclipses.csv')
    series=read('paired_profiles.csv.gz')
    overlap=[v for v in read('paired_overlaps.csv') if v['mode']=='near']
    periods=read('field_periods.csv.gz')
    f=head(2,'増光候補の時刻に近傍星で食が起きていた',
           'TESS 画像で標的と近傍星を同時に測り、主食と副食を別々に重ねた。太線は30分ごとの中央値。')
    text(f,.066,.824,'縦軸は光量変化（電子 / 秒）　　横軸は食中心からの時間',8.6,MUTED)
    text(f,.716,.824,'● 近傍星',8.8,CLAY)
    text(f,.854,.824,'● 標的',8.8,SEA)
    for j,tic in enumerate(['140137689','426943994']):
        group={q['kind']:q for q in tests if q['tic_id']==tic}
        a=group['primary']
        lines=[v for v in overlap if v['tic_id']==tic]
        top=.777-.362*j
        section(f,top,'TIC '+tic+'　　標的から %.1f 秒角'%float(a['separation']),'近傍星の Gaia DR4 ID　'+a['nearby'])
        for i,(kind,role) in enumerate([('primary','主食'),('secondary','副食')]):
            info=group[kind]
            assert info['measured']==info['negative']
            x=.069+.448*i
            text(f,x,top-.035,role+'　'+info['measured']+' 回すべてで近傍星が減光',8.6,TEXT)
            ax=axes(f,x+.052,top-.198,.35,.137,'Time from eclipse (h)')
            curves(ax,[v for v in series if v['tic_id']==tic and v['kind']==kind])
            ax.set_ylim((-90,24) if j==0 else (-245,55))
        p=float(a['period_days'])
        other=[r for r in periods if r['member']==a['nearby'] and r['catalog']=='eb']
        if j==0:
            q,=other
            r,=lines
            desc=[
                f"TESS の周期は {p:.5f} 日。Gaia 食連星解の {float(q['field_period_days']):.6f} 日に近い。S111 の単発候補は",
                f"副食中心との差が {1440*abs(float(r['delta_days'])):.2f} 分。同時に測った標的の S/N は {float(r['joint_snr']):.2f}。"]
        else:
            assert not other
            def count(k):
                return sum(q['test']==k and q['intersects']=='True' for q in lines)
            desc=[
                f"近傍星の周期 {p:.5f} 日は TESS から測定。照合した Gaia 食連星表にこの周期はない。",
                f"標的では約 42 日の周期探索で {count('periodic')} / 3 回、軌道に沿った積算で {count('stack')} / 3 回が近傍星の食と重なる。"]
        note(f,top-.268,desc)
    text(f,.066,.083,'画像内の減光位置と最も近い Gaia 星との対応には、星像の重なりや位置較正の不確かさが残る。',8.4,MUTED)
    return f


def wings(read):
    events=read('polarity_profiles.csv.gz')
    points=read('polarity_bins.csv.gz')
    dips=read('polarity_dips.csv')
    tic='137200389'
    data=[r for r in dips if r['tic_id']==tic]
    def one(s,kind,mode):
        q,=[r for r in events if r['tic_id']==s and r['mode']==mode and r['kind']==kind]
        return q
    a=one(tic,'stack','near')
    b=one(tic,'stack','clear1')
    assert a['no_nss_solution']=='True'
    f=head(3,'深い減光の直後に現れる見かけの増光',
           'TIC 137200389 は調べた DR4 NSS 表に解がない。正の信号を選んだ時刻の直前に、深い減光が繰り返す。')
    section(f,.812,'3回の測光を、選んだ増光の中心で重ねる','縦軸は標的の等級から換算した光量変化（%）')
    ax=axes(f,.135,.538,.784,.229,'Time from selected pulse (hours)')
    w=float(a['duration_days'])*24
    for i,(left,right) in enumerate([(-1.45,-.65),(-.35,.35),(.65,1.45)]):
        ax.axvspan(w*left,w*right,color=PALE if i==1 else WARM,zorder=-6)
    for j,(v,color) in enumerate(zip(data,[BLUE,SEA,CLAY],strict=True)):
        sector=v['sector']
        pts=[r for r in points if r['tic_id']==tic and r['sector']==sector]
        ax.plot(vector(pts,'relative_time')*w,vector(pts,'delta_ppm')/1.e4,color=color,
                lw=1.1,alpha=.85,label='S'+sector)
    ax.set_xlim(-29,29)
    ax.set_ylim(-9.3,2.2)
    ax.set_xticks(np.arange(-24,25,6))
    ax.legend(frameon=False,ncol=3,fontsize=8,loc='lower right')
    note(f,.473,[
        "水色が増光を測る区間、薄茶色が直前・直後の比較区間。減光は選んだ中心の約 10〜12 時間前にあり、",
        f"直前の比較区間に入る。3回の減光中心は周期 {float(data[0]['empirical_period']):.5f} 日の予測から最大 {max(abs(vector(data,'residual_min'))):.1f} 分のずれ。"])
    section(f,.389,'直前と直後を別々に比較する','中央の区間 − 比較区間')
    val=[('直前と比較',float(a['pc4_left_snr'])),('直後と比較',float(a['pc4_right_snr'])),
         ('減光を避けて両側と比較',float(b['pc4_mean_snr'])),('同じ条件で最強回を除外',float(b['pc4_mean_other']))]
    for j,(role,v) in enumerate(val):
        y=.346-.038*j
        text(f,.066,y,role,9.1,TEXT)
        text(f,.402,y,f'{v:+.2f}',9.7,INK,'right',bold=True,jp=False)
        line(f,y,.46,.921,GRID,1.5)
        line(f,y,min(.492,.492+v/50),max(.492,.492+v/50),SEA if v>=0 else CLAY,7.)
    note(f,.182,[
        f"直後との差は負で、前後が対称な増光は確認できない。下2行は減光を避け、離れた両側まで測れた {b['measured']} 回を使用。",
        "比較区間は光度曲線を見た後に設定した。誤検出率の推定には使えない。"])
    z=[float(one(q,k,'clear1')['pc4_mean_snr']) for q,k in [('319923546','window'),('446929717','stack')]]
    text(f,.066,.094,f"同様に TIC 319923546 と 446929717 で減光を避けた比較の S/N は、それぞれ {z[0]:+.2f} と {z[1]:+.2f}。",8.6,MUTED)
    return f


def run(smoke):
    dest=(OUT/'smoke' if smoke else OUT)/'signed_report'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    def read(name):
        return list(source(CAT/name,pins))
    path=(dest if smoke else CAT)/'eclipse_checks.pdf'
    meta=dict(CreationDate=datetime(2026,12,24,tzinfo=timezone.utc),Title='Selection 6 | Eclipse checks')
    with PdfPages(path,metadata=meta) as pdf:
        for f in (signs(read,pins),pairs(read),wings(read)):
            pdf.savefig(f)
            plt.close(f)
    dump(dest/'checks.json',dict(inputs=pins,summary=dict(pages=3),files={path.name:sha(path)},font=sha(FONT)))
    print('Pages',3,'inputs',len(pins),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
