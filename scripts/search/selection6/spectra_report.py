"""Japanese follow-up of the velocity direction and the photometric scale."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from . import OUT,CAT,sha,dump
from .census import source
from .overview import text,line,plt,INK,SEA,CLAY,BLUE,SLATE,TEXT,MUTED,GRID,FONT
from .signed_report import head,note,section,axes,vector,PALE,WARM

SOURCES=('272090787','382044802','52869343','63082902',
         '232617745','274625582','425703690','382302753',
         '193869596','440909981','408388950','7415956','337181672',
         '332914134','176040805','255546835','47641816')
A='232617745'
B='193869596'
C='382302753'


def rownum(f,x,y,z,h='right',c=INK,size=8.8,b=False):
    text(f,x,y,z,size,c,h,b,False)


class Data:
    def __init__(self,pins,preview):
        def get(label,name):
            area=OUT/'smoke'/label if preview else CAT
            return source(area/(name+'.csv.gz'),pins)
        self.orbits={r['model']:r for r in get('ca_spectra','ca_orbits')}
        self.check={(r['model'],r['subset']):r for r in get('ca_spectra','ca_comparisons')}
        self.grid=defaultdict(list)
        for r in get('ca_spectra','ca_grid'):
            self.grid[r['model']].append(r)
        self.beam={(r['model'],r['fit']):r for r in get('beam_fit','beam_tests')
                   if r['band']=='g' and r['quality']=='strict'}
        self.phot=list(get('gaia_light','gaia_light_tests'))
        self.links=list(get('gaia_light','gaia_light_links'))
        self.ztf=list(source(CAT/'ztf_more_tests.csv.gz',pins))
        assert set(SOURCES)<={r['tic_id'] for r in self.orbits.values()}

    def get(self,tic,mode='central',contains=''):
        o,=[r for r in self.orbits.values() if r['tic_id']==tic and r['mode']==mode and contains in r['origin']]
        key=o['model']
        return key,o,self.check[key,'full']


def survey(data):
    f=head(1,'Gaia の分光で軌道の向きと速度を確かめる',
           '代表的な 17 星　　DR4 の各観測で Ca II 三重線の位置を予想し、全観測を重ねて比較した。',
           'SPECTROSCOPY',4)
    section(f,.813,'OpenOrbit の軌道に沿って重ねた結果','単位は km/s　　横棒は時期を単位とした再標本化の中央 95%')
    y0=.734
    step=.0263
    for x,label in [(.066,'TIC'),(.246,'観測数'),(.344,'予測 K'),(.450,'最良の K'),(.590,'範囲')]:
        text(f,x,.772,label,8.5,MUTED,'left' if x<.1 else 'right')
    text(f,.784,.772,'最良の K / 予測 K',8.5,MUTED,'center')
    a=axes(f,.636,y0-16.5*step,.298,17.*step,'Signed K  /  predicted K',False)
    a.set(xlim=(-3.63,3.63),xticks=[-3,-2,-1,0,1,2,3],yticks=[],ylim=(16.5,-.5))
    for u,c in [(-1,BLUE),(0,GRID),(1,SEA)]:
        a.axvline(u,color=c,lw=1.,ls='-' if u==0 else '--',zorder=-1)
    for j,tic in enumerate(SOURCES):
        key,o,r=data.get(tic,'catalog')
        y=y0-step*j
        v,k,lo,hi=map(float,[o['expected_k'],r['free_k'],o['q025'],o['q975']])
        c=(BLUE if j<4 else CLAY if j in (8,9,10,11) else SEA)
        rownum(f,.066,y,tic,'left',c,size=8.5,b=True)
        rownum(f,.246,y,r['n'])
        rownum(f,.344,y,f'{v:.1f}')
        rownum(f,.450,y,f'{k:+.1f}',c=c,b=True)
        rownum(f,.590,y,f'[{lo:+.0f}, {hi:+.0f}]',size=7.8)
        a.plot([lo/v,hi/v],[j,j],color=c,lw=1.4)
        a.scatter(k/v,j,color=c,s=23,edgecolors='white',lw=.6,zorder=3)
        if j in (3,7,16):
            line(f,y-.013)
    note(f,.230,['予測値は光っている主星の位置が光の重心と一致する場合の速度半振幅。視差には公開補正を適用した。',
                 'この表ではカタログの向きを正とする。負は逆の向き。青の 4 星では予測の絶対値に近い。',
                 '橙の 4 星では予想した大振幅の動きを確認できない。弱い線の位置や別の星からの光にも注意が必要。'])
    section(f,.132,'読み方')
    note(f,.098,['各星で速度の基準値を調整した。線が弱い場合、各観測から個別に視線速度を決めることはできない。',
                 '横棒は時期の選び方への感度を示す。連星の確率や発見の有意度は表さない。'])
    return f


def profile(f,data,k,where,xlim,marks):
    rows=data.grid[k]
    x=vector(rows,'k')
    y=vector(rows,'score')
    h=data.check[k,'full']
    ref=float(h['constant_score'])
    a=axes(f,*where,'Signed velocity amplitude  [km/s]')
    a.set_xlim(*xlim)
    a.plot(x,y-ref,color=INK,lw=1.5,zorder=2)
    a.axvline(0,color=SLATE,lw=.8,ls=':')
    for m,c in marks:
        u,z=float(h[m+'_k']),float(h[m+'_score'])-ref
        a.plot([u,u],[0,z],color=c,lw=.8)
        a.scatter(u,z,s=36,edgecolor='white',lw=.7,color=c,zorder=4)
    a.relim()
    a.set_ylim(min(min(y[(x>xlim[0])&(x<xlim[1])]-ref),-.5)-.35,1.)
    a.set_ylabel('Change in line score',color=MUTED,fontsize=8)
    return a


def split(f,data,key,section_y,width=22.):
    labels=[('full','全観測'),('clean','混入を避ける'),('early','前半'),('late','後半'),
            ('line_0','850.0 nm'),('line_1','854.4 nm'),('line_2','866.5 nm')]
    z=section_y-.046
    step=.0305
    for x,title in [(.066,'組み合わせ'),(.272,'回数'),(.407,'最良の K'),(.583,'正の予測'),(.798,'負の予測')]:
        text(f,x,z,title,8.4,MUTED,'left' if x<.1 else 'center')
    for j,(s,title) in enumerate(labels):
        y=z-step*(j+1)
        r=data.check[key,s]
        k=float(r['free_k'])
        text(f,.066,y,title,8.4,TEXT)
        rownum(f,.272,y,r['n'],'center')
        rownum(f,.407,y,f'{k:+.1f}','center',INK,b=True)
        for i,(test,c) in enumerate([('predicted',SEA),('reversed',CLAY)]):
            x=.583+i*.215
            value=float(r[test+'_score'])-float(r['constant_score'])
            line(f,y,x-.087,x+.087,GRID,2.5)
            xx=x+min(.087,max(-.087,value/width*.087))
            line(f,y,min(x,xx),max(x,xx),c,3.5)
            rownum(f,x+.097,y,f'{value:+.2f}','left',c,7.9)
        if j in (1,3,6):
            line(f,y-.015)


def opposite(data):
    key,o,r=data.get(A)
    assert float(r['free_k'])<0 and all(float(data.check[key,s]['free_k'])<0 for s in ('clean','early','late','line_0','line_1','line_2'))
    assert int(o['predicted_above_reversed'])<int(o['trials'])//20
    f=head(2,'TIC 232617745　増光時に手前を通るのはどちらか',
           f"公開 NSS 軌道あり　　TESS の {float(o['period_days']):.3f} 日の周期と増光時刻を課した中心通過解",
           'FOREGROUND',4)
    section(f,.814,'パルス時に伴星が手前を通る向きを正に取る','速度変化なしとの差　　上ほど Ca II の位置がそろう')
    profile(f,data,key,(.138,.585,.434,.185),(-72.,72.),[('free',BLUE),('predicted',SEA),('reversed',CLAY)])
    for j,(label,field,c) in enumerate([('前景通過の予測','predicted_k',SEA),('反対向きの予測','reversed_k',CLAY),
                                      ('最もよく合う値','free_k',BLUE)]):
        y=.765-j*.046
        text(f,.616,y,label,8.9,TEXT)
        rownum(f,.934,y,f"{float(r[field]):+.1f}",c=c,size=10,b=True)
    text(f,.616,.620,'単位は km/s。再標本化の中央 95% は',8.5,MUTED)
    text(f,.616,.592,f"{float(o['q025']):+.1f} から {float(o['q975']):+.1f} km/s。",9.2,INK)
    section(f,.492,'観測を分けても速度変化は反対向き','棒は速度変化なしからの線のスコアの差')
    split(f,data,key,.492,2.)
    note(f,.185,[f"増光時の前景通過の方がよく合う再標本化は {o['predicted_above_reversed']} / {int(o['trials']):,} 回。条件を変えても逆向きが優勢だった。",
                 '暗い伴星による主星のレンズ増光と解釈するには、分光で見える星の運動と合わない。'])
    text(f,.066,.112,'2026 年 12 月 28 日の追観測の優先度を下げる',10.4,CLAY)
    text(f,.066,.080,'時刻表は測光の周期を延長した場合の目安として残した。増光の原因や連星の構成は未確定。',8.8,TEXT)
    return f



def dark(data):
    key,o,r=data.get(B,contains='periodic')
    f=head(3,'TIC 193869596　大きな速度変化が見えない',
           '公開 NSS 解なし　　G = 15.1　　OpenOrbit の視差には警告あり　　Gaia の各回の視線速度は未算出',
           'DARK COMPANION',4)
    section(f,.812,'TESS 画像で選んだ 33.7067 日の周期','Ca II 三重線　　41 回の観測')
    profile(f,data,key,(.135,.573,.473,.19),(-240.,240.),[('free',BLUE),('predicted',SEA),('reversed',CLAY)])
    for i,(k,c,title) in enumerate([('predicted',SEA,'前景通過の予測'),('reversed',CLAY,'反対向きの予測'),
                                    ('free',BLUE,'最もよく合う値')]):
        y=.754-i*.065
        text(f,.660,y,title,8.7,TEXT)
        rownum(f,.660,y-.031,f"{float(r[k+'_k']):+.1f} km/s",'left',c,10,True)
    text(f,.660,.551,'符号は 2 ページと同じ。',8.5,MUTED)
    section(f,.487,'速度変化がもたらす G バンドの明るさの変化','接近時に明るくなる効果を見積もった')
    for x,title in [(.066,'軌道'),(.432,'予測 K'),(.622,'黒体の目安'),(.825,'観測から得た係数')]:
        text(f,x,.448,title,8.5,MUTED,'left' if x<.1 else 'center')
    for j,(model,title) in enumerate([(key,'33.7067 日'),(data.get(B,contains='coherent')[0],'33.7507 日'),
                                     (data.get(B,'catalog')[0],'OpenOrbit の向き')]):
        y=.408-.046*j
        b=data.beam[model,'tide']
        text(f,.066,y,title,9,TEXT)
        rownum(f,.432,y,f"{float(b['expected_k']):.1f} km/s",'center')
        rownum(f,.622,y,f"{float(b['expected_ppm']):,.0f} ppm",'center',SEA)
        rownum(f,.825,y,f"{float(b['ppm']):+,.0f} ± {float(b['error_ppm']):,.0f} ppm",'center',INK,9,True)
        line(f,y-.023)
    note(f,.266,['上合と下合の近くを外した。軌道運動に伴う明るさの変化と潮汐変動の係数を同時に推定した。',
                 '黒体の目安は主星だけが光る仮定。実際のスペクトルと他の星からの混入で変わる。'])
    section(f,.190,'増光の予測時刻と重なる別の観測')
    z,=[v for v in data.ztf if v['clock']==o['origin']]
    k,=[v['clock'] for v in data.links if v['key']==o['origin'] and v['origin']=='direct_clocks.csv']
    g,=[v for v in data.phot if v['clock']==k and v['mask']=='use' and v['band']=='g']
    note(f,.149,[f"33.7067 日の予測窓で、Gaia G は {g['inside']} 点で {float(g['ppm']):+,.0f} ± {float(g['error_ppm']):,.0f} ppm。",
                 f"ZTF は比較星補正後の {z['peers_n']} 点で {float(z['peers_scaled_ppm']):+,.0f} ± {float(z['peers_scaled_error']):,.0f} ppm。周期を過去へ延ばすと時刻誤差も増える。",
                 '分光と測光を合わせても、大質量の暗い伴星が増光を起こしたとする裏付けは得られなかった。'])
    return f


def half(data):
    key,o,r=data.get(C)
    f=head(4,'TIC 382302753　分光は結論を出すには弱い',
           '公開 NSS 解なし　　TESS の 181.042 日を固定　　半年に近く、Gaia 走査則の影響に注意',
           'HALF-YEAR PERIOD',4)
    section(f,.814,'伴星の前景通過を仮定した速度変化','38 回のスペクトルを重ねた検査　　公表された有効速度は 6 回')
    profile(f,data,key,(.131,.578,.447,.188),(-72.,72.),[('free',BLUE),('predicted',SEA),('reversed',CLAY)])
    text(f,.628,.756,'予測 K と最適値',9.3,INK)
    rownum(f,.628,.718,f"{float(r['predicted_k']):+.1f}   /   {float(r['free_k']):+.1f} km/s",'left',SEA,10.6,True)
    text(f,.628,.664,'再標本化の中央 95%',9.1,TEXT)
    rownum(f,.628,.625,f"{float(o['q025']):+.1f}   to   {float(o['q975']):+.1f} km/s",'left',INK,10.4,True)
    text(f,.628,.584,'符号を一つに決められない。',8.5,MUTED)
    section(f,.491,'時期と測光の補正を変えてみる','数値は固定した軌道についての比較')
    splits=[data.check[key,q] for q in ('early','late')]
    note(f,.452,[f"前半 {splits[0]['n']} 回のスペクトルでは最適値が {float(splits[0]['free_k']):+.1f} km/s、後半 {splits[1]['n']} 回では {float(splits[1]['free_k']):+.1f} km/s。",
                 '次に速度変化に対応する Gaia G の変光を比べた。予測される通過時刻内には G の測定点がない。'])
    for x,label,align in [(.066,'G の変光モデル','left'),(.534,'観測数','right'),(.708,'黒体の目安','right'),(.934,'観測から得た係数','right')]:
        text(f,x,.378,label,8.3,MUTED,align)
    for i,(k,name) in enumerate([('tide','速度変化と潮汐'),('angle','走査角に依存する項も追加'),
                                ('annual','年周・半年周期と長期傾向も追加')]):
        b=data.beam[key,k]
        y=.339-i*.038
        text(f,.066,y,name,8.9,TEXT)
        rownum(f,.534,y,b['n'])
        rownum(f,.708,y,f"{float(b['expected_ppm']):,.0f} ppm",c=SEA)
        rownum(f,.934,y,f"{float(b['ppm']):+,.0f} ± {float(b['error_ppm']):,.0f} ppm",b=True)
        line(f,y-.019)
    note(f,.211,['年周変動を含めると測定誤差が大きくなる。G の変光だけで暗い伴星や自己レンズ増光を主張できない。'])
    section(f,.153,'この検査の限界')
    note(f,.119,['線のスコアは同じ速度曲線に沿って吸収が重なる度合い。1 観測ごとに連続光の傾きを調整した。',
                 '軌道と分光は同じ Gaia の観測を一部共有する。分光検査は TESS の増光の独立な再検出にはならない。'])
    return f


def run(smoke,preview):
    assert smoke or not preview
    root=OUT/('smoke/spectra_report' if smoke else 'spectra_report')
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    data=Data(pins,preview)
    path=(root if smoke else CAT)/'gaia_spectra.pdf'
    meta=dict(CreationDate=datetime(2026,12,24,tzinfo=timezone.utc),Title='Selection 6 | RVS and velocity checks')
    with PdfPages(path,metadata=meta) as pdf:
        for func in (survey,opposite,dark,half):
            fig=func(data)
            pdf.savefig(fig)
            plt.close(fig)
    dump(root/'checks.json',dict(summary=dict(stars=17,pages=4),inputs=pins,files={path.name:sha(path)},font=sha(FONT)))
    print('Pages',4,'stars',17,'inputs',len(pins),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
