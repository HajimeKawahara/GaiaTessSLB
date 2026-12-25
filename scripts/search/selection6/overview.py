"""Two-page Japanese summary of the source, coverage and visit denominators."""
from datetime import datetime, timezone
import argparse
import csv
import gzip
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from . import CAT,OUT,load,dump,sha

FONT=Path('/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf')
INK='#142d46'
TEXT='#25465d'
MUTED='#466176'
GRID='#dbe4e9'
CLAY='#a74924'
SEA='#007465'
SLATE='#597792'
BLUE='#1761ac'
SIGNS=[SLATE,SEA,CLAY]
HOLD='1419782601691058304_periodic'
NAMES={'272090787':'SLB5','382044802':'SLB6','52869343':'Selection 5 暫定候補',
       '63082902':'Selection 5 暫定候補','274625582':'追加検証が必要'}
mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans',
            'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
            'axes.spines.bottom':False,'xtick.color':MUTED,'ytick.color':MUTED,
            'xtick.labelsize':8,'ytick.labelsize':8,'xtick.major.size':0,'ytick.major.size':0})


def rows(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',newline='') as f:
        yield from csv.DictReader(f)


def text(fig,x,y,s,size=9,color=INK,ha='left',bold=False,jp=True):
    kwargs={'fontproperties':FontProperties(fname=str(FONT))} if jp else {}
    fig.text(x,y,s,ha=ha,va='center',color=color,fontsize=size,
             weight='bold' if bold else 'normal',**kwargs)


def line(fig,y,left=.067,right=.934,color=GRID,lw=.8):
    fig.add_artist(Line2D([left,right],[y,y],lw=lw,color=color,transform=fig.transFigure))


def page(num,title,desc,smoke):
    f=plt.figure(figsize=(8.27,11.69),facecolor='white')
    text(f,.067,.954,'SELECTION  6     /     GAIA DR4   +   TESS',9,SEA,bold=True,jp=False)
    text(f,.934,.954,'OpenOrbit  v2.4      •      0%d / 02'%num,9,MUTED,'right',jp=False)
    line(f,.936,color=INK,lw=1.)
    text(f,.067,.894,title,21)
    text(f,.067,.855,desc,10,TEXT)
    line(f,.055)
    text(f,.067,.034,'El-Badry et al. (2026)  /  Gaia, DPAC, TESS, MAST',8,MUTED,jp=False)
    text(f,.934,.034,'試験用部分標本' if smoke else 'GaiaTessSLB    探査開始 2026-12-23 UTC',8,CLAY if smoke else MUTED,'right')
    return f


def population(coverage,summary,efficiency,smoke):
    groups=summary['groups']
    count=groups['full']
    new=groups['new']
    absent=groups['no_nss_solution']
    desc=(f"全 4,141,690 軌道から選んだ {count['targets']:,} 天体のうち、"
          f"{count['searched_sources']:,} 天体で光度曲線を解析。")
    f=page(1,'OpenOrbit で広げた自己重力レンズ連星探査',desc,smoke)
    box=[(.067,new['targets'],'Selection 6 で新たに選んだ星'),
         (.365,absent['targets'],'DR4 の NSS 解がない星'),
         (.681,count['searched'],'解析した天体とセクターの組')]
    for i,(x,v,lbl) in enumerate(box):
        text(f,x,.798,f'{v:,}',21,(SEA,CLAY,INK)[i],bold=True,jp=False)
        text(f,x,.767,lbl,9,MUTED)
    line(f,.74)
    text(f,.067,.709,'軌道周期と既存探査との重なり',12)
    for x,s,col in zip([.067,.327,.648],['Selection 1〜5 と重複','新規、NSS 解あり','新規、NSS 解なし'],SIGNS):
        line(f,.676,x,x+.020,col,6.)
        text(f,x+.031,.676,s,8.8,TEXT)
    bins=[0.,10.,50.,100.,250.,500.,1000.,np.inf]
    labels=['< 10','10 – 50','50 – 100','100 – 250','250 – 500','500 – 1,000','≥ 1,000']
    values=np.zeros((3,len(labels)),int)
    for r in coverage:
        i=0 if r['prior']!='0' else 1+(r['no_nss_solution']=='True')
        b=np.searchsorted(bins,float(r['period_days']),side='right')-1
        values[i,b]+=1
    assert values.sum()==count['targets'] and values[1:].sum()==new['targets']
    assert values[2].sum()==absent['targets']
    ax=f.add_axes([.204,.455,.706,.201])
    left=np.zeros(len(labels))
    y=np.arange(len(labels))[::-1]
    for data,color in zip(values,SIGNS):
        ax.barh(y,data,left=left,height=.61,color=color)
        left+=data
    for j,n in enumerate(values.sum(axis=0)):
        ax.annotate(f'{n:,}',(n,y[j]),xytext=(5,0),textcoords='offset points',color=INK,va='center',fontsize=8.8)
    ax.set_yticks(y,labels=labels)
    ax.set_xlim(0,left.max()*1.16)
    ax.set_xticks([])
    ax.set_ylim(-.55,len(labels)-.45)
    text(f,.194,.442,'周期（日）',8,MUTED,'right')
    text(f,.922,.442,'天体数',8,MUTED,'right')
    text(f,.067,.411,f"新規対象の {new['searched_sources']:,} 天体で光度曲線を取得。この中で NSS 解のない星は {absent['searched_sources']:,} 天体。",9.5)
    text(f,.067,.388,'NSS 解の有無は DR4 の主表・補足表で照合。天体は Gaia の識別番号ごとに 1 回だけ数えた。',8.7,MUTED)
    line(f,.36)
    text(f,.067,.328,'測光データに人工パルスを加えたときの回収率',12)
    tests={}
    for j,kind in enumerate(('periodic','isolated')):
        x=.067+.467*j
        result=next(r for r in efficiency if r['method']==kind)
        n=result['tested']
        assert n>0
        title=['周期 50 日未満の反復増光','周期 50 日以上の単発増光'][j]
        text(f,x,.292,title,9.6,INK)
        text(f,x,.269,f'{n:,} 天体で試験',8.4,MUTED)
        amps=([300,1000,3000],[1000,3000,5000])[j]
        tests[kind]=[n]
        for k,a in enumerate(amps):
            value=result[f'recovered_{a}']
            tests[kind].append(value)
            y=.237-.037*k
            text(f,x,y,f'{a:,} ppm',8.3,MUTED,jp=False)
            x0=x+.095
            line(f,y,x0,x0+.199,GRID,6.)
            if value:
                line(f,y,x0,x0+.199*value/n,SEA if j==0 else BLUE,6.)
            text(f,x+.39,y,f'{100*value/n:.1f}%',9,INK,'right',True,False)
    text(f,.067,.120,'注入前から同じ時刻に信号が出た試行と、時刻の観測が足りない試行は分母から除いた。',8.7,MUTED)
    text(f,.067,.097,'回収は探索のしきい値を超え、時刻が合った段階まで。実際の連星の見つかる割合は推定していない。',8.7,MUTED)
    return f,dict(period_bins_days=bins[:-1],bins=values.tolist(),trials=tests)

def recurrence(path,smoke):
    keys={r['tic_id']:r for r in rows(path/'controls.csv')}
    assert set(keys)==set(list(NAMES)[:4])
    keys['274625582']=next(r for r in rows(path/'repeated.csv') if r['event_id']==HOLD)
    wanted={r['event_id'] for r in keys.values()}
    stats={r['event_id']:r for r in rows(path/'opposition.csv')
           if r['event_id'] in wanted and r['width']=='detected'}
    visits={k:[] for k in wanted}
    for v in rows(path/'visits.csv.gz'):
        if v['event_id'] in wanted and v['width']=='detected':
            visits[v['event_id']].append(v)
    f=page(2,'再検出した 4 系と、保留した反復増光の例',
           '検出時の幅で各回の増光を測定。点と縦線は個々の推定値と形式誤差、色付きの横線は加重平均。',smoke)
    text(f,.067,.817,'対象と探索周期',9,MUTED)
    text(f,.399,.817,'観測順の増光量（ppm）',9,MUTED)
    text(f,.934,.817,'加重平均（ppm）',9,MUTED,'right')
    results=[]
    for i,(tic,name) in enumerate(NAMES.items()):
        r=keys[tic]
        key=r['event_id']
        o=stats[key]
        values=sorted(visits[key],key=lambda x:float(x['center_btjd']))
        assert all(v['series']=='raw' for v in values)
        active=np.array([v['omitted_asteroid']=='False' for v in values])
        assert (~active).sum()==int(tic=='63082902')
        height=np.array([float(v['amplitude_ppm']) for v in values])
        dy=np.array([float(v['error_ppm']) for v in values])
        avg=np.average(height[active],weights=dy[active]**-2)
        err=np.sum(dy[active]**-2)**-.5
        assert np.allclose([avg,err],[float(o['ppm']),float(o['err'])])
        positive=int(sum(height[active]>0))
        count=int(sum(active))
        assert positive==int(o['positive']) and count==int(o['cycles'])
        results.append(dict(event_id=key,visits=count,positive=positive,ppm=avg,err=err))
        y=.743-i*.12
        col=SEA if i<2 else BLUE if i<4 else CLAY
        line(f,y+.056)
        text(f,.067,y+.024,'TIC '+tic,11,INK,bold=True,jp=False)
        text(f,.067,y-.002,name,9.4,col)
        text(f,.067,y-.026,f"{float(r['period_days']):.5f} 日",9,MUTED)
        text(f,.934,y+.013,f'{avg:,.0f} ± {err:,.0f}',11,col,'right',True,False)
        text(f,.934,y-.016,f'{count} 回中 {positive} 回が正',8.7,TEXT,'right')
        ax=f.add_axes([.397,y-.042,.321,.084])
        ax.axhline(0.,color=GRID,linewidth=1.)
        ax.axhline(avg,linewidth=1.,color=col)
        x=np.arange(len(height))[active]
        ax.errorbar(x,height[active],dy[active],fmt='o',mec='white',mew=.38,
                    ms=4.5 if len(x)<15 else 3.4,elinewidth=.85,color=col,alpha=.95)
        if not active.all():
            ax.scatter(np.arange(len(height))[~active],height[~active],s=26,
                       color=MUTED,marker='x',lw=1.2)
        ax.set_xlim(-.65,len(height)-.35)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3,steps=[1,2,5,10]))
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
        ax.tick_params(axis='y',labelsize=7.5,pad=3)
        ax.margins(y=.15)
    line(f,.201)
    text(f,.067,.175,'TIC 63082902 の × は小惑星（71543）と重なった 1 回。この点だけを平均と回数から外した。',8.8,TEXT)
    text(f,.067,.148,'TIC 274625582 は Gaia 単独の推定時刻で同じ増光が見えない。位相をずらした対照でも同程度の',8.8,TEXT)
    text(f,.067,.127,'信号が得られるため、保留とした。複数の測光処理は同じ露光を共有している。',8.8,TEXT)
    text(f,.067,.092,'探索で得た周期と局所測光値を表示。確定した軌道や物理モデルに基づく振幅は別途評価が必要。',8.6,MUTED)
    return f,results


def run(smoke):
    folder=OUT/'smoke/catalog' if smoke else CAT
    out=folder/'overview.pdf'
    summary=load(folder/'summary.json')
    assert summary['preliminary']==smoke
    efficiency=load(OUT/'smoke/injections/summary.json') if smoke else summary['injections']
    first,a=population(rows(folder/'coverage.csv'),summary,efficiency['breakdown'],smoke)
    second,b=recurrence(folder,smoke)
    meta=dict(Title='Selection 6  |  OpenOrbit × TESS',Creator='GaiaTessSLB',
              CreationDate=datetime(2026,12,23,tzinfo=timezone.utc))
    with PdfPages(out,metadata=meta) as pdf:
        for fig in (first,second):
            pdf.savefig(fig)
            plt.close(fig)
    files=['controls.csv','coverage.csv','opposition.csv','visits.csv.gz','repeated.csv','summary.json']
    pins={k:sha(folder/k) for k in files}
    dump((folder if smoke else OUT)/'overview.json',dict(preliminary=smoke,pages=2,
         pdf=sha(out),font=sha(FONT),population=a,visits=b,inputs=pins))
    print(out,a,b)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
