"""Illustrate the consequence of excluding adjacent dimmings."""
import argparse
from datetime import datetime,timezone

import numpy as np
from . import CAT,OUT,load,dump,sha
from .roster import index
from .overview import FONT,page,plt,PdfPages,text,line,SEA,CLAY,MUTED,INK,TEXT,SLATE,GRID

READ = ['182273653','349091983','153838604','341688154','65659135']
REF = ['272090787','382044802','52869343','63082902']


def strip(ax):
    ax.axvspan(-.5,.5,color='#d9f0e9',lw=0.)
    ax.axhline(0.,color='#9eafb9',lw=.65)
    ax.set_xticks([-2,-1,0,1,2])
    ax.set_xlim(-2.02,2.02)
    ax.grid(axis='y',color=GRID,linewidth=.4)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7.2)


def examples(data,panels,smoke):
    f = page(1,'減光のすぐ隣に現れた増光','左は探査時の光度。右は同じ画像で、減光を含めた場合と除いた場合の局所測光を比べた。',smoke)
    text(f,.104,.811,'探査時の相対光度  ［千分率］',9,MUTED)
    text(f,.572,.811,'画像からの再測光  ［千分率］',9,MUTED)
    j = 0
    for tic in READ[:2]:
        row = data[tic]
        blocks = sorted(panels[row['event_id']],key=lambda r:r['sector'])
        assert len(blocks)==2
        for item in blocks:
            y = .666-.151*j
            label = 'TIC '+tic+'    /    S'+str(item['sector'])
            text(f,.071,y+.115,label,8.6,INK,bold=True,jp=False)
            q = item['dip']
            assert q['masked']
            text(f,.523,y+.115,'減光の深さ  %.2f%%'%(q['depth']*.0001),8.1,CLAY,'right')
            text(f,.922,y+.115,'除外後の増光振幅   %+.0f ppm'%item['pc4'],8.2,SEA,'right')
            a = f.add_axes([.109,y,.371,.093])
            strip(a)
            x = np.array(item['days'])/item['width']
            z = np.array(item['survey'])/1000.
            k = np.array(item['keep'],bool)
            a.plot(x,z,color=SLATE,lw=.68)
            a.scatter(x[k],z[k],s=5,color=INK,lw=0,zorder=3)
            a.scatter(x[~k],z[~k],s=8,color=CLAY,lw=0,zorder=4)
            b = f.add_axes([.562,y,.371,.093])
            strip(b)
            x0,z0,_ = np.array(item['original']).T
            x1,z1,_ = np.array(item['curve']).T
            b.plot(x0/item['width'],z0/1000.,lw=.9,color=CLAY,alpha=.85)
            x1 /= item['width']
            for u in np.split(np.arange(len(x1)),np.flatnonzero(np.diff(x1)>.25)+1):
                b.plot(x1[u],z1[u]/1000.,'.-',lw=.88,color=SEA,ms=2.8)
            if j<3:
                for ax in (a,b):
                    ax.set_xticklabels([])
            j+=1
    text(f,.52,.175,'探索時の増光中心からの時間差  ［探索に使った幅を 1 とする］',8.7,TEXT,'center')
    line(f,.155)
    text(f,.067,.132,'左の茶色い点は基準光度の推定から除いたデータ。緑の帯が検査対象で、その内側の点はすべて残した。',8.55,TEXT)
    text(f,.067,.108,'右の茶線は除外前、緑線は除外後。近傍画素から得た4主成分と2次式で変動を補正した。',8.55,TEXT)
    text(f,.067,.084,'S88 と S109 では減光が増光の前後に分かれる。各回で減光位置を探すことで、位相のずれにも対応した。',8.55,MUTED)
    return f


def changes(data,report,smoke):
    f = page(2,'同じ観測を使った増光の再検査','前ページの2天体を含む5天体と既知の対照4天体。各行で増光時刻と幅を固定した。',smoke)
    text(f,.067,.795,'TIC',9,INK,jp=False,bold=True)
    text(f,.277,.795,'減光除外 / 有効',8.4,MUTED,'center')
    text(f,.424,.795,'除外前',8.8,CLAY,'right')
    text(f,.517,.795,'除外後',8.8,SEA,'right')
    text(f,.752,.795,'画像測光の合計 S/N',8.8,MUTED,'center')
    line(f,.777)
    for i,tic in enumerate(READ+REF):
        y = .744-i*.053-(.045 if i>=5 else 0.)
        r = data[tic]
        a,b = float(r['same_original_snr']),float(r['pc4_snr'])
        text(f,.067,y,tic,9,INK,jp=False,bold=True)
        text(f,.277,y,r['masked_measured']+' / '+r['pc4_cycles'],9,TEXT,'center',jp=False)
        text(f,.424,y,f'{a:.2f}',9.5,CLAY,'right',jp=False)
        text(f,.517,y,f'{b:.2f}',9.5,SEA,'right',jp=False,bold=True)
        ax = f.add_axes([.551,y-.016,.382,.033])
        ax.set_ylim(-1,1)
        ax.set_xlim(-2,20)
        for x in [0,5,10,15,20]:
            ax.axvline(x,color=MUTED if not x else GRID,lw=.74)
        ax.plot([a,b],[0,0],color=SLATE,lw=1.45)
        ax.plot(a,0,marker='o',ms=7,mfc='white',mec=CLAY,mew=1.35)
        ax.plot(b,0,marker='o',ms=4.9,mfc=SEA,mec='white',mew=.5)
        ax.set_yticks([])
        ax.set_xticks([0,5,10,15,20] if i==8 else [])
        if i==4:
            line(f,y-.036)
            text(f,.067,y-.058,'既知の4天体   /   SLB5、SLB6、Selection 5 の暫定候補2天体の順',8.8,SEA)
    line(f,.222)
    total = report['summary']
    text(f,.067,.192,'再測光した5天体では、近くの減光を外すと増光の S/N はいずれも 1.7 以下になった。',10.2,INK)
    text(f,.067,.158,'反復信号 {:,} 件を検査。観測の延べ {:,} 回のうち、{:,} 回で減光の除外基準を満たした。'.format(
        total['events'],total['visits'],total['masked']),8.7,TEXT)
    text(f,.067,.133,'比率の分子は減光を外して再測定できた回数。分母は画像測光に使えた回数で、前後の合計には同じ回を使った。',8.5,TEXT)
    text(f,.067,.110,'TIC 63082902 で小惑星が重なった回はあらかじめ除外。S/N はずらした時刻での散らばりから算出した。',8.5,TEXT)
    text(f,.067,.085,'周期と観測を選んだ後の検査であり、独立な検出有意度や標本全体の偽陽性率には換算できない。',8.5,MUTED)
    return f


def run(smoke):
    place = OUT/'smoke/dip_masks' if smoke else OUT/'dip_masks'
    table = place if smoke else CAT
    report = load(place/'checks.json')
    for f in [place/'profiles.json',table/'dip_masks.csv',table/'masked_visits.csv.gz']:
        assert report['files'][f.name]==sha(f)
    panels = load(place/'profiles.json')
    tests = index(table/'dip_masks.csv','event_id')
    controls = index(CAT/'controls.csv','tic_id')
    selected = [r for r in tests.values() if r['tic_id'] in READ]
    assert len(selected)==len(READ)
    data = {r['tic_id']:r for r in selected}
    data.update({tic:tests[controls[tic]['event_id']] for tic in REF})
    assert max(abs(float(data[k]['pc4_snr'])) for k in READ)<1.7
    assert min(float(data[k]['pc4_snr']) for k in REF)>5.
    file = table/'dip_masks.pdf'
    meta = dict(CreationDate=datetime(2026,12,23,tzinfo=timezone.utc),Title='Selection 6  |  Adjacent dimmings')
    with PdfPages(file,metadata=meta) as pdf:
        for fig in (examples(data,panels,smoke),changes(data,report,smoke)):
            pdf.savefig(fig)
            plt.close(fig)
    dump(place/'illustrations.json',dict(examples=[q['event_id'] for q in data.values()],pdf=sha(file),
             font=sha(FONT),report=sha(place/'checks.json'),pages=2))
    print(file)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
