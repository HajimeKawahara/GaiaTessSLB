"""Plot the predictive comparison for TIC 47641816 using the recorded fits."""
import argparse
from datetime import datetime,timezone

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from . import CAT,OUT,dump,sha
from .census import source
from .overview import text,line,plt,INK,SEA,CLAY,BLUE,SLATE,TEXT,MUTED,GRID,FONT
from .signed_report import head,note,section,axes,vector,PALE,WARM


def traces(rows):
    t=vector(rows,'dt')
    col=vector(rows,'scene_ppm')/1000.
    h=vector(rows,'tide')/1000.
    residual=vector(rows,'residual_ppm')
    np.testing.assert_allclose(residual,vector(rows,'projected_ppm')-vector(rows,'projected_tide'))
    np.testing.assert_allclose(residual,(col-h)*1000)
    assert np.all(np.diff(t)>0)
    return t,col,h


def figure(read):
    orbits=read('tidal_orbits.csv')
    central,=[o for o in orbits if o['orbit']=='joint' and o['i_deg']=='90.0']
    sb1,=[o for o in orbits if o['orbit']=='sb1' and o['i_deg']!='90.0']
    models={(q['model'],int(q['pc']),float(q['half_days'])):q for q in read('tidal_summary.csv')
            if q['set']=='by_sector'}
    points=read('tidal_profiles.csv.gz')
    table=[r for r in read('tidal_visits.csv') if r['holdout']!='-1' and r['pc']=='4' and r['half_days']=='4.0']
    visits=sorted([r for r in table if r['model']=='joint_time'],key=lambda r:float(r['center_btjd']))
    assert len(visits)==5 and len({r['sector'] for r in visits})==4
    assert all(float(v['additional_ppm'])==0. for v in table if v['model']=='joint_time_both')
    n=0
    q=models['joint_time',4,4.]
    delays=vector(visits,'joint_from_conj')
    f=head(1,'TIC 47641816　増光と近星点の関係',
           f"Gaia DR4 SB1　周期 {float(sb1['period_days']):.5f} 日　離心率 {float(sb1['e']):.3f}　　　TESS　4 セクターで 5 回の増光",
           'TIDAL VARIATION',1)
    section(f,.815,'時刻をそろえた TESS 測光','薄い点は30分値　　濃い点は3時間の中央値　　緑は潮汐モデル')
    for j,v in enumerate(visits):
        obs=[r for r in points if r['cycle']==v['cycle']]
        assert len(obs)==int(v['bins']) and all(r['sector']==v['sector'] for r in obs)
        t,y,h=traces(obs)
        y0=.714-.082*j
        a=axes(f,.212,y0,.703,.069,'' if j<4 else 'Time from selected pulse  [days]')
        a.set(xlim=(-4,4),ylim=(-5.5,4.5),yticks=[-4,0,4])
        a.axvspan(-.5*float(v['duration_days']),.5*float(v['duration_days']),color=PALE)
        a.axvline(-float(v['joint_from_conj']),color=CLAY,lw=1.15,ls=(0,(2,2)))
        a.scatter(t,y,s=3,color=SLATE,alpha=.3,lw=0)
        k=np.rint(t*8)
        blocks=[k==i for i in np.unique(k) if np.count_nonzero(k==i)>=3]
        a.scatter([np.mean(t[g]) for g in blocks],[np.median(y[g]) for g in blocks],
                  s=7,color=INK,lw=0,zorder=3)
        for g in np.split(np.arange(len(t)),1+np.where(np.diff(t)>.05)[0]):
            a.plot(t[g],h[g],color=SEA,lw=1.65,zorder=4)
        outside=(y<-5.5)|(y>4.5)
        n+=outside.sum()
        if np.any(outside):
            assert np.all(y[outside]<-5.5)
            a.scatter(t[outside],t[outside]*0-5.,color=CLAY,s=15,marker='v',clip_on=False)
        if j<4:
            a.set_xticklabels([])
        text(f,.066,y0+.048,'S'+v['sector'],9.6,INK,bold=True,jp=False)
        text(f,.066,y0+.024,f"{float(v['center_btjd']):.3f}",8,MUTED,jp=False)
    assert n>0
    note(f,.327,[
        f"左はセクターと中心 BTJD。縦軸は千 ppm、下向きの三角は範囲外の {n} 点。帯は探索で選んだパルス幅。",
        f"破線は Gaia の位置天文と視線速度から予測した伴星の下合。増光中心はその {delays.min():.2f}〜{delays.max():.2f} 日後にある。",
        "他のセクターで潮汐の振幅と時刻補正を決め、各区間の二次式と画像の主成分 4 個を差し引いて表示。"])
    section(f,.231,'1 セクターずつ外した予測の比較','重み付き残差平方和の減少率　／　±4日')
    for j,(k,label) in enumerate([('periodic','単独パルス'),('joint','潮汐（同時解）'),
                                  ('joint_time','潮汐＋時刻補正'),('joint_time_both','上記＋正のパルス')]):
        r=models[k,4,4.]
        rate=float(r['fraction'])
        y=.196-.022*j
        text(f,.066,y,label,8.5,TEXT)
        line(f,y,.305,.745,GRID,6.)
        line(f,y,.305,.305+.8*rate,SEA if j else BLUE,6.)
        text(f,.837,y,f'{rate*100:.1f}%',8.7,INK,'right',bold=True,jp=False)
        text(f,.934,y,r['improved']+' / 5',8.1,MUTED,'right',jp=False)
    text(f,.066,.095,f"潮汐の時刻補正は中央値 {float(q['shift_median']):+.2f} 日。右端は残差が減った回数。白色矮星の中心通過なら推定 {float(central['crossing_wd_peak_ppm']):.0f} ppm。",8.6,TEXT)
    text(f,.066,.071,'探索時刻を共有する形状検査。伴星の分類は未確定。   K95+   DOI  10.3847/1538-4357/ae0e63  (1)',8,MUTED)
    return f


def run(smoke):
    dest=(OUT/'smoke' if smoke else OUT)/'tidal_report'
    dest.mkdir(exist_ok=True,parents=True)
    pins={}
    path=(dest if smoke else CAT)/'tic47641816.pdf'
    meta=dict(CreationDate=datetime(2026,12,24,tzinfo=timezone.utc),Title='Selection 6 | TIC 47641816')
    with PdfPages(path,metadata=meta) as pdf:
        fig=figure(lambda name:list(source(CAT/name,pins)))
        pdf.savefig(fig)
        plt.close(fig)
    dump(dest/'checks.json',dict(inputs=pins,summary=dict(pages=1),files={path.name:sha(path)},font=sha(FONT)))
    print('Pages',1,'inputs',len(pins),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
