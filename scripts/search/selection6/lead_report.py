"""Ten-page Japanese follow-up of the TIC 274625582 timing alternatives."""
import argparse
from datetime import datetime,timezone
from functools import lru_cache
from unittest.mock import patch

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from . import CAT,OUT,sha,dump,rv,lead_profile
from .census import source
from .epoch_checks import pin
from .lead_map import TIC,SID
from .signed_report import (head,section,note,axes,vector,text,line,plt,INK,SEA,BLUE,CLAY,
                            SLATE,TEXT,MUTED,GRID,PALE,WARM,FONT)

PAGES=10
DENSE='valid.dense.chord'
FREE='valid.free.free_i'
TEAL='#499586'
SEASONS=(SEA,BLUE,CLAY)


def frame(n,title,detail):
    return head(n,title,detail,'TIC 274625582',PAGES)


def band(f,y,h=.028,color=PALE):
    f.add_artist(Rectangle((.06,y-h/2.),.88,h,facecolor=color,edgecolor='none',
                           transform=f.transFigure,zorder=-5))


def select(data,**terms):
    return [r for r in data if all(r[k]==str(v) for k,v in terms.items())]


def one(data,**terms):
    chosen=select(data,**terms)
    assert len(chosen)==1,(terms,len(chosen))
    return chosen[0]


def n(q,k):
    return float(q[k])


def fmt(q,first='ppm',second='error'):
    return f"{n(q,first):+.0f} ± {n(q,second):.0f}"


def row(f,y,values,xs,body=True,size=8.7,highlight=False):
    if highlight:
        band(f,y)
    for i,(x,v) in enumerate(zip(xs,values,strict=True)):
        text(f,x,y,v,size if body else size-.3,(SEA if highlight else INK) if body else MUTED,
             'right' if i else 'left',jp=not body or any(ord(c)>256 for c in v))


def foot(f,y,words,detail):
    band(f,y-.017,.061,WARM)
    text(f,.078,y,words,9.2,CLAY)
    text(f,.078,y-.033,detail,8.7,TEXT)


def orbit(read,name=DENSE):
    return one(read('lead_dynamics','lead_orbits.csv'),model_id=name)


def profile(read,clock):
    rows=read('lead_profile','lead_profile_bins.csv.gz')
    return sorted(select(rows,clock=clock,subset='all'),key=lambda r:int(r['hour']))


def plot_profile(f,read,clock,y,label,col):
    samples=profile(read,clock)
    x,v,e,a=[vector(samples,key) for key in ('hour','ppm','error','expected')]
    assert len(x)==31 and all(r['valid']=='True' for r in samples)
    section(f,y+.197,label,'各点は 1 時間平均 ± 1σ　　点線は白色矮星モデル')
    ax=axes(f,.147,y,.777,.165,'Hours from predicted center')
    ax.axvspan(-3.44,3.44,color=PALE,zorder=-4)
    ax.errorbar(x,v,yerr=e,fmt='o',ms=3.9,elinewidth=.95,capsize=1.6,color=col,zorder=4)
    ax.step(x,a,where='mid',color=INK,lw=1.35,ls='--',zorder=5)
    ax.set_xlim(-15.7,15.7)
    ax.set_xticks(np.arange(-15,16,3))
    ax.set_ylabel('Flux change (ppm)',fontsize=8.2,color=MUTED)
    ax.set_ylim(-510,585)
    assert min(v-e)>-510 and max(v+e)<585,(min(v-e),max(v+e))


def shapes(read,pins):
    m=orbit(read)
    assert m['measured']==m['positive']=='12'
    q=one(read('lead_dynamics','lead_orbit_held.csv'),velocity='valid',prescription='chord')
    g=one(read('lead_profile','lead_profile_summary.csv.gz'),clock='held',subset='all')
    s=one(read('census','census.csv.gz'),source_id=SID)
    assert s['new_source']=='True' and s['no_nss_solution']=='False'
    f=frame(1,'TIC 274625582　約 41 日ごとに浅い増光',
            'Gaia DR4 '+SID+'　　G = %.2f　　旧リスト外・公開 NSS 軌道あり'%n(s,'g_mag'))
    for x,value,title in [(.066,f"{n(m,'period_days'):.6f} d",'TESS から選んだ周期'),
                          (.36,fmt(m)+' ppm','12 回を合わせたピーク'),
                          (.67,fmt(q)+' ppm','他のシーズンから予測')]:
        text(f,x,.807,value,15.1,SEA,bold=True,jp=False)
        text(f,x,.774,title,8.8,TEXT)
    line(f,.747)
    plot_profile(f,read,'dense',.511,'12 回すべてを使って時刻を選ぶ',SEA)
    plot_profile(f,read,'held',.245,'各シーズンの時刻を残りの 2 シーズンで選ぶ',BLUE)
    note(f,.179,[
        '数値は有限光源モデルのピーク。図では形を仮定せず、露光時間と時間相関を含めて 31 区間を同時に推定した。',
        f"下図の中央 5 時間と両側の差は {fmt(g,'difference_ppm','difference_error')} ppm。同じ観測を使った形状の確認。"])
    foot(f,.106,'追観測を優先する候補。SLB としての追加同定は保留。','Gaia 単独の最良時刻では増光が再現せず、約 11 秒角北の星との分離にも不確かさが残る。')
    return f


def visits(read,pins):
    data=read('lead_dynamics','lead_orbit_visits.csv')
    full=sorted(select(data,model_id=DENSE),key=lambda r:int(r['sector']))
    folds={v['sector']:v for v in data if v['model_id'].startswith('valid.omit_') and v['model_id'].endswith('.chord')}
    free={v['sector']:v for v in data if v['model_id']==FREE}
    assert len(folds)==len(full)==12
    f=frame(2,'異なるシーズンで増光は繰り返すか',
        '3 シーズンに各 4 回。時刻を予測する際は、対象シーズンの光度を使わずに周期と基準時刻を選ぶ。')
    section(f,.817,'時刻を予測した 12 回の振幅','線は各回の 1σ。破線は同じ軌道から計算した高さ')
    ax=axes(f,.145,.545,.779,.231,'TESS sector')
    ax.set_ylabel('Peak (ppm)',fontsize=8.4,color=MUTED)
    ax.set_xticks(range(12),[r['sector'] for r in full])
    ax.set_xlim(-.61,11.61)
    for j,col in enumerate(SEASONS):
        take=full[4*j:4*j+4]
        x=4*j+np.arange(4)
        z=[folds[q['sector']] for q in take]
        ax.errorbar(x,vector(z,'ppm'),yerr=vector(z,'error'),fmt='o',ms=5.1,
                    linewidth=1.3,capsize=2.6,color=col)
        ax.hlines(n(z[0],'peak_ppm'),x[0]-.36,x[-1]+.36,color=INK,ls='--',lw=1.3)
        if j:
            ax.axvline(x[0]-.5,color=GRID,lw=1.)
    section(f,.472,'時刻と高さを 1 回ずつ照合','BTJD = BJD (TDB) − 2457000　　光度変化は ppm')
    xs=(.069,.234,.362,.506,.655,.799,.931)
    row(f,.435,('Sector','全体の中心','予測差（時）','Gaia 差（時）','全体 ± 1σ','予測 ± 1σ','予測 S/N'),xs,False,8.6)
    line(f,.419)
    for j,r in enumerate(full):
        s=r['sector']
        z=folds[s]
        c=n(r,'btjd')
        row(f,.4-.0216*j,(s,f'{c:.4f}',f"{(n(z,'btjd')-c)*24:+.2f}",f"{(n(free[s],'btjd')-c)*24:+.2f}",
            fmt(r),fmt(z),f"{n(z,'z'):+.2f}"),xs,size=8.55)
        if j in (3,7):
            line(f,.4-.0216*j-.011)
    q=one(read('lead_dynamics','lead_orbit_held.csv'),velocity='valid',prescription='chord')
    note(f,.12,[
        '差は各予測の中心から全体の中心を引いた値。Gaia 差は TESS の時刻を課さずに解いた軌道とのずれ。',
        f"他のシーズンから予測すると {q['positive']} / {q['measured']} 回が正。最大の 1 回を除いた S/N は {n(q,'drop'):.2f}。"])
    return f


def velocity(read,pins):
    m=orbit(read)
    path=OUT/'followup'/SID
    for suffix in ('epoch_rv.request.json','epoch_rv.csv'):
        pin(pins,path/suffix)
    with patch.object(rv,'FOLDER',path.parent):
        t,y,e,ok=rv.read_velocity(SID)
    assert len(t)==29 and ok.sum()==26
    spec=one(read('arc_spectra','arc_ca_orbits.csv.gz'),model=SID+'.lens.rise.repeat.central')
    stack=one(read('arc_spectra','arc_ca_comparisons.csv.gz'),model=spec['model'],subset='full')
    a=lead_profile.system(m)
    phi=((t-n(m,'center_btjd'))/a.p+.25)%1.-.25
    grid=np.linspace(-.25,.75,500)
    v=a.state(grid*a.p+a.nearest(),a.a1)[-1]+n(m,'gamma')
    f=frame(3,'Gaia から分かる軌道と質量',
        '主星の位置と視線速度を同じ軌道で計算。主星を単一光源とし、伴星の光が光中心に与える影響を無視した。')
    section(f,.814,'主星の視線速度　　位相 0 は予測した増光中心','丸は通常の速度選別　　ひし形は厳しい選別で除外')
    ax=axes(f,.144,.568,.778,.205,'Orbital phase',False)
    ax.plot(grid,v,lw=1.25,color=SLATE)
    for good,col,shape in [(ok,SEA,'o'),(~ok,CLAY,'D')]:
        ax.errorbar(phi[good],y[good],yerr=e[good],fmt=shape,ms=4.6,elinewidth=1.,
                    capsize=1.9,color=col,markeredgecolor='white',mew=.6)
    ax.axvline(0,color=BLUE,ls=':',lw=1.)
    ax.set_ylabel('RV (km/s)',color=MUTED,fontsize=8.4)
    ax.set_xlim(-.26,.76)
    ax.set_xticks(np.arange(-.25,.76,.125))
    note(f,.504,[
        f"位置 {m['al']} 回と速度 {m['rv']} 回。半振幅 K = {n(m,'K'):.2f} km/s。別の時刻格子で試した軌道の予測は {n(spec,'expected_k'):.2f} km/s。",
        f"Gaia の RVS スペクトル {spec['used']} 本で Ca 三重線を重ねると K = {n(stack,'free_k'):.1f} km/s。速度と元の観測を共有する。"])
    line(f,.449)
    section(f,.415,'軌道をどこまで固定するか','Δχ² は同じ速度選別で時刻を自由にした解との差')
    xs=(.068,.375,.467,.573,.676,.796,.931)
    row(f,.379,('条件','周期（日）','b','Δχ²','回数','予想 ppm','測定 ppm'),xs,False)
    line(f,.362)
    for j,(label,key) in enumerate([('Gaia 単独',FREE),('周期・時刻を固定','valid.dense.free_i'),
                    ('さらに中心通過',DENSE),('初期格子、b = 0.5','valid.lens.chord'),
                    ('中心通過、速度 26 回','strict.dense.chord')]):
        r=orbit(read,key)
        row(f,.34-.034*j,(label,f"{n(r,'period_days'):.5f}",f"{n(r,'b'):.2f}",f"{n(r,'delta'):.2f}",
                 r['measured'],f"{n(r,'expected'):.0f}",fmt(r)),xs,highlight=key==DENSE)
    note(f,.157,[
        f"主星の質量 {n(m,'primary_mass'):.3f}、半径 {n(m,'primary_radius'):.3f}（太陽単位）を仮定。伴星質量は {n(m,'companion_mass'):.3f} 太陽質量。",
        f"冷たい白色矮星の遮光を含めた計算で、中心通過時の幅は {24*n(m,'width'):.2f} 時間。b は主星半径で規格化した距離。",
        '速度の位相は支持されるが、予測時刻が数時間ずれるだけで増光の評価は変わる。'])
    return f



def companion(read,pins):
    f=frame(4,'Gaia の位置と速度から伴星の明るさを調べる',
            '主星と伴星を分離しないとき、Gaia が測る光中心は伴星の光の割合に応じて主星より小さな軌道を描く。')
    tab=read('lead_blend','lead_blend_summary.csv')
    profiles=read('lead_blend','lead_blend_profiles.csv')
    def case(label,kind=FREE):
        return one(tab,model_id=kind,case=label)
    def frac(q,key):
        return ('%.2f'%(100.*n(q,key))) if q[key] else '—'
    primary=case('primary')
    section(f,.812,'G 帯の光を伴星に割り当てて Gaia の軌道を再フィット','主星質量を固定。TESS の時刻は使わない。')
    a=axes(f,.123,.569,.484,.194,'Companion fraction of total G flux (%)',False)
    a.set_ylabel('Δχ²',fontsize=9)
    a.set_xlim(0,3.)
    a.set_ylim(-.6,13.)
    a.set_xticks(np.arange(0,3.1,.5))
    a.axhline(4.,ls=':',lw=1.,color=SLATE)
    labels=[('primary','主星の速度だけ',SEA,'-'),('inflated','位置誤差を 1.4 倍',BLUE,'--'),
            ('half','速度への寄与が半分',CLAY,'-.'),('centroid','速度も光中心を追う',SLATE,':')]
    for j,(label,legend,col,style) in enumerate(labels):
        points=select(profiles,model_id=FREE,case=label,at='grid')
        assert len(points)==25
        a.plot(vector(points,'beta')*100.,vector(points,'delta'),color=col,ls=style,lw=1.6)
        y=.746-.046*j
        f.add_artist(plt.Line2D([.65,.696],[y,y],transform=f.transFigure,lw=1.6,color=col,ls=style))
        text(f,.707,y,legend,8.8,col)
    text(f,.65,.55,'横の点線は Δχ² = 4',8.5,MUTED)
    note(f,.49,[
        '伴星光の割合を 0〜6% の範囲で変えた。縦軸は各モデルの最良値との差。表示は 3% まで。',
        '視線速度が主星を追うほど、明るい伴星との不一致が大きい。位置と速度が同じ割合で混ざると区別できない。'])
    line(f,.437)
    section(f,.406,'Δχ² が 4 に達する伴星光の割合','単位は全光量の %。上限の信頼度は校正していない。')
    xs=[.066,.474,.625,.788,.931]
    row(f,.368,('速度と位置の条件','全速度','厳格な速度選別','中心通過を固定','厳格＋固定'),xs,False)
    for j,(label,legend,_,_) in enumerate(labels):
        values=[frac(case(label,k),'cross_4') for k in [FREE,'strict.free.free_i',DENSE,'strict.dense.chord']]
        row(f,.332-j*.033,[legend,*values],xs,highlight=j==0)
    note(f,.200,[
        f"位置観測 73 回。速度は 29 回または 26 回。右 2 列では {n(orbit(read),'period_days'):.6f} 日の時刻と中心通過を仮定。",
        f"速度は主星のみとし、主星質量を ±15% 変えると左端の値は {frac(case('high_mass'),'cross_4')}〜{frac(case('low_mass'),'cross_4')}%。横線は 6% まで達しない場合。",
        f"負の値も許す整合性検査で、観測を {primary['blocks']} 組に分け 1 組ずつ外した最良値は {frac(primary,'min_omit')}〜{frac(primary,'max_omit')}%。"])
    foot(f,.105,'暗い伴星と整合するが、伴星の種類は決まらない。',
         '速度が混ざる仮定は感度の点検用。スペクトルの分離や光量比の実測には追加の分光観測が必要。')
    return f


def spectra(read,pins):
    f=frame(5,'伴星の速度で動く吸収線は見えるか',
        'Gaia RVS の 28 本のスペクトルから主星の吸収を推定し、伴星側での Ca II 三重線の深さを測った。')
    tab=read('lead_lines','lead_lines_tests.csv.gz')
    grid=read('lead_lines','lead_lines_grid.csv.gz')
    r=one(tab,model_id=FREE,case='baseline',line=3,subset='full')
    section(f,.811,'予測した伴星速度を基準に比較','吸収が強いほど正。塗り幅は形式誤差。')
    a=axes(f,.149,.579,.753,.183,'Velocity offset from the secondary (km/s)')
    c=sorted(select(grid,model_id=FREE,case='baseline',line=3,subset='full',scale=1.),key=lambda z:n(z,'offset'))
    x=vector(c,'offset')
    y,e=100.*vector(c,'depth'),100.*vector(c,'error')
    assert len(x)==61 and x[30]==0.
    a.set_xlim(-150.,150.)
    a.set_ylim(-1.7,1.7)
    a.set_ylabel('Ca II depth (%)',fontsize=8)
    a.axvline(0.,color=SLATE,ls=':',lw=.85)
    a.fill_between(x,y-e,y+e,color=SEA,alpha=.13,lw=0.)
    a.plot(x,y,color=SEA,lw=1.4)
    a.errorbar(0.,y[30],e[30],color=CLAY,fmt='o',ms=5,capsize=3,lw=1.3,zorder=4)
    note(f,.505,[
       '横軸のゼロは Gaia 単独の軌道からの予測。縦軸は 854.444 nm での吸収の深さを全連続光の割合で表す。',
       '主星の静止系では共通の線形状を推定。各観測では、主星の吸収の深さと位置に小さな変化を許した。'])
    line(f,.451)
    section(f,.423,'観測時期と線の形に対する感度','右は増光に合わせた中心通過の軌道。単位は %。')
    xs=[.066,.451,.671,.927]
    row(f,.383,('測定条件','分光回数','Gaia 単独の軌道','中心通過を固定'),xs,False)
    for j,(label,subset,case) in enumerate([('全ての有効な分光','full','baseline'),
                      ('厳格な品質条件','clean','baseline'),('前半','first','baseline'),
                      ('後半','last','baseline'),('速度差 45 km/s 以上','separated','baseline'),
                      ('主星の線形状を固定','full','rigid')]):
        pair=[one(tab,model_id=m,subset=subset,case=case,line=3) for m in (FREE,DENSE)]
        assert pair[0]['epochs']==pair[1]['epochs']
        vals=[f"{100.*n(q,'depth'):+.2f} ± {100.*n(q,'error'):.2f}" for q in pair]
        row(f,.348-.03*j,[label,pair[0]['epochs'],*vals],xs,highlight=j==0)
    text(f,.066,.155,f"全観測を {r['blocks']} 組に分け 1 組ずつ外した誤差は {100.*n(r,'jackknife'):.2f}%。仮に 1% の吸収を注入したとき、同じ深さの差を回収。",8.5,TEXT)
    foot(f,.106,'予測した速度に明瞭な第 2 の吸収線はない。',
        'この値は仮定した Ca II 吸収の深さ。G 帯での伴星光の割合への変換には星のスペクトルモデルが必要。')
    return f


def location(read,pins):
    def at(name):
        return read('lead_location','lead_location_'+name+'.csv.gz')
    grid=select(at('grid'),mode='original',subset='dense')
    epoch=sorted(select(at('visits'),mode='original',clock='dense'),key=lambda r:int(r['sector']))
    peak=one(at('summary'),mode='original',subset='dense')
    points=sorted(select(at('points'),mode='original',subset='dense'),key=lambda r:int(r['member']))
    pairs=select(at('pairs'),mode='original',subset='dense',source=0)
    assert len(points)==3 and len(epoch)==12 and len(grid)==1089
    tab={(int(q['east']),int(q['north'])):n(q,'z') for q in grid}
    axis=np.arange(-32,34,2)
    matrix=np.array([[tab[x,y] for x in axis] for y in axis])
    positions=[(0.,0.)]+[(np.mean(vector(epoch,'east_'+k)),np.mean(vector(epoch,'north_'+k))) for k in ('1','2')]
    x,y=n(peak,'best_east'),n(peak,'best_north')
    f=frame(6,'増光位置は北側の近接星とも重なる',
        '増光の時刻は固定。各セクターで同じ時系列処理を画素ごとに施し、2 秒角間隔で星の位置を動かした。')
    section(f,.821,'12 回を重ねた位置ごとの S/N','北が上、東が左。座標の原点は標的。TESS の 1 画素は約 21 秒角')
    ax=f.add_axes((.124,.48,.396,.298))
    im=ax.imshow(matrix,extent=(-33,33,-33,33),origin='lower',interpolation='nearest',
                 cmap='viridis',vmin=min(-1.,matrix.min()),vmax=matrix.max())
    ax.invert_xaxis()
    ax.set_xticks([30,15,0,-15,-30])
    ax.set_yticks([-30,-15,0,15,30])
    ax.set_xlabel('East (arcsec)',fontsize=8.2,color=MUTED)
    ax.set_ylabel('North (arcsec)',fontsize=8.2,color=MUTED)
    ax.contour(axis,axis,matrix,levels=[3,5,6],colors='white',linewidths=.55,alpha=.77)
    for i,(x0,y0) in enumerate(positions):
        ax.scatter(x0,y0,s=39 if not i else 24,marker='o' if not i else 's',facecolors='white',
                   edgecolors=INK,lw=1.,zorder=4)
    ax.scatter(x,y,s=71,marker='*',color=CLAY,edgecolors='white',lw=.7,zorder=5)
    bar=f.colorbar(im,cax=f.add_axes((.534,.509,.015,.24)))
    bar.ax.tick_params(labelsize=7.5)
    text(f,.615,.754,'○　標的　　□　近接星',9.,INK)
    text(f,.615,.718,'★　最大位置　　S/N %.2f'%n(peak,'best_z'),9.,CLAY)
    text(f,.615,.689,f"　　西 {-x:.0f} 秒角、北 {y:.0f} 秒角",9.,CLAY)
    text(f,.615,.636,'標的に模擬増光を注入',9.3,SEA)
    text(f,.615,.603,f"回収位置の距離の 90% 点は",8.9,TEXT)
    text(f,.615,.574,f"{n(peak,'wd_r90'):.1f} 秒角。実測以上のずれは",8.9,TEXT)
    text(f,.615,.545,f"{int(peak['wd_radius_ge']):,} / {int(peak['trials']):,} 試行で起きた。",8.9,TEXT)
    section(f,.407,'近接星の寄与を打ち消した場合','近接星の位置は固有運動を補正。表の距離は平均位置で計算')
    xs=(.068,.54,.65,.803,.932)
    row(f,.371,('位置','Gaia DR4 source_id','距離（″）','単独 S/N','除去後の標的'),xs,False)
    line(f,.354)
    for i,q in enumerate(points):
        test=one(pairs,removed=i) if i else None
        row(f,.331-.036*i,(['標的','近接星 1','近接星 2'][i],q['gaia'],f'{np.linalg.norm(positions[i]):.1f}',
            f"{n(q,'z'):.2f}",f"{n(test,'z'):.2f}" if test else '—'),xs,highlight=i==2)
    note(f,.211,[
        '単独は各位置に 1 星だけを置いた値。近接星 2 の星像を除くと、標的での増光は弱くなる。',
        f"近接星 2 が光源の場合、必要な増光は RP の光量比から概算して約 {100*n(points[2],'rp_fraction'):.0f}%。色や星像による違いが残る。",
        '空間共分散や位置合わせを変更しても、増光を標的だけに帰属させることは難しい。'])
    foot(f,.106,'次の観測では、約 11 秒角離れた 2 星を分離する。','標的と北の星を同時に測り、どちらが増光するかを判定する。TESS の光度系列だけでは両星が混ざる。')
    return f


def north(read,pins):
    def get(which,key):
        name='lead_'+which
        return read(name,name+'_'+key+'.csv.gz')
    observations=get('neighbor','visits')
    summaries=get('neighbor','summary')
    checks=get('resolve','summary')
    def pick(position,clock,band):
        return dict(clock=clock,position=position,filter='z'+band)
    key=pick(2,'dense','r')
    r=one(checks,**key)
    fit=one(summaries,method='halo',**key)
    visits=sorted(select(observations,method='halo',**key),key=lambda v:n(v,'delay_hours'))
    methods=100*vector(select(summaries,**key),'measured')
    assert len(visits)==int(r['n']) and len(methods)==6
    x,h,y,e=[vector(visits,k) for k in ('delay_hours','weight','fraction','noise')]
    f=frame(7,'北側の星に必要な増光は ZTF で見えない',
        'TESS で選んだ時刻に、近接星 2 だけが毎回光ると仮定。Gaia RP の光量比を使い、r バンドでも同じ増光率を予想した。')
    section(f,.819,'近接星 2 の r バンド測光',f"{r['nights']} 夜・{r['n']} 枚。各画像を同じ視野・検出器の比較夜と照合")
    ax=axes(f,.143,.56,.78,.21,'Hours from predicted center')
    ax.set_ylabel('Flux change (%)',fontsize=8.3,color=MUTED)
    ax.errorbar(x,100*y,100*e,fmt='o',ms=4.,mec=INK,mew=.45,mfc=SEA,ecolor=SLATE,lw=.85,capsize=2.)
    ax.scatter(x,100*n(r,'level')*h,s=18,marker='D',color=CLAY,zorder=4)
    ax.set_xlim(-3.8,3.8)
    ax.set_xticks(range(-3,4))
    ax.set_ylim(-10.,13.)
    ax.set_yticks([-8,-4,0,4,8,12])
    text(f,.155,.784,'●　画像での測定と形式誤差',8.4,SEA)
    text(f,.922,.784,'◆　各時刻で必要な増光率',8.4,CLAY,'right')
    section(f,.482,'増光を入れて測り直した結果','単位は %。比較夜の散らばりは、同じ夜の相関を残して再抽出した標準偏差')
    xs=[.079,.292,.398,.512,.649,.781,.922]
    row(f,.448,('星とフィルター','時刻格子','夜数','実測','比較夜の散らばり','注入','回収'),xs,False)
    line(f,.432)
    for i,(j,c,b) in enumerate([(2,'dense','r'),(2,'search','r'),(2,'dense','g'),(1,'dense','r')]):
        a=one(checks,**pick(j,c,b))
        row(f,.414-.033*i,(f'近接星 {j}　{b}','詳細' if c=='dense' else '初期',
            a['nights'],f"{100*n(a,'measured'):+.2f}",f"{100*n(a,'scatter'):.2f}",
            f"{100*n(a,'level'):.2f}",f"{100*n(a,'empirical'):.2f}"),xs,highlight=i==0)
    line(f,.296)
    note(f,.274,[
        f"近接星 2 の r では、比較に使った {fit['comparison_nights']} 夜から {int(r['draws']):,} 回再抽出。増光なしで中央 95% は {100*n(r,'q025'):+.2f} ～ {100*n(r,'q975'):+.2f}%。",
        f"実測値は測光法 6 通りで {min(methods):+.2f} ～ {max(methods):+.2f}%。星像の位置や広がりを変えても、注入量の {100*n(r,'low'):.0f} ～ {100*n(r,'high'):.0f}% を回収。",
        '初期と詳細で一部の画像を共有する。回収量は実際の周辺星の星像を注入して測った振幅の差。'])
    section(f,.182,'発生源はまだ確定できない')
    note(f,.147,[
        '近接星 2 が毎回ほぼ同じ色で光る場合は説明が難しい。色や時刻が変わる増光、間欠的な変動には制約が弱い。',
        '近接星 1 は分離が難しく、g バンドの精度も低い。標的は飽和しており、ここで標的の増光は測定していない。',
        'ZTF 公開画像を使用。測定値は lead_neighbor_visits.csv.gz、回収試験は lead_resolve_summary.csv.gz を参照。'])
    return f


def products(read,pins):
    data=read('lead_products','lead_products_summary.csv.gz')
    names=[('field4','画像・4 成分補正'),('native','画像・時間成分なし'),('TESS-SPOC_PDC','TESS-SPOC PDC'),
           ('TESS-SPOC_SAP','TESS-SPOC SAP'),('QLP_corrected','QLP 補正後'),('QLP_SAP','QLP SAP'),
           ('TARS_flux','TARS'),('SPOC_PDC','SPOC PDC'),('SPOC_SAP','SPOC SAP')]
    f=frame(8,'どの測光でも同じ増光が見えるか',
        '各シーズンで予測した時刻を使用。各系列の時間相関を別々に推定した。系列間で露光を共有する。')
    section(f,.818,'各系列で測れる観測を使用','点はピーク、横線は ± 1σ　　右端は正の回数 / 測定回数')
    ax=f.add_axes((.342,.525,.456,.252))
    ax.set_ylim(-.6,len(names)-.4)
    ax.grid(axis='x',color=GRID,lw=.6)
    ax.axvline(0.,lw=1.,color=INK)
    ax.set_xlabel('Held peak (ppm)',fontsize=8.4,color=MUTED)
    ax.set_yticks([])
    ax.set_xlim(-200.,440.)
    for j,(name,label) in enumerate(names):
        r=one(data,clock='held_dense',product=name,support='full')
        y=len(names)-j-1
        fy=.525+.252*(y+.6)/(len(names)+.2)
        col=BLUE if j in (2,3) else CLAY if j in (4,5) else SEA
        ax.errorbar(n(r,'ppm'),y,xerr=n(r,'error'),fmt='o',ms=5,color=col,lw=1.3,capsize=2.8)
        text(f,.066,fy,label,8.7,INK)
        text(f,.922,fy,r['positive']+' / '+r['measured'],8.9,col,'right',jp=False)
    line(f,.455)
    section(f,.422,'同じ露光にそろえたとき','同一セクター・共通の観測フレームだけを再測定　　単位は ppm')
    xs=(.068,.476,.608,.778,.931)
    row(f,.384,('光度系列','全観測 ± 1σ','共通回数','共通 ± 1σ','共通 S/N'),xs,False)
    line(f,.367)
    for j in [0,2,4,6]:
        name,label=names[j]
        v=one(data,clock='held_dense',product=name,support='full')
        q=one(data,clock='held_dense',product=name,support='matched')
        row(f,.347-.0162*j,(label,fmt(v),q['measured'],fmt(q),f"{n(q,'z'):.2f}"),xs,highlight=j==2)
    early=one(read('lead_joint','lead_joint_summary.csv'),product='image',model='dense',errors='adj')
    note(f,.198,[
        'TESS-SPOC と QLP では推定する高さが異なる。補正方法と使える観測の違いを含むため、独立な検出として足さない。',
        f"増光の前に見えた弱い減光も同時に測った。両方を測れた {early['visits']} 回の画像で、増光は {fmt(early,'up','up_error')} ppm。",
        f"先行する減光は {fmt(early,'down','down_error')} ppm で、最も深い 1 回を除いた符号付き S/N は {n(early,'down_drop'):.2f}。"])
    note(f,.091,['画像は星像の位置を合わせ、標的と近接 2 星を変動成分の推定から除いた。1 ページの画像解析とは補正法が異なる。'])
    return f


def chance(read,pins):
    f=frame(9,'同じ探索で偶然に強い値が出る頻度',
        '対照データでも周期・時刻・通過位置を選び直す。いずれも候補選びと利用できた観測に条件を付けた比較。')
    def frac(r,j,k):
        return f'{int(r[j]):,} / {int(r[k]):,}'
    series=read('lens_forecast','lens_forecasts.csv.gz')
    coarse=one(series,source_id=SID,sign=1)
    grid=one(read('lead_rotations','lead_rotation_tests.csv'),sign=1)
    flips=read('lead_flips','lead_flip_summary.csv.gz')
    pops=select(read('lens_population','lens_population.csv.gz'),source_id=SID,sample='nonreference',polarity='rise')
    p=one(pops,metric='forecast')
    section(f,.813,'観測値以上の試行数 / 比較できた試行数','左列は全体の反復スコア、右列は他シーズンからの予測スコア')
    xs=(.069,.683,.931)
    row(f,.768,('対照の作り方','反復','予測'),xs,False)
    line(f,.749)
    def flip(label):
        return [frac(one(flips,blocks=label,metric=m,sign=1),'ge','eligible') for m in ['score','gain']]
    cases=[('初期格子・セクター内で時刻をずらす',frac(coarse,'ge','trials'),frac(coarse,'gain_ge','comparison')),
           ('細かい格子・時刻を 45 秒刻みで評価',frac(grid,'ge','trials'),frac(grid,'gain_ge','comparison')),
           ('細かい格子・セクターごとに符号を変える',*flip('all')),
           ('細かい格子・シーズンごとに符号を変える',*flip('season')),
           ('初期格子・対照 4 星を除く標本内の最大値',frac(one(pops,metric='repeat'),'group_ge','group'),
            frac(p,'group_ge','group'))]
    for j,case in enumerate(cases):
        row(f,.722-j*.041,case,xs,size=9.,highlight=j==4)
    note(f,.508,[
        '符号反転は元の組合せを含む。シーズン全体で誤差を共有するとみなすと、比較は 8 通りにとどまる。',
        f"最下段は前段の画像探索で選んだ星だけを対象とする。予測で比較できた星は {int(p['eligible']):,} 個、標的の順位は {p['rank']} 位。",
        '詳細な格子は標的を選んだ後に追加。いずれの割合も全 74,620 星の探索を通した誤警報確率にはならない。'])
    line(f,.422)
    section(f,.389,'同じ CCD で同時に測った周囲の星','比較星との距離は 5 分角以上。共通変動の係数は他の時刻で推定')
    data=select(read('lead_detector','lead_detector_summary.csv.gz'),sign=1)
    xs=(.068,.53,.667,.8,.93)
    row(f,.352,('補正法','比較延べ数','観測回数','全体 ppm','予測 ppm'),xs,False)
    line(f,.334)
    for j,(key,tag,label) in enumerate([('original','all','元の画像測光'),('median','all','比較星中央値を引く'),
                         ('trained','all','比例係数を推定'),('trained','quiet','共通変動が強い時刻を除外')]):
        z=[one(data,clock=k,regression=key,subset=tag) for k in ['dense','held_dense']]
        r=z[0]
        row(f,.314-j*.034,(label,r['paired'],r['visits'],fmt(r),fmt(z[1])),xs,highlight=j==3)
    initial=one(read('lead_grid','lead_grid_held.csv.gz'),method='search grid',sign=1)
    note(f,.161,[
        '推定誤差の下限には元の画像測光の値を使用。最下段では比較星の中央値が大きく動いた S23 を除いた。',
        f"初期格子も各露光で時刻を丸めずに解き直すと、予測値は {fmt(initial)} ppm。時刻の離散化に感度がある。",
        '初期の BLS 周期から予測した結果は tic274625582.pdf を参照。時刻選択と測光方法の異なる検査を区別する。'])
    return f



def times(read,pins):
    f=frame(10,'次の増光をいつ確かめるか',
        '時刻は地球中心での予測を日本時間に換算した。観測所での可視性、天候、TESS の欠測は考慮していない。')
    windows=sorted(read('lead_windows','lead_windows.csv'),key=lambda r:int(r['label_cycle']))
    m=orbit(read)
    assert len(windows)==15 and sum(q['dense_detector']=='True' for q in windows)==7
    section(f,.815,'TESS に基づく 8 通りの予測','時刻は分まで表示　　着色は全 8 通りで検出器内の予定')
    text(f,.067,.773,f"BTJD (TDB) = {n(m,'center_btjd'):.6f} + {n(m,'period_days'):.8f} × E",11.5,INK,jp=False)
    text(f,.931,.773,'E は整数　　代表的な中心通過の解',8.7,MUTED,'right')
    xs=(.067,.326,.554,.83,.93)
    row(f,.735,('年月日（JST）','代表中心','中心の範囲','開始から終了の範囲','セクター'),xs,False)
    line(f,.719)
    for j,r in enumerate(windows):
        def clock(k):
            return r[k][11:16]
        def stamp(k):
            return r[k][5:10].replace('-','/')+' '+clock(k)
        a=clock('first_center_jst')+' – '+clock('last_center_jst')
        b=stamp('span_start_jst')+' – '+stamp('span_end_jst')
        sector='S'+r['dense_sector']+('*' if int(r['models_at_boundary']) else '')
        row(f,.699-j*.0254,(r['dense_jst'][:10],clock('dense_jst'),a,b,sector),xs,highlight=r['models_on_detector']=='8',size=8.55)
    note(f,.298,[
        '範囲は採用した 8 通りの最小値から最大値まで。信頼区間ではなく、Gaia 単独の予測はこの外にも広がる。',
        '＊はセクター境界から 2 日以内。2027 年 1 月の予測時刻は視野外。5 月の S117 が最初の視野内の機会。'])
    line(f,.246)
    section(f,.218,'反対側の合でも調べた','白色矮星が隠れる場合の減光を 17 セクターで確認')
    r=one(read('lead_rear','lead_rear_summary.csv.gz'),support='retimed',product='field4',model_id=DENSE,limit='9.0')
    alt=read('lead_windows','lead_alternatives.csv')
    earlier=one(alt,label_cycle=60,clock='fit_gaia')
    note(f,.18,[
        f"副食を測れた {r['visits']} 回の画像では {fmt(r)} ppm。Δχ² が 9 以下の軌道でも明瞭な副食は見えない。",
        f"増光の比較用に、Gaia 単独の 1 月の予測中心は {earlier['jst_geocenter'][:16].replace('T',' ')} JST。モデル間の差は観測計画で見込む。",
        '個々の基準時刻と周期は lead_alternatives.csv、UTC と JST の一覧は lead_windows.csv に収録。'])
    return f


def run(smoke,preview):
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/'lead_report'
    root.mkdir(exist_ok=True,parents=True)
    pins={}
    @lru_cache(maxsize=None)
    def read(stage,filename):
        folder=OUT/'smoke'/stage if preview and stage!='census' else CAT
        return [v for v in source(folder/filename,pins) if v.get('source_id',SID)==SID]
    meta=dict(CreationDate=datetime(2026,12,24,tzinfo=timezone.utc),Title='Selection 6 | TIC 274625582 | timing follow-up')
    path=(root if smoke else CAT)/('followup_'+TIC+'.pdf')
    with PdfPages(path,metadata=meta) as pdf:
        for i,create in enumerate([shapes,visits,velocity,companion,spectra,location,north,products,chance,times],1):
            f=create(read,pins)
            if preview:
                text(f,.485,.032,'部分標本での確認',8.,CLAY,'center')
            pdf.savefig(f)
            plt.close(f)
            print('Page',i,create.__name__,flush=True)
    assert i==PAGES
    dump(root/'checks.json',dict(inputs=pins,summary=dict(pages=PAGES),files={path.name:sha(path)},font=sha(FONT)))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
