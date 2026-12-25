"""Two-page inspection sheet for TIC 232617745, an unconfirmed repeat."""
import argparse
from datetime import datetime, timezone
import numpy as np
from astropy.coordinates import SkyCoord
from . import CAT, OUT, ROOT, dump, load, sha
from .roster import records
from .overview import (page,text,line,INK,MUTED,TEXT,CLAY,SEA,GRID,BLUE,SLATE,
                       plt,PdfPages,FONT)
from .reselect import pin
from .image_visits import find

SID = '1421967331295575424'
KEY = SID+'_stack_all'
TABLES = ['long_extrapolation','long_profiles','long_locations','long_minor_planets',
          'long_visits','long_timing','long_stability','long_blend','reselection',
          'ztf_coverage','planned_sectors','targets','coverage','epoch_checks','repeated']


def one(rows,**matches):
    target, = [r for r in rows if all(r[k]==str(v) for k,v in matches.items())]
    return target


def h(r,key='ppm',error='err'):
    return f"{float(r[key]):+,.0f} ± {float(r[error]):,.0f}"


def series(data,images,smoke):
    c = one(data['long_profiles'],mode='central')
    discovery = one(data['long_profiles'],mode='selected')
    event = one(data['repeated'],event_id=KEY)
    cov = one(data['coverage'])
    star = one(data['targets'])
    gaia = one(data['epoch_checks'],event_id=KEY)
    assert cov['new_source']=='True' and cov['nss_two_body']=='Orbital' and cov['searched']=='41'
    assert event['warnings']=='no_common_scale' and event['priority']=='caution'
    assert float(c['period_days'])==float(event['period_days'])
    assert c['cycles']==c['positive']=='3' and gaia['mass_scale']=='dark_photocentre'
    f = page(1,'TIC 232617745　約536日周期の弱い増光',
       '判定は保留。3回とも正だが、増光の強さは画像の補正・パルス幅・周辺星の扱いで変わる。',smoke)
    text(f,.067,.819,'Gaia DR4  '+SID,9.4,BLUE,jp=False,bold=True)
    text(f,.934,.819,'G = 14.00 等　　NSS Orbital あり　　過去の探査リストにない天体',8.7,MUTED,'right')
    line(f,.796)
    text(f,.067,.767,'1　41セクターのうち、同じ位相で測定できた3回',11.9)
    w = float(c['width'])
    text(f,.067,.741,f"探索周期 {float(c['period_days']):.4f} 日に時刻を固定。青い線は中心通過を仮定した幅 {24*w:.1f} 時間のモデル。",9,TEXT)
    visits = [r for r in data['long_visits'] if r['mode']=='central']
    assert [r['sector'] for r in visits]==['15','54','74']
    curves = images['full4']['curves']
    for i,r in enumerate(visits):
        s = r['sector']
        x = .099 + .291*i
        ax = f.add_axes([x,.544,.246,.128])
        text(f,x+.119,.701,'Sector '+s+'   ·   BTJD '+format(float(r['visit_btjd']),'.3f'),8.6,INK,'center',True,False)
        b = curves[s]['bins']
        dt,y,m = [np.array([v[k] for v in b]) for k in ['days','flux','model']]
        ax.axvspan(-w*12,w*12,color='#e1f0f6',lw=0)
        ax.axhline(0,color=SLATE,lw=.65)
        ax.scatter(dt*24,y/1000,s=7.8,alpha=.84,color=INK,linewidth=0)
        ax.plot(dt*24,m*float(r['ppm'])/1000,color=BLUE,lw=1.65)
        ax.set(xlim=(-35,35),ylim=(-5.2,7),xticks=[-24,-12,0,12,24],yticks=[-4,-2,0,2,4,6])
        ax.grid(axis='y',color=GRID,lw=.5)
        if i:
            ax.set_yticklabels([])
        text(f,x+.122,.502,h(r,'ppm','error')+' ppm',9.6,BLUE,'center',True,False)
    text(f,.067,.683,'千 ppm',7.6,MUTED)
    text(f,.067,.473,'横軸は各中心からの時間。黒点は星の像に合わせた測光（PRF）を約1.2時間ずつ平均したもの。',8.6,TEXT)
    text(f,.067,.452,'標的の像を除いた残差から主成分を求め、4成分と局所的な二次式で背景変動を補正した。',8.6,TEXT)
    line(f,.432)
    text(f,.067,.404,'2　最も強い1回を外すと、残る増光はどの程度か',11.9)
    for x,s in [(.067,'同じ3回を再測定'),(.635,'増光量（ppm）'),(.782,'合算 S/N'),(.932,'1回除外後')]:
        text(f,x,.371,s,8.6,MUTED,'left' if x<.1 else 'right')
    line(f,.355)
    methods = [('探索時の幅、主成分4個',discovery),('中心通過幅、主成分なし',one(data['long_stability'],variant='full0',product='prf')),
               ('中心通過幅、主成分4個',c),('中心通過幅、主成分8個',one(data['long_stability'],variant='full8',product='prf')),
               ('中心通過幅、外側画素の主成分4個',one(data['long_stability'],variant='remote4',product='prf')),
               ('中心通過幅、半径1.6画素の開口測光',one(data['long_stability'],variant='full4',product='ap1.6'))]
    for i,(label,r) in enumerate(methods):
        y = .334-i*.026
        color = BLUE if i==2 else INK
        text(f,.067,y,label,9.2,color)
        for x,s in [(.635,h(r)),(.782,format(float(r['snr']),'.2f')),(.932,format(float(r['other_snr']),'.2f'))]:
            text(f,x,y,s,9.2,color,'right',i==2,False)
    line(f,.182)
    text(f,.067,.159,f"探索時の幅は {float(discovery['width'])*24:.1f} 時間。各行は同じ露光を使い、誤差は時刻をずらした測定から求めた。",8.65,TEXT)
    text(f,.067,.131,f"OpenOrbit の公称周期は {float(star['period_days']):.2f} ± {float(star['period_error_days']):.2f} 日。Gaia の位置観測 {gaia['transits']} 回を用いた自由解は",8.65,TEXT)
    text(f,.067,.111,f"投影距離が主星半径の {float(gaia['free_b']):.1f} 倍。増光時刻と中心通過を課すと χ² は {float(c['central_delta']):.2f} 増え、白色矮星の予測は約 {float(c['central_wd_ppm']):,.0f} ppm。",8.65,TEXT)
    text(f,.067,.085,f"有効な視線速度は {gaia['valid_rv']} 点で軌道フィットには使えない。選択後の S/N を発見の有意度として扱わない。",8.6,CLAY)
    return f


def scene(data,images,field,smoke):
    f = page(2,'増光した星を絞り込めるか',
             '最も明るい標的と近接星の光が重なる。別の時期に、星を分けられる測光で再検証したい。',smoke)
    fit = one(data['long_locations'],variant='remote4')
    im = images['remote4']
    coord = np.array(im['coord'])
    score = np.asarray(im['score'])
    assert np.isclose(np.max(score),float(fit['best']))
    members = [r for r in data['long_blend'] if r['case']=='remote4_nominal']
    assert len(members)==3 and members[0]['member']==SID
    def pos(r):
        v = field[r['member']]
        return SkyCoord(float(v['ra']),float(v['dec']),unit='deg')
    star = pos(members[0])
    ax = f.add_axes([.096,.563,.32,.226])
    ax.imshow(score,extent=(coord[0]-1,coord[-1]+1,coord[0]-1,coord[-1]+1),
              origin='lower',cmap='Blues',vmin=-.8,vmax=5.8,interpolation='bilinear')
    ax.contour(coord,coord,score,levels=[2.,3.,4.,5.],colors=[SLATE,SLATE,GRID,'white'],linewidths=.63)
    ax.set(xlim=(48,-48),ylim=(-48,48),xticks=[40,20,0,-20,-40],yticks=[-40,-20,0,20,40])
    for i,m in enumerate(members):
        dx,dy = [v.arcsec for v in star.spherical_offsets_to(pos(m))]
        assert abs(np.hypot(dx,dy)-float(m['separation']))<.002
        ax.plot(dx,dy,'o',markersize=9.,color='white',mec=INK,mew=1.1)
        ax.text(dx,dy,'ABC'[i],fontsize=6.5,va='center',ha='center',color=INK,weight='bold')
    for width,color in [(3,'white'),(1.45,CLAY)]:
        ax.plot(float(fit['east']),float(fit['north']),marker='+',markersize=11,mew=width,color=color)
    text(f,.069,.812,'北（秒角）',8.1,MUTED)
    text(f,.096,.517,'東が左、等高線は S/N 2、3、4、5',8.3,MUTED)
    text(f,.468,.785,'近接星を同時に当てはめた結果',11.8)
    text(f,.468,.756,'外側画素で補正した3回を合算。振幅の分母は',8.65,TEXT)
    text(f,.468,.736,'各星の明るさによらず標的の基準光量で統一。',8.65,TEXT)
    for x,v in [(.468,'光源'),(.648,'離角'),(.749,'G 等'),(.935,'振幅（ppm）')]:
        text(f,x,.704,v,8.6,MUTED,'left' if x<.5 else 'right')
    line(f,.687,.468)
    for i,r in enumerate(members):
        y = .667-i*.029
        text(f,.468,y,['A  標的','B','C'][i],9.2,BLUE if not i else INK)
        for x,v in [(.648,f"{float(r['separation']):.1f}″"),(.749,f"{float(r['g']):.2f}"),(.935,h(r,'ppm','error'))]:
            text(f,x,y,v,9.1,BLUE if not i else INK,'right',False,False)
    line(f,.588,.468)
    text(f,.468,.562,f"標的だけなら S/N {float(fit['target']):.2f}。3星を許すと {float(members[0]['snr']):.2f}。",9.1,CLAY)
    local = one(data['long_blend'],case='remote4_local',best=True)
    assert local['member']==members[1]['member']
    text(f,.468,.539,'時刻を微調整すると、単一光源の最良位置は',8.65,TEXT)
    text(f,.468,.519,'比較した3星の中で A から B に移る。',8.65,TEXT)
    text(f,.067,.485,f"＋は格子上の極大で、標的から {float(fit['radius']):.0f} 秒角。標的に増光を注入しても {int(fit['injected_radius_ge']):,} / {int(fit['injections']):,} 回はこれ以上離れた。",8.8,TEXT)
    line(f,.462)
    text(f,.067,.437,'他の位相と地上測光での確認',11.8)
    a = one(data['reselection'],sign=1)
    z = one(data['ztf_coverage'],clock='selected')
    assert int(a['pass_both'])==0 and int(a['pass_enough'])==305 and int(z['edge'])==0
    assert all(r['within_radius']=='0' for r in data['long_minor_planets']) and len(data['long_minor_planets'])==3
    text(f,.067,.408,f"同じ星で位相をずらして探索をやり直した。元の時刻から離れた {int(a['disjoint']):,} 試行のうち、探索を通過し、",8.7,TEXT)
    text(f,.067,.389,f"3回以上を測れた {a['pass_enough']} 試行では同等以上の画像信号はなかった。同じ露光を再利用しており、",8.7,TEXT)
    text(f,.067,.370,'この星を選んだ効果や幅の調整を含む探査全体の誤検出率は求められない。',8.7,TEXT)
    text(f,.067,.340,f"ZTF DR24 では良質な {int(z['usable']):,} 点のうち2周期の {z['inside']} 点が増光幅内。比較星で補正すると {h(z,'peers_ppm','peers_formal_error')} ppm。",8.7,TEXT)
    text(f,.067,.321,'予想信号より誤差が大きい。TESS の3時刻では JPL の照合で42秒角以内の既知の小天体はなかった。',8.7,TEXT)
    line(f,.299)
    text(f,.067,.272,'次に比べる2通りの時刻（地心 UTC）',11.8)
    for x,label in [(.067,'年月日'),(.334,'探索時刻の延長'),(.559,'局所調整後'),(.748,'目安の幅'),(.933,'TESS 予定')]:
        text(f,x,.245,label,8.4,MUTED,'right' if x>.1 else 'left')
    line(f,.230)
    for i,n in enumerate([6,7]):
        x = one(data['planned_sectors'],cycle=n,clock='nominal')
        r = one(data['planned_sectors'],cycle=n,clock='local')
        y = .211-.029*i
        assert r['utc_geocenter'][:10]==x['utc_geocenter'][:10]
        stamp = r['utc_geocenter'][:10].replace('-',' / ')
        for col,v in [(.067,stamp),(.334,x['utc_geocenter'][11:16]),(.559,r['utc_geocenter'][11:16]),
                      (.748,f"± {24*float(r['local_abs90_days']):.1f} h")]:
            text(f,col,y,v,9.65,INK,'right' if col>.1 else 'left',False,False)
        term = '視野外' if r['planned_detector']=='False' else 'Sector '+r['sector']
        text(f,.933,y,term,9.1,SEA if i else MUTED,'right')
    line(f,.165)
    g = one(data['long_timing'],pc=4)
    text(f,.067,.143,f"局所解の周期は {float(g['period']):.4f} 日。表の幅は、想定信号を同じ星に注入した場合の時刻誤差の絶対値の90百分位。",8.55,TEXT)
    text(f,.067,.123,'この周期の信号が実在する場合に限った目安で、別の周期や系統誤差は含まない。観測予定は変更されうる。',8.55,TEXT)
    text(f,.067,.090,'ZTF DR24 / IPAC IRSA      ·      JPL Horizons, SB Identification      ·      HEASARC, TESS-Point',8,MUTED,jp=False)
    return f


def run(smoke):
    files = [CAT/(name+'.csv') for name in TABLES]
    data = {p.stem:[v for v in records(p) if v['source_id']==SID] for p in files}
    scene_path = OUT/'long_stability/checks.json'
    field = find(SID,'field.json').with_suffix('.csv')
    files.extend([field,scene_path])
    im = load(scene_path)['images'][KEY]
    members = {r['source_id']:r for r in records(field)}
    dest = OUT/'smoke/long_report' if smoke else OUT/'long_report'
    dest.mkdir(parents=True,exist_ok=True)
    path = (dest if smoke else CAT)/'tic232617745.pdf'
    meta = dict(Title='TIC 232617745  |  Selection 6',CreationDate=datetime(2026,12,23,tzinfo=timezone.utc))
    with PdfPages(path,metadata=meta) as pages:
        for i,fig in enumerate([series(data,im,smoke),scene(data,im,members,smoke)],1):
            pages.savefig(fig,dpi=160)
            if smoke:
                fig.savefig(dest/f'page{i}.png',dpi=119)
            plt.close(fig)
    dump(dest/'checks.json',dict(inputs=pin(files),font=sha(FONT),pages=2,sha256=sha(path)))
    print(path,sha(path))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    run(**vars(cli.parse_args()))
