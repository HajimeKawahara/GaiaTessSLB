"""Japanese diagnostics of the 181-day non-NSS lead, TIC 382302753."""
import argparse
from datetime import datetime,timezone
from functools import lru_cache

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

from . import CAT,OUT,dump,sha,rv
from .census import source
from .overview import text,line,plt,INK,SEA,CLAY,BLUE,SLATE,TEXT,MUTED,GRID,FONT
from .signed_report import head,note,section,axes,vector,PALE,WARM

TIC='382302753'
KEY='direct_4766375351563534336_stack_all'


def one(data,**values):
    q,=[r for r in data if all(r[k]==str(v) for k,v in values.items())]
    return q


def orbit(read,index):
    rows=[r for r in read('chord_orbits.csv') if int(r['index'])==index]
    return min(rows,key=lambda r:float(r['chi2']))


def signals(read):
    r=one(read('census.csv.gz'),tic_id=TIC)
    assert r['new_source']==r['no_nss_solution']=='True' and r['flag_bits']=='8'
    model=orbit(read,0)
    p=float(model['period_days'])
    f=head(1,'TIC 382302753　181 日ごとの増光を保留',
           f"Gaia DR4  {r['source_id']}　　G = {float(r['g_mag']):.2f}　　既探査リスト外　　公開 NSS 解なし",
           'PHOTOMETRY',4)
    section(f,.816,'TESS の検出時刻をそろえた残差','縦軸は千 ppm　　横軸の 0 は探索で選んだ時刻')
    traces=read('chord_activity_curves.csv.gz')
    observations=read('chord_activity_visits.csv')
    width=float(model['duration_days'])
    observed=one(read('chord_control_summary.csv'),model='pc4',index=0)
    for i,s in enumerate([3,9,29,36,63,69]):
        y0=.736-i*.064
        obs=one(observations,sector=s,model='pc4',index=0)
        samples=[q for q in traces if int(q['sector'])==s and q['model']=='pc4']
        t=vector(samples,'t')
        z=vector(samples,'residual')/1000.
        np.testing.assert_allclose(z*1000,vector(samples,'rate')-vector(samples,'prediction'))
        a=axes(f,.155,y0,.645,.055,'' if i<5 else 'Time from selected epoch  [days]')
        a.set(xlim=(-1.4,1.4),ylim=(-12.5,12.5),yticks=[-8,0,8])
        assert max(abs(z))<12.5
        a.axvspan(-width/2,width/2,color=PALE,zorder=-1)
        a.scatter(t,z,color=SLATE,s=3.4,lw=0,alpha=.48)
        bins=np.rint(t*10)
        groups=[bins==j for j in np.unique(bins) if np.sum(bins==j)>=2]
        a.scatter([np.mean(t[g]) for g in groups],[np.median(z[g]) for g in groups],lw=0,s=7,color=INK)
        a.plot(t,vector(samples,'narrow')*float(observed['nominal_ppm'])/1000.,color=SEA,lw=1.4)
        if i<5:
            a.tick_params(labelbottom=False)
        text(f,.068,y0+.029,f'S{s:02}',9,INK,bold=True,jp=False)
        text(f,.928,y0+.029,f"{float(obs['snr']):+.2f}",8.8,SLATE,'right',jp=False)
    text(f,.928,.785,'S/N',8.,MUTED,'right',jp=False)
    note(f,.353,['薄い点は約 30 分値、濃い点は 0.1 日ごとの中央値。右端は各回の局所 S/N。緑は共通の増光モデル。',
                 '前後 1.4 日を外して各セクターの変動を推定。画像の主成分 4 個と時間相関を含めた。'])
    summary=read('wide_chord_summary.csv')
    predicate=dict(index=0,method='pc4',sample='all',sky_terms=6,half=1.3,member='target')
    wide=one(summary,sources='bright',**predicate)
    assert wide['positive']==wide['n']=='7'
    small=one(read('direct_red_summary.csv.gz'),test_id=KEY)
    levels=read('wide_chord_levels.csv')
    bg=float(one(levels,sector=96)['sky_on'])
    assert one(levels,sector=89)['n_core']==''
    line(f,.295)
    section(f,.268,'測光法による振幅の違い',f'選択周期 {p:.6f} 日　　幅 {24*width:.2f} 時間')
    for x,txt in [(.066,'抽出と変動補正'),(.626,'振幅と誤差  (ppm)'),(.788,'S/N'),(.932,'正の回数')]:
        text(f,x,.237,txt,8.3,MUTED,'left' if x<.1 else 'right')
    for j,(name,y,dy,snr,hits) in enumerate([
          ('13 × 13　局所 2 次式と主成分',wide['ppm'],wide['error'],wide['snr'],'7 / 7'),
          ('7 × 7　近傍の食を除いた局所 GP',small['amplitude'],small['uncertainty'],small['snr'],small['positive']+' / '+small['available']),
          ('13 × 13　全期間の GP と主成分',observed['nominal_ppm'],observed['nominal_error'],observed['nominal'],
           str(sum(float(v['snr'])>0 for v in observations if v['model']=='pc4' and v['index']=='0'))+' / 6')]):
        ypos=.209-.028*j
        text(f,.066,ypos,name,8.65,TEXT)
        text(f,.626,ypos,f'{float(y):,.0f}  ±  {float(dy):.0f}',9.4,INK,'right',jp=False)
        text(f,.788,ypos,f'{float(snr):.2f}',9.3,SEA,'right',bold=True,jp=False)
        text(f,.932,ypos,hits,9.2,INK,'right',jp=False)
    note(f,.110,[f'S89 は欠測。S96 は基準画像との差が背景で約 {bg:,.0f} 電子 / 秒 / 画素。広いパルスは欠測も重なる。',
             '上段の図と表の 3 行目は、幅の違う 2 モデルを比較できる 6 回に限定した。同じ画像の再解析。'])
    return f


def shifted(read):
    f=head(2,'周期の選び方と混入光の影響',
           'TIC 382302753　　4,095 回の時刻シフトと、増光位置を変えた画像の再測定', 'CONTROLS',4)
    all_rows=read('direct_null.csv.gz')
    full=one(all_rows,tic_id=TIC,subset='positive_all')
    geo=one(all_rows,tic_id=TIC,subset='positive_geometry')
    assert full['transits']=='False'
    hold=one(read('stack_holdout_summary.csv'),tic_id=TIC,subset='positive_all',partition='season')
    section(f,.815,'最初の検出を別の時刻で繰り返す','45 セクター　　時刻・幅・軌道を再選択')
    note(f,.778,[f"通過を要求しない探索のスコアは {float(full['score']):.2f}。同じ強さ以上が {full['ge']} / {full['trials']} 回あった。",
                 f"選ばれた軌道サンプルでは伴星は星面を横切らない。横切る組に限ると対照の {float(geo['tail'])*100:.1f}% が同等以上。",
                 f"4 観測期を順に除いて選び直すと、除外した {hold['tested']} 回は全て正。ただし残りだけで閾値を超えたのは {hold['above']} / 4 期。"])
    line(f,.690)
    section(f,.660,'時刻を微調整した場合の対照試験','6 セクター　　2 種類の幅と 3 種類の変光補正')
    tab=read('chord_control_summary.csv')
    trials=read('chord_control_maxima.csv.gz')
    q=max(tab,key=lambda v:float(v['positive']))
    cutoff=float(q['positive'])
    high=np.asarray([float(r['positive']) for r in trials]).reshape(6,-1).max(0)
    low=np.asarray([float(r['negative']) for r in trials]).reshape(6,-1).max(0)
    assert high[0]==cutoff and len(high)==4096
    assert np.sum(high[1:]>=cutoff)==int(q['all_ge']) and np.sum(low[1:]>=cutoff)==int(q['all_neg'])
    a=axes(f,.124,.470,.384,.150,'Maximum local S/N',False)
    bins=np.linspace(np.floor(min(low.min(),high.min())),np.ceil(max(low.max(),high.max())),40)
    a.hist(high[1:],bins,color=SEA,alpha=.77)
    a.hist(low[1:],bins,histtype='step',color=CLAY,lw=1.4)
    a.axvline(cutoff,color=INK,lw=1.5,ls=(0,(2,2)))
    a.set_ylabel('Trials',fontsize=8,color=MUTED)
    text(f,.566,.609,'探索後の最大 S/N',9.2,INK)
    text(f,.932,.609,f'{cutoff:.2f}',11,INK,'right',bold=True,jp=False)
    for j,(s,k,col) in enumerate([('増光の対照','all_ge',SEA),('減光の対照','all_neg',CLAY)]):
        y=.565-.035*j
        text(f,.566,y,s,8.8,col)
        text(f,.932,y,q[k]+' / '+q['trials'],9.3,col,'right',jp=False)
    text(f,.566,.484,'点線は選択後の実測値',8.2,MUTED)
    note(f,.404,['各期で 24 か所の別時刻に置き直し、毎回ノイズを再推定。組み合わせごとに時刻のずれを最大 10,201 組試した。',
                 '元の発見条件で選んだ同じ星とセクターを使う。カタログ全体に対する誤検出確率には換算できない。'])
    line(f,.349)
    section(f,.323,'増光の位置と近傍星','各位置で最も強い 1 回を外した S/N　　7 × 7 画素')
    positions=read('chord_map.csv')
    xy=[v for v in positions if v['origin']=='grid']
    grid=vector(xy,'other').reshape(37,37)
    assert min(int(v['n']) for v in xy)==7
    a=f.add_axes((.103,.105,.291,.180))
    lim=max(abs(grid.min()),abs(grid.max()))
    # Keep the scale centered on zero.
    cm=LinearSegmentedColormap.from_list('sky',[(0,CLAY),(.5,'#fff9f1'),(.79,SEA),(1,INK)])
    im=a.imshow(grid,extent=(-37,37,-37,37),origin='lower',cmap=cm,vmin=-lim,vmax=lim)
    a.set(xlim=(37,-37),xticks=[30,15,0,-15,-30],yticks=[-30,-15,0,15,30])
    a.set_xlabel('East  [arcsec]',fontsize=8,color=MUTED)
    a.set_ylabel('North  [arcsec]',fontsize=8,color=MUTED)
    f.colorbar(im,cax=f.add_axes((.410,.105,.012,.18)))
    other=one(positions,origin='neighbor')
    a.scatter(0.,0.,s=42,color='white',marker='+',lw=1.2)
    a.scatter(float(other['east']),float(other['north']),s=23,facecolors='none',edgecolors='#ffd078',lw=1)
    level=one(read('wide_chord_levels.csv'),sector=3)
    close=one(read('wide_chord_summary.csv'),index=0,method='pc4',sky_terms=6,sources='close',sample='all',half=1.3,member='target')
    y,x=np.unravel_index(np.argmax(grid),grid.shape)
    note_at=[f"白い十字が対象、黄丸が {float(level['nearest_arcsec']):.2f} 秒角離れた星。",
             f"最大位置は東 {x*2-36:+d}、北 {y*2-36:+d} 秒角。",f"対象の S/N は {float(positions[0]['other']):.2f}、近傍星では {float(other['other']):.2f}。",
             '両星を別々に扱うと振幅の誤差が増え、',f"13 × 13 画素で対象の S/N は {float(close['snr']):.2f} まで下がる。",
             'この画像だけでは増光源を分離できない。']
    for i,label in enumerate(note_at):
        text(f,.510,.260-i*.029,label,8.8,TEXT)
    return f


def astrometry(read):
    r=one(read('census.csv.gz'),tic_id=TIC)
    p=float(r['period_days'])
    dp=float(r['period_error_days'])
    f=head(3,'Gaia の軌道と増光は両立するか',
           f'TIC 382302753　　OpenOrbit  {p:.3f} ± {dp:.3f} 日　　走査則による警告あり  (flag_bits = 8)', 'GAIA AND TIMING',4)
    wd,center=(orbit(read,i) for i in (0,10))
    scans=[v for v in read('scan_models.csv.gz') if v['test_id']==KEY and v['clock']=='central']
    assert len(scans)==4 and all(q['transits']=='69' for q in scans)
    section(f,.813,'走査方向の位置残差　69 回','灰色は比較モデル　　緑は TESS の時刻と周期を固定した軌道を追加')
    info=[('base','位置・固有運動・視差'),('odd','走査角の 3, 5 倍角も追加'),('half_year','半年周期の楕円を追加')]
    for j,(key,label) in enumerate(info):
        y=.763-.049*j
        q=one(scans,nuisance=key)
        text(f,.066,y,label,8.8,TEXT)
        for off,k,col in [(.008,'nuisance_chi2',SLATE),(-.008,'plus_orbit_chi2',SEA)]:
            val=float(q[k])
            line(f,y+off,.319,.319+val*.00255,col,5)
            text(f,.919,y+off,f'{val:.1f}',8.4,col,'right',bold=True,jp=False)
    text(f,.922,.793,'χ²',8.2,MUTED,'right')
    annual=one(scans,nuisance='half_year')
    note(f,.614,[f"半年周期の楕円を許すと、追加した軌道のうち独立に識別できる成分は二乗和の {float(annual['identifiable'])*100:.1f}%。",
                 '走査角の項だけでは軌道信号は消えない。周期が半年に近く、天体の運動と系統誤差を見分けにくい。'])
    line(f,.555)
    section(f,.524,'視線速度　6 点','緑は暗い伴星を仮定した予測　　破線は振幅も自由にした予測')
    obs=read('chord_velocities.csv')
    fit=one(read('chord_velocity_fits.csv'),omit=-1)
    e,w,tp,k,period=[float(wd[key]) for key in ['e','omega','tp','K','period_days']]
    a=axes(f,.140,.331,.396,.155,'Phase from periastron')
    a.errorbar(vector(obs,'phase'),vector(obs,'rv_kms'),yerr=vector(obs,'sigma'),fmt='o',
               ms=4,color=INK,ecolor=SLATE,capsize=2,zorder=4)
    phase=np.linspace(0,1,401)
    unit=rv.rv([period,1.,e,w,tp,0.],phase*period+tp)
    np.testing.assert_allclose(rv.rv([period,k,e,w,tp,float(fit['gamma_dark'])],vector(obs,'t_btjd')),
                               vector(obs,'predicted'),atol=1.e-7)
    a.plot(phase,unit*k+float(fit['gamma_dark']),lw=1.7,color=SEA)
    a.plot(phase,unit*float(fit['K_free'])+float(fit['gamma']),ls='--',lw=1.3,color=CLAY)
    a.set(xlim=(-.02,1.02),ylim=(-65,80))
    a.set_ylabel('RV  [km/s]',fontsize=8,color=MUTED)
    diff=vector(obs,'rv_kms')[2]-vector(obs,'rv_kms')[1]
    delta=24*np.diff(vector(obs,'t_btjd'))[1]
    for i,t in enumerate([f"暗い伴星の質量　{float(wd['companion_mass_msun']):.2f} 太陽質量",
             f"予測半振幅　{float(fit['K_dark']):.1f} km/s",
             f"自由振幅　{float(fit['K_free']):+.1f} ± {float(fit['K_error']):.1f} km/s",
             f"約 {delta:.1f} 時間差の 2 点が {abs(diff):.0f} km/s ずれる。",
             '位相の偏りと散らばりが大きく、','今回の視線速度から裏付けは得られない。']):
        text(f,.583,.478-.028*i,t,8.6,INK if i<3 else TEXT)
    line(f,.259)
    section(f,.231,'白色矮星の仮定と次の観測時刻','ここで示す時刻は候補を検証するための目安')
    future=read('chord_timing_future.csv')
    ref=one(future,model='selection',cycle=19)
    future_diffs=vector([v for v in future if v['cycle']=='19' and v['held_season']=='-1'],'from_selection_days')*24.
    assert all(q['detector']=='False' and q['aberrated']=='False' for q in future)
    assert set(int(q['cycle']) for q in future)==set(range(19,23))
    table=read('chord_timing_fits.csv')
    held=[one(table,index=0,held_season=3,sample='all',model='red_pc4',limit=lim) for lim in (.3,.75)]
    note(f,.193,[f"探索幅に合う通過では b = {float(wd['b']):.2f}、予測は {float(wd['crossing_wd_peak_ppm']):.0f} ppm。中心通過は {float(center['duration_days']):.2f} 日幅で {float(center['crossing_wd_peak_ppm']):.0f} ppm。",
                 f"第 3 観測期を外し、時刻調整の範囲を ±0.30 日から ±0.75 日に広げると、除外分の S/N は {float(held[0]['test_snr']):+.1f} から {float(held[1]['test_snr']):+.1f}。",
                 f"次回の公称中心は {ref['utc_geocenter'][:16].replace('T',' ')} UTC　／　{ref['jst'][11:16]} JST。時刻の安定性は低い。",
                 f"全観測期を使う局所モデル間でも {future_diffs.min():+.1f} ～ {future_diffs.max():+.1f} 時間ずれる。これは信頼区間ではない。",
                 '2028 年 8 月までの予測 4 回は、参照した TESS の観測計画では全て視野外。'])
    return f


def detectors(read):
    f=head(4,'同じ検出器で、同時に明るくなる星を調べる',
           'TIC 382302753　　同じカメラと CCD で撮った星を、対象と同じ時刻・同じ幅で再測定', 'DETECTOR',4)
    source=[r for r in read('ensemble_epochs.csv.gz') if r['test_id']==KEY and r['method']=='pc4']
    source.sort(key=lambda r:int(r['sector']))
    assert len(source)==7 and all(r['status']=='measured' for r in source)
    later=[r for r in read('coeval_epochs.csv.gz') if r['stage']=='direct' and r['test_id']==KEY]
    others=[r for r in read('ensemble_fits.csv.gz') if r['test_id']==KEY]
    summary=[q for q in read('ensemble_summary.csv.gz') if q['method']=='pc4' and q['subset']=='clean']
    result=one(summary,test_id=KEY,regression='raw')
    assert sum(int(q['paired']) for q in source)==len(others)
    section(f,.809,'各回の比較星と対象の局所 S/N',f"比較星は延べ {len(others)} 件　　橙線は中央値　　横軸は 0 付近を拡大（asinh）")
    a=axes(f,.125,.559,.541,.218,'Local S/N   (PC4)',False)
    a.axvline(0.,lw=.75,color=SLATE,zorder=0)
    # Spread out the central controls and retain the outliers at the edges.
    a.set_xscale('asinh',linear_width=1.5)
    a.set(xticks=[-12,-6,-3,-1,0,1,3,6],xticklabels=['−12','−6','−3','−1','0','1','3','6'])
    ticks=np.arange(len(source))[::-1]
    sectors=[r['sector'] for r in source]
    a.set(yticks=ticks,yticklabels=['S'+s for s in sectors],ylim=(-.5,6.5))
    for x,label in [(.779,'正の比較星'),(.923,'対象以上')]:
        text(f,x,.783,label,8.,MUTED,'right')
    pooled=[]
    for i,r in zip(ticks,source,strict=True):
        s=r['sector']
        v=vector([q for q in others if q['sector']==s],'pc4')
        m=float(r['common'])
        z=float(r['target'])
        assert len(v)==int(r['paired']) and np.isclose(m,np.median(v))
        assert np.sum(v>=z)==int(r['ge']) and np.sum(v>0)==int(r['positive'])
        jitter=np.mod(np.arange(len(v))*.618,1.)*.52-.26
        a.scatter(v,i+jitter,s=8,lw=0,color=SLATE,alpha=.57)
        a.plot([m,m],[i-.34,i+.34],color=CLAY,lw=1.7)
        a.scatter(z,i,color=SEA,marker='D',s=24,lw=.55,edgecolor='white',zorder=6)
        y=.559+(i+.5)*.218/7.
        text(f,.779,y,r['positive']+' / '+r['paired'],9,INK,'right',jp=False)
        text(f,.923,y,r['ge'],9,INK,'right',jp=False)
        ref=one(later,sector=s)
        if ref['bright']=='True':
            pooled.append(s)
    q=one(source,sector=9)
    note(f,.499,['緑のひし形が対象。灰色は 4 分角以上離れた比較星。近い順に最大 40 星を選び、同じ露光で測れた組を表示。',
               f"S9 では {q['paired']} 星中 {q['positive']} 星が正。比較星の中央値 {float(q['common']):+.2f} 以上になったのは、別時刻の {q['common_ge']} / {q['controls']} 回。",
               '各星で主成分 4 個を差し引いた局所測光を行い、同じセクターの他の時刻の散らばりで割った。'])
    line(f,.412)
    section(f,.384,'共通の変動を引いた後の強さ','同じ時刻の測光を 3 通りで比較')
    for x,label in [(.066,'補正法'),(.523,'正の回数'),(.704,'合算 S/N'),(.931,'最大の 1 回を除外')]:
        text(f,x,.345,label,8.6,MUTED,'left' if x<.1 else 'right')
    for j,(key,label) in enumerate([('raw','補正前'),('median','比較星の中央値を引く'),('trained','別時刻で比例係数を推定')]):
        r=one(summary,test_id=KEY,regression=key)
        y=.312-.032*j
        text(f,.066,y,label,9.,INK)
        text(f,.523,y,r['positive']+' / '+r['used'],9.,INK,'right',jp=False)
        text(f,.704,y,f"{float(r['snr']):.2f}",9.5,SEA,'right',bold=True,jp=False)
        text(f,.931,y,f"{float(r['drop']):.2f}",9.5,TEXT,'right',jp=False)
    note(f,.204,[f"中央値が正なのは {result['common_positive']} / {result['used']} 回。共通成分を引いても対象には小さな増光が残る。",
              '複数の測光データ製品を含む、より広い比較でも同時刻の変動を調べた。',
              'S'+'、S'.join(pooled)+' では全比較星か同じ測光製品の組に増光側の偏りがある。',
              'この印は中央値が 0.65 以上、または 3 を超える星が 16% 以上のときにつく（比較 12 星以上）。',
              '変動の一部は検出器内で共有される。補正後に残る光が対象星のレンズ現象かは未確定。'])
    return f


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'chord_report'
    dest.mkdir(parents=True,exist_ok=True)
    pins={}
    @lru_cache(maxsize=None)
    def read(name):
        folder=CAT
        if preview:
            for label in ('chord_controls','chord_activity','chord_timing','chord_test','chord_field','direct_red','scan_tests','image_ensemble','coeval'):
                p=OUT/'smoke'/label
                if (p/name).is_file():
                    folder=p
                    break
        return [r for r in source(folder/name,pins) if name!='census.csv.gz' or r['tic_id']==TIC]
    meta=dict(CreationDate=datetime(2026,12,24,tzinfo=timezone.utc),Title='Selection 6 | TIC 382302753')
    path=(dest if smoke else CAT)/('tic'+TIC+'.pdf')
    with PdfPages(path,metadata=meta) as pdf:
        for make in (signals,shifted,astrometry,detectors):
            fig=make(read)
            pdf.savefig(fig)
            plt.close(fig)
    dump(dest/'checks.json',dict(inputs=pins,summary=dict(pages=4),files={path.name:sha(path)},font=sha(FONT)))
    print('Pages',4,'inputs',len(pins),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
