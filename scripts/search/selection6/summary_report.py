"""Eighteen-page reading guide to the disjoint Selection 6 samples and tests."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from datetime import datetime, timezone

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from . import CAT,OUT,load,dump,sha
from .catalog import write
from .epoch_checks import pin
from .overview import plt,rows,text,line,FONT,INK,SEA,BLUE,CLAY,SLATE,GRID,MUTED,TEXT

PALE = '#edf5f5'
COOL = '#eff4f8'
WARM = '#fcf2eb'
METHODS = {'isolated':[1000,3000,5000], 'periodic':[300,1000,3000]}
LABEL = dict(primary='主標本',supplement='明るい星などの追加',faint='暗い星の追加',edge='選択の境界付近')
REFERENCE = ['272090787','382044802','52869343','63082902']


def box(f,x,y,w,h,color):
    f.add_artist(Rectangle((x,y),w,h,facecolor=color,edgecolor='none',
                           transform=f.transFigure,zorder=-4))


def num(f,x,y,val,color=INK,size=9,ha='right',bold=False):
    text(f,x,y,val,size,color,ha,bold,jp=False)


def page(i,title,desc,preview):
    f=plt.figure(figsize=(8.27,11.69))
    text(f,.063,.957,'SELECTION   6      /      GAIA  DR4     +     TESS',9,SEA,bold=True,jp=False)
    num(f,.937,.957,f'OPENORBIT   2.4           {i:02d}   /   18',MUTED,8.4)
    line(f,.939,.063,.937)
    text(f,.063,.901,title,18.8)
    text(f,.063,.864,desc,9.5,MUTED)
    line(f,.052,.063,.937)
    num(f,.063,.032,'GaiaTessSLB    /    openorbit_20261223',MUTED,7.8,'left')
    if preview:
        text(f,.937,.032,'検算用の部分標本',7.9,CLAY,'right')
    else:
        text(f,.937,.032,'探索段階の結果　　同じ星の複数の検出は独立ではない',7.9,MUTED,'right')
    return f


def bar(f,x,y,width,fraction,color,h=.009):
    assert 0.<=fraction<=1.
    box(f,x,y-h/2,width,h,COOL)
    box(f,x,y-h/2,width*fraction,h,color)


def metric(f,x,y,value,label,col=INK):
    num(f,x,y,value,col,17,'left',True)
    text(f,x,y-.031,label,8.7,MUTED)


def title(f,y,name,desc=''):
    text(f,.063,y,name,11.6,SEA)
    if desc:
        text(f,.937,y,desc,8.1,MUTED,'right')


def census(g,preview):
    a,b,d = g['all'],g['new'],g['no_nss_solution']
    prior = g['previously_listed']
    f=page(1,'OpenOrbit で広げた自己重力レンズ連星の探索',
           '対照 4 星を再検出。新たな確定例はない。TIC 274625582 を追観測で優先し、NSS 解なしの 56033923 は保留。',preview)
    metric(f,.063,.807,f"{a['targets']:,}",'選んだ天体数')
    metric(f,.349,.807,f"{b['targets']:,}",'Selection 1〜5 になかった星',SEA)
    metric(f,.673,.807,f"{d['targets']:,}",'調べた DR4 NSS 各表に解なし',CLAY)
    w = .874*b['targets']/a['targets']
    box(f,.063,.719,w,.024,SEA)
    box(f,.063+w,.719,.874-w,.024,SLATE)
    text(f,.063,.698,f"新規　{100*b['targets']/a['targets']:.1f}%　うち {b['with_data']:,} 天体を測光",9.1,SEA)
    text(f,.937,.698,f"既出　{prior['targets']:,} 天体　うち {prior['prior_photometry']:,} 天体に以前の測光",9.1,TEXT,'right')
    line(f,.671,.063,.937)
    title(f,.64,'重複を除いた標本','Gaia DR4 source_id で照合。右端は天体・セクター組の総数。')
    xx=[.063,.417,.585,.756,.937]
    for j,(x,s) in enumerate(zip(xx,['選択','全体','新規','測光あり','天体・セクター組'])):
        text(f,x,.601,s,8.6,MUTED,'right' if j else 'left')
    line(f,.586,.063,.937)
    parts=[k for k in LABEL if k in g]+['all']
    for i,k in enumerate(parts):
        y=.564-.034*i
        r=g[k]
        if k=='all':
            box(f,.052,y-.016,.896,.032,PALE)
        text(f,.063,y,LABEL.get(k,'合計'),9.1,INK)
        for x,field in zip(xx[1:],['targets','new_source','with_data','total_sectors']):
            num(f,x,y,f"{r[field]:,}",SEA if field=='new_source' else INK,9.3,bold=k=='all')
    text(f,.063,.390,f"測光ありは {a['with_data']:,} 天体。観測位置の再点検で {a['added_sectors']:,} 組を追加。"
                         f"利用できるデータがない {a['unmeasured']:,} 天体は未測定。",8.5,TEXT)
    title(f,.343,'どの範囲で NSS から漏れていたか','各行は上の行に含まれる。合計しない。')
    for i,(key,name) in enumerate([('no_astro_two_body','位置観測の二体軌道なし'),
                                 ('no_astro_multiple_or_acceleration','多重軌道・加速度解もなし'),
                                 ('no_nss_solution','他の NSS 解もなし'),
                                 ('no_nss_solution_or_multiplicity','多重性の印もなし')]):
        r=g[key]
        y=.299-.041*i
        text(f,.063,y,name,9.3,CLAY if i==2 else TEXT)
        bar(f,.336,y,.392,r['targets']/g['no_astro_two_body']['targets'],CLAY if i==2 else SLATE,.016)
        num(f,.828,y,f"{r['targets']:,}",CLAY if i==2 else INK,9.5,bold=i==2)
        num(f,.937,y,f"{100*r['targets']/a['targets']:.1f}%",MUTED,8.5)
    line(f,.148,.063,.937)
    text(f,.063,.126,'「NSS 解なし」では、分光の傾向・分解された対・変光誘起運動などの表も照合。単一星フラグとは区別した。',8.4,TEXT)
    text(f,.063,.103,f"この群は全て過去の標的リスト外。以前の標的で周期が 1% を超えて変わった星は {a['prior_period_diff']:,} 天体。",8.4,TEXT)
    text(f,.063,.080,'約 414 万軌道から選別。別表だけの 4 星は集計外。セクター 111 は 2026 年 12 月 9 日までの部分測光。',8.4,MUTED)
    return f


def recoveries(files):
    terms=defaultdict(Counter)
    for file in files:
        for r in rows(file):
            if r['mag']!='-1' or r['subset'] not in ('all','no_nss'):
                continue
            method=r['method']
            for level in METHODS[method]:
                group=terms[method,r['subset'],level]
                for key in ('selected','usable','preexisting','tested'):
                    group[key]+=int(r[key])
                group['recovered']+=int(r['recovered_'+str(level)])
    result=[]
    for (method,label,amp),q in sorted(terms.items()):
        assert q['tested']+q['preexisting']==q['usable']<=q['selected']
        assert 0<=q['recovered']<=q['tested']
        result.append(dict(method=method,subset=label,ppm=amp,**q))
    assert len(result)==12
    return result


def coverage(g,probes,preview):
    n=g['no_nss_solution']
    f=page(2,'NSS 解のない星で、どこまで見えたか',
           '光度曲線があっても、合の瞬間に観測しているとは限らない。軌道と実際の観測の重なりを調べた。',preview)
    title(f,.809,'増光を観測できる機会','右端は NSS 解なしの全標的に対する割合')
    items=[('with_data','測光あり（補完分を含む）'),('original_data','当初の探索に測光あり'),
           ('geometric','増光を許す軌道標本あり'),('at_least_one_window','1回以上の観測機会'),
           ('at_least_two_windows','2回以上の観測機会')]
    for i,(key,label) in enumerate(items):
        v=n[key]
        y=.759-.046*i
        color=SEA if i>=3 else SLATE
        text(f,.063,y,label,9.2,TEXT)
        bar(f,.335,y,.394,v/n['targets'],color,.018)
        num(f,.833,y,f'{v:,}',color,10,bold=True)
        num(f,.937,y,f"{100*v/n['targets']:.1f}%",MUTED,9)
    text(f,.063,.526,'同じ軌道標本で条件を満たす観測が1組でもあれば数えた。機会の数は実際の通過回数を表さない。',8.6,TEXT)
    text(f,.063,.502,'軌道の試行は各星4,096回。どちらの星が手前に来るかの不定性も考慮した。観測機会は当初の測光で集計。',8.6,MUTED)
    line(f,.473,.063,.937)
    title(f,.442,'模擬パルスの回収','NSS 解なしの注入標本　　回収数 / 有効な試行数')
    selected = [r for r in probes if r['subset']=='no_nss']
    for i,(mode,description) in enumerate([('isolated','単発試験　周期 50 日以上'),('periodic','周期試験　周期 50 日未満')]):
        x=.063+i*.461
        text(f,x,.396,description,9.7,INK)
        for j,row in enumerate(t for t in selected if t['method']==mode):
            y=.348-j*.055
            value=row['recovered']/row['tested']
            num(f,x,y,f"{row['ppm']:,} ppm",MUTED,8.5,'left')
            bar(f,x+.115,y,.17,value,(SEA,BLUE)[i],.016)
            num(f,x+.405,y,f"{row['recovered']:,} / {row['tested']:,}",INK,8.7)
            num(f,x+.115,y-.017,f"{100*value:.1f}%",(SEA,BLUE)[i],7.5,'left')
    line(f,.195,.063,.937)
    text(f,.063,.168,'回収率の読み方',10.4,SEA)
    text(f,.063,.14,'処理済み測光に模擬信号を加え、同じ探索を実行。時刻が測れず試験できない例と元からの検出を除いた。',8.5,TEXT)
    text(f,.063,.117,'これは指定した高さ・幅・観測条件の検出試験。画像での増光源の同定や、その後の候補選別の効率は含まない。',8.5,TEXT)
    text(f,.063,.094,'明るさや周期で層別に選んだ試験標本の単純集計であり、母集団の存在率を推定するための重みは付けていない。',8.5,MUTED)
    return f

def consistency(tests, events, controls, eclipse, swept, preview):
    n, = [r for r in tests if float(r['local_snr'])==2. and float(r['delta_chi2'])==9.]
    q = {r['event_id']:r for r in events}
    assert len(q)==int(n['all_clocks'])
    count = int(n['combined_sources'])
    f=page(3,'同じ周期と時刻で反復するか',
           '当初の光度曲線で抽出した反復候補について、最も強い1回への依存、増光の形、Gaia 軌道との一致を調べた。',preview)
    title(f,.81,'段階ごとに残る天体数','複数の周期・時刻を試した星は、ひとつの組が全条件を満たすときに1回数えた。')
    for j,(key,name) in enumerate([('all','画像再測光の対象'),('repeat','最強回を除き、残りの S/N が 2 以上'),
              ('sides','さらに前後それぞれとの差の S/N が 2 以上'),('combined','さらに増光時刻を課した Gaia 解で Δχ² が 9 以下')]):
        k=int(n[key+'_sources'])
        y=.755-j*.043
        color=SEA if j==3 else SLATE
        text(f,.063,y,name,9.3,TEXT)
        bar(f,.509,y,.31,k/int(n['all_sources']),color,.015)
        num(f,.927,y,f'{k:,}',color,11,bold=True)
    text(f,.063,.579,'近い減光を除いて再測光。前後との比較では画像から測った光量に時間方向の多項式を当てていない。',8.5,MUTED)
    text(f,.063,.556,'境界値は結果を見てから選んだ点検用の目安。偽陽性の確率や、新天体の発見基準としては使えない。',8.5,MUTED)
    line(f,.53,.063,.937)
    title(f,.501,'対照4天体は全て再検出','振幅と正の回数は初回の検出幅。右2列は画像測光による確認。')
    xx=[.063,.332,.501,.667,.816,.932]
    for j,(x,name) in enumerate(zip(xx,['TIC','周期（日）','正 / 有効','振幅（ppm）','除外後 S/N','両側 S/N'])):
        text(f,x,.463,name,8.3,MUTED,'right' if j else 'left')
    for j,tic in enumerate(REFERENCE):
        r=controls[tic]
        e=q[r['event_id']]
        assert e['combined_check']=='True'
        y=.425-.043*j
        if j%2==0:
            box(f,.052,y-.019,.896,.038,COOL)
        num(f,.063,y,tic,INK,9.3,'left',True)
        num(f,.332,y,f"{float(r['period_days']):.5f}")
        num(f,.501,y,f"{r['positive']} / {r['cycles']}")
        num(f,.667,y,f"{float(r['raw_ppm']):,.0f} ± {float(r['err']):.0f}")
        num(f,.816,y,f"{float(e['masked_other_snr']):.2f}",SEA,9.5,bold=True)
        num(f,.932,y,f"{float(e['both_sides_snr']):.2f}",SEA,9.5,bold=True)
    text(f,.063,.257,'上2件は SLB5 と SLB6、下2件は Selection 5 の暫定候補。「両側」は前後それぞれとの S/N の小さい方。',8.4,TEXT)
    text(f,.063,.234,'TIC 63082902 では、小惑星 (71543) の通過と重なる S46 の1回を外しても、検出幅で残る7回が全て正。',8.4,TEXT)
    assert {r['tic_id'] for r in events if r['combined_check']=='True'}>=set(REFERENCE)|{'198382838'}
    m, = [r for r in eclipse if r['event_id']=='1434121435908310784_stack_geometry'
          and r['estimator']=='pc4' and r['nominal']=='True']
    line(f,.204,.063,.937)
    a=one(swept,event_id='6193036111447842304_periodic',sector=64)
    assert {r['tic_id'] for r in events if r['combined_check']=='True'}==set(REFERENCE)|{'198382838','101774986'}
    title(f,.174,'対照以外の2天体は食と小惑星の影響',f"上の条件を通過した {count} 天体のうち、NSS 解なしは {n['no_nss_sources']} 天体")
    text(f,.063,.139,f"TIC 198382838　　約 22% 暗くなる主食と副食を測り、その時刻から除外範囲を決めると S/N {float(m['snr']):.2f}。",8.8,TEXT)
    text(f,.063,.114,f"TIC 101774986　　S64 の画像に小惑星 (45232) の軌跡を加えて測ると S/N は {float(a['raw_snr']):.2f} から {float(a['variable_snr']):.2f} に低下。",8.8,TEXT)
    text(f,.063,.081,"閾値別の集計は repeat_sensitivity.csv、検証図は dip_masks.pdf と faint/tic101774986.pdf に収録。",8.5,MUTED)
    return f


def examples(clocks, blend, season, phases, get, preview):
    f=page(4,'初回に保留した 3 天体の再評価',
           '新規は過去の標的リスト外を指す。初回の判定を残し、追加の分光・画像検査が示す制約を併記した。',preview)
    key = '1421967331295575424_stack_all'
    event = next(r for r in clocks if r['event_id']==key)
    assert event['new_source']=='True' and event['no_nss_solution']=='False'
    star = [r for r in blend if r['event_id']==key and r['case']=='remote4_nominal']
    obj, = [r for r in star if r['primary']=='True']
    title(f,.808,'TIC 232617745　　新規標的、NSS 軌道あり','P = %.3f 日'%float(event['period_days']))
    text(f,.063,.769,'3回とも正だが、最強回と近傍2星の扱いで結果が変わる。下図は検出時のパルス幅での測定。',9.1,TEXT)
    tests=[('3回の合計',float(event['pc4_snr'])),('最大の1回を外す',float(event['pc4_other_snr'])),
           ('近傍星と同時に測る',float(obj['snr']))]
    for j,(label,z) in enumerate(tests):
        y=.724-.041*j
        text(f,.063,y,label,9.1,TEXT)
        bar(f,.302,y,.287,z/5.,CLAY if j==0 else SLATE,.016)
        num(f,.663,y,f'{z:.2f}',INK,9.6,bold=True)
    text(f,.649,.755,'S/N',7.7,MUTED,'center',jp=False)
    box(f,.705,.619,.231,.129,PALE)
    text(f,.821,.72,'3星同時測光の標的振幅',8.2,MUTED,'center')
    num(f,.821,.68,f"{float(obj['ppm']):,.0f} ± {float(obj['error']):,.0f}",SEA,12,'center',True)
    num(f,.821,.651,'ppm',MUTED,8.4,'center')
    re, = [r for r in phases if r['event_id']==key and r['sign']=='1']
    text(f,.063,.591,f"位相をずらして周期と幅を選び直した {int(re['shifts']):,} 回のうち、元と重ならず3回以上測れたのは {int(re['enough']):,} 回。",8.6,TEXT)
    text(f,.063,.568,f"別の共通幅で画像を測ると、元の S/N {float(re['snr']):.2f} 以上は {re['pc4_ge']} 回。標的を選ぶ過程は含まない。",8.6,MUTED)
    v,c=spectra(get,'232617745',key)
    box(f,.051,.438,.898,.101,WARM)
    text(f,.067,.515,'追加の分光検査で優先度を下げた',9.6,CLAY)
    text(f,.067,.485,f"伴星が手前なら予測 K は {float(v['expected_k']):+.1f} km/s。Gaia の {c['n']} 本のスペクトルが示す変化は {float(c['free_k']):+.1f} km/s と逆向き。",9.3,INK)
    text(f,.067,.457,f"予測の向きが逆向きよりよく合う再標本化は {v['predicted_above_reversed']} / {int(v['trials']):,} 回。旧資料の次回予測は分光検査前のもの。",8.25,TEXT)
    title(f,.389,'TIC 274625582　　新規標的、NSS 軌道あり','初回の周期　40.75249 日')
    z, = [r for r in season if r['product']=='PRF_mask' and r['direction']=='positive']
    text(f,.063,.351,'初回は 6 回のうち 5 回が正。観測時期を順に外して予測した画像の合算は次の通り。',9.1,TEXT)
    text(f,.063,.327,f"{float(z['height_ppm']):+.0f} ± {float(z['height_error']):.0f} ppm。Gaia で時刻を絞った再探索では 12 回が正となり、優先度を上げた（8 ページ）。",9.1,TEXT)
    line(f,.298,.063,.937)
    title(f,.265,'TIC 425703690　　Selection 5 でも検出','S5-0182')
    text(f,.063,.229,'同じ単発増光が再検出された。近傍星との分離と背景補正に不確かさがあり、反復は未確認。',9.1,TEXT)
    text(f,.063,.205,'増光中の216枚は全て追加の画像安定性条件を外れた。時刻を合わせた Gaia 解は外れ値の扱いに依存する。',8.8,TEXT)
    line(f,.173,.063,.937)
    text(f,.063,.143,'詳細な観測図と時刻',9.3,SEA)
    text(f,.063,.117,'gaia_spectra.pdf　　tic232617745.pdf　　followup_274625582.pdf　　revisited.pdf',9,TEXT)
    text(f,.063,.089,'NSS 解なしの標本は without_nss.csv、個別判断は各標本の dispositions.csv、図は atlas.pdf を参照。',8.5,MUTED)
    return f

def one(data,**match):
    q,=[r for r in data if all(r[k]==str(v) for k,v in match.items())]
    return q


def spectra(get,tic,stem):
    v=one(get('ca_spectra','ca_orbits.csv.gz'),tic_id=tic,mode='central',origin=stem)
    q=one(get('ca_spectra','ca_comparisons.csv.gz'),model=v['model'],subset='full')
    assert v['used']==q['n'] and v['status']=='measured'
    return v,q


def direct_search(get,preview):
    f=page(5,'画像から光度曲線を作り直して探す',
           '元画像からの測光、Gaia 分光の暫定軌道、長周期の重ね合わせを追加点検。3 ページ目とは探索の手順が異なる。',preview)
    data=get('follow_review','follow_sensitivity.csv')
    tables=[one(data,sample=k,stage='all',sign=1,min_z=2.,max_delta=9.) for k in ['all','new','no_nss']]
    title(f,.812,'再測光した星のうち、いくつ残るか','同じ周期・時刻・幅に限って検査結果を結合')
    for x,label in zip([.063,.611,.761,.929],['条件を順に追加','全標本','新規','NSS 解なし']):
        text(f,x,.771,label,8.7,MUTED,'left' if x<.1 else 'right')
    steps=[('total','増光側の点検対象'),('joint','2 通りの画像測光で合算 S/N が 3 以上'),
           ('repeat','両方で最強の 1 回を除外後も S/N が 2 以上'),
           ('sides','前後の基準光度との比較でも S/N が 2 以上'),
           ('timed','Gaia 時系列で同じ周期・時刻を検査できた'),
           ('clock','その周期と時刻に固定しても Δχ² が 9 以下')]
    for j,(field,label) in enumerate(steps):
        y=.729-j*.041
        if j%2==0:
            box(f,.052,y-.018,.896,.036,COOL)
        text(f,.063,y,label,9,TEXT)
        for x,r in zip([.611,.761,.929],tables):
            num(f,x,y,r[field+'_stars'],SEA if x>.9 else INK,10.1,bold=j==5)
    c=tables[0]
    text(f,.063,.481,'時間相関を含めた測光と、周辺の減光を除いた局所測光を比較。前後の基準光度は近くと遠くの2通り。',8.5,TEXT)
    text(f,.063,.457,f"基準光度の条件を使わず、反復と軌道の一致まで求めると対照 {c['repeat_clock_controls']} / 4 星を回収。"
                     f"全条件では {c['clock_controls']} / 4 星。",8.5,TEXT)
    text(f,.063,.433,'この表は選別の感度を示す。軌道の品質、食、近傍星、移動天体、分光の判定は別に必要。',8.5,MUTED)
    line(f,.410,.063,.937)
    title(f,.379,'NSS 解なしで見つかった短周期の例','Gaia の Ca II 吸収線を重ねて速度変化も検査')
    tab=get('follow_review','follow_review.csv.gz')
    xx=[.063,.332,.491,.639,.782,.928]
    for x,txt in zip(xx,['TIC','周期（日）','合算 S/N','最強回を除外','予測 K','分光の K']):
        text(f,x,.337,txt,8.5,MUTED,'left' if x<.1 else 'right')
    for j,(tic,key) in enumerate([('193869596','direct_1346573574165764224_periodic'),
                                  ('408388950','direct_172131848160683904_coherent')]):
        m=one(tab,stage='direct',test_id=key)
        orbit,d=spectra(get,tic,key)
        assert m['no_nss_solution']=='True' and m['new_source']=='True'
        y=.299-j*.038
        num(f,xx[0],y,tic,INK,9.2,'left',True)
        for x,v in zip(xx[1:],[f"{float(m['period_days']):.5f}",f"{float(m['snr']):.2f}",
                               f"{float(m['drop1']):.2f}",f"{float(orbit['expected_k']):.1f}",f"{float(d['free_k']):+.1f}"]):
            num(f,x,y,v,CLAY if x>.76 else INK,9.3,bold=x>.76)
    text(f,.063,.216,'S/N は時間相関を含めた測光。右2列は km/s。暗い伴星の中心通過を仮定し、増光時に伴星が手前の向きを正とした。',8.4,TEXT)
    text(f,.063,.191,'どちらも軌道から予想される大きな速度変化は見えない。後者の S70 の単発増光は上の周期と異なる時刻にある。',8.4,TEXT)
    line(f,.161,.063,.937)
    text(f,.063,.132,'結果を調べる',9.5,SEA)
    text(f,.063,.107,'星と時刻ごとの数値は follow_review.csv.gz、基準を変えた件数は follow_sensitivity.csv。',8.6,TEXT)
    text(f,.063,.082,'Gaia の分光・測光は gaia_spectra.pdf、食の影響は eclipse_checks.pdf、天体別検索は index.html を参照。',8.6,MUTED)
    return f


def strongest(get,preview):
    tic='382302753'
    key='direct_4766375351563534336_stack_all'
    hits=get('follow_review','follow_review.csv.gz')
    q=one(hits,test_id=key,stage='direct')
    assert q['no_nss_solution']=='True' and q['new_source']=='True' and int(q['flag_bits'])&8
    orbital,ca=spectra(get,tic,key)
    f=page(6,'TIC 382302753　半年周期の信号を点検',
           'NSS 解なし。小さな増光が重なるが、前ページの基準では測光法で結果が変わり、自己レンズ連星かは未確定。',preview)
    metric(f,.063,.803,f"{float(q['period_days']):.6f} d",'TESS で選択した周期')
    metric(f,.403,.803,f"{float(q['duration_days'])*24:.2f} h",'探索に使った幅',SEA)
    metric(f,.696,.803,f"{float(q['fixed_delta']):.2f}",'Gaia の時刻・周期固定 Δχ²',CLAY)
    line(f,.737,.063,.937)
    title(f,.706,'同じ 7 回の測光を比較','幅と周期を固定。点線はゼロ、線分は測光誤差。')
    w=one(get('chord_field','wide_chord_summary.csv'),index=0,method='pc4',sources='bright',
          sample='all',sky_terms=6,half=1.3,member='target')
    values=[('広い画像で局所測光',w['ppm'],w['error'],w['positive'],w['n']),
            ('小さい画像で相関を考慮',q['amplitude'],q['uncertainty'],q['positive'],q['available']),
            ('小さい画像で減光を除外',q['mask_pc4_ppm'],q['mask_pc4_error'],q['mask_pc4_positive'],q['mask_measured'])]
    for x,txt in [(.063,'測光法'),(.635,'正 / 有効'),(.932,'相対振幅（ppm）')]:
        text(f,x,.67,txt,8.5,MUTED,'left' if x<.1 else 'right')
    a=f.add_axes((.334,.529,.218,.127))
    a.set_xlim(-300,3100)
    a.set_ylim(-.5,2.5)
    a.set_yticks([])
    a.set_xticks([])
    a.axvline(0,color=SLATE,lw=1,ls=':')
    for j,(label,val,err,k,n) in enumerate(values):
        assert int(n)==7
        y=.635-.0423*j
        col=SEA if j==0 else SLATE
        text(f,.063,y,label,8.8,TEXT)
        num(f,.635,y,f'{k} / {n}')
        num(f,.925,y,f'{float(val):,.0f} ± {float(err):,.0f}',col,9.4,bold=True)
        a.errorbar(float(val),2-j,xerr=float(err),color=col,fmt='o',ms=5,capsize=2,lw=1.4)
    text(f,.063,.502,f"増光幅に合わせた白色矮星モデルのピークは約 {float(w['expected_ppm']):.0f} ppm。4.66 秒角離れた星と分離しにくい。",8.7,TEXT)
    line(f,.477,.063,.937)
    title(f,.447,'判断を保留した理由','多くの周期や時刻を試すと偶然そろうこともある')
    cases=get('direct_null','direct_null.csv.gz')
    raw=one(cases,tic_id=tic,subset='positive_all')
    geo=one(cases,tic_id=tic,subset='positive_geometry')
    hold=one(get('stack_holdout','stack_holdout_summary.csv'),tic_id=tic,partition='season',subset='positive_all')
    reasons=[
        f"4 観測期を順に外して予測すると、外した側では {hold['positive']} / {hold['tested']} 回が正。残る側で探索閾値を超えたのは {hold['above']} / 4 期。",
        f"別の時刻で周期も選び直し、同等以上が {raw['ge']} / {int(raw['trials']):,} 回。選んだ軌道サンプルのままでは星面を横切らない。",
        f"星面を横切る試行に限ると、対照の {100*float(geo['tail']):.1f}% が同等以上。走査則の警告があり、半年周期の系統誤差と区別しにくい。",
        f"中心通過を仮定した予測 K は {float(orbital['expected_k']):.1f} km/s。分光は {float(ca['free_k']):+.1f} km/s だが、再標本化では符号も確定しない。"]
    for j,txt in enumerate(reasons):
        text(f,.063,.407-.031*j,txt,8.5,TEXT)
    next_visit=one(get('chord_timing','chord_timing_future.csv'),cycle=19,model='selection')
    assert next_visit['detector']==next_visit['aberrated']=='False'
    t=datetime.fromisoformat(next_visit['jst'])
    box(f,.052,.162,.896,.114,WARM)
    text(f,.067,.248,'仮の周期を延長した次の中心時刻　　日本時間（地心）',8.9,CLAY)
    text(f,.067,.217,f"{t:%Y年%m月%d日　%H:%M}　　時刻は測光法や再フィットで半日ほど動く。",10.5,INK)
    text(f,.067,.187,'予定の TESS 視野外。確認には前後の光度を含む観測と、近傍星を分離した測光が必要。',8.6,TEXT)
    text(f,.063,.119,'全観測の図と対照試験は tic382302753.pdf、速度変化と独立の測光検査は gaia_spectra.pdf を参照。',8.6,SEA)
    text(f,.063,.089,'これらの統計は同じ天体・観測を再利用した条件付きの点検値。全探索を通した誤検出率を表さない。',8.5,MUTED)
    return f


def physical(get,preview):
    f=page(7,'Gaia から合の時刻を予測し、画像を再探索',
           '初回の反復・単発などで残った 1,080 星で、TESS の増光時刻を使わずに Gaia の観測を再フィットした。',preview)
    groups=get('lens_review','lens_counts.csv')
    data=get('lens_review','lens_review.csv.gz')
    all_stars=one(groups,sample='all',sign=1)
    if not preview:
        assert int(all_stars['stars'])==938
    title(f,.813,'1 星につき増光と減光を別々に選ぶ','各行は天体数。新規と NSS 解なしには重なりがある。')
    fields=['stars','available','baseline','scaled','forecast']
    xpos=[.063,.352,.496,.65,.79,.931]
    for x,k in zip(xpos,['標本','対象','測定','反復・形状','振幅','季節予測']):
        text(f,x,.772,k,8.5,MUTED,'left' if x<.2 else 'right')
    for i,(sample,sign,label) in enumerate([('all',1,'全体の増光'),('reference',1,'対照 4 星'),
                                  ('new',1,'新規標的'),('no_nss',1,'NSS 解なし'),
                                  ('other',1,'対照を除く増光'),('other',-1,'対照を除く減光')]):
        q=one(groups,sample=sample,sign=sign)
        y=.738-.033*i
        if i in (1,3,5):
            box(f,.052,y-.015,.896,.031,COOL)
        col=SEA if i==4 else (CLAY if i==3 else INK)
        text(f,.063,y,label,8.8,col)
        for x,k in zip(xpos[1:],fields):
            num(f,x,y,q[k],col,9.4,bold=k=='forecast')
    text(f,.063,.529,'反復・形状　3 回以上あり、時間相関や逆符号の信号を考慮しても S/N 3 以上、最強回を外しても 2 以上。',8.4,TEXT)
    text(f,.063,.504,'さらに前後の比較で各 S/N 1 以上、周期・時刻を固定した Gaia の Δχ² が 9 以下。振幅は予測の 0.33〜3 倍。',8.4,TEXT)
    text(f,.063,.479,'季節予測　時期ごとに除外して予測した側でも 3 回以上、S/N 3 以上、最強回除外後 2 以上を要求した。',8.4,TEXT)
    text(f,.063,.454,'全体と予測の両方で、各星の時刻をずらし選び直した対照のうち同等以上の割合が 5% 以下のものを数えた。',8.4,TEXT)
    line(f,.429,.063,.937)
    title(f,.398,'同じ探索で得たピークの高さと時刻の再現性','粗い格子での測定。周期を正確に知る場合とは異なる。')
    xs=[.063,.339,.5,.688,.814,.93]
    for x,k in zip(xs,['TIC','周期（日）','正 / 測定','振幅（ppm）','全 S/N','予測 S/N']):
        text(f,x,.36,k,8.3,MUTED,'left' if x<.2 else 'right')
    for i,tic in enumerate(REFERENCE+['274625582','233168175','193869596']):
        row=one(data,sign=1,tic_id=tic)
        y=.328-.029*i
        col=SEA if row['forecast']=='True' else TEXT
        if i==4:
            box(f,.052,y-.014,.896,.028,PALE)
        num(f,xs[0],y,tic,col,9.1,'left',True)
        for x,v in zip(xs[1:],[f"{float(row['period_days']):.5f}",f"{row['positive']} / {row['measured']}",
                            f"{float(row['ppm']):,.0f} ± {float(row['error']):,.0f}",f"{float(row['z']):.2f}",
                            f"{float(row['held_z']):.2f}"]):
            num(f,x,y,v,col,9.1,bold=x>.91)
    text(f,.063,.11,'上 4 星は対照。下 2 星は NSS 解なし。TIC 233168175 は 4 回が正でも時期を外すと信号が弱まる。',8.5,TEXT)
    text(f,.063,.083,'時刻・振幅を試した後の診断。星の選択、周辺の食、軌道の信頼性は別に確認する。全行は lens_review.csv.gz。',8.3,MUTED)
    return f


def candidate(get,preview):
    f=page(8,'追観測を優先する TIC 274625582',
           '新規標的。DR4 には位置と視線速度を用いた NSS 解がある。周期を絞り直すと、12 回とも正の信号が残る。',preview)
    data=get('lead_dynamics','lead_orbits.csv')
    m=one(data,model_id='valid.dense.chord')
    h=one(get('lead_dynamics','lead_orbit_held.csv'),velocity='valid',prescription='chord')
    free=one(data,model_id='valid.free.free_i')
    initial=one(get('lens_review','lens_review.csv.gz'),tic_id='274625582',sign=1)
    metric(f,.063,.806,f"{float(m['period_days']):.6f} d",'再探索で選択した周期')
    metric(f,.391,.806,f"{float(m['width'])*24:.2f} h",'中心通過の幅',BLUE)
    metric(f,.663,.806,f"{float(m['expected']):.0f} ppm",'白色矮星を仮定した予測値',SEA)
    line(f,.745,.063,.937)
    title(f,.712,'時刻の決め方による違い','左は振幅と 1 標準誤差。破線はゼロ。')
    xs=[.063,.681,.803,.931]
    for x,k in zip(xs,['選択した時刻','振幅（ppm）','正 / 測定','S/N']):
        text(f,x,.668,k,8.5,MUTED,'left' if x<.2 else 'right')
    a=f.add_axes((.316,.461,.203,.18))
    a.set_xlim(-170.,450.)
    a.set_ylim(-.5,3.5)
    a.set_yticks([])
    a.set_xticks([])
    a.axvline(0,color=SLATE,lw=.9,ls='--')
    for i,(label,r,col) in enumerate([('Gaia 単独で最良',free,CLAY),('TESS 併用、初期格子',initial,SLATE),
                                    ('細かい格子、中心通過',m,SEA),('各時期を除外して予測',h,BLUE)]):
        y=.6185-.045*i
        text(f,.063,y,label,8.8,col)
        mu,e,z=[float(r[k]) for k in ['ppm','error','z']]
        a.errorbar(mu,3-i,xerr=e,color=col,fmt='o',ms=5,capsize=2,lw=1.4)
        num(f,xs[1],y,f"{mu:+.0f} ± {e:.0f}",col,9.5,bold=True)
        num(f,xs[2],y,f"{r['positive']} / {r['measured']}")
        num(f,xs[3],y,f"{z:+.2f}",col,9.5,bold=True)
    text(f,.063,.427,f"中心通過に合わせた Gaia の Δχ² は {float(m['delta']):.2f}。推定伴星質量 {float(m['companion_mass']):.2f} 太陽質量、主星の速度半振幅 {float(m['K']):.1f} km/s。",8.7,TEXT)
    text(f,.063,.401,'初期格子は周辺減光を含む簡略モデル。他の 3 行には主星の有限サイズ、遮蔽、光行時間を含めた。',8.4,TEXT)
    line(f,.376,.063,.937)
    title(f,.345,'発見を主張するには独立した観測が必要','時刻の予測にも同じ星の TESS データを使っている')
    p=one(get('lens_population','lens_population.csv.gz'),tic_id='274625582',sample='nonreference',
          polarity='rise',metric='forecast')
    text(f,.063,.309,f"初期格子で対照 4 星を除き、予測を評価できた {p['eligible']} 星で最大値を比較。同等以上は {int(p['group_ge']):,} / {int(p['group']):,} 回。",8.7,TEXT)
    text(f,.063,.283,'この比較は追跡対象を選んだ後のもの。時刻の格子を変えると予測精度が変わる。Gaia 単独の時刻では弱い。',8.5,TEXT)
    north=one(get('lead_resolve','lead_resolve_summary.csv.gz'),position=2,clock='dense',filter='zr')
    text(f,.063,.257,
      f"北 11 秒角の星が増光源なら約 {100*float(north['level']):.0f}% 必要。ZTF r では {100*float(north['measured']):+.1f}%（比較夜の散らばり {100*float(north['scatter']):.1f}%）。主星は飽和。",8.6,TEXT)
    w=sorted(get('lead_windows','lead_windows.csv'),key=lambda r:int(r['label_cycle']))
    a=w[0]
    b=next(r for r in w if r['dense_detector']=='True')
    assert a['dense_detector']=='False' and b['dense_sector']=='117'
    box(f,.051,.134,.898,.097,PALE)
    text(f,.068,.207,'仮の次回予測　　地心・日本時間、8 通りの測光モデルによる中心時刻の範囲',8.8,SEA)
    for y,r,label in [(.18,a,'TESS 視野外'),(.154,b,'TESS 視野内の最初の機会　S117')]:
        period=r['dense_jst'][:10].replace('-',' / ')+'　　 '+r['first_center_jst'][11:16]+' 〜 '+r['last_center_jst'][11:16]
        text(f,.067,y,period+'　　 '+label,9.2,INK)
    text(f,.063,.099,'詳細は followup_274625582.pdf。モデル間の幅は信頼区間を表さない。実際の露光は観測後に確認する。',8.5,TEXT)
    text(f,.063,.074,'個々の時刻と測光は index.html と lead_windows.csv に収録。候補として保留し、採用済みの結果は維持した。',8.4,MUTED)
    return f


def missing(get,preview):
    f=page(9,'NSS 解のない星で増光に見えたもの',
       '時刻をずらした試験で上位に来た周期信号と、小惑星の近くで見えた単発の信号を、元画像に戻って調べた。',preview)
    ranks=get('rank_frames','rank_clocks.csv')
    targets=[r for r in ranks if r['no_nss_solution']=='True' and r['sign']=='1' and
             float(r['rank_family_tail'])<=.01]
    profiles=get('rank_profiles','rank_shape_summary.csv.gz')
    residuals=get('rank_red','rank_red_summary.csv.gz')
    order=['103463045','281599057','398879802','172927062','142269053','440909981']
    assert len(targets)==len(order) and {r['tic_id'] for r in targets}==set(order)
    title(f,.811,'周期増光の上位 6 星','Gaia の時刻誤差内で探索。各星の 1,023 回の時刻ずらしで上側確率が 1% 以下')
    xs=[.07,.305,.425,.538,.667,.802,.931]
    def heading(y,head):
        for i,(x,h) in enumerate(zip(xs,head,strict=True)):
            text(f,x,y,h,8.3,MUTED,'right' if i else 'left')
        line(f,y-.016,.063,.937)
    heading(.771,['TIC','周期（日）','画像','減光除外','相関補正','最強回除外','逆符号'])
    for j,tic in enumerate(order):
        r=one(targets,tic_id=tic)
        q=one(residuals,test_id=r['test_id'])
        def height(s,mode):
            row=one(profiles,tic_id=tic,mode=mode,sign=s)
            return s*float(row['pc4_snr'])
        y=.734-.032*j
        if j<3:
            box(f,.054,y-.014,.892,.029,WARM)
        num(f,xs[0],y,tic,INK,9,'left',True)
        vals=[float(r['period_days']),height(1,'original'),height(1,'mask'),float(q['snr']),float(q['drop1']),height(-1,'original')]
        for i,value in enumerate(vals,1):
            num(f,xs[i],y,f'{value:.4f}' if i==1 else f'{value:+.1f}',CLAY if j<3 and i==6 else INK)
    text(f,.063,.536,'周期以外は局所 S/N。左から、画像での再測光、近くの減光を除いた値、時間相関を考慮した値、その最強回を外した値。',8.45,TEXT)
    text(f,.063,.51,'右端は別途選んだ減光時刻での値。上 3 星は深い食に隣接し、増光の前後で基準光度がそろわない。',8.55,TEXT)
    text(f,.063,.484,'TIC 281599057 は除外後も弱い残差がある。下 3 星は相関補正後に最強の 1 回を除くと S/N が 1 未満。',8.55,TEXT)
    line(f,.455,.063,.937)
    all_tracks=get('track_review','track_review.csv.gz')
    stats=one(get('track_review','track_counts.csv'),sample='missing_nss',stage='combined')
    title(f,.421,'小惑星の軌跡を入れた再測光','NSS 解なしの画像追跡で、観測区間の重なりをまとめて集計')
    text(f,.063,.384,
        f"{stats['all_stars']} 星の {stats['all_tests']} 件を {stats['all_groups']} 区間に整理。移動方向を確認した {stats['directed_groups']} 区間のうち、{stats['attenuated_groups']} 区間で増光が弱まった。",9.,INK)
    xs=[.07,.296,.423,.559,.683,.81,.931]
    heading(.35,['TIC','セクター','小惑星','補正前','変光を許容','位置も補正','移動方向'])
    for j,(tic,number) in enumerate([('408388950','85051'),('195194292','1464'),('245824425','78471'),
                                    ('387454727','62184'),('293842715','372837')]):
        q=one(all_tracks,sample_test='initial',tic_id=tic,number=number)
        y=.313-.031*j
        num(f,xs[0],y,tic,INK,9,'left',True)
        num(f,xs[1],y,'S'+q['sector'])
        num(f,xs[2],y,'('+q['number']+')')
        for i,k in enumerate(['raw','variable','derivative','direction'],3):
            num(f,xs[i],y,f"{float(q[k+'_snr']):+.2f}",SEA if 3<i<6 else INK)
    text(f,.063,.15,'右 4 列は S/N。軌跡の明るさを露光ごとに調整し、さらに位置のずれも考慮。移動方向は逆向きの軌跡との比較。',8.6,TEXT)
    text(f,.063,.124,'移動の証拠があり、補正前は 3 以上、両補正後に絶対値が 3 未満なら減衰とした。別の時刻の増光は個別に判定した。',8.45,TEXT)
    text(f,.063,.098,'TIC 293842715 では残るが、幅と高さが軌道の予想に合わない。各区間は track_review.csv.gz を参照。',8.55,CLAY)
    return f


def opportunity(get,preview):
    details=get('opportunity_review','opportunity_counts.csv')
    maxima=get('opportunity_population','opportunity_extremes.csv')
    f=page(10,'増光の有無を問わず、NSS 解のない星を再探索',
        '予想振幅と観測時刻から、2 回以上を合わせた S/N が 6 に届き得る星を選び、Gaia の軌道と TESS 画像を再解析した。',preview)
    def stats(name,sign=1):
        return one(details,sample=name,sign=sign)
    total=stats('missing_nss')
    prior=stats('overlap')
    extra=stats('additional')
    if not preview:
        assert [total['stars'],prior['stars'],extra['stars']]==['632','133','499']
    metric(f,.063,.803,total['stars'],'観測の機会で選んだ星')
    metric(f,.362,.803,prior['stars'],'7 ページの再解析と重複')
    metric(f,.685,.803,extra['stars'],'今回新たに軌道を再解析',SEA)
    line(f,.735,.063,.937)
    title(f,.707,'正負の反復信号を同じ条件で検査','単位は天体数。対照 4 星は上の集計に含まない。')
    xs=[.063,.323,.441,.574,.685,.799,.932]
    def header(y,labels):
        for j,(x,s) in enumerate(zip(xs,labels,strict=True)):
            text(f,x,y,s,8.3,MUTED,'right' if j else 'left')
        line(f,y-.015,.063,.937)
    header(.669,['対象','星数','画像測定','形状','振幅','予測','2 回のみ'])
    for j,(name,sign,label) in enumerate([
            ('missing_nss',1,'増光　全体'),('overlap',1,'　うち重複'),
            ('additional',1,'　うち追加'),('missing_nss',-1,'減光　全体'),
            ('reference',1,'対照の増光')]):
        y=.635-.031*j
        r=stats(name,sign)
        if j==2:
            box(f,.051,y-.014,.898,.029,PALE)
        col=SEA if j==2 else INK
        text(f,xs[0],y,label,8.8,col)
        for x,k in zip(xs[1:],['stars','available','baseline','scaled','forecast','double_clean']):
            num(f,x,y,r[k],col,9.,bold=k in ('forecast','double_clean'))
    text(f,.063,.47,'画像測定は 2 回以上を検査できた星。形状・振幅・予測は 7 ページと同じく、3 回以上を使う段階的な条件。',8.6,TEXT)
    text(f,.063,.446,'右端は別枠。2 回だけ測れた場合に、両方で S/N 2 以上、合計 3.5 以上。軌道、振幅、近傍星と減光も確認した。',8.5,TEXT)
    title(f,.396,'同じ標本のどこかで、これ以上の信号が出る頻度','対照 4 星を除く。全体は上の増光・減光と同じ標本。')
    xs=[.063,.321,.501,.653,.795,.932]
    header(.357,['検査','測定星数','増光首位 TIC','増光全体','減光全体','増光追加分'])
    for j,(stat,label) in enumerate([('rank','両側の順位'),('binned','時間平均した測光'),
                                     ('repeat','個別露出の反復'),('forecast','季節を外す予測'),
                                     ('remaining','予測の最強回除外')]):
        def top(sample='missing_nss',side='rise'):
            hit=[q for q in maxima if (q['metric'],q['sample'],q['polarity'])==(stat,sample,side)]
            assert len(hit)<=1
            return hit[0] if hit else None
        r=top()
        y=.321-.031*j
        if j==3:
            box(f,.051,y-.014,.898,.029,COOL)
        text(f,.063,y,label,8.6,INK)
        num(f,xs[1],y,r['eligible'] if r else '–')
        num(f,xs[2],y,r['tic_id'] if r else '–',SEA,8.7)
        for x,m in zip(xs[3:],[r,top(side='dip'),top('additional')]):
            val=f"{100*float(m['tail']):.2f}%" if m else '–'
            num(f,x,y,val,INK,8.9)
    text(f,.063,.156,'各星の観測時刻をセクター内でずらして探索をやり直し、各回で最も強い星を選ぶ。順位は 1,023 回、他は 4,095 回。',8.4,TEXT)
    text(f,.063,.13,'割合は実測以上の回数と比較可能な回数に各 1 を加えた比。増光追加分では、追加標本だけで首位を選び直す。',8.45,TEXT)
    text(f,.063,.104,'測光データと複数の検査が重なるため、各割合を掛け合わせない。全行は opportunity_review.csv.gz に収録。',8.4,MUTED)
    return f


def table_header(f,y,xs,labels,sz=8.3):
    for j,(x,s) in enumerate(zip(xs,labels,strict=True)):
        text(f,x,y,s,sz,MUTED,'right' if j else 'left')
    line(f,y-.015,.063,.937)


def sampled(get,preview):
    f=page(11,'軌道を多数引き直すと増光はどれだけ残るか',
           'NSS 解がない星で、TESS のピークを選ぶ前に OpenOrbit の誤差から周期・前景通過時刻・幅・高さを組み合わせた。',preview)
    small=get('draw_review','draw_counts.csv')
    dense=get('dense_review','dense_counts.csv')
    source=get('draw_search','draw_sources.csv.gz')
    resample=get('dense_grid','dense_grid.csv.gz')
    model=get('dense_injections','dense_injection_summary.csv')
    narrow=one(model,approach='physical',group='all',scale='1.0',snr_bin='high')
    filled=one(model,approach='physical',group='all',scale='1.0',snr_bin='all')
    assert int(narrow['trials'])==72 and int(filled['trials'])==550
    metric(f,.063,.803,f"{len(source)-4:,}",'元の軌道で増光の可能性あり')
    metric(f,.39,.803,f"{len(resample)-4:,}",'軌道を引き直した星')
    metric(f,.693,.803,'65,536','各星の新たな試行数',SEA)
    line(f,.735,.063,.937)
    title(f,.707,'同じ基準で残った増光と減光の星数','対照 4 星を除く。数は星ごと、行の間で重複あり。')
    xs=[.063,.395,.53,.65,.765,.855,.931]
    table_header(f,.668,xs,['軌道数と選び方','検査星数','増光','減光','良質星数','増光','減光'])
    for j,(src,mode,label) in enumerate([(small,'all','4,096　全通過の合計'),
                                        (small,'repeat','4,096　反復'),
                                        (dense,'all','65,536　全通過の合計'),
                                        (dense,'repeat','65,536　反復'),
                                        (dense,'free','65,536　反復、高さ自由')]):
        y=.634-.034*j
        if j==3:
            box(f,.051,y-.015,.898,.031,PALE)
        text(f,.063,y,label,8.85,TEXT)
        for h,name in enumerate(('missing_nss','unflagged')):
            up,down=[one(src,sample=name,rule=mode,sign=k) for k in (1,-1)]
            assert up['stars']==down['stars']
            for m,(v,col) in enumerate([(up['stars'],INK),(up['review'],SEA),(down['review'],CLAY)]):
                num(f,xs[3*h+1+m],y,f'{int(v):,}',col,9.7,bold=j==3)
    text(f,.063,.46,'良質星は OpenOrbit のフラグが 0 の星。右の増光・減光はその内数。新しい試行では予想 S/N 3 以上の時刻を検査。',8.45,TEXT)
    text(f,.063,.435,'反復は 2 回以上を使い、最強の 1 回やそのセクターを除いて再検査した。増光と同程度の数の減光も残る。',8.55,TEXT)
    line(f,.408,.063,.937)
    title(f,.378,'別に作った人工信号を同じ時系列に加える','予想どおりの高さで、理想的な S/N が 6 以上の 72 星')
    text(f,.063,.34,'時刻の一致',8.9,TEXT)
    text(f,.063,.307,'回収',8.9,TEXT)
    text(f,.063,.274,'時刻の一致',8.9,TEXT)
    text(f,.063,.241,'回収',8.9,TEXT)
    for j,(key,tone) in enumerate([('earlier_possible',SLATE),('earlier',BLUE),('possible',SLATE),('recovered',SEA)]):
        y=.34-j*.033
        w=int(narrow[key])
        num(f,.351,y,'4,096' if j<2 else '65,536',MUTED,9.)
        bar(f,.385,y,.40,w/72,tone,.015)
        num(f,.931,y,f'{w} / 72',tone,10.,bold=j%2==1)
    text(f,.063,.198,'各回の中心が注入幅の半分以内で、予測・注入の各 8 割以上が対応すれば時刻が一致。回収には探索首位での一致と、',8.4,TEXT)
    text(f,.063,.173,'その星の時刻をずらした比較でも高い値が必要。画像や物理モデルの検証に進む前の回収数を示す。',8.4,TEXT)
    text(f,.063,.135,f"弱い信号も含む 550 星では {filled['earlier']} 星から {filled['recovered']} 星に増えた。元の試行でのみ回収した {filled['lost']} 星もあり、格子による取りこぼしがある。",8.5,INK)
    text(f,.063,.094,'表は draw_counts.csv と dense_counts.csv。人工信号は dense_injection_summary.csv の physical を参照。',8.35,MUTED)
    return f


def adaptive(get,preview):
    f=page(12,'白色矮星が手前を通る場合に絞って再探索',
           '良質な軌道のうち、2 回以上で予想 S/N が合計 6 以上になる星が対象。星ごとに軌道を追加し、時刻の抜けを減らした。',preview)
    meta=get('wd_panel','wd_panel.csv.gz')
    stars=[q for q in meta if q['selected']=='True' and not q['control_tic']]
    chosen=get('wd_grid','wd_grid.csv.gz')
    follow=get('wd_review','wd_counts.csv')
    base=get('wd_recovery','wd_recovery_summary.csv.gz')
    extra=get('wd_scan','wd_scan_efficiency.csv.gz')
    real=get('wd_scan','wd_scan_winners.csv.gz')
    total=sum(int(r['selected']) for r in chosen)
    metric(f,.063,.803,f"{len(stars):,}",'NSS 解のない対象')
    metric(f,.361,.803,str(sum(r['added']=='True' for r in stars)),'10 ページの条件外',SEA)
    metric(f,.669,.803,f'{total:,}','対照も含む全試行軌道')
    line(f,.735,.063,.937)
    title(f,.703,'独立に作った白色矮星の増光を加えた場合','時刻一致、検出、前後の形状などの条件を順に点検')
    xs=[.063,.339,.463,.575,.686,.81,.93]
    table_header(f,.66,xs,['試行方法','注入星数','時刻あり','時刻一致','検出','全条件','回収率'])
    stats=[one(base,method=name,group='all') for name in ['small','dense']]+[one(extra,method='repeat')]
    for j,(r,name) in enumerate(zip(stats,['4,096','65,536','白色矮星に絞って追加'],strict=True)):
        y=.618-j*.041
        if j==2:
            box(f,.052,y-.018,.896,.036,PALE)
        final=int(r['selected'] if j==2 else r['reviewed'])
        denom=int(r['trials'])
        text(f,.063,y,name,8.75,INK)
        for x,v in zip(xs[1:-1],[denom,r['possible'],r['matches'],r['recovered'],final],strict=True):
            num(f,x,y,v,INK,9.4)
        num(f,.93,y,f'{100*final/denom:.1f}%',SEA,10.3,bold=True)
    text(f,.063,.492,'明るいパルスを置けた 252 星から、注入前に同じ時刻で検出した場合を除いた。時刻ありは一致可能な軌道を含む数。',8.45,TEXT)
    text(f,.063,.467,'時刻一致は首位と注入時刻の一致。検出は前ページの回収に相当する。全条件ではさらに振幅、両側の形状などを検査。',8.35,TEXT)
    text(f,.063,.442,'高い S/N と反復が見込める場合でも、多くを見逃す。全連星の検出効率やレンズの存在率には換算できない。',8.5,CLAY)
    line(f,.416,.063,.937)
    title(f,.385,'実データで白色矮星の仮説を検査','表の 2 種類の探索は TESS の観測を共有する。')
    for j,(rule,label) in enumerate([('repeat','予定の高さ'),('free','高さ自由')]):
        matches=[r for r in real if not r['control_tic'] and r['rule']==rule and r['review']=='True']
        n=Counter(r['sign'] for r in matches)
        if j==0:
            assert {r['tic_id'] for r in real if r['control_tic'] and r['sign']=='1' and r['rule']==rule
                    and r['review']=='True'}==set(REFERENCE)
        x=.063+.45*j
        text(f,x,.345,label,9.,TEXT)
        num(f,x+.228,.345,'+   '+str(n['1']),SEA,11,'right',True)
        num(f,x+.36,.345,'−   '+str(n['-1']),CLAY,11,'right',True)
    text(f,.063,.31,'上段は軌道を追加した探索で全条件を通った星。対照は別に集計し、予定の高さで 4 星とも増光を回収した。',8.5,TEXT)
    xs=[.063,.338,.465,.59,.717,.824,.933]
    table_header(f,.268,xs,['Gaia で時刻を推定','星数','画像測定','形状','振幅','予測','2 回のみ'])
    for j,(name,sign,label) in enumerate([('missing_nss',1,'増光'),('additional',1,'　うち追加分'),
                                         ('missing_nss',-1,'減光'),('reference',1,'対照の増光')]):
        r=one(follow,sample=name,sign=sign)
        y=.235-j*.031
        if j==0:
            box(f,.052,y-.014,.896,.029,COOL)
        text(f,.063,y,label,8.7,INK)
        for x,k in zip(xs[1:],['stars','available','baseline','scaled','forecast','double_clean'],strict=True):
            num(f,x,y,r[k],SEA if k in ('forecast','double_clean') else INK,9.2,bold=j==0)
    text(f,.063,.105,'下段は Gaia から予測し直し、元画像で反復を探した結果。列は 10 ページと共通。検出前の星数に対照を含めない。',8.4,TEXT)
    text(f,.063,.08,'wd_scan_efficiency.csv.gz、wd_scan_winners.csv.gz、wd_counts.csv に検査法ごとの結果を収録。',8.3,MUTED)
    return f


def digits(record,k,places=2,cap=1000.,sign=False):
    value=record.get(k)
    if value in ('',None):
        return '–'
    x=float(value)
    if abs(x)>cap:
        return f'>{cap:g}' if x>0 else f'<{-cap:g}'
    return f'{x:+.{places}f}' if sign else f'{x:.{places}f}'


def shortlist(get,preview):
    data=get('pulse_review','pulse_review.csv.gz')
    subset=[r for r in data if r['primary']=='True' and not r['control_tic']]
    pairs=[r for r in subset if r['sign']=='1']
    assert len(pairs)==25 and len({r['source_id'] for r in pairs})==23
    assert len(subset)==60
    f=page(13,'NSS に解のない 23 星の増光時刻を画像で再点検',
        '軌道の選択ごとに 1 行。上から OpenOrbit フラグなし、ありの順で、それぞれ G 等級順。数値の大きさ順ではない。',preview)
    cols=[.063,.244,.317,.419,.482,.563,.65,.737,.83,.931]
    table_header(f,.818,cols,['TIC','探索','G','周期（日）','回','探索値','画像','局所','星分離','Δχ²'],8.45)
    data=sorted(pairs,key=lambda r:(r['flag_bits']!='0',float(r['g_mag']),float(r['period_days'])))
    name={'draw':'A','dense':'B','adaptive':'C'}
    n=sum(r['flag_bits']=='0' for r in data)
    for j,r in enumerate(data):
        y=.784-.02105*j-.009*(j>=n)
        wd=r['model']=='wd'
        if j==n:
            line(f,y+.016,.063,.937)
        if j%2==0:
            box(f,.052,y-.0103,.896,.0206,PALE if j<n else COOL)
        num(f,.063,y,r['tic_id'],INK,8.8,'left',True)
        num(f,cols[1],y,name[r['grid']]+(' / W' if wd else ' / P'),SEA if wd else SLATE,8.0)
        num(f,cols[2],y,digits(r,'g_mag',2))
        num(f,cols[3],y,digits(r,'period_days',2,cap=1.e4))
        num(f,cols[4],y,r.get('projection_measured') or '–',INK,8.8)
        for x,k in zip(cols[5:9],['z','projection_z','projection_local_z','deblended_z'],strict=True):
            num(f,x,y,digits(r,k,2,cap=100.),SEA if k=='projection_z' else INK,8.75,bold=k=='projection_z')
        col=CLAY if r['orbit_fixed_delta'] and float(r['orbit_fixed_delta'])>9 else TEXT
        num(f,cols[9],y,digits(r,'orbit_fixed_delta',1,cap=100.),col,8.8)
    text(f,.063,.232,'A は 4,096 試行、B は 65,536 試行、C は白色矮星の追加試行。W は白色矮星、P は点レンズを仮定。',8.3,TEXT)
    text(f,.063,.209,'探索値から星分離までは S/N。画像は元の露出で再測光し、局所は時間相関、星分離は近接星の光を考慮。',8.35,TEXT)
    text(f,.063,.186,'回は画像で測れた回数。Δχ² は Gaia にこの周期と時刻を課したときの増分。9 を超える値を茶色で表示。',8.35,TEXT)
    counts=get('pulse_review','pulse_counts.csv')
    def compare(k):
        return [one(counts,subset='primary',sample='no_nss',grid='all',sign=h,criterion=k)['stars']
                for h in (1,-1)]
    pos,neg=compare('scaled')
    p2,n2=compare('stable_separated')
    box(f,.052,.076,.896,.084,PALE)
    text(f,.065,.136,f'画像の反復・局所形状・軌道・振幅の条件を通ったのは増光 {pos} 星、減光 {neg} 星。',9.35,SEA)
    text(f,.065,.108,f'さらに星分離後も反復したのは増光 {p2} 星、減光 {n2} 星。近接星の光を除くと感度が落ちる場合がある。',8.65,INK)
    return f


def visit_panel(f,y,r,raw,native,cal):
    key=r['test_id']
    table={int(v['cycle']):v for v in raw if v['test_id']==r['repeat_original'] and v['status']=='measured'}
    full={int(v['cycle']):v for v in native if v['test_id']==key and v['mode']=='projection'
          and v['status']=='measured' and v['used']=='True'}
    cycles=sorted(table.keys()|full.keys())
    expected=float(r['expected'])
    assert cycles and len(table)==int(r['measured'])
    title(f,y,'TIC '+r['tic_id'],f"周期 {float(r['period_days']):.5f} 日　　幅 {24.*float(r['duration_days']):.2f} 時間　　予想 {expected:,.0f} ppm")
    a=f.add_axes((.124,y-.155,.795,.118))
    a.axhline(0,c=SLATE,ls=':',lw=1.)
    a.axhline(expected/1000.,c=CLAY,ls='--',lw=1.)
    ticks=[]
    for j,n in enumerate(cycles):
        sector=(table.get(n) or full[n])['sector']
        ticks.append('S'+sector)
        for offset,group,shape,color in [(-.12,table,'s',SLATE),(.12,full,'o',SEA)]:
            if n in group:
                v=group[n]
                a.errorbar(j+offset,float(v['ppm'])/1000.,yerr=float(v['error'])/1000.,fmt=shape,
                           color=color,ms=4.,lw=1.15,capsize=2.3,mfc=color if shape=='o' else 'white')
    a.set_xlim(-.55,len(cycles)-.45)
    a.set_xticks(range(len(cycles)),labels=ticks)
    a.set_ylabel('1,000 ppm',fontsize=8.25,color=SLATE,labelpad=4)
    a.tick_params(labelsize=7.9,colors=SLATE,length=0,pad=5)
    a.spines[:].set_visible(False)
    a.grid(axis='y',lw=.5,color=GRID)
    a.set_axisbelow(True)
    flux=f"{float(r['ppm']):+,.0f} ± {float(r['error']):,.0f}"
    def measured(prefix):
        return ('–' if not r.get(prefix+'ppm') else
                f"{float(r[prefix+'ppm']):+,.0f} ± {float(r[prefix+'error']):,.0f}")
    text(f,.063,y-.204,f"探索時 {flux}　　画像 {measured('projection_')}　　星分離 {measured('deblended_')}　（ppm）",8.65,INK)
    frac=float(r['repeat_family_tail'])
    text(f,.063,y-.229,f"最強回を除く画像の S/N は {digits(r,'projection_drop1')}。時刻をずらすと、標本内のどこかで同等以上の反復スコアが出る割合は {100*frac:.1f}%。",8.55,TEXT)
    q=one(cal,test_id=key)
    return q['clock']


def upcoming(get,preview):
    f=page(14,'増光が同じ位相で繰り返すかを確かめる',
           'NSS 解のない星のうち、白色矮星の仮説で複数回が重なった 2 例。いずれも標本全体の比較ではまれと言えない。',preview)
    data=get('pulse_review','pulse_review.csv.gz')
    links=get('pulse_calendar','pulse_calendar_links.csv')
    windows=get('pulse_calendar','pulse_calendar_windows.csv')
    text(f,.063,.822,'□  探索時の測光',9.,SLATE)
    text(f,.295,.822,'●  画像からの再測光',9.,SEA)
    text(f,.57,.822,'破線は予想振幅。誤差は各回の測光誤差。',8.5,CLAY)
    codes=[]
    for tic,y in [('416192952',.778),('236934780',.49)]:
        r=one(data,tic_id=tic,sign=1,primary=True)
        a,b=(('draw_search','draw_visits.csv.gz'),('pulse_profiles','pulse_visits.csv.gz')) if tic=='416192952' else (
            ('wd_scan','wd_scan_visits.csv.gz'),('wd_profiles','wd_clock_visits.csv.gz'))
        codes.append(visit_panel(f,y,r,get(*a),get(*b),links))
    line(f,.229,.063,.937)
    title(f,.202,'同じ周期を仮定した次の観測機会','S112〜134 の計画から、各星で最初に視野に入る回')
    for j,k in enumerate(codes):
        v=next(q for q in windows if q['clock']==k and q['planned_detector']=='True')
        center=datetime.fromisoformat(v['jst_geocenter'])
        y=.162-j*.03
        num(f,.063,y,'TIC  '+v['tic_id'],INK,9.,'left',True)
        text(f,.316,y,f"{center:%Y年%m月%d日　%H:%M} ごろ（日本時間）",9.,INK)
        num(f,.786,y,'S'+v['sector'],SEA,9.4,bold=True)
        text(f,.935,y,'境界に注意' if v['interior']!='True' else '視野内',8.7,CLAY if v['interior']!='True' else SEA,'right')
    text(f,.063,.087,'軌道の選び方で時刻は変わる。欠測や計画変更は含まない。全予測は pulse_calendar_windows.csv を参照。',8.4,MUTED)
    return f


def wide_results(get,preview):
    f=page(15,'NSS に解がない 9,920 天体の最終判定',
           '測光できた 9,795 天体で広域の増光条件を通ったのは 19 天体。軌道の警告まで含めて採用できる例はない。',preview)
    index=get('final_review','nss_status.csv.gz')
    wide=get('wide_review','wide_clocks.csv.gz')
    sources=get('rise_checks','rise_sources.csv')
    selected=[q for q in wide if not q['control_tic'] and q['pass_cuts']=='True']
    assert len(index)==9920 and len(sources)==19
    metric(f,.063,.806,'9,795','TESS 測光あり',SEA)
    metric(f,.363,.806,'72','観測セクターなし')
    metric(f,.674,.806,'53','有効な測光なし')
    title(f,.716,'同じ条件で減光も数えた','対照 4 星を除外。感度や偽陽性率の推定には使わない。')
    xx=[.063,.356,.509,.645,.765,.937]
    for i,(x,t) in enumerate(zip(xx,['符号','通過した規則数','天体数','新規','既出','うち NSS 解なし'])):
        text(f,x,.676,t,8.6,MUTED,'right' if i else 'left')
    line(f,.661,.063,.937)
    for j,(s,t) in enumerate([('1','増光'),('-1','減光')]):
        hits=[q for q in selected if q['sign']==s]
        stars={q['source_id']:q for q in hits}.values()
        n=sum(q['new_source']=='True' for q in stars)
        u=sum(q['no_nss_solution']=='True' for q in stars)
        y=.638-.036*j
        text(f,xx[0],y,t,9.3,INK)
        for x,val in zip(xx[1:],[len(hits),len(stars),n,len(stars)-n,u]):
            num(f,x,y,str(val),SEA if x==xx[-1] else INK,10,bold=x==xx[-1])
    text(f,.063,.557,'全 73,567 星から選んだ増光のうち NSS に解のある 116 星は、広域検査での画像・軌道の一括確認が未完了。',8.6,TEXT)
    title(f,.501,'NSS 解なしの 19 天体で同じ増光時刻を確認','28 件の規則を 19 組の周期・時刻に統合')
    steps=[('','広域の増光条件を通過'),('image','画像で反復を確認'),('red','時間相関を考慮しても反復'),
           ('persistent','増光の前後を比べても残る'),('quiet_scale','分離・位置・軌道・振幅・比較星でも残る'),
           ('quiet_clean','OpenOrbit の警告もなし')]
    for i,(k,desc) in enumerate(steps):
        n=sum(not k or v[k]=='True' for v in sources)
        y=.453-i*.043
        text(f,.063,y,desc,9.1,INK)
        bar(f,.481,y,.355,n/19,SEA if i<4 else CLAY,.017)
        num(f,.937,y,str(n),SEA if i<4 else CLAY,10.5,bold=True)
    line(f,.202,.063,.937)
    text(f,.063,.173,'対照の読み方',10.5,SEA)
    text(f,.063,.14,'19 天体に絞る前に多くの周期を試している。規則の重複や同じ画像の再測定を、独立な再検出として数えない。',8.9,TEXT)
    text(f,.063,.111,'一例は Selection 3 にもある TIC 458479571。36.60 日の見かけの増光は、食や外れ値を基準光度から除くと',8.9,TEXT)
    text(f,.063,.082,'+53 ± 82 ppm に下がる。天体別の全判定は final_candidates.csv、測光の有無は nss_status.csv.gz を参照。',8.9,TEXT)
    return f


def wide_individual(get,preview):
    from .final_review import REASONS
    f=page(16,'広域の増光条件を通った 19 天体',
           'NSS 解なし。各列は同じ周期・中心時刻・幅を用いた測定。減光は負の値で示す。候補間で振幅は比較しない。',preview)
    data={}
    for r in get('rise_checks','rise_checks.csv'):
        t=r['tic_id']
        assert data.setdefault(t,r)['clock']==r['clock']
    assert set(data)==set(REASONS)
    xx=[.063,.274,.347,.429,.509,.598,.653,.69]
    for i,(x,t) in enumerate(zip(xx,['TIC','周期（日）','画像','相関','分離','Δχ²','警告','主な判断理由'])):
        text(f,x,.804,t,8.4,MUTED,'left' if i in [0,7] else 'right')
    line(f,.787,.063,.937)
    for i,r in enumerate(sorted(data.values(),key=lambda a:(a['persistent']!='True',-float(a['projection_local_z'])))):
        y=.763-i*.0288
        keep=r['quiet_scale']=='True'
        if keep or i%2==1:
            box(f,.054,y-.014,.892,.028,PALE if keep else '#f6f8fa')
        tic=r['tic_id']
        num(f,xx[0],y,tic,SEA if keep else INK,8.7,'left',keep)
        for j,k in enumerate(['period_days','projection_z','projection_local_z','deblended_z','orbit_fixed_delta','flag_bits']):
            a=float(r[k])
            val=f'{a:.2f}' if j<4 else f'{a:.1f}' if j==4 else str(int(a))
            num(f,xx[j+1],y,val,CLAY if (a<0 or (j==5 and a)) else INK,8.5)
        text(f,xx[-1],y,REASONS[tic],8.3,SEA if keep else INK)
    line(f,.217,.063,.937)
    title(f,.188,'数値の読み方','元の規則と全 28 行は rise_checks.csv')
    text(f,.063,.153,'画像・相関・分離は順に、画像の再測光、時間相関を考慮した測光、近傍星と同時に測った場合の S/N。',8.8,TEXT)
    text(f,.063,.124,'Δχ² は増光の時刻を課した軌道での増分。大きい値ほど時刻を説明しづらい。警告は OpenOrbit のビット和。',8.8,TEXT)
    text(f,.063,.095,'局所的な S/N が高くても、最強回やセクターを除いた検査、位置、振幅、軌道の整合が別途必要。',8.8,TEXT)
    return f


def final_examples(get,preview):
    f=page(17,'TIC 56033923　4 回の増光と軌道の不安定性',
           '25.06281 日周期。比較星で補正しても S/N 4.05。観測期によって変わる軌道と、試行数の影響から保留とした。',preview)
    visits=sorted((q for q in get('rise_detector','rise_detector_visits.csv.gz') if q['tic_id']=='56033923'),
                  key=lambda q:float(q['center']))
    assert len(visits)==4
    sky=next(q for q in get('sky_stability','sky_stability.csv') if q['tic_id']=='56033923')
    title(f,.812,'画像で測った増光と 1σ の誤差','横軸は観測順。S98 で 2 回を観測。')
    a=f.add_axes((.137,.579,.446,.188))
    a.axhline(0,color=SLATE,lw=.9)
    a.axhline(12.688,color=SEA,lw=1,ls='--')
    for j,r in enumerate(visits):
        a.errorbar(j,float(r['ppm'])/1000,yerr=float(r['error'])/1000,fmt='o',ms=5.2,lw=1.6,capsize=3,color=SEA)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set(xlim=(-.42,3.42),ylim=(-2,31))
    a.set_xticks(range(4),labels=['S'+q['sector']+'\n'+format(float(q['center']),'.2f') for q in visits])
    a.set_yticks([0,10,20,30])
    a.set_ylabel('Flux change  (1,000 ppm)',size=8,color=SLATE)
    a.tick_params(labelsize=8.3,colors=SLATE,length=0,pad=6)
    a.grid(axis='y',lw=.5,color=GRID)
    a.set_axisbelow(True)
    text(f,.627,.747,'画像の加重平均（破線）',9.1,MUTED)
    num(f,.627,.712,'+12,688 ± 3,056 ppm',SEA,11.4,'left',True)
    text(f,.627,.673,'近傍星の分離後',9.1,MUTED)
    num(f,.627,.644,'+13,916 ± 3,246 ppm',INK,10.7,'left')
    text(f,.627,.602,'時間相関を考慮した S/N',9.1,MUTED)
    num(f,.627,.571,'3.05',INK,11.2,'left')
    text(f,.357,.511,'セクターと予測中心時刻（BTJD）',8.2,MUTED,'center')
    line(f,.48,.063,.937)
    title(f,.448,'保留の根拠','Gaia DR4   3184594834100108160')
    text(f,.063,.412,'OpenOrbit の警告 17 は観測期を外したときの不安定性と視差に関するもの。Gaia の観測期を一つずつ外すと、',8.9,TEXT)
    text(f,.063,.384,f"周期は {float(sky['free_period_lo']):.3f}〜{float(sky['free_period_hi']):.3f} 日。観測期間で増光幅の約 {float(sky['drift_widths']):.0f} 倍ずれ得る。これは事後分布の区間ではない。",8.9,TEXT)
    text(f,.063,.356,'位相をずらした 1,023 組のうち 951 組で、NSS 解なしのどこかに同等以上のスコアがあった（全回の規則）。',8.9,TEXT)
    text(f,.063,.328,'別の 25.07734 日の予測は観測期を外すと S/N 0.08。異なる周期での結果を 4 回の確認に加えていない。',8.9,TEXT)
    title(f,.274,'別の条件で残った NSS 解なしの 4 天体','19 天体の表とは別の抽出')
    notes=[
        ('441804342','332.70 日、3 回とも正。観測期を外した予測から最強回を除くと S/N 1.45。'),
        ('140968070','77.51 日、15 回中 14 回が正。同じ 11 回で画像 +440 ± 222、QLP −45 ± 171 ppm。'),
        ('428332037','41.79 日、5 回とも正。1.4 秒角の近傍星を分離し、外れ値を除くと S/N 0.47。'),
        ('341423967','339.55 日で +2,854 ± 717 ppm。観測が 2 回に限られ独立な予測の裏付けが弱い。')]
    for j,(tic,desc) in enumerate(notes):
        y=.229-.038*j
        num(f,.063,y,tic,INK,9.3,'left',True)
        text(f,.228,y,desc,8.6,TEXT)
    text(f,.063,.076,'観測期別の予測を通過したのは、NSS 解なし 133 星で増光 0・減光 1 天体。対照 4 星では増光 3・減光 0 天体。',8.6,SEA)
    return f


def final_archive(get,preview):
    f=page(18,'別の観測でどこまで確かめられたか',
           'Kepler・K2 と TESS の両方で測光できた 1,213 天体について、同じ周期・時刻をもう一方の観測で調べた。',preview)
    k=get('kepler_light','kepler_coverage.csv')
    both=[r for r in k if int(r['usable'])>0 and int(r['total_sectors'])>0]
    assert len(both)==1213
    mission=[r for r in get('mission_transfer','mission_counts.csv') if r['group']=='no_nss_solution']
    metric(f,.063,.806,'1,233','Kepler・K2 の有効測光',SEA)
    metric(f,.367,.806,'168','うち NSS 解なし')
    metric(f,.673,.806,'22,404','両ミッション間の時刻検査')
    title(f,.712,'NSS 解なしで反復条件を通った天体数','測光法間の重複を合算しない')
    for i,(band,label) in enumerate([('tess','過去の時刻を TESS で確認'),('pdc','TESS の時刻を補正済み測光で確認'),('sap','TESS の時刻を開口測光で確認')]):
        y=.661-i*.04
        text(f,.063,y,label,9.4,TEXT)
        for j,sign in enumerate(['1','-1']):
            q,=[s for s in mission if s['band']==band and s['sign']==sign]
            text(f,.587+j*.185,y,['増光','減光'][j],8.7,MUTED)
            num(f,.7+j*.185,y,q['repeated'],SEA if j==0 else CLAY,11,bold=True)
    text(f,.063,.539,'減光で残った TIC 14394716 は約 220.32 日の深い食。TESS S71 では約 18% 暗くなった。',8.9,TEXT)
    line(f,.508,.063,.937)
    title(f,.475,'個別に判定を見直した例','画像で測れた過去の時刻は 668 件')
    q,=[v for v in get('earlier_difference','earlier_differences.csv') if v['tic_id']=='158795331' and v['kind']=='kepler']
    for j,(tic,tag,first,second) in enumerate([
        ('158795331','既出・保留',f"KIC 7190639。{float(q['period_days']):.2f} 日の 3 回の増光が画像にも残る（+{float(q['profile_ppm']):.0f} ± {float(q['profile_error']):.0f} ppm）。",
         'TESS は +629 ± 2,023 ppm で検証力が低い。Selection 5 とも重複する。'),
        ('271347126','既知変光','KIC 7373255。13.66 日の反復は既知のハートビート星の変光と整合。','ミッションをまたぐ再現性だけでは自己重力レンズとは決められない。'),
        ('35203957','速度不一致','暗い伴星が予測する速度変化は −91 または −104 km/s。LAMOST は約 +9 km/s。','観測品質と時刻に注意を要するが、予測と符号が異なるため優先度を下げた。')]):
        y=.43-.084*j
        num(f,.063,y,tic,INK,9.4,'left',True)
        text(f,.063,y-.029,tag,8.4,CLAY)
        text(f,.24,y,first,8.9,TEXT)
        text(f,.24,y-.029,second,8.9,TEXT)
    box(f,.052,.073,.896,.124,PALE)
    text(f,.072,.173,'集計の範囲　　2026 年 12 月 25 日 07:46 JST 時点',9.6,SEA)
    text(f,.072,.142,'完了した測定とその照合だけを収録。未完了の広域画像・軌道検査、過去の測光に対応する追加の軌道検証、',8.5,INK)
    text(f,.072,.117,'測光の空白を埋める追加取得などは判定に使っていない。観測できなかった対象は未測定として区別した。',8.5,INK)
    text(f,.072,.092,'既存の採用モデルは維持。新規確定 0 は今回の判定であり、母集団での存在率や検出率を示す値ではない。',8.5,INK)
    return f


def final_pages(get,preview):
    return [calc(get,preview) for calc in (wide_results,wide_individual,final_examples,final_archive)]


def run(smoke,preview):
    assert smoke or not preview
    dest=OUT/('smoke/report_release' if smoke else 'report_release')
    dest.mkdir(exist_ok=True,parents=True)
    out=dest if smoke else CAT
    source=CAT
    repeat=CAT
    pins={}
    def read(file):
        pin(pins,file)
        return list(rows(file))
    pin(pins,source/'census.json')
    totals=load(source/'census.json')
    assert not totals['preliminary']
    g=totals['groups']
    tests=read(repeat/'repeat_sensitivity.csv')
    clocks=read(repeat/'repeat_support.csv')
    parts=[CAT if k=='main' else CAT/k for k in totals['batches']]
    files=[directory/'recovery.csv' for directory in parts]
    for path in files:
        pin(pins,path)
    probes=recoveries(files)
    products=[]
    if (CAT/'recovery_combined.csv').is_file():
        published=read(CAT/'recovery_combined.csv')
        assert len(published)==len(probes)
        assert all(stored=={k:str(v) for k,v in raw.items()} for stored,raw in zip(published,probes,strict=True))
    else:
        products.append(out/'recovery_combined.csv')
        write(products[0],probes)
    control={r['tic_id']:r for r in read(CAT/'controls.csv')}
    assert set(control)==set(REFERENCE)
    solar=read(CAT/'eclipse_contrasts.csv')
    swept=read(CAT/'faint/swept_pulses.csv')
    @lru_cache(None)
    def get(label,name):
        area=OUT/'smoke'/label if preview and label in (
            'lens_review','lens_population','lead_dynamics','lead_windows','track_review','lead_resolve',
            'opportunity_review','opportunity_population','wd_review','pulse_review','pulse_profiles',
            'wd_profiles','pulse_calendar') else CAT
        return read(area/name)
    def companion_tables():
        yield from (read(CAT/(n+'.csv')) for n in ['long_blend','season_test','reselection'])
    if not preview:
        cases=read(CAT/'dispositions.csv')
        holds={r['tic_id'] for r in cases if r['decision']=='hold'}
        assert {'232617745','274625582','425703690'}<=holds
    path=out/'selection6.pdf'
    metadata=dict(CreationDate=datetime(2026,12,24,22,46,36,tzinfo=timezone.utc),Title='Selection 6  |  OpenOrbit and TESS')
    with PdfPages(path,metadata=metadata) as pdf:
        for i,fig in enumerate([census(g,preview),coverage(g,probes,preview),
            consistency(tests,clocks,control,solar,swept,preview),
            examples(clocks,*companion_tables(),get,preview),
            direct_search(get,preview),strongest(get,preview),
            physical(get,preview),candidate(get,preview),missing(get,preview),opportunity(get,preview),
            sampled(get,preview),adaptive(get,preview),shortlist(get,preview),upcoming(get,preview), *final_pages(get,preview)],1):
            pdf.savefig(fig)
            plt.close(fig)
    stats=dict(pages=i,targets=g['all']['targets'],new=g['new']['targets'],pairs=g['all']['total_sectors'],
               repeats=len(clocks),recovery_rows=len(probes),preliminary=preview)
    hashes={p.name:sha(p) for p in (path,*products)}
    dump(dest/'checks.json',dict(inputs=pins,files=hashes,summary=stats,font=sha(FONT)))
    print(stats,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
