"""Report the exploratory timing check and testable alternatives for TIC 274625582."""
import argparse
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import CAT, OUT, dump, load, sha
from .catalog import write
from .roster import records
from .overview import text, line, INK, BLUE, CLAY, MUTED, SEA, GRID, TEXT
from .season_test import SID, KEY

BJD = 2457000.
J2000 = datetime(2000,1,1,12)


def calendar(btjd):
    # This is the barycentric time coordinate shown as a Gregorian label.
    # There is no assumed observatory, time zone or visibility correction.
    return J2000 + timedelta(days=float(btjd+BJD-2451545.))


def ephemerides(gaia,blind,shared):
    c,p=gaia['t0_btjd'],gaia['theta'][0]
    cov=np.array(gaia['epoch_period_covariance'])
    first = int((2451545.+(datetime(2027,1,1)-J2000).total_seconds()/86400-BJD-c)//p)
    for n in range(first,first+12):
        gaia_t=c+n*p
        if calendar(gaia_t).year!=2027:
            continue
        epoch = np.array([n,1.])
        err = float(np.sqrt(epoch @ cov @ epoch))
        r=dict(source_id=SID,tic_id='274625582',cycle=n,gaia_btjd=gaia_t,gaia_local_sigma_days=err,
               gaia_calendar_tdb=calendar(gaia_t).isoformat(timespec='minutes'))
        for label,stamp,q in [('bls',blind['center'],blind['period']),
                              ('shared',shared['center'],shared['period'])]:
            t=stamp+q*round((gaia_t-stamp)/q)
            r[label+'_btjd']=t
            r[label+'_minus_gaia_days']=t-gaia_t
            r[label+'_calendar_tdb']=calendar(t).isoformat(timespec='minutes')
        yield r


def figure(path,matched,tests,calendar_rows):
    fig=plt.figure(figsize=(8.27,11.69),facecolor='white')
    def put(x,y,label,size=9,color=INK,ha='left',bold=False,jp=True):
        text(fig,x,y,label,size,color,ha,bold,jp)
    put(.067,.954,'SELECTION  6     /     TIC 274625582',9,SEA,bold=True,jp=False)
    put(.934,.954,'Gaia DR4   '+SID,8,MUTED,'right',jp=False)
    line(fig,.936,color=INK,lw=1)
    put(.065,.898,'弱い反復増光は、別の観測時期にも現れるか',19)
    put(.067,.859,'判定は保留。時刻と測光法を変えると、増光の強さが一定しない。',10.5,CLAY)
    put(.067,.816,'1    同じ露光での比較',12)
    put(.067,.79,'時刻の決め方ごとに、測光パイプラインと対象位置に固定した画像測光（PRF）を比べた。',9,TEXT)
    clocks=['gaia','bls','shared','withheld']
    names=['Gaia 単独','TESS 探索','共通位相','別時期で予測']
    for i,pipe in enumerate(['QLP','TESS-SPOC']):
        ax=fig.add_axes([.216+.377*i,.604,.331,.131])
        ax.set_xlim(-145,404)
        ax.set_ylim(-.7,3.7)
        ax.axvline(0,color='#8296a4',lw=.8)
        ax.set_yticks([])
        ax.set_xticks([-100,0,100,200,300])
        ax.grid(axis='x',color=GRID,lw=.6,zorder=-1)
        ax.set_title(pipe,fontsize=9.5,color=TEXT)
        for k,(code,name) in enumerate(zip(clocks,names)):
            r=matched[code,pipe]
            y=3-k
            if not i:
                put(.067,.604+.131*(y+.7)/4.4,name,8.6)
            for key,color,dy in [('prf',BLUE,-.135),('corrected',SEA,.135)]:
                ax.errorbar(float(r[key]),y+dy,xerr=float(r[key+'_error']),fmt='o',ms=4,
                            color=color,capsize=2,elinewidth=1)
            ax.text(397,y,'n='+r['visits'],ha='right',va='center',fontsize=7,color=MUTED)
    put(.067,.569,'●  画像測光',9,BLUE)
    put(.231,.569,'●  補正済み測光',9,SEA)
    put(.45,.569,'単位は ppm。横線は誤差、n は観測した回数。',8.4,MUTED)
    put(.067,.538,'TESS 探索と共通位相では全期間を使って増光時刻を選んだ。共通位相は複数の処理に同じ周期と',8.8,TEXT)
    put(.067,.519,'基準時刻を課し、Gaia の局所解からのずれに応じて評価を下げた。各処理で使える露光は異なる。',8.8,TEXT)
    line(fig,.494)
    put(.067,.465,'2    観測時期を一つずつ除いた検証',12)
    put(.067,.438,'180日を超える空白で17セクターを4期に分けた。残りの画像測光で時刻と強度を調整し、',9,TEXT)
    put(.067,.419,'除いた時期の予測を検証。測定できた3期について、各処理で使える全露光を集計した。',9,TEXT)
    for x,h in [(.067,'測光'),(.441,'正の回数'),(.671,'振幅（ppm）'),(.932,'同等以上の対照')]:
        put(x,.384,h,8.6,MUTED,'left' if x<.1 else 'right')
    line(fig,.367)
    for i,(label,k) in enumerate([('画像測光（PRF）','PRF_mask'),('QLP','QLP_corrected'),('TESS-SPOC','TESS-SPOC_PDC')]):
        y=.348-i*.028
        a=tests[k]
        put(.067,y,label,9.2)
        for x,v in [(.441,f"{a['signed_visits']} / {a['visits']}"),
                    (.671,f"{float(a['height_ppm']):+.0f} ± {float(a['height_error']):.0f}"),
                    (.932,f"{int(a['controls_ge']):,} / {int(a['controls']):,}")]:
            put(x,y,v,9.4,TEXT,'right',jp=False)
    put(.067,.255,'対照は位相を共通にずらし、周期選択と予測をやり直したもの。上表は予測による残差の減少を比較。',8.7,MUTED)
    put(.067,.236,'この星の選択には全期間を使用した。各測光は露光を共有しており、独立した確認には至っていない。',8.7,MUTED)
    line(fig,.213)
    put(.067,.184,'3    今後の検証で区別したい時刻',12)
    first=calendar_rows[0]
    put(.067,.155,'2027年最初の予測中心を BTJD（BJD TDB − 2,457,000）で示す。増光幅の目安は約6時間。',8.9,TEXT)
    put(.067,.128,f"Gaia   {first['gaia_btjd']:.3f} ± {first['gaia_local_sigma_days']:.3f} d",9.7,BLUE,bold=True,jp=False)
    put(.43,.128,f"BLS   {first['bls_btjd']:.3f}",9.7,SEA,bold=True,jp=False)
    put(.686,.128,f"共通位相   {first['shared_btjd']:.3f}",9.6,SEA)
    put(.067,.098,'Gaia の誤差は局所共分散から伝播した1σ。測光による二つの時刻は仮説で、時刻精度は未確定。',8.7,MUTED)
    put(.067,.079,'可視性や観測地点での時刻補正は含まない。全予測は timing_2027.csv に収録。',8.7,MUTED)
    line(fig,.055)
    put(.067,.034,'Gaia / DPAC    •    TESS, MAST    •    OpenOrbit v2.4',8,MUTED,jp=False)
    put(.934,.034,'追加検証用の仮説',8,CLAY,'right')
    fig.savefig(path,metadata=dict(Title='TIC 274625582',CreationDate=datetime(2026,12,23,tzinfo=timezone.utc)))
    if path.parent!=CAT:
        fig.savefig(path.with_suffix('.png'),dpi=111)
    plt.close(fig)


def run(smoke):
    inputs={}
    def pin(path):
        inputs[str(path.relative_to(CAT.parents[1]))]=sha(path)
        return path
    g=load(pin(OUT/'gaia_checks'/(KEY+'.json')))['valid']['fits']['free']
    b=load(pin(OUT/'prf'/KEY/'result.json'))
    s=load(pin(OUT/'clock_scan'/SID/'results.json'))['shared']['positive']
    schedule=list(ephemerides(g,b,s))
    assert len(schedule) in (8,9)
    pred=load(pin(OUT/'season/predictions.json'))
    tests={r['product']:r for r in records(pin(CAT/'season_test.csv')) if r['direction']=='positive'}
    matched={(r['clock'],r['comparison']):r for r in records(pin(CAT/'paired.csv'))}
    assert len(pred['seasons'])==4 and sum(len(z['sectors']) for z in pred['seasons'])==17
    assert all(int(t['seasons'])==3 for t in tests.values())
    dest=OUT/'smoke/timing' if smoke else CAT
    dest.mkdir(parents=True,exist_ok=True)
    write(dest/'timing_2027.csv',schedule)
    figure(dest/'tic274625582.pdf',matched,tests,schedule)
    dump((dest if smoke else OUT/'season')/'timing.json',dict(inputs=inputs,gaia_period=g['theta'][0],
         bls_period=b['period'],shared_period=s['period'],first=schedule[0],last=schedule[-1],
         figure=sha(dest/'tic274625582.pdf'),times=sha(dest/'timing_2027.csv')))
    print(len(schedule),schedule[0],schedule[-1])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    run(**vars(parser.parse_args()))
