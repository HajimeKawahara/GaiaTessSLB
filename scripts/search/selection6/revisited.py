"""Revisit two single events from the earlier selections with new orbital and pixel tests."""
import argparse
from datetime import datetime, timezone

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.optimize import minimize
from scipy.stats import binned_statistic

from scripts.common.pulse_search import robust_sigma
from scripts.search.lc_lookalikes import native, profile
from scripts.search.selection3_review import clean
from . import ROOT, OUT, CAT, dump, load, sha
from . import dynamics, motion, rv, solo
from .catalog import write
from .overview import text, line, INK, BLUE, SEA, CLAY, MUTED, GRID
from .prf import calibrate
from .roster import records

KEY = 'tic425703690_s0102_gaia5795606707192913536_compact_t4130.458581_d0.500000'
SID = '5795606707192913536'
TAG = '425703690_s0102_4130.458581'
ASTEROID_TAG = '242968631_s0071_3241.750866'


def fit_shape(t, y, cad, kind, degree):
    """Compare identical baselines and equal numbers of profile parameters."""
    basis = np.polynomial.polynomial.polyvander(t, degree)
    noise = robust_sigma(np.diff(y))/np.sqrt(2)
    def model(params):
        h = profile(t, cad, kind, *params)
        design = np.column_stack([basis, h])
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        return beta, design@beta
    def chi(params):
        beta, prediction = model(params)
        return np.sum(((y-prediction)/noise)**2) if beta[-1] > 0 else 1e40
    initial = [(0,.5), (-.05,.4), (-.15,.25), (-.12,.35), (.08,.22)]
    fits = (minimize(chi, z, method='Nelder-Mead', bounds=[(-.26,.26),(.04,.80)]) for z in initial)
    best = min(fits, key=lambda f:f.fun)
    assert best.success and best.fun < 1e35
    beta, prediction = model(best.x)
    return dict(height_ppm=beta[-1], shift=best.x[0], duration=best.x[1],
                loss=best.fun, noise=noise), prediction


def shapes(photometry, center):
    output, drawings = [], {}
    for label, (time, flux) in photometry.items():
        dt = np.median(np.diff(time))
        for half in (.55, .75, 1., 1.5):
            mask = (abs(time-center)<half) & np.isfinite(flux)
            t = time[mask]-center
            y = flux[mask]-np.median(flux[mask])
            for degree in (1,2):
                row = dict(product=label, half=half, degree=degree, n=len(y), cadence=dt)
                curves = [t,y]
                for model in ('pulse','flare'):
                    result, pred = fit_shape(t,y,dt,model,degree)
                    curves.append(pred)
                    row.update({model+'_'+k:v for k,v in result.items()})
                row['flare_minus_pulse'] = row['flare_loss']-row['pulse_loss']
                output.append(row)
                if half==.75 and degree==2:
                    drawings[label] = curves
    return output, drawings


def astrometry(t, record, old):
    astro, velocities = dynamics.astrometric_epochs(SID), rv.read_velocity(SID)
    time, y, err, base, n = astro
    r = old['gaia']['fits']['free']
    m = dynamics.apparent(time,base,r['period'],r['eccentricity'],r['omega'],r['tp'],r['cos_i'])
    delta = y-m@np.linalg.lstsq(m/err[:,None],y/err,rcond=None)[0]
    score = delta/err
    assert np.isclose(score@score,r['al_chi2'])
    good = abs(score)<8.
    factor = np.maximum(abs(score)/3., 1.)
    residual = [dict(btjd=x, error=s, residual=z, standard=z/s, retained=a, error_factor=b)
                for x,s,z,a,b in zip(time,err,delta,good,factor,strict=True)]
    # Counts of CCD samples refer only to the complete fit. Work with the
    # retained transit means throughout the sensitivity analysis.
    filtered = (time[good], y[good], err[good], base[good], None)
    inflated = (time, y, err*factor, base, n)
    rows, fits = [], {}
    for name, selection in [('all',astro), ('drop_8',filtered), ('scale_3',inflated)]:
        data = solo.fit(t,record,selection,velocities)
        fits[name] = data
        for kind, z in data['fits'].items():
            assert z['converged']
            if name == 'all':
                assert np.isclose(z['chi2'],old['gaia']['fits'][kind]['chi2'])
            var = np.asarray(z.get('period_time_covariance', []))
            # A fixed center has only the conditional period uncertainty.
            projection = np.ones(2)
            error = np.sqrt(projection@var@projection) if var.size else z['p_error']
            rows.append(dict(test=name, fit=kind, n_al=data['transits'], n_rv=data['valid_rv'],
                free_dof=data['free_dof'], **{k:z[k] for k in
                ('period','p_error','shift','tc','i_deg','chi2','al_chi2','rv_chi2','delta',
                 'b','duration','central_width','dark_mass','point_ppm')},
                time_error=z.get('tc_error'), rv_mass=z['rv_scales']['companion_mass_msun'],
                next_btjd=z['tc']+z['period'], next_local_error=error))
    return clean(rows), clean(residual), clean(fits)


def collect():
    old = load(OUT/'solo'/KEY/'result.json')
    star = load(OUT/'targets'/(SID+'.json'))['match']
    measurement = load(OUT/'velocity/events'/(KEY+'.json'))['fit']
    case = load(OUT/'sectors'/(SID+'_s0102.json'))['sector']
    assert old['source_id'] == star['source_id'] == case['source_id'] == SID
    assert case['provenance'] == 'QLP'
    c = measurement['centers'][0]
    width = measurement['duration']
    field = OUT/'imaging'/SID
    members = sorted(records(field/'field.csv'),key=lambda r:r['source_id']!=SID)
    assert members[0]['source_id'] == SID and sha(field/'field.csv') == load(field/'field.json')['sha256']
    a = calibrate(field/'s0102.json',members,c,float(star['period_days']),width)
    x, img = a.raw
    prf = (img-a.ref)@a.op['prf'][0]*a.units
    lc = native(dict(product='QLP'),ROOT/case['path'])
    q = load(OUT/'skybot'/TAG/'jpl_id.json')['reply']
    assert q.get('warning') == 'no matching records'
    stats = dict(event_id=KEY, center=c, width=width, JPL=q['warning'],
                 native_core=int(sum(abs(x-c)<width/2)), motion_core=int(sum(abs(a.t-c)<width/2)),
                 reference=old['images']['position'], nearby=old['images']['deblend']['others'],
                 photometry={case['path']:sha(ROOT/case['path']), **a.cal['inputs']})
    tables, drawings = shapes({'QLP':(lc['time'],1e6*lc['flux']), 'SAP':(lc['time'],1e6*lc['sap']),
                               'PRF':(x,prf)},c)
    orbit, residuals, fits = astrometry(star,measurement,old)
    return tables, drawings, orbit, residuals, stats, fits


def pulse_page(shapes, drawings, orbit, stats):
    fig = plt.figure(figsize=(8.27,11.69))
    text(fig,.066,.955,'SELECTION 6    /    RETURNING TARGETS',9,SEA,bold=True,jp=False)
    text(fig,.935,.955,'01    /    02',9,MUTED,'right',jp=False)
    text(fig,.064,.905,'TIC 425703690　単発増光を引き続き保留',17.5)
    text(fig,.065,.866,'Selection 5 の S5-0182 と同じ増光。TESS の他の観測は、推定周期での再来時刻をカバーしていません。',8.8)
    line(fig,.838)
    text(fig,.065,.809,'Sector 102   /   BTJD 4130.45858 を中心とする測光',11,INK)
    text(fig,.066,.778,'同じ時期の TESS 観測です。点は30分ごとの中央値、曲線は元の時間分解能での当てはめです。',8.7,MUTED)
    for j,(k, values) in enumerate(drawings.items()):
        t, y, p, f = values
        ax = fig.add_axes([.087+.297*j,.591,.252,.14])
        edges = np.arange(-18,18.01,.5)
        u = binned_statistic(t*24,y,'median',bins=edges)[0]
        ax.plot(.5*(edges[1:]+edges[:-1]),u/1000,'.',ms=4.3,color=MUTED,alpha=.85)
        ax.plot(t*24,p/1000,c=BLUE,lw=1.7)
        ax.plot(t*24,f/1000,c=CLAY,lw=1.4,ls='--')
        ax.set(xlim=(-18,18),xticks=[-16,-8,0,8,16],xlabel='Hours',title=k+'  /  ppt')
        ax.grid(axis='y',lw=.48,color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.title.set_fontsize(10)
    text(fig,.065,.525,'実線　レンズ増光の近似波形',9.2,BLUE)
    text(fig,.382,.525,'破線　フレアの近似波形',9.2,CLAY)
    text(fig,.936,.525,'両方とも二次式で背景を近似',8.6,MUTED,'right')
    n = sum(r['flare_minus_pulse']>0 for r in shapes)
    text(fig,.065,.489,f"測光法・時間幅・背景の次数を変えた{len(shapes)}通りのうち、{n}通りで増光波形の残差が小さくなりました。",9.2)
    text(fig,.065,.464,'前後1.5日を直線で近似すると全測光で優劣が逆転します。これらは相関した比較です。',9.2)
    text(fig,.065,.439,f"位置固定の画像測光（PRF）では、増光中の{stats['native_core']}枚すべてが厳しい画像変動の制限を外れます。",9.2)
    text(fig,.065,.414,'通常の品質フラグだけで測ると増光が残りますが、約5秒角離れた星と十分には分離できません。',9.2)
    line(fig,.382)
    text(fig,.065,.352,'Gaia の位置と視線速度の再フィット',11,INK)
    text(fig,.065,.322,'位置の残差が30σを超える2回の扱いで、次の合の時刻が変わります。',9,MUTED)
    labels = ['位置観測の扱い','通過回数','周期（日）','衝突径数','次の合（BTJD）','中心通過のΔχ²']
    xx = [.065,.364,.502,.618,.795,.939]
    for j,label in enumerate(labels):
        text(fig,xx[j],.286,label,8.2,MUTED,'right' if j else 'left')
    line(fig,.268)
    for i,(test,name) in enumerate([('all','すべて使用'),('drop_8','8σ以上を除外'),('scale_3','3σ超の点の重みを低減')]):
        a = {r['fit']:r for r in orbit if r['test']==test}
        r, z = a['free'], a['central']
        labels = [name, str(r['n_al']),f"{r['period']:.3f}", f"{r['b']:.2f}",
                  f"{r['next_btjd']:.1f} ± {r['next_local_error']:.1f}", f"{z['delta']:.2f}"]
        for j,v in enumerate(labels):
            text(fig,xx[j],.245-i*.031,v,8.7,INK,'right' if j else 'left',jp=(j==0))
    line(fig,.16)
    z=next(r for r in orbit if r['test']=='drop_8' and r['fit']=='central')
    text(fig,.065,.13,'表の周期と合は増光時刻を使わない自由解。右端は増光時刻に中心通過を課したときの悪化量です。',8.4)
    text(fig,.065,.101,f"2回を除外し中心通過を仮定すると、次は BTJD {z['next_btjd']:.2f} ± {z['next_local_error']:.2f} です。現象の同定には再観測が必要です。",8.4)
    text(fig,.065,.065,'BTJD は BJD TDB − 2457000。誤差は各モデル内の局所近似で、系統誤差や観測可能性を含みません。',8.3,MUTED)
    return fig


def moving_page(doc):
    fig=plt.figure(figsize=(8.27,11.69))
    r=doc['measurement']
    text(fig,.066,.955,'SELECTION 6    /    RETURNING TARGETS',9,SEA,bold=True,jp=False)
    text(fig,.935,.955,'02    /    02',9,MUTED,'right',jp=False)
    text(fig,.064,.905,'TIC 242968631　視野を横切った小惑星',17.5)
    text(fig,.065,.866,'Selection 1 の S1-0027 と同じ増光。TESS の位置から見た (3477) Kazbegi の動きで説明できます。',8.8)
    line(fig,.838)
    text(fig,.065,.805,'Sector 71   /   差分像と JPL Horizons の予測',11,INK)
    text(fig,.065,.774,'各時刻の赤い領域が光量の増加です。＋は対象星、○は小惑星の予測位置です。',9,MUTED)
    limit=max(np.max(abs(np.array(b['image']))) for b in doc['stamps'])*.85
    for j,b in enumerate(doc['stamps']):
        ax=fig.add_axes([.064+j*.30,.539,.264,.201])
        ax.imshow(b['image'],origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='nearest')
        ax.plot(*b['xy'],'o',mfc='none',mec=INK,mew=1.7,ms=19)
        ax.plot(*doc['target'],'+',c='white',ms=18,mew=4.1)
        ax.plot(*doc['target'],'+',c=INK,ms=16,mew=1.7)
        ax.set(xlim=(-.5,8.5),ylim=(-.5,8.5),xticks=[],yticks=[])
        ax.set_xlabel(f"{b['hour']:+.1f} h",fontsize=10,labelpad=5)
    text(fig,.065,.47,'対象星と小惑星を分離した測光',11,INK)
    text(fig,.065,.436,'対象位置の測光',9,BLUE)
    text(fig,.365,.436,'予測した混入成分',9,CLAY)
    text(fig,.693,.436,'混入を除いた測光',9,SEA)
    ax=fig.add_axes([.118,.22,.813,.192])
    t=24*(np.array(doc['time'])-r['detection_btjd'])
    ax.axvspan(-r['width']*12,r['width']*12,color=GRID,alpha=.55)
    ax.axhline(0,color=MUTED,lw=.6)
    for name,color in [('target_ppm',BLUE),('corrected_ppm',SEA)]:
        edges=np.arange(-5.5,5.51,.25)
        y=binned_statistic(t,doc[name],'mean',bins=edges)[0]
        ax.plot(.5*(edges[1:]+edges[:-1]),y,'o',ms=3.9,color=color)
    ax.plot(t,doc['modeled_ppm'],color=CLAY,lw=2)
    ax.set(xlabel='Hours from BTJD %.6f'%r['detection_btjd'],ylabel='ppm',xlim=(-5.5,5.5))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    line(fig,.156)
    text(fig,.065,.129,f"最接近時は星から {r['minimum_pixels']:.2f} 画素。固定位置の増光は {r['target_ppm']:.0f} ± {r['target_error']:.0f} ppm から {r['corrected_ppm']:.0f} ± {r['corrected_error']:.0f} ppm に減少します。",9.2)
    text(fig,.065,.092,'星の光度変化では説明できない画像成分だけで小惑星の明るさを測り、対象位置への混入を予測しました。',8.4,MUTED)
    text(fig,.065,.065,'各点は15分平均、背景の帯は検出したパルスの幅です。誤差は同じセクターで時刻をずらした試験に基づきます。',8.4,MUTED)
    return fig


def run(smoke):
    root=OUT/'smoke/revisited' if smoke else CAT
    root.mkdir(exist_ok=True,parents=True)
    dest=root if smoke else OUT
    moving=OUT/('smoke/motion' if smoke else 'motion')/'3477.json'
    entry=motion.analyze(3477,'Kazbegi',ASTEROID_TAG,OUT,smoke)
    tables, drawings, orbit, residual, stats, fits=collect()
    files={'single_shapes.csv':tables, 'single_orbits.csv':orbit, 'single_residuals.csv':residual,
           'asteroid_3477.csv':[entry]}
    for name, rows in files.items():
        write(root/name,clean(rows))
    path=root/'revisited.pdf'
    with PdfPages(path,metadata={'Title':'Two earlier single pulses',
                                'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)}) as pdf:
        for f in (pulse_page(tables,drawings,orbit,stats), moving_page(load(moving))):
            pdf.savefig(f,dpi=160)
            plt.close(f)
    count=sum(v['flare_minus_pulse']>0 for v in tables)
    doc=dict(preliminary=smoke, pulse_preferred=count, checks=len(tables), stats=stats, fits=fits,
             asteroid=sha(moving), files={name:sha(root/name) for name in [*files, path.name]})
    dump(dest/'revisited.json',clean(doc))
    print(count,len(tables),stats['native_core'],stats['motion_core'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    run(parser.parse_args().smoke)
