"""Check localized emission along TESS-centered Horizons trajectories.

The decision to measure an image uses only a center-time identification
inside two TESS pixels. Test direction by reversing each trajectory and
measuring paired differences in displaced intervals of the same sector.
"""
import argparse
from datetime import datetime, timezone

import numpy as np
from astropy.time import Time
from astropy.io import fits
from scripts.search.selection3_review import clean
from scripts.pixels.tic52869343 import mad
from . import load, dump, sha, ROOT, OUT, CAT, imaging
from .crossings import DEST, paths, inspect, sources, request, clock, TIME_TOL
from .roster import BATCHES, records
from .prf import calibrate
from .catalog import write
from .motion import trajectory, fit_image

CACHE = DEST / 'tracks'
TRIAL = OUT / 'smoke/crossing_images'


def folder(event,number):
    _,_,dest,earlier = paths(event)
    if (earlier/f'{number}.json').exists():
        return earlier
    return CACHE/dest.name


def field_for(event):
    sid = event['source_id']
    field = BATCHES[event['sample']]/'imaging'/sid/'field.json'
    if field.exists():
        return field
    return DEST/'imaging'/sid/'field.json'


def fetch(event,number):
    target,cube,_,_ = paths(event)
    star = load(target)['match']
    if not field_for(event).exists():
        imaging.FIELDS = DEST/'imaging'
        imaging.field(star)
    d = folder(event,number)
    d.mkdir(exist_ok=True,parents=True)
    info = d/f'{number}.json'
    if not info.exists():
        jd = clock(event,cube)[0].utc.jd
        def calendar(t):
            return Time(t,format='jd',scale='utc').isot[:19].replace('T',' ')
        params = dict(COMMAND=f'{number};',CENTER='500@-95',OBJ_DATA='YES',EPHEM_TYPE='OBSERVER',
                      START_TIME=calendar(jd-.8),STOP_TIME=calendar(jd+.8),STEP_SIZE='5 m',
                      TIME_DIGITS='SECONDS',ANG_FORMAT='DEG',QUANTITIES='1,9',EXTRA_PREC='YES',
                      CSV_FORMAT='YES')
        url,reply = request('https://ssd.jpl.nasa.gov/api/horizons.api',
                            {'format':'json',**{k:"'"+v+"'" for k,v in params.items()}})
        assert '$$SOE' in reply.get('result','') and '$$EOE' in reply['result'],str(reply)[:200]
        path = d/f'horizons_{number}.json'
        dump(path,reply)
        dump(info,dict(target=number,jd=jd,parameters=params,url=url,sha256=sha(path)))
    trajectory(d,number)


def matches(partial):
    if not partial:
        return list(records(CAT/'minor_planet_matches.csv'))
    data = []
    for x in sources(True):
        _,cube,dest,prev = paths(x)
        if cube.exists() and any((d/'jpl_id.json').exists() for d in (dest,prev)):
            data.extend(inspect(x,False)[1])
    return data


def quality_check(a,cube,c,w):
    """Allow a labeled test when every in-pulse cadence has exactly bit 2048.

    The sky model, PRF and reference still come from unflagged images.
    Neither these flagged images nor the result enters the strict screen.
    """
    inside = int((np.abs(a.raw[0]-c)<w/2).sum())
    if inside:
        return dict(quality_bits=0,strict_core=inside,flagged_core=0)
    data = fits.getdata(ROOT/load(cube)['path'],1)
    t = data['TIME'].astype(float)
    good = np.isfinite(t)
    for k in ['FLUX','FLUX_ERR']:
        good &= np.isfinite(data[k]).all(axis=(1,2))
    good &= (data['FLUX']!=0).any(axis=(1,2)) & (data['FLUX_ERR']>0).all(axis=(1,2))
    flags = data['QUALITY']
    strict = good & (flags==0)
    assert np.array_equal(a.raw[0],t[strict])
    assert np.array_equal(a.raw[1],data['FLUX'][strict].reshape(-1,81))
    core = (abs(t-c)<w/2) & good
    assert core.any() and (flags[core]==2048).all()
    keep = strict | (good & (flags==2048))
    assert np.all(np.diff(t[keep])>0)
    a.raw = t[keep],data['FLUX'][keep].astype(float).reshape(-1,81)
    return dict(quality_bits=2048,strict_core=0,flagged_core=int(core.sum()))


def measure(event,number,output):
    sid = event['source_id']
    target,cube,_,_ = paths(event)
    star = load(target)['match']
    assert star['source_id']==sid and star['tic_id']==event['tic_id']
    t = clock(event,cube)[0]
    d = folder(event,number)
    meta = d/f'{number}.json'
    info = load(meta)
    assert abs(info['jd']-t.utc.jd)<TIME_TOL and int(info['target'])==number
    assert info['parameters']['CENTER']=='500@-95'
    field = field_for(event)
    assert sha(field.with_suffix('.csv'))==load(field)['sha256']
    members = sorted(records(field.with_suffix('.csv')),key=lambda r:r['source_id']!=sid)
    assert members[0]['source_id']==sid
    c,w = float(event['center_btjd']),float(event['duration_days'])
    a = calibrate(cube,members,c,float(star['period_days']),w)
    quality = quality_check(a,cube,c,w)
    record,raw = fit_image(a,cube,trajectory(d,number),c,w)
    off = np.array(raw['offsets'])
    diff = off[:,0]-off[:,1]
    delta = record['moving_ppm']-record['reversed_ppm']
    row = dict(**event,number=number,**quality,**record,forward_minus_reverse=delta,
               direction_error=mad(diff),direction_ge=int(np.sum(diff>=delta)))
    files = (target,cube,field,field.with_suffix('.csv'),meta,d/f'horizons_{number}.json')
    pins = {str(f.relative_to(ROOT)):sha(f) for f in files}
    pins.update(a.cal['inputs'])
    save = output/f"{event['source_id']}_s{int(event['sector']):04d}_{number}.json"
    assert row['moving_error']>0 and row['direction_error']>0 and row['corrected_error']>0
    dump(save,clean(dict(measurement=row, calibration=a.cal, inputs=pins, **raw)))
    def print_pair(k):
        return '%+d ± %d'%(round(row[k+'_ppm']),round(row[k+'_error']))
    print(star['tic_id'],number, 'closest',round(row['minimum_pixels'],2),'moving',print_pair('moving'),
          'reversed',print_pair('reversed'),'direction',round(delta/row['direction_error'],2),
          'fixed',print_pair('target'),'residual',print_pair('corrected'),flush=True)
    return row,save,pins


def plot(rows,paths,pdf,smoke):
    from .overview import (line, text, plt, PdfPages, Line2D, MaxNLocator,
                           INK, GRID, SEA, CLAY, BLUE, MUTED)
    with PdfPages(pdf,metadata={'Title':'Selection 6 | 小惑星の影響',
                  'CreationDate':datetime(2026,12,23,tzinfo=timezone.utc)}) as pages:
        for page in range(0,len(rows),2):
            f = plt.figure(figsize=(8.27,11.69),facecolor='white')
            text(f,.063,.962,'SELECTION  6     /     TESS   +   JPL HORIZONS',9,SEA,bold=True,jp=False)
            text(f,.937,.962,f'{page//2+1:02d}   /   {(len(rows)+1)//2:02d}',9,MUTED,'right',jp=False)
            line(f,.944,.063,.937,color=INK)
            text(f,.062,.912,'単発増光に重なった小惑星の検証',18)
            text(f,.063,.880,'差分像の赤は増光、丸は小惑星の予測位置、十字は恒星の位置。時刻はパルス中心を基準とする。',8.8)
            for j,r in enumerate(rows[page:page+2]):
                y = .85 - j*.382
                d = load(paths[page+j])
                line(f,y,.063,.937)
                flag = '    /    QUALITY 2048' if r['quality_bits'] else ''
                text(f,.063,y-.023,f"TIC {r['tic_id']}    /    Sector {r['sector']}{flag}",11.6,INK,bold=True,jp=False)
                text(f,.937,y-.023,r['object'],11,CLAY,'right',bold=True,jp=False)
                limit = max(abs(np.asarray(b['image'])).max() for b in d['stamps'])
                for k,b in enumerate(d['stamps']):
                    ax = f.add_axes([.063+.145*k,y-.154,.138,.113])
                    ax.imshow(b['image'],origin='lower',vmin=-.85*limit,vmax=.85*limit,cmap='RdBu_r',interpolation='nearest')
                    ax.plot(*b['xy'],'o',mfc='none',mec='#103552',mew=1.35,ms=14)
                    ax.plot(*d['target'],'+',c='white',ms=11,mew=3)
                    ax.plot(*d['target'],'+',c='#103552',ms=10,mew=1.4)
                    ax.set(xlim=(-.5,8.5),ylim=(-.5,8.5),xticks=[],yticks=[])
                    text(f,.132+.145*k,y-.164,f"{b['hour']:+.1f} h",8,MUTED,'center',jp=False)
                text(f,.525,y-.059,f"BTJD  {float(r['center_btjd']):.5f}      V {r['V']:.1f}",9,INK,bold=True,jp=False)
                text(f,.525,y-.082,f"最接近 {r['minimum_pixels']:.2f} 画素    対照 {r['controls']} 回",9)
                for k,(field,label,color) in enumerate([('target','標的',BLUE),('corrected','差し引き後',SEA)]):
                    text(f,.525,y-.11-.022*k,label,9,color)
                    text(f,.937,y-.11-.022*k,f"{r[field+'_ppm']:+,.0f} ± {r[field+'_error']:,.0f} ppm",
                         10,color,'right',bold=True,jp=False)
                text(f,.525,y-.164,f"順方向と逆方向の差   {r['forward_minus_reverse']/r['direction_error']:+.1f} σ",8.8,MUTED)
                ax = f.add_axes([.143,y-.319,.79,.118])
                t = 24*(np.array(d['time'])-float(r['center_btjd']))
                w = float(r['duration_days'])
                span = min(16.,max(6.,w*15))
                ax.axhline(0,color=MUTED,lw=.6)
                ax.axvspan(-12*w,12*w,color='#e2edf4',alpha=.5)
                step = max(.24*span/6,np.median(np.diff(t))*1.1)
                for name,col in [('target_ppm',BLUE),('corrected_ppm',SEA)]:
                    h = np.array(d[name])
                    groups = np.floor(t/step)
                    data = [(t[groups==g].mean(),h[groups==g].mean()) for g in np.unique(groups[abs(t)<span])]
                    ax.plot(*np.array(data).T,'.',ms=4.6,color=col,alpha=.93)
                ax.plot(t,d['modeled_ppm'],color=CLAY,lw=1.5)
                ax.set(xlim=(-span,span),ylabel='ppm',xlabel='Hours')
                ax.grid(axis='y',color=GRID,lw=.45)
                ax.yaxis.set_major_locator(MaxNLocator(4))
            if page+1==len(rows):
                # Use the unpaired panel to compare the positions and fluxes.
                line(f,.468,.063,.937)
                text(f,.063,.444,'移動光源の差し引き前後',12,INK)
                text(f,.937,.444,'観測時刻をずらした対照から誤差を推定',8.4,MUTED,'right')
                header = [( .064,'TIC'),(.275,'小惑星番号'),(.422,'最接近 (画素)'),
                          (.599,'混入量 (ppm)'),(.800,'残差 (ppm)'),(.934,'残差 S/N')]
                for j,(x,title) in enumerate(header):
                    text(f,x,.414,title,8.3,MUTED,'right' if j else 'left')
                for i,rec in enumerate(rows):
                    y = .390-.022*i
                    z = rec['corrected_ppm']/rec['corrected_error']
                    labels = (rec['tic_id'],str(rec['number']),f"{rec['minimum_pixels']:.2f}",
                              f"{rec['implied_ppm']:+,.0f}",
                              f"{rec['corrected_ppm']:+,.0f} ± {rec['corrected_error']:,.0f}",f'{z:+.2f}')
                    for j,((x,_),value) in enumerate(zip(header,labels)):
                        text(f,x,y,value,8.7,CLAY if j==5 and abs(z)>=2 else INK,
                             'right' if j else 'left',jp=False)
                line(f,.196,.063,.937,color=GRID)
                text(f,.063,.174,'小惑星を一定の明るさと仮定した。差し引き後にも信号が残る場合、他の光源やモデル誤差を含みうる。',8.6)
                text(f,.063,.150,'TIC 5675311 は増光中の全フレームに品質フラグ 2048 が付くため、補助的な測定とした。',8.6)
            for i,(x,c,title) in enumerate([(.068,BLUE,'標的位置での測光'),(.351,CLAY,'移動光源からの混入推定'),(.685,SEA,'差し引いた後の測光')]):
                f.add_artist(Line2D([x,x+.033],[.077,.077],lw=1.8,color=c,transform=f.transFigure))
                text(f,x+.045,.077,title,9,c)
            line(f,.059,.063,.937)
            text(f,.063,.041,'標的の変動を除いた画像成分に等光度の小惑星を当てはめ、標的位置の測光への寄与を推定。',8.25,MUTED)
            text(f,.063,.025,'誤差と順逆差の単位は同じセクターで時刻を移したときのばらつき。軌道や光学応答の系統誤差を含まない。',8.25,MUTED)
            pages.savefig(f,dpi=150)
            if smoke:
                f.savefig(TRIAL/f'page{page//2+1}.png',dpi=110)
            plt.close(f)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    p = parser.add_mutually_exclusive_group()
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--smoke',action='store_true')
    parser.add_argument('--partial',action='store_true',help='Test already cached cases while building the cohort')
    args = parser.parse_args()
    assert not args.partial or args.fetch or args.smoke
    cohort = matches(args.partial)
    assert cohort
    rows,files,pins,missing = [],[],{},[]
    for event in cohort:
        number = int(event['object'].split()[0])
        if args.fetch:
            try:
                fetch(event,number)
                print('ready',event['tic_id'],number,flush=True)
            except Exception as err:
                print('unavailable',event['tic_id'],number,repr(err)[:360],flush=True)
                missing.append(event['event_id'])
            continue
        if args.partial and not (folder(event,number)/f'{number}.json').exists():
            continue
        row,file,fileset = measure(event,number,(TRIAL if args.smoke else DEST)/'fits')
        for k,v in fileset.items():
            assert pins.setdefault(k,v)==v
        rows.append(row)
        files.append(file)
    assert not missing,missing
    if args.fetch:
        return
    assert len(files)==len(set(files)) and rows
    dest = TRIAL if args.smoke else CAT
    out = TRIAL if args.smoke else DEST
    csv,pdf = dest/'crossings.csv',dest/'crossings.pdf'
    write(csv,clean(rows))
    plot(rows,files,pdf,args.smoke)
    dump(out/'measurements.json',dict(fits=len(rows),events=len({r['event_id'] for r in rows}),
         csv=sha(csv),pdf=sha(pdf),inputs=pins,individual={f.name:sha(f) for f in files}))


if __name__=='__main__':
    run()
