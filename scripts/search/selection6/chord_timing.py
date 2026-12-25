"""Local timing sensitivity of the 181-day signal in TIC 382302753.

Keep the eight windows selected by the original ephemeris. S89 lacks
coverage at the center. The S96 gap also affects the central chord.
Move the endpoints of the measured range by up to 0.30 days each,
then repeat for 0.75 days, interpolating every intervening shift. Test two
conditional widths and three noise models. Fit the background covariance
outside the union of the trial pulses. Use a common nonnegative amplitude
on each training set. Report excluded-season contrasts separately.
Ephemeris selection already used TESS and Gaia. This is not a new search,
a significance calibration, or a posterior for future timings.
"""
import argparse
from collections import defaultdict
from datetime import datetime,timezone,timedelta
from types import SimpleNamespace

import numpy as np
from scipy.linalg import cholesky,solve_triangular
from astropy.coordinates import SkyCoord

from scripts.search.selection3_review import clean
from . import CAT,OUT,ROOT,dump,sha
from . import chord_field as wide,chord_test as chord,red_model as red,scene_fit as scene
from . import pointing
from .catalog import write
from .census import source
from .epoch_checks import pin

STEP=.015
N=50
LIMITS=(20,50)
EARLY=2
LATE=16
HALF=2.5
GRID=np.stack(np.meshgrid(np.arange(-N,N+1),np.arange(-N,N+1)),axis=0).reshape(2,-1).T
ZERO=int(np.flatnonzero((GRID==0).all(axis=1))[0])


def shift(n):
    return GRID@np.array([LATE-n,n-EARLY])*(STEP/(LATE-EARLY))


def prepare(a,c,n,rate):
    """Return one binned rate and a function for equally binned pulse templates."""
    width=.30
    stride=max(1,round(1./48/a.cad))
    x=red.local(a,c,width,HALF,stride)
    if x is None:
        return
    i,j=np.searchsorted(a.times,[c-HALF,c+HALF])
    d=a.times[i:j]-c
    bins=np.rint(d/(a.cad*stride)).astype(int)
    first=np.r_[0,np.flatnonzero(np.diff(bins))+1]
    counts=np.diff(np.r_[first,len(d)])
    assert np.allclose(x.t,np.add.reduceat(d,first)/counts)
    x.y*=1.e6/rate
    offsets,index=np.unique(np.round(shift(n),11),return_inverse=True)
    def response(width,mu):
        h=chord.chord(d[:,None],offsets[None,:],width,a.cad,mu)
        area=width*(1.-chord.U+chord.U*mu*np.pi/4.)/(1.-chord.U+chord.U*mu)
        b=np.add.reduceat(h,first,axis=0)/counts[:,None]
        assert not (abs(b[abs(x.t)>1.39])>1.e-9).any()
        valid=h.sum(axis=0)*a.cad/area
        return b,index,valid
    return x,response


def estimate(x,templates,info,model,limit):
    inside=np.all(abs(GRID)<=limit,axis=1)
    x.train=abs(x.t)>limit*STEP+.64
    X=x.X if model!='red_native' else x.X[:,:3]
    restricted=SimpleNamespace(**dict(vars(x),X=X))
    k=red.learn(restricted)
    assert k and k['noise']>0.
    K=np.diag(x.e**2)
    if model=='white_pc4':
        noise=k['white_only']
        k.update(noise=noise,ratio=0.,length=0.,improvement=0.)
    else:
        noise=k['noise']
        if k['ratio']:
            K+=red.ker(np.subtract.outer(x.t,x.t),k['length'])*k['ratio']**2
    L=cholesky(K,lower=True)*noise
    def whiten(a):
        return solve_triangular(L,a,lower=True)
    basis=red.basis(whiten(X))
    residual=whiten(x.y)
    residual-=basis@(basis.T@residual)
    for ix,(b,index,coverage) in templates.items():
        assert not (abs(b[x.train][:,np.unique(index[inside])])>1.e-9).any()
        u=whiten(b)
        u-=basis@(basis.T@u)
        measured=(u.T@residual)[index]
        precision=np.sum(u**2,axis=0)[index]
        ok=inside&(coverage[index]>=.85)&(coverage[index]<=1.15)&(precision>0.)
        if not ok[ZERO]:
            assert ix==10 and info['sector']==96 and coverage[index[ZERO]]<.85
            continue
        fixed=measured[ZERO]/precision[ZERO]
        err=precision[ZERO]**-.5
        assert np.isclose(fixed/err,measured[ZERO]/np.sqrt(precision[ZERO]))
        meta=dict(info,**k,model=model,index=ix,grid_covered=sum(ok),grid_size=sum(inside),limit=limit*STEP,
                  fixed_ppm=fixed,error=err,fixed_snr=fixed/err,coverage=coverage[index[ZERO]])
        yield meta,measured,precision,ok


def grid_search(items,clock,predicted):
    p,t0=clock
    subsets=[('all',items),('without96',[a for a in items if a[0]['sector']!=96])]
    for label,data in subsets:
        if label=='all' and data[0][0]['index']==10:
            continue
        season=sorted(set(r[0]['season'] for r in data))
        groups=[-1]+season
        for hold in groups:
            use=[z for z in data if z[0]['season']!=hold]
            yes=[z for z in data if z[0]['season']==hold or hold==-1]
            score=sum(z[1] for z in use)
            info=sum(z[2] for z in use)
            legal=np.logical_and.reduce([z[3] for z in use])
            statistic=np.where(legal,score/np.sqrt(np.maximum(info,1.e-25)),-np.inf)
            j=int(np.argmax(statistic))
            assert statistic[j]>-np.inf
            amp=max(0.,score[j]/info[j])
            slope=(GRID[j,1]-GRID[j,0])*STEP/(LATE-EARLY)
            clock0=t0+STEP*GRID[j,0]-EARLY*slope
            a,b=score[ZERO],info[ZERO]
            info_fixed=2.*predicted*a-predicted**2*b
            measured=[z for z in yes if z[3][j]]
            observed=sum(z[1][j] for z in measured)
            sensitivity=sum(z[2][j] for z in measured)
            m=data[0][0]
            output=dict(model=m['model'],index=m['index'],sample=label,held_season=hold,
                 n_train=len(use),n_test=len(yes),measured=len(measured),allowed=sum(legal),
                 fixed_ppm=a/b,fixed_error=1./np.sqrt(b),fixed_snr=a/np.sqrt(b),
                 predicted_ppm=predicted,wd_gain=info_fixed,bright_ppm=amp,bright_snr=statistic[j],
                 t0_btjd=clock0,period_days=p+slope,early=STEP*GRID[j,0],late=STEP*GRID[j,1],
                 limit=m['limit'],boundary=bool(np.isclose(max(abs(GRID[j]))*STEP,m['limit'])),positive=sum(z[1][j]>0 for z in measured),
                 test_score=observed,test_precision=sensitivity,test_gain=2.*amp*observed-amp**2*sensitivity)
            if sensitivity:
                output.update(test_ppm=observed/sensitivity,test_error=sensitivity**-.5,
                              test_snr=observed/np.sqrt(sensitivity))
            yield output


def future(rows,clock,t,pins):
    model,positions=pointing.projections(t)
    schedule=pointing.program(model)
    coord=SkyCoord(float(t['ra']),float(t['dec']),unit='deg')
    pin(pins,pointing.PLACE/'sector.html')
    pin(pins,pointing.PLACE/'reader/tess_stars2px.py')
    p,t0=clock
    for n in range(19,23):
        fixed=t0+n*p
        for r in [None,*rows]:
            when=(float(r['t0_btjd'])+n*float(r['period_days']) if r else fixed)
            utc,correction=pointing.geocentric(when,coord)
            date=datetime.fromisoformat(utc).replace(tzinfo=timezone.utc)
            s,=[j for j,v in schedule.items() if v['start']<=utc[:10]<v['stop']]
            header={k:r[k] for k in ('model','index','sample','held_season','boundary','limit')} if r else dict(model='selection')
            yield dict(header,cycle=n,btjd=when,from_selection_days=when-fixed,
                       utc_geocenter=utc,jst=date.astimezone(timezone(timedelta(hours=9))).isoformat(),
                       correction_days=correction,sector=s,detector=(s,False) in positions,
                       aberrated=(s,True) in positions)


def run(smoke,preview):
    assert smoke or not preview
    dest=(OUT/'smoke' if smoke else OUT)/'chord_timing'
    dest.mkdir(exist_ok=True,parents=True)
    where=dest if smoke else CAT
    pins={}
    t,=[q for q in source(CAT/'census.csv.gz',pins) if q['source_id']==chord.SID]
    data={int(q['sector']):q for q in source(CAT/'detector_sectors.csv.gz',pins) if q['source_id']==chord.SID}
    grid=list(source((OUT/'smoke/chord_test' if preview else CAT)/'chord_orbits.csv',pins))
    models={i:min((v for v in grid if int(v['index'])==i),key=lambda r:float(r['chi2'])) for i in (0,10)}
    ref={int(r['sector']):r for r in source((OUT/'smoke/chord_field' if preview else CAT)/'wide_chord_levels.csv',pins)}
    fields=scene.fields.read(t,pins)
    tests=[q for q in source(CAT/'direct_opportunities.csv.gz',pins) if q['test_id']==chord.KEY]
    clock=None
    trials=defaultdict(list)
    visits=[]
    last=0.
    season=0
    for entry in sorted(tests,key=lambda q:float(q['center_btjd'])):
        n,s,c=int(entry['cycle']),int(entry['sector']),float(entry['center_btjd'])
        p=float(entry['period_days'])
        if not clock:
            clock=p,c-n*p
        assert abs(c-clock[1]-clock[0]*n)<1.e-7
        if c-last>2.5*p:
            season+=1
        last=c
        a=wide.detector(t,data[s],pins)
        static,X,J=wide.field_fit(a,fields,c)
        assert np.isclose(static['ref_eps'],float(ref[s]['ref_eps']))
        a.proj=wide.project(np.column_stack((wide.sky(a,6),J)),a.noise)
        x,_,_,_,_=scene.fit(a,X[:,:-1])
        pair=prepare(x,c,n,static['ref_eps'])
        if pair is None:
            assert s==89
            continue
        y,function=pair
        templates={i:function(float(m['duration_days']),float(m['mu'])) for i,m in models.items()}
        for mode in ('white_pc4','red_pc4','red_native'):
            info=dict(sector=s,season=season,cycle=n,center_btjd=c)
            for limit in LIMITS:
                for item in estimate(y,templates,info,mode,limit):
                    result=item[0]
                    visits.append(result)
                    trials[mode,result['index'],limit].append(item)
        print('S',s,season,n,flush=True)
    scores=[]
    for (mode,ix,limit),group in trials.items():
        assert group[0][0]['cycle']==EARLY
        assert len(group)==(7 if ix==0 else 6)
        assert group[-1][0]['cycle']==(LATE if ix==0 else 12)
        scores+=list(grid_search(group,clock,float(models[ix]['crossing_wd_peak_ppm'])))
    projections=list(future(scores,clock,t,pins))
    files={}
    for suffix,table in [('visits',visits),('fits',scores),('future',projections)]:
        path=where/('chord_timing_'+suffix+'.csv')
        write(path,clean(table))
        files[path.name]=sha(path)
    summary=dict(sectors=len(tests),tested=len(set(q['sector'] for q in visits)),models=len(scores),
                 grid=len(GRID),inner=(2*LIMITS[0]+1)**2,observations=len(visits),future=len(projections),
                 projected=sum(r['detector'] for r in projections))
    dump(dest/'checks.json',dict(summary=summary,inputs=pins,files=files))
    print(summary,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
