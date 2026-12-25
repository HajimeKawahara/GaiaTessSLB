"""Time-resolved 1-hour pulse profiles at five recorded schedules.

Fit all hour bins at once, explicitly integrating the data basis over
each exposure and projecting out the same sector trends, discontinuities
and pixel components as for the search. No pulse shape is enforced.
Bin heights and the recorded inter-bin covariance refer to that fit.
Also propagate the finite-source model through the same observation
operator. Its positive amplitude is not fitted to these data.

Uncertainties are conditional on the selected timing and covariance.
Held sectors do not set their own clock. Neither a binned fit statistic
nor a per-bin error is a survey significance.
"""
import argparse
from collections import defaultdict
import numpy as np

from scripts.search.selection3_review import clean
from . import CAT,OUT,sha,dump
from . import lead_grid,lead_dynamics as phys,lead_binary
from .catalog import write
from .census import source
from .lead_map import TIC,SID

HOURS=np.arange(-15,16,dtype=float)
IDS={'free':'free.free_i','lens':'lens.chord','dense':'dense.chord','dip':'dense_dip.free_i'}
MASKS=('all','season_1','season_2','season_3')


def basis(dt,cad):
    """Fractional overlap with disjoint one-hour bins."""
    d=24.*np.asarray(dt)[:,None]-HOURS[None,:]
    span=24.*cad
    assert span>0.
    over=np.minimum(.5,d+span/2.)-np.maximum(-.5,d-span/2.)
    return np.clip(over/span,0.,1.)


def system(q):
    names='period_days h k ci primary_mass K node primary_radius'
    return lead_binary.Binary(*(float(q[k]) for k in names.split()))


def block(curve,s,visit,orbit):
    center=float(visit['btjd'])
    scatter=max(1.,float(visit['scatter'] or 1.))
    dt=curve.t-center
    exposure=basis(dt,curve.cad)
    assert np.all(exposure.sum(axis=1)<1.+1.e-9)
    true=np.zeros(len(dt))
    near=abs(dt)<.75
    val,peak=lead_binary.exposure(orbit,dt[near],curve.cad)
    assert np.isclose(peak,float(visit['peak_ppm']),atol=1.e-7)
    true[near]=val
    weight=(curve.white*scatter)**-2
    x=exposure.T*weight
    work=x@phys.projected(curve,np.column_stack((exposure,true)))
    precision=work[:,:-1]
    if visit['status']=='measured':
        num=true@curve.v
        den=true@phys.projected(curve,true)
        np.testing.assert_allclose([peak*num/den,peak*curve.white/np.sqrt(den)],
                                   [float(visit['raw']),float(visit['formal'])],atol=1.e-5)
    return dict(precision=precision,data=x@curve.v,model=work[:,-1],
                coverage=24.*curve.cad*exposure.sum(axis=0),counts=(exposure>0.).sum(axis=0))


def solve(blocks,name,subset):
    def total(field):
        return sum(r[field] for r in blocks)
    def sq(y):
        return y@h@y
    h=total('precision')
    h=.5*(h+h.T)
    use=h.diagonal()>1.e-14
    assert use.any()
    sparse=h[np.ix_(use,use)]
    condition=np.linalg.cond(sparse)
    assert condition<1000.
    inv=np.zeros_like(h)
    inv[np.ix_(use,use)]=np.linalg.inv(sparse)
    obs=inv@total('data')
    expected=inv@total('model')
    err=np.sqrt(inv.diagonal())
    meta=dict(source_id=SID,tic_id=TIC,clock=name,subset=subset)
    entries=[]
    covariance=[]
    for j,hour in enumerate(HOURS):
        row=dict(meta,hour=int(hour),cadences=int(total('counts')[j]),coverage=total('coverage')[j],
                 sectors=sum(d['coverage'][j]>0. for d in blocks),valid=use[j])
        if use[j]:
            row.update(ppm=obs[j],error=err[j],z=obs[j]/err[j],expected=expected[j])
        entries.append(row)
        for k in range(j+1):
            covariance.append(dict(clock=name,subset=subset,hour_i=int(hour),hour_j=int(HOURS[k]),
                covariance=inv[j,k],precision=h[j,k]))
    info=sq(expected)
    assert info>0.
    scale=expected@h@obs/info
    summary=dict(meta,sectors=len(blocks),bins=int(use.sum()),condition=condition,chi2_null=sq(obs),
                chi2_expected=sq(obs-expected),scale=scale,scale_error=info**-.5,
                chi2_free=sq(obs-scale*expected),scale_z=scale*np.sqrt(info))
    def mean(take):
        v=take&use
        assert v.any()
        return v.astype(float)/sum(v)
    t=abs(HOURS)
    mid=mean(t<=2.)
    wings=mean((t>=5.)&(t<=10.))
    tests=dict(inner=mid,outer=wings,difference=mid-wings,
               left=mean((HOURS>=-9)&(HOURS<=-5)),right=mean((HOURS>=5)&(HOURS<=9)),
               symmetry=mean((HOURS>=1)&(HOURS<=3))-mean((HOURS<=-1)&(HOURS>=-3)))
    for kind,v in tests.items():
        a=v@obs
        e=np.sqrt(v@inv@v)
        summary.update({kind+'_ppm':a,kind+'_error':e,kind+'_expected':v@expected,kind+'_z':a/e})
    return summary,entries,covariance


def run(smoke,preview):
    assert smoke or not preview
    root=(OUT/'smoke' if smoke else OUT)/'lead_profile'
    root.mkdir(parents=True,exist_ok=True)
    pins={}
    q,curves,groups,_=lead_grid.setup(preview,pins)
    assert len(curves)==12 and len(groups)==3
    where=OUT/'smoke/lead_dynamics' if preview else CAT
    fits={r['model_id']:r for r in source(where/'lead_orbits.csv',pins)}
    epochs={(r['model_id'],int(r['sector'])):r for r in source(where/'lead_orbit_visits.csv',pins)}
    built={}
    sums=[]
    visits=[]
    matrix=[]
    records=[]
    for name in [*IDS,'held']:
        all_data=defaultdict(list)
        for s,a in sorted(curves.items()):
            seq=next(j for j,group in enumerate(groups,1) if s in group)
            key='valid.'+(f'omit_{seq}.chord' if name=='held' else IDS[name])
            model=fits[key]
            v=epochs[key,s]
            if key not in built:
                built[key]=system(model)
            part=block(a,s,v,built[key])
            for subset in ('all',MASKS[seq]):
                all_data[subset].append(part)
            visits.append(dict(clock=name,model_id=key,sector=s,season=seq,status=v['status'],
                center_btjd=float(v['btjd']),cadence=a.cad,white=a.white,scatter=float(v['scatter'] or 1.),
                coverage=part['coverage'].sum(),samples=int((part['counts']).sum())))
        for subset in MASKS:
            r,vec,mat=solve(all_data[subset],name,subset)
            sums.append(r)
            records+=vec
            matrix+=mat
            if subset=='all':
                print(name,*(round(r[k],2) for k in ['scale_z','inner_ppm','inner_error','difference_z',
                                   'left_z','right_z','symmetry_z','chi2_null','chi2_expected']),flush=True)
    files={}
    for key,data in [('summary',sums),('bins',records),('covariance',matrix),('epochs',visits)]:
        file=(root if smoke else CAT)/('lead_profile_'+key+'.csv.gz')
        write(file,clean(data))
        files[file.name]=sha(file)
    info=dict(profiles=len(sums),epochs=len(visits),bins=len(records),valid=sum(bool(r['valid']) for r in records),
              covariance=len(matrix))
    dump(root/'checks.json',dict(inputs=pins,files=files,summary=info))
    print(info,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true')
    cli.add_argument('--preview',action='store_true')
    run(**vars(cli.parse_args()))
