"""Reconstruct the scores of the physical templates and the omitted seasons.

Use the CSV measurements, the Gaia covariance and the stored rotation maxima.
Avoid calling the search or its C++ kernel. The precision calculation itself
is checked against a direct dense solve in test_lens_curve.
"""
from collections import Counter, defaultdict
import math

import numpy as np

from . import CAT,OUT
from .check_review import archive
from .rechecks import by_columns
from .validate import rows,table,close,yes


def density_ratio(z,h):
    # A broad unshifted component is common to both models.
    broad=.01/(math.pi*5.*(1.+(z/5.)**2))
    def f(t):
        return .99*math.exp(-.5*t*t)/math.sqrt(2.*math.pi)+broad
    return math.log(f(z-h)/f(z))


def height(r,visits,sign,prefix=''):
    use=[v for v in visits if v['status']=='measured']
    assert len(use)==int(r[prefix+'measured'])
    if not use:
        return
    use.sort(key=lambda v:-sign*float(v['z']))
    w=[float(v['error'])**-2 for v in use]
    y=[float(v['ppm']) for v in use]
    h=sum(a*b for a,b in zip(y,w,strict=True))/sum(w)
    e=1./math.sqrt(sum(w))
    for key,x in [('ppm',h),('error',e),('z',sign*h/e),('peak',sign*float(use[0]['z'])),
                  ('chi2',sum((a-h)**2*b for a,b in zip(y,w,strict=True)))]:
        close(x,r[prefix+key])
    assert int(r[prefix+'positive'])==sum(a*sign>0. for a in y)
    assert int(r[prefix+'sectors'])==len({v['sector'] for v in use})
    first=r[prefix+'best']
    assert first==use[0]['sector']
    other=[i for i,v in enumerate(use) if v['sector']!=first]
    for key,idx in [('drop1',range(1,len(y))),('drop2',range(2,len(y))),('away',other)]:
        if idx:
            close(sign*sum(w[i]*y[i] for i in idx)/math.sqrt(sum(w[i] for i in idx)),r[prefix+key])
        else:
            assert not r.get(prefix+key)


def verify_branch(r,gaia,visits,sectors):
    q=gaia[r['prediction']]
    assert q['source_id']==r['source_id'] and q['node']==r['node']!='opposite'
    assert q['geometry']=='central' and q['velocity_mask']=='valid' and yes(q['eligible'])
    p,c,d2,b=[float(r[k]) for k in ('period_days','center_btjd','mahalanobis2','impact')]
    assert int(r['index'])<int(r['points']) and 0.<=d2<=9.000001 and b in (0.,.5,.8)
    a,t,cov=[float(q[k]) for k in ('sigma_period','sigma_tc','covariance_pt')]
    diff=np.array([p-float(q['period_days']),c-float(q['center_btjd'])])
    mat=np.array([[a*a,cov],[cov,t*t]])*max(1.,float(q['chi2dof']))
    assert abs(diff[0])<=.06*float(q['period_days'])+1.e-8
    assert math.isclose(diff@np.linalg.solve(mat,diff),d2,abs_tol=1.e-7,rel_tol=1.e-6)
    mu=math.sqrt(1.-b**2)
    close(mu,r['mu'])
    close(float(q['central_width_days'])*mu,r['duration_days'])
    assert r['model'] in ('wd','point')
    expect=float(q['uniform_'+r['model']+'_ppm'])*(.4+.6*mu)/.8
    assert expect>0.
    close(expect,r['expected'])
    sign=int(r['sign'])
    assert sign in (1,-1) and len(visits)==int(r['visits'])
    for v in visits:
        assert v['sector'] in sectors
        close(c+int(v['cycle'])*p,v['center_btjd'])
        assert abs(float(v['center_btjd'])-float(v['grid_btjd']))<=.50002*float(v['step'])
        assert 0<=int(v['index'])<int(v['cells'])
        assert float(v['scatter'])>=1. and .78<=float(v['coverage'])<=1.22
        ze=float(v['grid_error'])
        z=float(v['grid_ppm'])/ze
        close(z,v['grid_z'])
        close(density_ratio(sign*z,expect/ze),v['gain'])
        if v['status']=='measured':
            assert .78<=float(v['continuous_coverage'])<=1.22
            e=float(v['formal_ppm'])
            y=float(v['raw_ppm'])-float(v['offset_z'])*e
            se=float(v['scatter'])*e
            close(y,v['ppm'])
            close(se,v['error'])
            close(y/se,v['z'])
            close(density_ratio(sign*y/se,expect/se),v['exact_gain'])
        else:
            assert v['status']=='gap' and not v.get('z')
    height(r,visits,sign)


def check_tail(r,score):
    close(r['score'],score[0])
    assert len(score)==int(r['trials'])+1 and np.isfinite(score).all()
    n=np.count_nonzero(score[1:]>=score[0]-1.e-10)
    assert n==int(r['ge'])
    close((1+n)/len(score),r['tail'])
    for key,q in [('median',.5),('q95',.95),('q99',.99)]:
        close(np.quantile(score[1:],q),r[key])


def grouping(file):
    out=defaultdict(list)
    for (test,_),v in by_columns(file,'test_id cycle').items():
        out[test].append(v)
    return out


def search(preview=False,opportunity=None,wd=False):
    if wd:
        assert opportunity is None
        opportunity='native'
    assert opportunity in (None,'native','binned')
    binned=opportunity=='binned'
    stage='wd_native' if wd else 'opportunity_lens' if binned else 'opportunity_native' if opportunity else 'lens_search'
    prefix='wd_native_' if wd else 'opportunity_lens_' if binned else 'opportunity_native_' if opportunity else 'lens_'
    name='wdnative' if wd else 'opportunity' if binned else 'native' if opportunity else 'lens'
    path=archive(preview,stage)
    folder=OUT/'smoke' if preview else OUT
    if wd:
        gaia=table(archive(preview,'wd_epochs')/'wd_predictions.csv.gz','prediction')
        route={s:('opportunity' if yes(q['opportunity']) else 'wd' if yes(q['extra']) else 'pulse')
               for s,q in table(CAT/'wd_panel.csv.gz').items() if yes(q['selected'])}
        rates={}
        for kind in ('opportunity','pulse','wd'):
            src='opportunity_rates' if kind=='opportunity' else kind+'_images'
            file=archive(preview,src)/(kind+'_rates.csv.gz')
            if preview and not file.exists():
                continue
            for k,r in by_columns(file,'source_id sector').items():
                if route.get(k[0])==kind:
                    rates[k]=r
    elif opportunity:
        gaia=table(archive(preview,'opportunity_epochs')/'opportunity_predictions.csv.gz','prediction')
        if not binned:
            rates=by_columns(archive(preview,'opportunity_rates')/'opportunity_rates.csv.gz','source_id sector')
        else:
            stars_with_rates=table(archive(preview,'opportunity_ranks')/'opportunity_rank_sources.csv.gz')
    else:
        gaia=table(archive(preview,'predict_epochs')/'gaia_predictions.csv.gz','prediction')
        rates=by_columns(archive(preview,'arc_rates')/'arc_rates.csv.gz','source_id sector')
    stars=table(path/(prefix+'sources.csv.gz'))
    noise=by_columns(path/(prefix+'noise.csv.gz'),'source_id sector')
    tests=table(path/(prefix+'fits.csv.gz'),'test_id')
    visits=grouping(path/(prefix+'visits.csv.gz'))
    assert tests.keys()==visits.keys()
    if binned:
        assert stars.keys()==stars_with_rates.keys()
        for sid,r in stars.items():
            assert int(r['predictions'])==int(stars_with_rates[sid]['eligible'])
            assert (r['series']=='hybrid')==(int(stars_with_rates[sid]['sets'])==2)
    else:
        if wd and preview:
            assert noise.keys()<=rates.keys()
        else:
            assert rates.keys()==noise.keys()
    files=Counter()
    groups=defaultdict(set)
    for (sid,s),r in noise.items():
        q=stars[sid] if binned else rates[sid,s]
        files[sid]+=1
        assert r['tic_id']==q['tic_id']
        if r['status']=='measured':
            if binned:
                assert r['product'] in ('direct','supplied','added') and int(r['duplicates'])>=0
                assert r['series']==q['series'] and float(r['cadence_days'])>0.
            else:
                assert q['status']=='measured' and q['n']==r['samples']
            assert int(r['samples'])-int(r['trim'])>=40 and int(r['rank'])>=1 and float(r['white'])>0.
            assert float(r['tau'])>=0 and float(r['ratio'])>=0
            groups[sid].add(s)
    with np.load(folder/stage/'controls.npz') as v:
        ids=list(map(str,v['source_id']))
        data=v['maxima']
    assert data.shape[0]==len(set(ids))==len(ids) and data.shape[2:]==(2,2)
    assert len(tests)==4*len(ids) and files.keys()==stars.keys()
    idx={sid:i for i,sid in enumerate(ids)}
    for sid,x in stars.items():
        assert len(groups[sid])==int(x['curves']) and files[sid]==int(x['sectors' if binned else 'images'])
        assert yes(x['tested'])==(sid in idx)
    for test,r in tests.items():
        sid=r['source_id']
        col=int(r['sign']=='-1')
        j=['total','repeat'].index(r['rule'])
        key=('dip' if col else 'rise')+'_'+r['rule']+'_'
        assert test==sid+'.'+name+'.'+key[:-1].replace('_','.') and r['tic_id']==stars[sid]['tic_id']
        for k in 'score ge tail z drop1 ppm error measured expected model'.split():
            assert r.get(k,'')==stars[sid].get(key+k,'')
        check_tail(r,data[idx[sid],:,col,j])
        group=visits[test]
        verify_branch(r,gaia,group,groups[sid])
        assert sorted(int(q['cycle']) for q in group)==list(map(int,r['cycles'].split()))
        g=[float(v['gain']) for v in group]
        assert len(g)>=2
        total=sum(g)
        high=max(g)
        trim=min(total,math.sqrt(2.)*(total-high))
        cost=float(r['mahalanobis2'])/2
        for k,y in [('largest',high),('total',total-cost),('other',total-high),
                    ('trim',trim-cost),('score',(total,trim)[j]-cost)]:
            close(r[k],y)
    return dict(stars=len(stars),sectors=len(noise),tested=len(ids),tests=len(tests),
                visits=sum(map(len,visits.values())),draws=data.shape[1]-1)


def forecast(preview=False,opportunity=False,wd=False):
    opportunity=opportunity or wd
    prefix='wd_' if wd else 'opportunity_' if opportunity else 'lens_'
    stage=prefix+'forecast' if opportunity else 'lens_forecast'
    path=archive(preview,stage)
    full=archive(preview,prefix+'native' if opportunity else 'lens_search')
    main=prefix+'native_' if opportunity else 'lens_'
    fits=table(full/(main+'fits.csv.gz'),'test_id')
    predictions=table((archive(preview,prefix+'epochs')/(prefix+'predictions.csv.gz')
        if opportunity else archive(preview,'predict_epochs')/'gaia_predictions.csv.gz'),'prediction')
    groups=defaultdict(set)
    for v in rows(full/(main+'noise.csv.gz')):
        if v['status']=='measured':
            groups[v['source_id']].add(v['sector'])
    tests=table(path/(prefix+'forecasts.csv.gz'),'test_id')
    folds=table(path/(prefix+'splits.csv.gz'),'split')
    events=grouping(path/(prefix+'held.csv.gz' if opportunity else 'lens_predictions.csv.gz'))
    assert tests.keys()=={k for k,q in fits.items() if q['rule']=='repeat'}
    assert events.keys()<=folds.keys()
    by_test=defaultdict(list)
    for v in folds.values():
        by_test[v['test_id']].append(v)
    assert tests.keys()==by_test.keys()
    folder=OUT/'smoke' if preview else OUT
    with np.load(folder/stage/'controls.npz') as raw:
        assert len(raw.files)*2==len(tests)
        for test,r in tests.items():
            f=fits[test]
            sign=int(r['sign'])
            sid=r['source_id']
            assert r['source_id']==f['source_id'] and r['sign']==f['sign'] and f['rule']=='repeat'
            close(f['score'],r['score'])
            a=raw[sid][int(sign<0)]
            assert np.isfinite(a).all() and a.shape==(int(r['trials'])+1,5)
            score,g,n,top,parts=a.T
            check_tail(r,score)
            assert np.all((n>=parts)&(parts>=0)&(parts<=int(r['groups'])))
            assert np.all(np.floor(n)==n) and np.all(np.floor(parts)==parts)
            held=set()
            values=[]
            matching=0
            assert int(r['groups'])==len(by_test[test])
            for v in by_test[test]:
                assert v['source_id']==sid and v['sign']==r['sign']
                part=set(v['held'].split())
                assert part and set(v['training'].split())==groups[sid]-part
                assert not held.intersection(part)
                held.update(part)
                e=events[v['split']]
                if v['status']=='insufficient training':
                    assert not e and not v['training_score']
                    continue
                assert v['status']==('measured' if e else 'gap')
                verify_branch(v,predictions,e,part)
                close(v['gain'],sum(float(t['gain']) for t in e))
                values+=e
                for t in e:
                    d=math.remainder(float(t['center_btjd'])-float(f['center_btjd']),float(f['period_days']))
                    close(d,t['from_full_days'])
                    matching+=abs(d)<=float(f['duration_days'])/2.
            assert held==groups[sid] and matching==int(r['matching'])
            height(r,values,sign,'held_')
            assert n[0]==len(values)==int(r['tested'])
            assert parts[0]==int(r['seasons'])==len({v['test_id'] for v in values})
            z=[float(v['gain']) for v in values]
            close(sum(z),g[0])
            close(max(z,default=0.),top[0])
            if z:
                close(sum(z),r['gain'])
                close(max(z),r['strongest'])
            if len(z)>1:
                close(sum(z)-max(z),r['remaining'])
            mask=parts[1:]>=2
            assert yes(r['eligible'])==(parts[0]>=2) and mask.sum()==int(r['comparison'])
            for k,x in [('gain',g),('rest',g-top),('normalized',g/np.sqrt(np.maximum(n,1.)))]:
                if yes(r['eligible']):
                    count=np.count_nonzero(x[1:][mask]>=x[0]-1.e-10)
                    assert count==int(r[k+'_ge'])
                    close((count+1.)/(mask.sum()+1.),r[k+'_tail'])
                else:
                    assert not r[k+'_ge'] and not r[k+'_tail']
    return dict(tests=len(tests),folds=len(folds),epochs=sum(map(len,events.values())))


def grids(preview=False):
    folder=archive(preview,'lead_grid')
    choices=table(folder/'lead_grid_choices.csv.gz','test_id')
    events=grouping(folder/'lead_grid_visits.csv.gz')
    held=by_columns(folder/'lead_grid_held.csv.gz','method sign')
    search={v['sign']:v for v in rows(archive(preview,'lens_search')/'lens_fits.csv.gz')
            if v['tic_id']=='274625582' and v['rule']=='repeat'}
    with np.load((OUT/'smoke' if preview else OUT)/'lead_grid/clocks.npz') as f:
        grid=f['grid']
        disks=f['group']
    assert np.bincount(disks).tolist()==[int(search['1']['points']),8192,8192]
    assert grid.shape==(len(disks),3) and np.isfinite(grid).all()
    assert set(search)=={'1','-1'} and np.all((grid[:,2]>=0.)&(grid[:,2]<=9.000001))
    assert choices.keys()==events.keys()
    full={(v['method'],v['sign']):v for v in choices.values() if v['held']=='all'}
    assert full.keys()==held.keys() and len(choices)==len(held)*4
    combined=defaultdict(list)
    for key,r in choices.items():
        j=int(r['index'])
        assert r['disk']==str(disks[j])
        method=r['method']
        if method in ('search grid','more chords'):
            assert not disks[j]
        if method.startswith('disk'):
            assert j==0 or disks[j]==(1 if method=='disk A' else 2)
        if method in ('union WD','union point'):
            assert r['model']==method.split()[-1].lower()
        if method=='search grid':
            assert float(r['impact']) in (0.,.5,.8)
        p,c,d2=grid[j]
        close(p,r['period_days'])
        close(c,r['center_btjd'])
        close(d2,r['mahalanobis2'])
        sign=int(r['sign'])
        group=method,r['sign']
        target=full[group]
        test=[]
        train=[]
        for v in events[key]:
            n=int(v['cycle'])
            t=n*p+c
            close(t,v['center_btjd'])
            for prefix,ref in [('full',target),('ref',search[r['sign']])]:
                close(t-float(ref['center_btjd'])-n*float(ref['period_days']),v[prefix+'_days'])
            assert yes(v['training'])==(v['sector'] not in r['held'].split())
            e=float(v['error'])
            h=float(r['expected'])/e
            z=float(v['ppm'])/e
            close(z,v['z'])
            close(h*(sign*z-.5*h) if method=='Gaussian' else density_ratio(sign*z,h),v['gain'])
            (train if yes(v['training']) else test).append(v)
        assert len(train)==int(r['training_n'])>=2
        s=sum(float(v['gain']) for v in train)
        out=s-max(float(v['gain']) for v in train)
        close(min(s,math.sqrt(2.)*out)-(0. if method=='no cost' else .5*d2),r['score'])
        height(r,train,sign,'train_')
        height(r,train if r['held']=='all' else test,sign)
        combined[group]+=test
    for k,r in held.items():
        data=combined[k]
        assert len({v['sector'] for v in data})==len(data)
        assert int(r['seasons'])==len({v['test_id'] for v in data})
        height(r,data,int(k[1]))
        close(sum(float(v['gain']) for v in data),r['gain'])
        assert int(r['matching'])==sum(abs(float(v['full_days']))<=.5*float(full[k]['duration_days']) for v in data)
        assert int(r['near_original'])==sum(abs(float(v['ref_days']))<=.5*float(search[k[1]]['duration_days']) for v in data)
    return dict(points=len(grid),choices=len(choices),epochs=sum(map(len,events.values())),summaries=len(held))


def locations(preview=False):
    from .check_lead import fitted
    root=archive(preview,'lead_location')
    rec=list(rows(root/'lead_location_visits.csv.gz'))
    summary=by_columns(root/'lead_location_summary.csv.gz','mode subset')
    points=by_columns(root/'lead_location_points.csv.gz','mode subset member')
    pairs=by_columns(root/'lead_location_pairs.csv.gz','mode subset source removed')
    grid=by_columns(root/'lead_location_grid.csv.gz','mode subset east north')
    original=dict(search=by_columns(archive(preview,'lens_search')/'lens_visits.csv.gz','test_id sector cycle'),
                  dense=by_columns(archive(preview,'lead_grid')/'lead_grid_visits.csv.gz','test_id sector cycle'))
    for r in rec:
        assert int(r['off'])>24 and (int(r['trained'])>0)==(r['mode']=='covariance')
        q=original[r['clock']][r['test_id'],r['sector'],r['cycle']]
        close(q['center_btjd'],r['center_btjd'])
        close(float(r['ppm'])/float(r['error']),r['z'])
        if r['mode']=='original':
            for k in ('ppm','error','z'):
                assert math.isclose(float(q[k]),float(r[k]),abs_tol=1.e-5)
    assert len(summary)==10 and len(points)==30 and len(pairs)==40 and len(grid)==33**2*len(summary)
    for (model,part),v in summary.items():
        a=[q for q in rec if q['mode']==model and q['clock']==part]
        assert len(a)==int(v['n'])==len({r['cycle'] for r in a})==len({r['sector'] for r in a})
        origin=grid[model,part,'0','0']
        y,e=fitted(a,'ppm','error')
        primary=points[model,part,'0']
        for r in (v,origin,primary):
            close(y,r['ppm'])
            close(e,r['error'])
            close(y/e,r['z'])
        for j in ('1','2'):
            q=pairs[model,part,'0',j]
            stem='null_'+j
            value,err=fitted(a,stem+'_ppm',stem+'_error')
            close(value,q['ppm'])
            close(err,q['error'])
            close(value/err,q['z'])
            u=points[model,part,j]
            close(float(v['z'])-float(u['z']),u['delta'])
            close(float(u['corr'])*e/float(u['error']),u['response'])
            ratio=10.**((float(primary['rp'])-float(u['rp']))/2.5)
            close(ratio,u['rp_ratio'])
            close(float(u['ppm'])*1.e-6/ratio,u['rp_fraction'])
            assert int(u['target_le'])<=int(v['trials']) and int(u['neighbor_ge'])<=int(v['trials'])
        best=max((r for (m,t,x,n),r in grid.items() if m==model and t==part),key=lambda r:float(r['z']))
        close(best['z'],v['best_z'])
        close(best['east'],v['best_east'])
        close(best['north'],v['best_north'])
        close(math.hypot(float(best['east']),float(best['north'])),v['radius'])
        assert 0.<=float(v['wd_r50'])<=float(v['wd_r90'])<=32.*math.sqrt(2.)
        assert 0<=int(v['wd_radius_ge'])<=int(v['trials'])
    return dict(epochs=len(rec),maps=len(summary),grid=len(grid),pairs=len(pairs))


def products(preview=False):
    root=archive(preview,'lead_products')
    groups=by_columns(root/'lead_products_summary.csv.gz','clock support product')
    curves=by_columns(root/'lead_products_noise.csv.gz','support product sector')
    records=by_columns(root/'lead_products_visits.csv.gz','clock support product sector')
    from_grid=archive(preview,'lead_grid')
    search={r['sign']:r for r in rows(archive(preview,'lens_search')/'lens_fits.csv.gz')
            if r['tic_id']=='274625582' and r['rule']=='repeat'}
    dense={}
    for r in rows(from_grid/'lead_grid_choices.csv.gz'):
        if r['method']=='union':
            for s in r['held'].split():
                dense[s,r['sign']]=r
    data=defaultdict(list)
    assert {k[1:] for k in records}==curves.keys()
    assert len({k[-1] for k in curves})==17
    for (clock,support,product,s),v in records.items():
        assert int(curves[support,product,s]['samples'])>=50
        key=clock,support,product
        data[key].append(v)
        sign=v['sign']
        assert (sign=='-1')==clock.endswith('_dip')
        ref=search[sign] if clock.startswith('search') else dense[s if clock.startswith('held') else 'all',sign]
        for k in ('center_btjd','period_days','duration_days','expected','impact'):
            close(v[k],ref[k])
        close(v['btjd'],float(v['center_btjd'])+int(v['cycle'])*float(v['period_days']))
        if v['status']=='measured':
            noise=float(v['formal_ppm'])
            close(float(v['raw_ppm'])-noise*float(v['bias']),v['ppm'])
            close(noise*float(v['scatter']),v['error'])
            close(float(v['ppm'])/float(v['error']),v['z'])
            close(density_ratio(int(sign)*float(v['z']),float(v['expected'])/float(v['error'])),v['gain'])
        else:
            assert v['status'] in ('outside','gap','no comparison') and not v['gain']
    assert groups.keys()==data.keys()
    for key,r in groups.items():
        visits=data[key]
        assert len(visits)==int(r['all_sectors'])
        height(r,visits,int(r['sign']))
        use=[v for v in visits if v['status']=='measured']
        assert [v['sector'] for v in use]==r['observed'].split()
        assert [v['cycle'] for v in use]==r['cycles'].split()
        close(sum(float(v['gain']) for v in use),r['gain'])
    return dict(products=len(curves),series=len(data),positions=len(records))


def flips(preview=False):
    folder=archive(preview,'lead_flips')
    tests=by_columns(folder/'lead_flip_patterns.csv.gz','mask')
    choices=by_columns(folder/'lead_flip_choices.csv.gz','mask omitted')
    tabled=by_columns(folder/'lead_flip_summary.csv.gz','blocks sign metric')
    raw=archive(preview,'lead_grid')
    visit={r['test_id']:r for r in rows(raw/'lead_grid_choices.csv.gz') if r['method']=='union'}
    parts=[set(map(int,visit['rise.union.'+str(i)]['held'].split())) for i in range(1,4)]
    sectors=sorted(set.union(*parts))
    n=1<<len(sectors)
    assert len(tests)==n==4096 and len(choices)==4*n and len(tabled)==16
    with np.load((OUT/'smoke' if preview else OUT)/'lead_grid/clocks.npz') as bank:
        grid=bank['grid']
    repeated={}
    for i in range(n):
        k=str(i)
        r=tests[k,]
        negatives={s for j,s in enumerate(sectors) if (i>>j)&1}
        assert set(map(int,r['negative'].split()))==negatives
        assert yes(r['season_flip'])==all(not part&negatives or part<=negatives for part in parts)
        full=choices[k,'0']
        rows_out=[choices[k,str(j)] for j in range(1,4)]
        close(full['training'],r['score'])
        close(float(full['weighted_sum'])/math.sqrt(float(full['weight'])),r['full_z'])
        assert int(r['count'])==sum(int(v['coverage']) for v in rows_out)
        assert int(r['seasons'])==sum(int(v['coverage'])>0 for v in rows_out)
        for key in ('weighted_sum','weight','gain'):
            close(sum(float(v[key]) for v in rows_out),r[key])
        if float(r['weight'])>0.:
            close(float(r['weight'])**-.5,r['held_error'])
            close(float(r['weighted_sum'])/float(r['weight']),r['held_ppm'])
            close(float(r['held_ppm'])/float(r['held_error']),r['held_z'])
        for j,q in enumerate([full,*rows_out]):
            p,c,d=grid[int(q['index'])]
            close(q['period_days'],p)
            close(q['center_btjd'],c)
            close(q['mahalanobis2'],d)
            # Changing an omitted sign cannot affect the training decision.
            if j>0:
                label=(j,frozenset(negatives-parts[j-1]))
                frozen=tuple(q[f] for f in ('index','impact','model','training'))
                assert repeated.setdefault(label,frozen)==frozen
            if i in (0,n-1):
                v=visit[('rise' if i==0 else 'dip')+'.union.'+str(j)]
                assert q['index']==v['index'] and q['model']==v['model']
                close(q['impact'],v['impact'])
                close(q['training'],v['score'])
                assert int(v['measured'])==int(q['coverage'])
    for (blocks,sign,metric),row in tabled.items():
        keep=[v for v in tests.values() if blocks=='all' or yes(v['season_flip'])]
        assert int(row['patterns'])==len(keep)==(n if blocks=='all' else 8)
        matches=[v for v in keep if metric in ('score','full_z') or int(v['seasons'])>=2]
        assert int(row['eligible'])==len(matches)
        observed=float(tests[('0' if sign=='1' else str(n-1)),][metric])
        close(row['score'],observed)
        ge=sum(float(v[metric])>=observed-1.e-10 for v in matches)
        assert int(row['ge'])==ge>=1
        close(row['fraction'],ge/len(matches))
    return dict(patterns=n,choices=len(choices),results=len(tabled))


def rotations(preview=False):
    base=OUT/'smoke' if preview else OUT
    folder=archive(preview,'lead_rotations')
    observe=archive(preview,'lead_grid')
    checks=by_columns(folder/'lead_rotation_tests.csv','sign')
    records=by_columns(folder/'lead_rotation_choices.csv','sign omitted')
    exact={ (v['sign'],v['test_id'].split('.')[-1]):v for v in rows(observe/'lead_grid_choices.csv.gz')
           if v['method']=='union'}
    assert records.keys()==exact.keys() and len(records)==8
    with np.load(base/'lead_grid/clocks.npz') as f:
        grid=f['grid']
    with np.load(base/'lead_rotations/controls.npz') as f:
        decision=f['decisions']
        offsets=f['offsets']
        ids=f['sectors']
    assert offsets.shape[0]==len(set(ids))==12
    assert np.all((offsets>=0.)&(offsets<1.)) and np.all(offsets[:,0]==0.)
    assert decision.shape==(4,offsets.shape[1],2,7) and np.isfinite(decision).all()
    for col,key in enumerate(('1','-1')):
        a=decision[:,:,col]
        index=a[:,:,1].astype(int)
        assert np.all((index>=0)&(index<len(grid))) and np.all(index==a[:,:,1])
        assert np.all(np.isin(a[:,:,2],[0.,.2,.35,.45,.5,.55,.65,.75,.8,.85,.92]))
        assert np.all(np.isin(a[:,:,3],[0.,1.]))
        assert np.all((a[:,:,5]>=0.)&(a[:,:,5]<=12.))
        assert np.all(a[0,:,5]>=2)
        x=a[0]
        rule=np.minimum(x[:,4],np.sqrt(2.)*(x[:,4]-x[:,6]))-.5*grid[index[0],2]
        assert np.allclose(rule,x[:,0],atol=1.e-7,rtol=1.e-8)
        for j,v in enumerate(a[:,0]):
            q=records[key,str(j)]
            ref=exact[key,str(j)]
            assert q['continuous_model']==ref['model'] and q['continuous_index']==ref['index']
            close(q['continuous_score'],ref['score'])
            close(q['continuous_impact'],ref['impact'])
            assert ('wd','point')[int(v[3])]==q['model']
            for k,z in zip(('training_score','index','impact','gain','count','largest'),v[[0,1,2,4,5,6]],strict=True):
                close(q[k],z)
            for k,z in zip(('period_days','center_btjd','mahalanobis2'),grid[int(v[1])],strict=True):
                close(q[k],z)
        row=checks[key,]
        check_tail(row,x[:,0])
        close(float(row['score'])-float(exact[key,'0']['score']),row['score_offset'])
        h=a[1:]
        mask=h[:,:,5]>0.
        g=h[:,:,4].sum(axis=0)
        peak=np.max(np.where(mask,h[:,:,6],-np.inf),axis=0)
        n=h[:,:,5].sum(axis=0)
        ok=mask.sum(axis=0)>=2
        assert ok[0] and int(row['comparison'])==ok[1:].sum()
        assert int(row['tested'])==n[0] and int(row['seasons'])==mask[:,0].sum()
        close(g[0],row['gain'])
        close(peak[0],row['strongest'])
        close(g[0]-peak[0],row['remaining'])
        for k,y in [('gain',g),('rest',g-peak),('normalized',g/np.sqrt(np.maximum(1.,n)))]:
            expect=sum(y[ok]>=y[0]-1.e-10)
            assert int(row[k+'_ge'])==expect-1
            close(row[k+'_tail'],expect/ok.sum())
    return dict(signs=len(checks),choices=decision.size//7,draws=offsets.shape[1]-1)

def astrometry_fit(row,al,vel):
    """Check a retarded binary fit by iterating emission times externally."""
    from .check_review import coords
    from astropy import constants,units
    q={k:float(v) for k,v in row.items() if k in (
       'plx plx_bias axis ci inclination_deg node pmra pmdec offset_ra offset_dec '
       'center_btjd period_days periastron_btjd lag_s e omega h k K gamma orbit_au projected_a1 '
       'primary_mass companion_mass primary_radius wd_radius los b early late').split() and v}
    q.update(eccentricity=q['e'],omega_rad=q['omega'])
    c=constants.c.to_value(units.au/units.day)
    gm=constants.GM_sun.to_value(units.au**3/units.day**2)
    p,e,m,s=q['period_days'],q['e'],q['primary_mass'],q['companion_mass']
    sini=math.sin(math.radians(q['inclination_deg']))
    a=(gm*(m+s)*(p/math.tau)**2)**(1./3.)
    a1=a*s/(m+s)
    close(a,q['orbit_au'])
    close(a1*q['plx'],q['axis'])
    close(a1*sini,q['projected_a1'])
    close(math.hypot(q['h'],q['k']),e)
    close(q['K'],a1*sini*math.tau/p*149597870.7/86400./math.sqrt(1.-e*e))
    close(q['wd_radius'],.0112*math.sqrt((1.44/s)**(2./3.)-(s/1.44)**(2./3.)))
    def apparent(t,axis):
        time=t
        for _ in range(5):
            x,y=coords(time,q)
            time=t-axis*y*sini/c
        return x*axis,y*axis
    t,theta,y,dy,pf=al
    x1,y1=apparent(t,a1)
    mu=(t-900.)/365.25
    east=q['offset_ra']+q['pmra']*mu
    north=q['offset_dec']+q['pmdec']*mu
    proj=(x1*np.cos(theta-q['node'])+q['ci']*y1*np.sin(theta-q['node']))
    along=east*np.sin(theta)+north*np.cos(theta)+pf*(q['plx']+q['plx_bias'])+q['plx']*proj
    chi=np.sum(((y-along)/dy)**2)
    assert math.isclose(chi,float(row['chi2_al']),rel_tol=1.e-7,abs_tol=1.e-6)
    t,v,err,status=vel
    if row['velocity']=='strict':
        t,v,err=[r[status==0] for r in (t,v,err)]
    assert len(t)==int(row['rv'])
    x,y=apparent(t,a1)
    predicted=q['gamma']+q['K']*(x/np.hypot(x,y)+q['h'])
    close(np.sum(((v-predicted)/err)**2),row['chi2_rv'])
    close(float(row['chi2_al'])+float(row['chi2_rv']),row['chi2'])
    close(float(row['chi2'])-float(row['reference']),row['delta'])
    assert float(row['delta'])>=-1.e-6
    tc=q['center_btjd']
    f,g=coords(np.array([tc-q['lag_s']/86400.]),q)
    close(f[0],0.)
    assert g[0]>0.
    t=tc+np.array([q['early'],-.0001,0.,.0001,q['late']])
    x1,y1=apparent(t,a1)
    x2,y2=apparent(t,a1-a)
    close((y1[2]-y2[2])*sini,q['los'])
    rho=np.hypot(x1-x2,(y1-y2)*q['ci'])/(q['primary_radius']*constants.R_sun.to_value(units.au))
    close(rho[0],1.)
    close(rho[-1],1.)
    close(q['b'],rho[2])
    assert rho[1]>rho[2]<rho[3]
    close(q['late']-q['early'],row['width'])


def profile_fit(summary,samples):
    use=[v for v in samples if v['status']=='measured']
    assert len(use)==int(summary['measured'])
    if not use:
        return
    y,e,ref=np.array([[v[k] for k in ('ppm','error','peak_ppm')] for v in use],float).T
    w=e**-2
    a,b=np.dot(w,y*ref),np.dot(w,ref*ref)
    high=np.argmax(y/e)
    left=np.arange(len(y))!=high
    close(summary['ppm'],np.average(y,weights=w))
    close(summary['error'],1./math.sqrt(sum(w)))
    close(summary['expected'],np.average(ref,weights=w))
    close(summary['ratio'],a/b)
    close(summary['ratio_err'],1./math.sqrt(b))
    close(summary['z'],a/math.sqrt(b))
    close(summary['chi2_fixed'],np.sum(w*(y-ref)**2))
    close(summary['chi2_scale'],np.sum(w*(y-ref*a/b)**2))
    close(summary['improvement'],np.sum(w*y*y)-float(summary['chi2_fixed']))
    close(summary['drop'],np.sum((w*y*ref)[left])/np.linalg.norm((ref/e)[left]))
    assert int(summary['positive'])==sum(y>0.)
    assert summary['strongest']==use[high]['sector']


def physical(preview=False):
    from . import ROOT,load
    from .check_review import load_obs
    base=archive(preview,'lead_dynamics')
    manifest=(base if preview else OUT/'lead_dynamics')/'checks.json'
    paths={(p.parent.name,p.name):p for p in (ROOT/f for f in load(manifest)['inputs'])
           if p.name in ('epoch_astrometry.vot','epoch_rv.csv')}
    sid='1419782601691058304'
    al,rv=load_obs(sid,paths)
    models=table(base/'lead_orbits.csv','model_id')
    folds=by_columns(base/'lead_orbit_held.csv','velocity prescription')
    cells=by_columns(base/'lead_orbit_visits.csv','model_id sector')
    assert len(models)==50 and len(folds)==4 and len(cells)==504
    groups=defaultdict(list)
    withheld=defaultdict(list)
    for (key,sector),v in cells.items():
        m=models[key]
        close(v['btjd'],float(m['center_btjd'])+int(v['cycle'])*float(m['period_days']))
        if v['integration_check']:
            assert 0.<=float(v['integration_check'])<.04
        assert v['status'] in ('gap','measured')
        if v['status']=='measured':
            z=float(v['raw'])/float(v['formal'])-float(v['bias'])
            close(float(v['formal'])*z,v['ppm'])
            close(float(v['formal'])*float(v['scatter']),v['error'])
            close(z/float(v['scatter']),v['z'])
            close(float(v['ppm'])/float(v['peak_ppm']),v['scale'])
            close(float(v['error'])/float(v['peak_ppm']),v['sigma'])
            close((float(v['scale'])-.5)/float(v['sigma'])**2,v['gain'])
        groups[key].append(v)
        if m['clock'].startswith('omit_'):
            withheld[m['velocity'],m['prescription']].append(v)
    assert groups.keys()==models.keys() and withheld.keys()==folds.keys()
    for k,r in models.items():
        assert r['source_id']==sid and r['tic_id']=='274625582'
        assert k=='.'.join([r['velocity'],r['clock'],r['prescription']])
        astrometry_fit(r,al,rv)
        profile_fit(r,groups[k])
        close(float(r['improvement'])-float(r['delta']),r['improvement_less_orbit'])
    for k,r in folds.items():
        assert len({e['sector'] for e in withheld[k]})==len(withheld[k])==12
        profile_fit(r,withheld[k])
    return dict(models=len(models),measurements=len(cells),holds=len(folds),astrometry=len(al[0]),rv=len(rv[0]))

def verify_maxima(key,res,groups,sids,v,entries):
    sign=key[-1]
    assert v.shape[:2]==(len(sids),2)
    assert v.shape[2]==int(res['trials'])+1
    observed=v[:,:,0]
    x=v.max(axis=1) if sign=='either' else v[:,int(sign=='dip')]
    one=x[:,0]
    maxima=x.max(axis=0)
    best,i,sizes=groups['.'.join(key)]
    assert np.array_equal(best,maxima) and np.array_equal(i,x.argmax(axis=0))
    assert np.array_equal(sizes,np.isfinite(x).sum(axis=0))
    assert res['source_id']==sids[int(i[0])]
    close(res['peak'],max(one))
    assert int(res['eligible'])==sizes[0]
    null=np.sort(maxima[1:][np.isfinite(maxima[1:])])
    assert len(null)==int(res['valid'])
    count=(len(null)-np.searchsorted(null,maxima[0]-1.e-10))
    assert int(res['ge'])==count
    close(res['tail'],(count+1.)/(len(null)+1.))
    for q in (50,95,99):
        close(res['q'+str(q)],np.percentile(null,q))
    assert len(entries[key])==sizes[0]
    for j in np.flatnonzero(np.isfinite(one)):
        r=entries[key][sids[j]]
        assert int(r['index'])==j
        close(one[j],r['score'])
        assert int(r['rank'])==np.count_nonzero(one>one[j]+1.e-10)+1
        assert int(r['rises'])==np.count_nonzero(observed[:,0]>=one[j]-1.e-10)
        assert int(r['dips'])==np.count_nonzero(observed[:,1]>=one[j]-1.e-10)
        for tag,region in [('local',x[j,1:]),('group',maxima[1:])]:
            total=np.count_nonzero(np.isfinite(region))
            ge=np.count_nonzero(region>=one[j]-1.e-10)
            assert int(r[tag])==total and int(r[tag+'_ge'])==ge
            close(r[tag+'_tail'],(ge+1.)/(total+1.))


def population(preview=False):
    """Check the family maxima against each draw from every eligible source."""
    base=archive(preview,'lens_population')
    folder=OUT/'smoke' if preview else OUT
    summary=by_columns(base/'lens_extremes.csv','sample metric polarity')
    entries=defaultdict(dict)
    for r in rows(base/'lens_population.csv.gz'):
        k=(r['sample'],r['metric'],r['polarity'])
        assert r['source_id'] not in entries[k]
        entries[k][r['source_id']]=r
    assert len(summary)==36 and summary.keys()==entries.keys()
    forecast=table(archive(preview,'lens_forecast')/'lens_forecasts.csv.gz','test_id')
    meta={r['source_id']:r for r in forecast.values() if r['sign']=='1' and not r['control_tic']}
    with np.load(folder/'lens_population/maxima.npz') as summary_data:
        groups={k:summary_data[k] for k in summary_data.files}
    ordered=sorted(meta,key=int)
    with np.load(folder/'lens_forecast/controls.npz') as controls:
        # Draw zero has the actual data. The next 4095 are common indices,
        # even for stars with more trials.
        block=np.stack([controls[k][:,:4096] for k in ordered])
    for key,res in summary.items():
        sample,metric,sign=key
        selected=[j for j,k in enumerate(ordered) if sample=='nonreference'
                  or yes(meta[k]['new_source'] if sample=='new' else meta[k]['no_nss_solution'])]
        sids=[ordered[j] for j in selected]
        assert list(map(str,groups[sample+'_ids']))==sids and len(sids)==int(res['stars'])
        original,g,n,top,mask=np.moveaxis(block[selected],-1,0)
        if metric=='repeat':
            v=original
        else:
            if metric=='forecast':
                v=g
            elif metric=='remaining':
                v=g-top
            else:
                v=np.min([original,g,math.sqrt(2.)*(g-top)],axis=0)
            v=np.where(mask>=2.,v,-np.inf)
        verify_maxima(key,res,groups,sids,v,entries)
    return dict(groups=len(summary),comparisons=sum(map(len,entries.values())),nonreference=len(ordered))


def review(preview=False,opportunity=False,wd=False):
    opportunity=opportunity or wd
    prefix='wd_' if wd else 'opportunity_' if opportunity else 'lens_'
    from . import CAT
    def project(stage,file,keys):
        return by_columns(archive(preview,stage)/file,keys)
    search=prefix+'native' if opportunity else 'lens_search'
    main=prefix+'native_' if opportunity else 'lens_'
    stars=table(archive(preview,search)/(main+'sources.csv.gz'))
    totals=project(prefix+'review',prefix+'counts.csv','sample sign')
    final=project(prefix+'review',prefix+'review.csv.gz','source_id sign')
    if not opportunity:
        legacy=project('arc_review','arc_review.csv','source_id sign')
        assert legacy.keys()==final.keys()
    seen=table(CAT/'census.csv.gz')
    shape=project(prefix+'shapes',prefix+'shapes.csv.gz','test_id sample mode')
    pair=table(archive(preview,prefix+'shapes')/(prefix+'pairs.csv.gz'),'test_id')
    fit=table(archive(preview,prefix+'orbits')/(prefix+'orbits.csv'),'test_id')
    choice=project(search,main+'fits.csv.gz','source_id sign rule')
    forecast=table(archive(preview,prefix+'forecast')/(prefix+'forecasts.csv.gz'),'test_id')
    groups=project(prefix+'population',prefix+'population.csv.gz','sample source_id polarity metric')
    assert len(final)==len(stars)*2
    assert fit.keys()==forecast.keys()==pair.keys() and len(shape)==4*len(fit)
    assert len(totals)==(12 if opportunity else 10)
    done=set()
    def num(v,name,default=-math.inf):
        return float(v[name]) if v[name] else default
    def repeated(v):
        return num(v,'measured')>=3 and num(v,'z')>=3 and min(num(v,'drop1'),num(v,'away'))>=2
    for (sid,d),r in final.items():
        s=seen[sid]
        assert all(s[k]==r[k] for k in ('tic_id','no_nss_solution','new_source','control_tic','flag_bits'))
        assert r['available']==stars[sid]['tested']
        if not opportunity:
            assert all(legacy[sid,d][k]==r['image_'+k] for k in ('test_id','period_days','consistent','tail'))
        if not yes(r['available']):
            assert not r['test_id'] and (sid,d,'repeat') not in choice
            continue
        key=r['test_id']
        done.add(key)
        op=final[sid,str(-int(d))]
        assert op['test_id']==r['reverse_test_id']==pair[key]['reverse']
        picked=choice[sid,d,'repeat']
        assert all(r[k]==picked[k] for k in ('test_id','period_days','center_btjd','expected',
                   'duration_days','score','measured','z','ppm','error','drop1','tail','model','impact'))
        assert all(r[k]==fit[key][k] for k in ('source_id','constraint','timing_checked','fixed_delta',
                   'central_delta','free_period','fixed_b','fixed_mass','strict_delta','central_width'))
        assert all(r[k]==pair[key][k] for k in ('adjusted_z','adjusted_error','adjusted_away','adjusted_drop'))
        f=forecast[key]
        assert all(r[k]==f[k] for k in ('gain','gain_tail','held_ppm','held_error','held_z','held_drop1',
                   'held_measured','held_away','remaining','gain_ge','matching'))
        assert all(r['forecast_'+k]==f[k] for k in ('trials','score','ge','tail','eligible'))
        for when,x in [('full',''),('held','held_')]:
            for method,y in [('projection','projected_'),('deblended','separated_')]:
                block=shape[key,when,method]
                for k in ('amplitude','error','measured','positive','z','drop1','away','masked',
                          'near_pc4_lower_snr','far_pc4_lower_snr'):
                    assert r[x+y+k]==block[k]
        pol='rise' if d=='1' else 'dip'
        for metric in ('repeat','forecast','remaining','joint'):
            g=groups.get(('missing_nss' if opportunity else 'nonreference',sid,pol,metric))
            if g is None:
                assert not r[metric+'_rank']
            else:
                assert g['eligible']==r[metric+'_members']
                assert all(r[metric+'_'+k]==g[k] for k in ('rank','group_ge','group_tail','dips','rises'))
        a=shape[key,'full','projection']
        h=shape[key,'full','deblended']
        checks=dict(multi=repeated(picked),red_repeat=repeated(a),joint_repeat=repeated(h))
        checks['clock9']=r['constraint']=='fixed_clock' and r['timing_checked']=='True' and -1.e-4<=num(r,'fixed_delta')<=9.
        checks['central9']=checks['clock9'] and -1.e-4<=num(r,'central_delta')<=9.
        checks['stable_pair']=num(r,'adjusted_z')>=3. and min(num(r,'adjusted_away'),num(r,'adjusted_drop'))>=2.
        checks['consistent']=all(checks[k] for k in ('clock9','red_repeat','stable_pair'))
        for i in (1,2):
            checks['sides'+str(i)]=min(num(a,k+'_pc4_lower_snr') for k in ('near','far'))>=i
        checks['baseline']=all(checks[k] for k in ('consistent','sides1','multi'))
        checks['tail05']=0.<=num(picked,'tail')<=.05
        checks['held05']=0.<=num(f,'gain_tail')<=.05
        checks['group05']=0.<=num(r,'forecast_group_tail')<=.05
        checks['opposed']=num(op,'adjusted_z')>=3. and num(op,'adjusted_drop')>=2.
        checks['deep_reverse']=(num(op,'projected_z')>=5.
                                and num(op,'projected_amplitude')>2.*num(a,'amplitude',math.inf))
        if r['error']:
            signed=int(d)*num(picked,'ppm')
            exp=num(picked,'expected')
            close(r['signed_peak_ratio'],signed/exp)
            close(r['difference_sigma'],(signed-exp)/num(picked,'error'))
        checks['scaled']=checks['baseline'] and .33<=num(r,'signed_peak_ratio')<=3.
        checks['forecast']=(checks['scaled'] and checks['tail05'] and checks['held05']
                    and num(f,'held_measured')>=3. and num(f,'held_z')>=3. and num(f,'held_drop1')>=2.)
        for k,test in checks.items():
            assert yes(r[k])==test,(key,k)
    assert done==fit.keys()
    for (label,d),t in totals.items():
        def use(x):
            if opportunity:
                if label=='all':
                    return True
                if label=='reference':
                    return bool(x['control_tic'])
                if wd:
                    return not x['control_tic'] and {
                        'missing_nss':yes(x['no_nss_solution']),'prior_epoch':yes(x['prior_epoch_search']),
                        'overlap':yes(x['opportunity']),'additional':not yes(x['opportunity'])
                    }[label]
                return not x['control_tic'] and {
                    'missing_nss':yes(x['no_nss_solution']),'unflagged':int(x['flag_bits'])==0,
                    'overlap':yes(x['prior_epoch_search']),'additional':not yes(x['prior_epoch_search'])
                }[label]
            return {'all':True,'reference':bool(x['control_tic']),'other':not x['control_tic'],
                    'new':yes(x['new_source']),'no_nss':yes(x['no_nss_solution'])}[label]
        sub=[r for (sid,sgn),r in final.items() if d==sgn and use(r)]
        assert int(t['stars'])==len(sub)
        for k in t.keys()-{'sample','sign','stars'}:
            assert sum(r[k]=='True' for r in sub)==int(t[k])
    return dict(rows=len(final),tested=len(done),baseline=int(totals['all','1']['baseline']),
                forecast=int(totals['all','1']['forecast']),other=int(totals['missing_nss' if opportunity else 'other','1']['forecast']))
