"""Recover image and pipeline diagnostics from individual sector rows."""
from collections import defaultdict
import math

from . import CAT
from .check_review import archive
from .rechecks import by_columns
from .validate import yes,close,rows


def fitted(entries,value,error,weights=None):
    w=[float(r[weights or error])**-2 for r in entries]
    y=sum(a*float(r[value]) for r,a in zip(entries,w,strict=True))/sum(w)
    se=math.sqrt(sum((a*float(r[error]))**2 for r,a in zip(entries,w,strict=True)))/sum(w)
    return y,se


def maps(preview=False):
    root=archive(preview,'lead_map')
    rec=list(rows(root/'lead_map_visits.csv'))
    assert len(rec)==12 and len({v['cycle'] for v in rec})==len(rec)
    summary=by_columns(root/'lead_map_summary.csv','mode subset')
    points=by_columns(root/'lead_map_points.csv','mode subset member')
    pairs=by_columns(root/'lead_map_pairs.csv','mode subset source removed')
    grid=by_columns(root/'lead_map_grid.csv.gz','mode subset east north')
    ref=by_columns(archive(preview,'rank_scene')/'rank_scene_visits.csv.gz','test_id sector cycle model')
    for r in rec:
        q=ref[r['test_id'],r['sector'],r['cycle'],'solo']
        assert q['status']==r['status']
        if r['status']=='measured':
            close(q['ppm'],r['solo4_ppm'])
            close(q['error_ppm'],r['solo4_error'])
            close(q['native_snr'],r['native_snr'])
            for n in ('1','2'):
                close(math.hypot(float(r['east_'+n]),float(r['north_'+n])),r['separation_'+n])
    assert len(summary)==15 and len(points)==45 and len(pairs)==60
    assert len(grid)==33**2*len(summary)
    for (model,part),v in summary.items():
        a=[q for q in rec if q['status']=='measured' and
           (part=='all' or (part=='ranked')==yes(q['ranked']))]
        assert len(a)==int(v['n'])
        origin=grid[model,part,'0','0']
        y,e=fitted(a,model+'_ppm',model+'_error')
        for r in (v,origin,points[model,part,'0']):
            close(y,r['ppm'])
            close(e,r['error'])
            close(y/e,r['z'])
        for j in ('1','2'):
            q=pairs[model,part,'0',j]
            stem=model+'_except'+j
            value,err=fitted(a,stem+'_ppm',stem+'_error')
            close(value,q['ppm'])
            close(err,q['error'])
            close(value/err,q['z'])
            u=points[model,part,j]
            close(float(v['z'])-float(u['z']),u['delta'])
            close(float(u['corr'])*e/float(u['error']),u['response'])
        best=max((r for (m,t,x,n),r in grid.items() if m==model and t==part),key=lambda r:float(r['z']))
        close(best['z'],v['best_z'])
        close(best['east'],v['best_east'])
        close(best['north'],v['best_north'])
        close(math.hypot(float(best['east']),float(best['north'])),v['radius'])
        for k in ('grid_ge','fixed_ge','wd_radius_ge','fit_radius_ge'):
            assert 0<=int(v[k])<=int(v['trials'])
    return dict(maps=len(summary),visits=len(rec),pairs=len(pairs),grid=len(grid))


def folds(preview=False):
    folder=archive(preview,'lead_folds')
    summary=by_columns(folder/'lead_fold_summary.csv','support product clock')
    curves=by_columns(folder/'lead_fold_visits.csv.gz','support product clock sector')
    stamps=by_columns(folder/'lead_fold_timestamps.csv','sector')
    assert len(stamps)==17 and len(summary)==162
    for v in stamps.values():
        assert int(v['cutout'])>=int(v['overlap'])>50
        assert int(v['best_shift'])==0 and float(v['corr'])>float(v['next_corr'])
        assert float(v['spacecraft_max_s'])<float(v['cadence_s'])/4.
    groups=defaultdict(list)
    for (k,h,t,s),r in curves.items():
        assert s in {x[0] for x in stamps}
        if k=='matched':
            target=curves[k,'field4',t,s]
            assert target['status']==r['status']
            assert stamps[s,]['overlap']==r['frames']
        offset=math.remainder(float(r['btjd'])-float(r['epoch']),float(r['period']))
        close(offset,0.)
        if r['status']=='measured':
            close(float(r['ppm'])/float(r['error']),r['snr'])
            assert int(r['windows'])>=25 and .85<=float(r['coverage'])<=1.15
            if k=='matched':
                close(float(r['ppm'])-float(target['ppm']),r['minus_field'])
                close(target['error'],r['field_error'])
            groups[k,h,t].append(r)
    assert len(curves)==sum(int(q['sectors']) for q in summary.values())
    for key,q in summary.items():
        data=groups[key]
        assert int(q['measured'])==len(data)
        if data:
            choice='field_error' if key[0]=='matched' else None
            y,e=fitted(data,'ppm','error',choice)
            close(y,q['ppm'])
            close(e,q['error'])
            close(y/e,q['snr'])
            assert int(q['positive'])==sum(float(v['ppm'])>0. for v in data)
            if len(data)>1:
                best=max(data,key=lambda r:float(r['snr'])*(-1 if key[2]=='opposite' else 1))
                assert best['sector']==q['strongest']
                y,e=fitted([v for v in data if v!=best],'ppm','error',choice)
                close(y/e,q['drop_z'])
            if choice:
                y,e=fitted(data,'minus_field','minus_field_error',choice)
                close(y,q['minus_field'])
                close(e,q['minus_field_error'])
    return dict(sectors=len(stamps),visits=len(curves),folds=len(summary),measured=sum(map(len,groups.values())))


def dual(preview=False):
    base=archive(preview,'lead_joint')
    comparison=by_columns(base/'lead_joint_summary.csv','product model errors')
    data=by_columns(base/'lead_joint_visits.csv','product model sector')
    for (name,geometry,mode),r in comparison.items():
        records=[v for (k,g,s),v in data.items() if k==name and g==geometry]
        assert len(records)==int(r['attempted'])
        group=[v for v in records if v['status']=='measured']
        assert len(group)==int(r['visits'])
        if not group:
            continue
        def evaluate(records):
            pp=pd=dd=bp=bd=0.
            for v in records:
                def get(k):
                    return float(v[mode+'_'+k])
                a,b,d=get('up_error'),get('down_error'),get('correlation')
                x,y=get('up'),get('down')
                assert a>0 and b>0 and -1<d<1
                scale=1./(1.-d*d)
                pp+=scale/a**2
                dd+=scale/b**2
                pd-=scale*d/(a*b)
                bp+=scale*(x/a-d*y/b)/a
                bd+=scale*(y/b-d*x/a)/b
                close(get('up_z'),x/a)
                close(get('down_z'),y/b)
                close(get('up_alone'),x-y*d*a/b)
                close(get('down_alone'),y-x*d*b/a)
                close(get('improvement'),(x/a)**2+(get('down_alone')/get('down_alone_error'))**2)
                assert int(v['controls'])>=16 and int(v['training'])>0
                if mode=='adj':
                    assert a+1.e-6>=float(v['raw_up_error']) and b+1.e-6>=float(v['raw_down_error'])
                close(float(v['separation_hours']),24*(float(v['up_btjd'])-float(v['down_btjd'])))
            det=pp*dd-pd*pd
            x=(dd*bp-pd*bd)/det
            y=(pp*bd-pd*bp)/det
            a,b=math.sqrt(dd/det),math.sqrt(pp/det)
            return dict(up=x,down=y,up_error=a,down_error=b,up_z=x/a,down_z=y/b,up_alone=bp/pp,
                        down_alone=bd/dd,improvement=x*bp+y*bd,correlation=-pd/math.sqrt(pp*dd),
                        fixed_up=2.*float(r['predicted'])*bp-pp*float(r['predicted'])**2)
        for k,v in evaluate(group).items():
            close(r[k],v)
        for k in ('up','down'):
            own=[v for v in group if v['sector']!=r[k+'_top']]
            if len(group)>1:
                assert len(own)==len(group)-1
                alt=evaluate(own)
                close(alt[k+'_z'],r[k+'_drop'])
    return dict(products=len({k[0] for k in data}),tests=len(comparison),windows=len(data),
                complete=sum(r['status']=='measured' for r in data.values()))


def calendar(preview=False):
    from datetime import datetime
    from astropy.time import Time
    folder=archive(preview,'lead_windows')
    events=by_columns(folder/'lead_alternatives.csv','label_cycle clock')
    series=by_columns(folder/'lead_windows.csv','label_cycle')
    before={r['cycle']:r for r in rows(CAT/'planned_sectors.csv')
            if r['tic_id']=='274625582' and r['clock']=='gaia'}
    expected={r['sign']:r for r in rows(archive(preview,'arc_scan')/'arc_clocks.csv') if r['tic_id']=='274625582'}
    assert len(series)==15 and len(events)==26*len(series)
    for (n,k),r in events.items():
        t=float(r['btjd'])
        close(t,float(r['t0_btjd'])+int(r['clock_cycle'])*float(r['period_days']))
        close(before[n]['btjd'],r['old_gaia_btjd'])
        close(before[n]['gaia_local_sigma_days'],r['old_gaia_local_sigma_days'])
        close(24.*(t-float(series[n,]['rise_btjd'])),r['from_rank_hours'])
        if k in ('image_rise','image_dip'):
            event=expected[r['sign']]
            close(r['period_days'],event['period_days'])
            close(r['t0_btjd'],event['center_btjd'])
        a=datetime.fromisoformat(r['utc_geocenter'])
        b=datetime.fromisoformat(r['jst_geocenter'])
        assert a==b and b.utcoffset().total_seconds()==32400.
        assert r['sector_start']<=r['utc_geocenter'][:10]<r['sector_stop']
        assert datetime.fromisoformat(r['start_utc'])==datetime.fromisoformat(r['start_jst'])<b
        assert datetime.fromisoformat(r['end_utc'])==datetime.fromisoformat(r['end_jst'])>b
        assert abs(float(r['light_days']))<.006
        dt=Time(a,scale='utc').tdb.jd-2457000.
        assert abs(dt+float(r['light_days'])-t)*86400.<.511
    for (n,),r in series.items():
        q,m=events[n,'rank'],events[n,'image_dip']
        assert q['jst_geocenter']==r['rise_jst'] and m['jst_geocenter']==r['dip_jst']
        assert q['planned_detector']==r['on_detector'] and m['planned_detector']==r['dip_detector']
        close(m['from_rank_hours'],r['dip_shift_hours'])
        d=events[n,'dense']
        assert d['jst_geocenter']==r['dense_jst'] and d['sector']==r['dense_sector']
        close(d['from_rank_hours'],r['dense_shift_hours'])
        block=[events[n,label] for label in ('rank','lens','dense','disk_A','disk_B','omit_1','omit_2','omit_3')]
        assert int(r['models_on_detector'])==sum(yes(x['planned_detector']) for x in block)
        assert int(r['models_at_boundary'])==sum(yes(x['near_boundary']) for x in block)
        assert r['first_center_jst']==min(x['jst_geocenter'] for x in block)
        assert r['last_center_jst']==max(x['jst_geocenter'] for x in block)
        for code in ('jst','utc'):
            assert r['span_start_'+code]==min(x['start_'+code] for x in block)
            assert r['span_end_'+code]==max(x['end_'+code] for x in block)
        alternatives=[float(events[n,k]['from_rank_hours']) for k in ('bls','shared','rank','image_rise')]
        close(min(alternatives),r['other_min_hours'])
        close(max(alternatives),r['other_max_hours'])
    return dict(cycles=len(series),alternatives=len(events),visible=sum(yes(q['on_detector']) for q in series.values()))


def detector(preview=False):
    from statistics import median
    base=archive(preview,'lead_detector')
    grid=by_columns(archive(preview,'lead_grid')/'lead_grid_visits.csv.gz','test_id sector')
    tests=by_columns(base/'lead_detector_visits.csv.gz','test_id sector')
    stars=by_columns(base/'lead_detector_stars.csv.gz','sector other')
    sums=by_columns(base/'lead_detector_summary.csv.gz','clock sign regression subset')
    peers=defaultdict(list)
    offsets=defaultdict(list)
    by=defaultdict(list)
    for r in rows(base/'lead_detector_peers.csv.gz'):
        k=r['sector'],r['other']
        assert stars[k]['status']=='paired' and float(r['arcsec'])>=300.
        peers[r['test_id'],r['sector']].append(float(r['normalized']))
    for r in rows(base/'lead_detector_offsets.csv.gz'):
        key=r['test_id'],r['sector']
        assert len(offsets[key])==int(r['offset'])
        if int(r['offset'])==0:
            close(r['btjd'],grid[key]['center_btjd'])
        offsets[key].append((float(r['formal']),float(r['common'])))
    assert len(stars)==349 and len(sums)==64
    assert tests.keys()==offsets.keys()==peers.keys()
    for key,r in tests.items():
        assert r['status']=='measured' and len(peers[key])==int(r['paired'])
        assert r['ppm']==grid[key]['ppm'] and r['error']==grid[key]['error']
        n=int(r['sign'])
        close(r['common'],median(peers[key]))
        assert sum(n*z>=n*float(r['raw_snr']) for z in peers[key])==int(r['ge'])
        assert len(offsets[key])==int(r['controls'])+1
        common=[x for y,x in offsets[key][1:]]
        close(r['common_sigma'],1.4826*median(abs(x-median(common)) for x in common))
        for pref,b in [('raw',0.),('median',1.),('trained',float(r['slope']))]:
            top,*rest=[y-b*x for y,x in offsets[key]]
            m=median(rest)
            noise=1.4826*median(abs(z-m) for z in rest)
            close(top-m,r[pref+'_score'])
            close(noise,r[pref+'_noise'])
            close((top-m)/noise,r[pref+'_snr'])
        by[r['clock'],r['sign']].append(r)
    for (clock,d,reg,sub),r in sums.items():
        seq=[v for v in by[clock,d] if sub=='all' or abs(float(v['common']))<3.*float(v['common_sigma'])]
        assert int(r['visits'])==len(seq)
        assert int(r['paired'])==sum(int(x['paired']) for x in seq)
        data=[]
        for v in seq:
            f=float(v['formal'])
            if reg=='original':
                y,e=float(v['ppm']),float(v['error'])
            else:
                y=f*float(v[reg+'_score'])
                e=max(f*float(v[reg+'_noise']),float(v['error']))
            data.append(dict(s=v['sector'],y=y,e=e))
        y,e=fitted(data,'y','e')
        close(r['ppm'],y)
        close(r['error'],e)
        close(r['chi2'],sum(((v['y']-y)/v['e'])**2 for v in data))
        close(r['z'],y/e)
        best=max(data,key=lambda v:int(d)*v['y']/v['e'])['s']
        assert best==r['peak_sector']
        a,b=fitted([v for v in data if v['s']!=best],'y','e')
        close(r['drop'],a/b)
    return dict(epochs=len(tests),comparisons=len(stars),windows=sum(map(len,offsets.values())),
                peers=sum(map(len,peers.values())),summaries=len(sums))


def profile(preview=False):
    import numpy as np
    folder=archive(preview,'lead_profile')
    ref=by_columns(archive(preview,'lead_dynamics')/'lead_orbit_visits.csv','model_id sector')
    sums=by_columns(folder/'lead_profile_summary.csv.gz','clock subset')
    epochs=by_columns(folder/'lead_profile_epochs.csv.gz','clock sector')
    bins=by_columns(folder/'lead_profile_bins.csv.gz','clock subset hour')
    matrices=by_columns(folder/'lead_profile_covariance.csv.gz','clock subset hour_i hour_j')
    assert len(sums)==20 and len(epochs)==60 and len(bins)==620 and len(matrices)==9920
    for (clock,s),r in epochs.items():
        first=ref[r['model_id'],s]
        close(r['center_btjd'],first['btjd'])
        close(r['cadence'],first['cad'])
        assert r['status']==first['status'] and int(r['season']) in [1,2,3]
        if clock=='held':
            assert r['model_id']=='valid.omit_'+r['season']+'.chord'
    t=np.arange(-15,16)
    x=abs(t)
    joint={}
    for (clock,subset),r in sums.items():
        z=[bins[clock,subset,str(i)] for i in t]
        assert all(yes(v['valid']) for v in z)
        assert int(r['sectors'])==(12 if subset=='all' else 4)
        y,e,a=[np.array([float(v[k]) for v in z]) for k in ('ppm','error','expected')]
        h=np.zeros((31,31))
        cov=np.zeros_like(h)
        for i,j in zip(*np.tril_indices(31),strict=True):
            q=matrices[clock,subset,str(t[i]),str(t[j])]
            h[i,j]=h[j,i]=float(q['precision'])
            cov[i,j]=cov[j,i]=float(q['covariance'])
        np.testing.assert_allclose(h@cov,np.eye(31),atol=1.e-10)
        np.testing.assert_allclose(np.diag(cov),e**2)
        np.testing.assert_allclose(y/e,[float(v['z']) for v in z])
        joint[clock,subset]=(h,h@y,h@a)
        normal=np.linalg.cholesky(cov)
        obs=np.linalg.solve(normal,y)
        model=np.linalg.solve(normal,a)
        k,=np.linalg.lstsq(model[:,None],obs,rcond=None)[0]
        error=1./np.linalg.norm(model)
        close(r['scale'],k)
        close(r['scale_error'],error)
        close(r['scale_z'],k/error)
        close(r['chi2_null'],sum(obs**2))
        close(r['chi2_expected'],sum((obs-model)**2))
        close(r['chi2_free'],sum((obs-model*k)**2))
        mid=(x<3)/5.
        side=((x>4)&(x<11))/12.
        for label,w in [('inner',mid),('outer',side),('difference',mid-side),
                        ('left',((t>=-9)&(t<=-5))/5.),('right',((t>=5)&(t<=9))/5.),
                        ('symmetry',np.where(x<=3,np.sign(t),0.)/3.)]:
            close(r[label+'_ppm'],y@w)
            close(r[label+'_error'],np.linalg.norm(w@normal))
            close(r[label+'_expected'],a@w)
            close(r[label+'_z'],(y@w)/np.linalg.norm(w@normal))
    for name in ('free','lens','dense','dip','held'):
        for i,v in enumerate(joint[name,'all']):
            parts=[joint[name,'season_'+str(j)][i] for j in (1,2,3)]
            np.testing.assert_allclose(v,sum(parts),atol=1.e-10)
    return dict(summaries=len(sums),epochs=len(epochs),bins=len(bins),matrices=len(matrices))


def rear(preview=False):
    folder=archive(preview,'lead_rear')
    orbit=by_columns(archive(preview,'lead_dynamics')/'lead_orbits.csv','model_id')
    profiles=by_columns(folder/'lead_rear_models.csv.gz','model_id index')
    groups=by_columns(folder/'lead_rear_summary.csv.gz','support product model_id limit')
    scans=by_columns(folder/'lead_rear_scans.csv.gz','support product model_id index')
    noise=by_columns(folder/'lead_rear_noise.csv.gz','support product model_id sector')
    assert len(profiles)==776 and len(groups)==432 and len(noise)==2224
    assert len(scans)==13968
    for (name,i),r in profiles.items():
        ref=orbit[name,]
        close(r['period'],ref['period_days'])
        close(r['front'],ref['center_btjd'])
        p,c,d=map(float,[r[k] for k in ('period','front','phase')])
        close(r['h'],float(ref['h'])+float(r['coordinate'])*float(r['sigma_h']))
        assert int(i)/12.==float(r['coordinate'])
        assert .48<d<.52 and 0.<=float(r['back_b'])<1.
        close(r['back'],c+d*p)
        close(r['lag_days'],p*(d-.5))
        close(float(r['al'])+float(r['rv']),float(ref['chi2'])+float(r['delta']))
        assert float(r['delta'])>=-1.e-5
        a,b,u,v=map(float,[r[k] for k in ('first','second','third','last')])
        assert a<b<0.<u<v
        if i=='0':
            for k in ('ci','K','h','k','node'):
                close(r[k],ref[k])
            close(r['mass'],ref['companion_mass'])
    kept=defaultdict(list)
    n=defaultdict(set)
    for r in rows(folder/'lead_rear_visits.csv.gz'):
        name,s,i=r['model_id'],r['sector'],r['index']
        v=profiles[name,i]
        key=r['support'],r['product'],name,i
        assert s not in n[key]
        n[key].add(s)
        close(r['btjd'],float(v['back'])+int(r['cycle'])*float(v['period']))
        meta=noise[key[0],key[1],name,s]
        assert float(meta['scatter'])>=1. and int(meta['controls'])>30
        if r['status']=='measured':
            assert .78<=float(r['coverage'])<=1.22
            e=float(r['formal'])
            close(r['ppm'],float(r['raw'])-e*float(meta['bias']))
            close(r['error'],e*float(meta['scatter']))
            close(r['z'],float(r['ppm'])/float(r['error']))
            kept[key].append(dict(y=float(r['ppm']),e=float(r['error']),s=s,cycle=r['cycle']))
        else:
            assert r['status'] in ('outside','gap') and not r['ppm']
    assert scans.keys()==n.keys()
    by=defaultdict(list)
    for k,q in scans.items():
        by[k[:3]].append(q)
        model=profiles[k[2:]]
        assert model['delta']==q['delta'] and model['phase']==q['phase']
        assert len(n[k])==int(q['available'])
        data=kept[k]
        assert len(data)==int(q['visits'])==len({d['cycle'] for d in data})
        assert q['selected'].split()==[v['s'] for v in data]
        if not data:
            assert not q['z']
            continue
        m,e=fitted(data,'y','e')
        close(q['ppm'],m)
        close(q['error'],e)
        close(q['z'],m/e)
        close(q['two_sigma'],max(0.,-m)+2.*e)
        close(q['chi2'],sum(((v['y']-m)/v['e'])**2 for v in data))
        low=min(data,key=lambda d:d['y']/d['e'])['s']
        assert low==q['low_sector'] and sum(d['y']<0. for d in data)==int(q['negative'])
        if len(data)>1:
            a,b=fitted([v for v in data if v['s']!=low],'y','e')
            close(q['drop_low'],a/b)
    for k,q in groups.items():
        full=scans[(*k[:3],'0')]
        assert all(q[key]==val for key,val in full.items())
        subset=[v for v in by[k[:3]] if float(v['delta'])<=float(k[3])]
        use=[r for r in subset if int(r['visits'])>=3]
        assert len(subset)==int(q['tried']) and int(q['tested'])==len(use)
        close(q['earliest'],min(float(r['phase']) for r in subset))
        close(q['latest'],max(float(r['phase']) for r in subset))
        assert int(q['min_visits'])==min(int(r['visits']) for r in subset)
        if use:
            close(q['min_z'],min(float(v['z']) for v in use))
            close(q['max_z'],max(float(v['z']) for v in use))
            close(q['largest_bound'],max(float(v['two_sigma']) for v in use))
    return dict(models=len(profiles),groups=len(groups),scans=len(scans),epochs=sum(map(len,n.values())),
                measured=sum(map(len,kept.values())))


def blend(preview=False):
    """Evaluate both emission times for all photocentre and velocity contrasts."""
    import numpy as np
    from astropy import constants,units
    from . import OUT,ROOT,load
    from .check_review import load_obs,coords
    fc=archive(preview,'lead_blend')
    m=load((fc if preview else OUT/'lead_blend')/'checks.json')
    paths={(p.parent.name,p.name):p for p in (ROOT/f for f in m['inputs'])
            if p.name in ('epoch_astrometry.vot','epoch_rv.csv')}
    sid='1419782601691058304'
    al,rv=load_obs(sid,paths)
    choices={'primary':(0.,1.,1.),'inflated':(0.,1.4,1.),'half':(.5,1.,1.),
             'centroid':(1.,1.,1.),'low_mass':(0.,1.,.85),'high_mass':(0.,1.,1.15)}
    gm=constants.GM_sun.to_value(units.au**3/units.day**2)
    c=constants.c.to_value(units.au/units.day)
    ref={r['model_id']:r for r in rows(archive(preview,'lead_dynamics')/'lead_orbits.csv')}
    models=by_columns(fc/'lead_blend_summary.csv','model_id case')
    assert len(models)==24 and set(k[1] for k in models)==set(choices)
    fits=defaultdict(list)
    omitted=defaultdict(list)
    sums=defaultdict(lambda:[0,0])
    for file in ('profiles','blocks'):
        for r in rows(fc/('lead_blend_'+file+'.csv')):
            k=(r['model_id'],r['case'])
            q=ref[k[0]]
            assert r['source_id']==sid and r['tic_id']=='274625582'
            v={k:float(r[k]) for k in ('period_days center_btjd periastron_btjd h k ci K node lag_s '
                    'primary_mass companion_mass plx plx_bias pmra pmdec offset_ra offset_dec gamma '
                    'beta velocity_fraction').split()}
            alpha,scatter,f=choices[r['case']]
            close(v['velocity_fraction'],alpha*v['beta'])
            close(scatter,r['al_scale'])
            close(v['primary_mass'],float(q['primary_mass'])*f)
            if q['clock']=='dense':
                for col in ('period_days','center_btjd','ci'):
                    close(q[col],v[col])
            v.update(eccentricity=math.hypot(v['h'],v['k']),omega_rad=math.atan2(v['k'],v['h']))
            e=v['eccentricity']
            si=math.sqrt(1.-v['ci']**2)
            m1,m2=v['primary_mass'],v['companion_mass']
            x=m2/(m1+m2)
            a=(gm*(m1+m2)*(v['period_days']/math.tau)**2)**(1./3.)
            close(x,r['fraction'])
            close(v['plx']*a*x,r['angular_primary'])
            close(v['plx']*a*(x-v['beta']),r['angular_photo'])
            K=a*si*math.tau/v['period_days']*149597870.7/86400./math.sqrt(1.-e*e)
            close(K*x,v['K'])
            close(K*(x-v['velocity_fraction']),r['apparent_k'])
            t,angle,y,err,pf=al
            tr,velocity,s,flag=rv
            if q['velocity']=='strict':
                tr,velocity,s=[a[flag==0] for a in (tr,velocity,s)]
            if file=='blocks':
                pairs=((t,angle,y,err,pf),(tr,velocity,s))
                def keep(z):
                    return (z<float(r['first'])-1.e-7)|(z>float(r['last'])+1.e-7)
                for i,g in enumerate(pairs):
                    sums[k][i]+=int((~keep(g[0])).sum())
                t,angle,y,err,pf=[a[keep(t)] for a in pairs[0]]
                tr,velocity,s=[a[keep(tr)] for a in pairs[1]]
                omitted[k].append(v['beta'])
            else:
                fits[k].append(r)
                close(float(r['chi2'])-float(models[k]['best']),r['delta'])
            assert len(t)==int(r['al']) and len(tr)==int(r['rv'])
            ts=np.r_[t,tr]
            def position(ratio):
                guess=ts
                for _ in range(5):
                    m,n=coords(guess,v)
                    guess=ts-a*ratio*n*si/c
                along=(m[:len(t)]*np.cos(angle-v['node'])+
                       n[:len(t)]*v['ci']*np.sin(angle-v['node']))
                rv=(m/np.hypot(m,n)+v['h'])[len(t):]
                return a*ratio*along,K*ratio*rv
            v1,y1=position(x)
            v2,y2=position(x-1.)
            drift=(t-900.)/365.25
            sky=(v['offset_ra']+v['pmra']*drift)*np.sin(angle)+(v['offset_dec']+v['pmdec']*drift)*np.cos(angle)
            model=sky+pf*(v['plx']+v['plx_bias'])+v['plx']*((1.-v['beta'])*v1+v['beta']*v2)
            observed=v['gamma']+(1.-v['velocity_fraction'])*y1+v['velocity_fraction']*y2
            a2=np.sum(((model-y)/(err*scatter))**2)
            b2=np.sum(((observed-velocity)/s)**2)
            for name,value in [('chi2_al',a2),('chi2_rv',b2),('chi2',a2+b2)]:
                assert math.isclose(float(r[name]),value,rel_tol=2.e-7,abs_tol=1.e-6),(k,name,value,r[name])
    assert fits.keys()==models.keys()
    for key,group in fits.items():
        report=models[key]
        scan=[g for g in group if g['at']=='grid']
        assert len(scan)==25
        for j,r in enumerate(scan):
            close(j*.0025,r['beta'])
        close(report['zero'],scan[0]['chi2'])
        if key[1]=='primary':
            assert abs(float(ref[key[0]]['chi2'])-float(report['zero']))<2.e-6
        best=min((r for r in group if float(r['beta'])>=0.),key=lambda r:float(r['chi2']))
        close(best['chi2'],report['best'])
        close(best['beta'],report['best_beta'])
        for level in (1,4,9):
            col='cross_'+str(level)
            if report[col]:
                r,=[v for v in group if v['at']==col]
                close(report[col],r['beta'])
                assert abs(float(r['delta'])-level)<2.e-5
            else:
                assert float(scan[-1]['delta'])<level
        if key in omitted:
            assert sums[key]==[73,int(ref[key[0]]['rv'])]
            assert int(report['blocks'])==len(omitted[key])
            close(report['min_omit'],min(omitted[key]))
            close(report['max_omit'],max(omitted[key]))
    return dict(variants=len(fits),profiles=sum(map(len,fits.values())),blocks=sum(map(len,omitted.values())))


def lines(preview=False):
    """Check the secondary template, line combination and omitted blocks."""
    import numpy as np
    from .check_review import coords
    from . import OUT,ROOT,load
    from astropy import units,constants
    from astropy.table import Table
    from scipy.linalg import block_diag
    from scipy.interpolate import BSpline
    path=archive(preview,'lead_lines')
    models={q['model_id']:q for q in rows(archive(preview,'lead_dynamics')/'lead_orbits.csv')}
    tests=by_columns(path/'lead_lines_tests.csv.gz','model_id case subset line')
    fits=by_columns(path/'lead_lines_fits.csv.gz','model_id case subset line')
    cols=by_columns(path/'lead_lines_grid.csv.gz','model_id case subset line scale offset')
    assert len(tests)==240 and len(fits)==180 and len(cols)==65*len(tests)
    groups=defaultdict(list)
    keys={'normal','numerator'}
    for k,r in cols.items():
        assert k[:4] in tests
        norm,val=float(r['normal']),float(r['numerator'])
        close(val/norm,r['depth'])
        close(norm**-.5,r['error'])
        close(val/math.sqrt(norm),r['z'])
        if k[3]=='3':
            for f in keys:
                close(sum(float(cols[k[:3]+(str(j),)+k[4:]][f]) for j in range(3)),r[f])
        if float(k[4])==1. and float(k[5])==0.:
            for name in ('depth','z','error'):
                close(tests[k[:4]][name],r[name])
            if k[3]!='3':
                q=fits[k[:4]]
                close(.01+float(r['depth']),q['injected'])
    for q in rows(path/'lead_lines_omissions.csv.gz'):
        close(float(q['numerator'])/float(q['normal']),q['depth'])
        groups[q['model_id'],q['case']].append(q)
    assert len(groups)==12
    for key,vals in groups.items():
        r=tests[key+('full','3')]
        assert len(vals)==21 and sum(int(q['n']) for q in vals)==28
        d=np.array([float(x['depth']) for x in vals])
        close(np.std(d)*math.sqrt(len(vals)-1.),r['jackknife'])
        close(max(float(r['error']),float(r['jackknife'])),r['error_floor'])
        close(min(d),r['omit_min'])
        close(max(d),r['omit_max'])
    used={v['transit_id']:v for v in rows(CAT/'ca_epochs.csv.gz')
          if v['tic_id']=='274625582' and yes(v['usable'])}
    assert len(used)==28
    entries=by_columns(path/'lead_lines_velocities.csv.gz','model_id case transit_id')
    assert len(entries)==len(groups)*len(used)
    tracks={}
    for key in groups:
        orbit=models[key[0]]
        axis=float(orbit['orbit_au'])
        m,q=float(orbit['primary_mass']),float(orbit['companion_mass'])
        xx=axis*q/(m+q)
        si=math.sqrt(1.-float(orbit['ci'])**2)
        use=dict(orbit,eccentricity=orbit['e'],omega_rad=orbit['omega'])
        t=np.array([float(v['btjd']) for v in used.values()])
        gamma=float(orbit['gamma'])
        def predicted(s):
            a=t
            for it in range(4):
                x,y=coords(a,use)
                a=t-y*s*si/constants.c.to_value(units.au/units.day)
            return gamma+float(orbit['K'])*s/xx*(x/np.hypot(x,y)+float(orbit['h']))
        v1=predicted(xx)
        v2=predicted(xx-axis)
        tracks[key]=(v1,v2)
        for j,(tid,v) in enumerate(used.items()):
            r=entries[key+(tid,)]
            assert yes(v['clean'])==yes(r['clean'])
            close(v['btjd'],r['btjd'])
            close(r['secondary'],v2[j])
            close(r['velocity'],v1[j])
    # Rebuild one model directly from the DR4 spectra by a single least
    # squares solve, rather than sequentially projecting each exposure.
    manifest=load((path if preview else OUT/'lead_lines')/'checks.json')
    obs={}
    for f in manifest['inputs']:
        if not f.endswith('.vot'):
            continue
        x=Table.read(ROOT/f,format='votable')
        for r in x:
            if r['source_id']==1419782601691058304:
                obs[str(r['transit_id'])]=r
    tags=('valid.free.free_i','baseline')
    c=299792.458
    wave=np.arange(961)*.025+846.
    knots=np.arange(-33,34)*10.
    spl=BSpline(knots,np.eye(len(knots)-4),3)
    for j,line in enumerate([850.035,854.444,866.452]):
        def shape(w,v):
            dx=w-line*math.sqrt((1.+v/c)/(1.-v/c))
            return (.8*np.exp(-.5*(dx/.046)**2)+.2*np.exp(-.5*(dx/.135)**2))
        base,local,rhs=[],[],[]
        for tid,v,u in zip(used,*tracks[tags],strict=True):
            r=obs[tid]
            y,e=[np.ma.filled(np.ma.asarray(r[f],dtype=float),np.nan) for f in ['flux','flux_error']]
            x=c*np.log(wave/(line*math.sqrt((1.+v/c)/(1.-v/c))))
            good=((abs(x)<290.)&np.isfinite(y)&np.isfinite(e)&(e>0.)&(abs(y-1.)<=np.maximum(1.1,7*e)))
            scale=np.median(e[good])
            w=wave[good]
            z=x[good]/290.
            base.append(spl(x[good])/scale)
            local.append(np.column_stack([z**0,z,z**2,shape(w,v),shape(w,v+1.)-shape(w,v-1.)])/scale)
            rhs.append(np.column_stack([1.-y[good],shape(w,u)*(.55,1.,.85)[j]])/scale)
        matrix=np.column_stack([np.vstack(base),block_diag(*local)])
        rhs=np.vstack(rhs)
        q=rhs-matrix@np.linalg.lstsq(matrix,rhs,rcond=1.e-9)[0]
        n,a=q[:,1]@q[:,1],q[:,1]@q[:,0]
        key=tags+('full',str(j))
        close(a/n,tests[key]['depth'])
        close(n**-.5,tests[key]['error'])
        close(q[:,0]@q[:,0],fits[key]['chi2'])
    return dict(cases=len(groups),tests=len(tests),grid=len(cols),epochs=len(used),individual=len(fits))


def neighbor(preview=False):
    """Check the two ZTF windows, field photometry and individual contrasts."""
    from collections import Counter
    import numpy as np
    from astropy.io import ascii,fits
    from astropy.time import Time
    from astropy import units
    from astropy.coordinates import SkyCoord,get_body_barycentric
    from astropy.constants import c
    from . import OUT,load,sha
    folder=archive(preview,'lead_neighbor')
    def read(label):
        return list(rows(folder/('lead_neighbor_'+label+'.csv.gz')))
    obs={r['pid']:r for r in read('images')}
    ref=defaultdict(list)
    for q in read('comparisons'):
        a,b=obs[q['pid']],obs[q['reference']]
        assert yes(a['selected']) and yes(b['off'])
        assert 1.<abs(float(a['btjd'])-float(b['btjd']))<200.
        assert all(a[k]==b[k] for k in ('field','filter','channel','exptime'))
        night=b['night']
        assert len(ref[q['pid']])+1==int(q['rank'])
        assert all(obs[j]['night']!=night for j in ref[q['pid']])
        ref[q['pid']].append(q['reference'])
    assert {j for j,a in obs.items() if yes(a['selected'])}==set(ref)
    assert {k for v in ref.values() for k in v}==set(obs)-set(ref)
    assert all(len(v)==8 for v in ref.values())
    choices={v['method']:v for v in rows(archive(preview,'lead_grid')/'lead_grid_choices.csv.gz')
             if v['sign']=='1' and v['held']=='all'}
    alt={'dense':choices['union'],'search':choices['search grid']}
    images=OUT/'lead_neighbor'
    table=ascii.read(images/'science.tbl',format='ipac')
    assert len(table)==load(images/'science.json')['rows']
    epochs=Time(np.array(table['obsjd'],float)+np.array(table['exptime'])/172800.,format='jd',scale='utc').tdb
    target=SkyCoord(255.57879821,53.17010409,unit='deg')
    dt=(get_body_barycentric('earth',epochs).dot(target.cartesian)/c).to_value(units.day)
    # The maximum topocentric correction is smaller than 22 ms.
    times=epochs.jd-2457000.+dt
    keys=list(map(str,table['pid']))
    chosen=set()
    for name,test in alt.items():
        w,p,center=[float(test[k]) for k in ('duration_days','period_days','center_btjd')]
        offset=(times-center+p/2)%p-p/2
        assert np.min(abs(abs(offset)-w/2))>.04/86400.
        hits={keys[i] for i in np.flatnonzero(abs(offset)<=w/2)}
        assert hits=={k for k,r in obs.items() if yes(r[name+'_inside'])}
        chosen.update(hits)
    assert chosen==set(ref)
    for i,pid in enumerate(keys):
        if pid not in obs:
            continue
        assert abs(times[i]-float(obs[pid]['btjd']))<.025/86400.
        f=images/'images'/(pid+'.fits')
        assert load(f.with_suffix('.json'))['sha256']==sha(f)
        assert str(fits.getheader(f)['DBPID'])==pid
    models={q['pid']:q for q in read('models')}
    assert set(models)==set(obs)
    rates=read('rates')
    by={}
    for q in rates:
        k=(q['pid'],q['position'],q['mode'])
        assert k not in by and models[k[0]]['status']=='measured'
        assert 0.<float(q['retained'])<=1. and int(q['pixels'])>=26
        f=10.**(.4*(26.-float(models[k[0]]['zp'])))
        close(f*float(q['rate']),q['standard'])
        close(f*float(q['error']),q['uncertainty'])
        by[k]=q
    amps={}
    for q in read('calibrated'):
        k=q['pid'],q['position'],q['method']
        v=by[k[:2]+(('halo' if q['method']=='absolute' else q['method']),)]
        assert v['member']==q['member']
        close(float(q['correction'])*float(q['flux']),v['standard'])
        close(float(q['correction'])*float(q['error']),v['uncertainty'])
        amps[k]=float(q['flux'])
    labels=('clock','filter','position','method')
    def key(q):
        return tuple(q[k] for k in labels)
    visits=defaultdict(list)
    for r in read('visits'):
        visits[key(r)].append(r)
        j,mode=r['position'],r['method']
        exposure=obs[r['pid']]
        test=alt[r['clock']]
        p,w,center,b=[float(test[k]) for k in ('period_days','duration_days','center_btjd','impact')]
        x=float(exposure['btjd'])-center-p*int(r['cycle'])
        assert abs(x)<=.5*w
        window=float(exposure['exptime'])/86400.
        mu=math.sqrt(1.-b*b)
        z=np.linspace(x-.5*window,x+.5*window,101)*2/w
        assert np.max(abs(z))<=1.
        factor=np.mean(.4+.6*mu*np.sqrt(1.-z*z))/(.4+.6*mu)
        assert abs(float(r['weight'])-factor)<1.e-5
        comps=[pid for pid in ref[r['pid']] if (pid,j,mode) in amps]
        assert comps==r['reference'].split()
        close(np.mean([amps[pid,j,mode] for pid in comps]),r['baseline'])
        value=amps[r['pid'],j,mode]-float(r['baseline'])
        close(value/float(r['normalization']),r['fraction'])
    skips=defaultdict(dict)
    for r in read('omissions'):
        skips[key(r)][r['role'],r['night']]=float(r['amplitude'])
    summary=read('summary')
    assert {key(r) for r in summary}==set(visits)==set(skips)
    for r in summary:
        v=visits[key(r)]
        nums=Counter(q['night'] for q in v)
        assert (len(v),len(nums))==(int(r['exposures']),int(r['nights']))
        h=np.array([float(q['weight']) for q in v])
        k=np.array([nums[q['night']] for q in v])
        y=np.array([float(q['fraction']) for q in v])
        w=h/k
        m=float(w@y/(w@h))
        close(m,r['measured'])
        omit=skips[key(r)]
        for night in nums:
            b=w*np.array([q['night']!=night for q in v])
            close(b@y/(b@h),omit['science',night])
        var=0.
        for status in ['science','comparison']:
            vals=[val for (s,n),val in omit.items() if s==status]
            var+=np.var(vals)*(len(vals)-1)
        close(math.sqrt(var),r['error'])
    return dict(available=len(table),selected=len(ref),images=len(obs),models=len(rates),
                fits=len(summary),visits=sum(map(len,visits.values())))


def resolve(preview=False):
    """Recreate all exposure-weighted injections and the matched-night null."""
    import numpy as np
    from collections import Counter
    from . import OUT
    path=archive(preview,'lead_resolve')
    source=archive(preview,'lead_neighbor')
    def read(folder,name):
        return list(rows(folder/('lead_'+name+'.csv.gz')))
    table=read(source,'neighbor_visits')
    frames={v['pid']:v for v in read(source,'neighbor_images')}
    flux={(v['pid'],v['position']):float(v['flux']) for v in read(source,'neighbor_calibrated')
          if v['method']=='halo'}
    def key(v):
        return v['position'],v['clock'],v['filter']
    results={key(v):v for v in read(source,'neighbor_summary')
             if v['method']=='halo' and v['position'] in ('1','2')}
    steps=defaultdict(dict)
    for v in read(path,'resolve_injections'):
        inner=key(v)+(v['model'],)
        close(float(v['fraction'])*float(v['weight']),v['input_change'])
        close(float(v['input_change'])*float(v['recovery']),v['output_change'])
        assert (int(v['templates'])>=1)==(v['model']=='observed')
        assert v['pid'] not in steps[inner]
        steps[inner][v['pid']]=v
    points=read(path,'resolve_tests')
    assert len(steps)==len(points)==8*len(results)==64
    for q in points:
        k=key(q)+(q['model'],)
        v=steps[k]
        assert set(v)=={r['pid'] for r in table if key(r)==k[:3] and r['method']=='halo'}
        nights=Counter(r['night'] for r in v.values())
        power=sum(float(r['weight'])**2/nights[r['night']] for r in v.values())
        delta=sum(float(r['weight'])*float(r['output_change'])/nights[r['night']] for r in v.values())
        close(delta/power,q['output'])
        close(delta/power/float(q['level']),q['recovery'])
        close(q['level'],results[k[:3]]['rp_level'])
    sub=read(path,'resolve_summary')
    assert len(sub)==len(results) and set(results)==set(map(key,sub))
    file=(OUT/'smoke' if preview else OUT)/'lead_resolve/repeats.npz'
    with np.load(file,allow_pickle=False) as data:
        assert set(data.files)=={'.'.join(k) for k in results}
        for q in sub:
            k=key(q)
            rec=results[k]
            tests=[r for r in points if key(r)==k]
            emp,=[r for r in tests if r['model']=='observed']
            close(q['empirical'],emp['output'])
            close(q['measured'],rec['measured'])
            close(q['low'],min(float(t['recovery']) for t in tests))
            close(q['high'],max(float(t['recovery']) for t in tests))
            part=[v for v in table if key(v)==k and v['method']=='halo']
            nights=Counter(v['night'] for v in part)
            groups=[r['reference'].split() for r in part]
            back=sorted({frames[j]['night'] for g in groups for j in g})
            draws=int(q['draws'])
            U=np.random.default_rng(int(q['seed'])).random((draws,len(back)))
            H=np.array([float(v['weight']) for v in part])
            w=H/np.array([nights[v['night']] for v in part])
            offsets=[]
            p=np.arange(draws)
            for exposure,candidates in zip(part,groups,strict=True):
                r=np.array([flux[i,k[0]] for i in candidates])
                indices=[back.index(frames[j]['night']) for j in candidates]
                choice=U[:,indices].argmin(axis=1)
                other=np.broadcast_to(r,(draws,len(r))).copy()
                other[p,choice]=np.nan
                offsets.append((r[choice]-np.nanmean(other,axis=1))/float(exposure['normalization']))
            test=w@np.array(offsets)/(w@H)
            assert np.allclose(test,data['.'.join(k)],rtol=1.e-10,atol=1.e-12)
            close(np.std(test),q['scatter'])
            close(np.quantile(test,.025),q['q025'])
            close(np.quantile(test,.975),q['q975'])
            for name,amt in [('injection_le',1.),('half_le',.5)]:
                assert int(np.count_nonzero(test+amt*float(q['empirical'])<=float(q['measured'])))==int(q[name])
    return dict(tests=len(points),cases=len(sub),injections=sum(map(len,steps.values())),draws=draws)

def recovery(preview=False):
    """Evaluate scheduled crossing errors directly from the restored times."""
    import numpy as np
    from . import OUT
    path=archive(preview,'lead_recovery')
    ref={r['model_id']:r for r in rows(CAT/'lead_orbits.csv')}
    observed,=[float(r['score']) for r in rows(CAT/'lead_rotation_tests.csv') if r['sign']=='1']
    targets={r['label_cycle']:float(r['btjd']) for r in rows(CAT/'lead_alternatives.csv')
             if r['clock']=='dense' and r['label_cycle'] in ('60','63')}
    assert len(targets)==2
    with np.load(OUT/'lead_grid/clocks.npz') as bank:
        grid=bank['grid']
    trials=defaultdict(dict)
    for r in rows(path/'lead_recovery_trials.csv.gz'):
        key=r['signal'],yes(r['subtracted'])
        i=int(r['trial'])
        assert i>0 and i not in trials[key]
        trials[key][i]=r
        p,c,d=grid[int(r['index'])]
        for k,y in [('period_days',p),('center_btjd',c),('mahalanobis2',d),('observed',observed)]:
            close(y,r[k])
        assert r['model'] in ('wd','point') and 0.<=float(r['impact'])<1.
        assert yes(r['strong'])==(float(r['score'])>=observed)
        if key[0]=='none':
            assert not r['injected_ppm'] and not r['error_60_h']
            continue
        x=ref['valid.'+key[0]]
        period=float(x['period_days'])
        center=float(x['center_btjd'])
        for k,v in [('period',period),('center',center),('width',x['width']),('ppm',x['expected'])]:
            close(v,r['injected_'+k])
        close(86400.*(p-period),r['period_error_s'])
        for label,t in targets.items():
            actual=center+period*round((t-center)/period)
            fitted=c+p*round((t-c)/p)
            close(24.*(fitted-actual),r['error_'+label+'_h'])
    assert len(trials)==9 and len({k[0] for k in trials})==7
    size,={len(v) for v in trials.values()}
    assert size==2047 or preview
    assert all(set(v)==set(range(1,size+1)) for v in trials.values())
    stats=by_columns(path/'lead_recovery_summary.csv.gz','signal subtracted subset')
    assert len(stats)==16
    for (name,removed),data in trials.items():
        for subset in (('all',) if name=='none' else ('all','strong')):
            head=stats[name,str(removed),subset]
            sample=[r for r in data.values() if subset=='all' or yes(r['strong'])]
            assert int(head['n'])==len(sample) and int(head['trials'])==len(data)
            assert int(head['strong'])==sum(yes(r['strong']) for r in sample)
            assert int(head['wd'])==sum(r['model']=='wd' for r in sample)
            close(head['observed'],observed)
            if not sample:
                continue
            names=['score']
            if name!='none':
                names.append('period_error_s')
                x=ref['valid.'+name]
                for key in ('period','center','width','ppm'):
                    close(head['injected_'+key],sample[0]['injected_'+key])
                for lab,t in targets.items():
                    assert int(head['cycle_'+lab])==round((t-float(x['center_btjd']))/float(x['period_days']))
                    names.append('error_'+lab+'_h')
                    error=np.abs([float(r[names[-1]]) for r in sample])
                    for k in (1,2,4):
                        assert (error<=k).sum()==int(head[f'within_{lab}_{k}h'])
                    assert (error<=12.*float(x['width'])).sum()==int(head['in_pulse_'+lab])
            for k in names:
                v=sorted(float(r[k]) for r in sample)
                for q in ('05','16','50','84','95'):
                    u=(len(v)-1)*int(q)*.01
                    f=u-math.floor(u)
                    close(head[k+'_q'+q],(1.-f)*v[math.floor(u)]+f*v[math.ceil(u)])
    high=stats['dense.chord','False','strong']
    return dict(cases=len(trials),trials=size,experiments=size*len(trials),summaries=len(stats),
                dense_ge=int(high['n']),may_2h=int(high['within_63_2h'] or 0))
