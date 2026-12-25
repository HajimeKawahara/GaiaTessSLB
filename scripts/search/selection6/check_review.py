"""Check the exact cross-matches, Gaia-only ephemerides and delivered index.

The trial records check the bytes. Here the joins, velocities, positions and
light-curve statistics are evaluated from the individual archived entries.
"""
from collections import Counter,defaultdict
import json
import math
from statistics import median

from . import ROOT,CAT,OUT,load,sha
from .rechecks import by_columns
from .validate import close,rows,table,yes


def archive(preview,run):
    return OUT/'smoke'/run if preview else CAT


def number(r,k):
    return float(r[k]) if r[k] else -math.inf


def key(r):
    return (r['source_id'],int(r.get('sign',1)),float(r['period_days']),float(r['center_btjd']),
            float(r['duration_days']))


def counts(items):
    return dict(stars=len({x['source_id'] for x in items}),tests=len(items),
                controls=len({x['control_tic'] for x in items if x['control_tic']}),
                clocks=len({key(x) for x in items}))


def follow(preview=False):
    base=archive(preview,'follow_review')
    combined=by_columns(base/'follow_review.csv.gz','stage test_id')
    search=table(CAT/'direct_clocks.csv','test_id')
    lia=table(CAT/'lia_follow.csv','test_id')
    stack={r['source_id']+'_'+r['subset']:r for r in rows(CAT/'direct_null.csv.gz')}
    index=defaultdict(set)
    for k,r in search.items():
        index[key(r)].add(k)
    models={}
    previous={}
    for s in ('direct','lia','stack'):
        field=archive(preview and s!='lia',s+'_profiles')
        profiles=by_columns(field/(s+'_shape_summary.csv.gz'),'test_id mode')
        red=archive(preview and s!='lia',s+'_red')
        for row in rows(red/(s+'_red_summary.csv.gz')):
            k=row['test_id']
            ref=combined[s,k]
            previous[s,k]=row
            assert key(row)==key(ref)
            assert all(row[f]==ref[f] for f in ['available','positive','snr','amplitude','uncertainty','drop1','drop2'])
            for kind in ('original','mask','ramp'):
                q=profiles[k,kind]
                assert key(q)==key(ref)
                assert all(ref[kind+'_'+f]==q[f] for f in ['pc4_snr','pc4_other','native_snr','pc4_ppm'])
                if kind=='mask':
                    for f,v in q.items():
                        if f.startswith(('near_','far_')):
                            assert ref[f]==v
        if s!='stack':
            target=archive(preview,s+'_orbits')
            for row in rows(target/(s+'_orbits.csv')):
                k=row['test_id']
                assert k not in models
                models[k]=row
    assert previous.keys()==combined.keys()
    coeval=by_columns(CAT/'coeval_clocks.csv.gz','stage test_id')
    if not preview:
        assert coeval.keys()==combined.keys() and set(models)==set(search)|set(lia)
        # The null table includes trials below threshold and two filters
        # that can select the very same draw. Test the complete set of
        # retained signed draws and verify there are no duplicate clocks.
        def draw_id(v):
            return v['source_id'],v['subset'].split('_')[0],int(v['draw']),float(v['width'])
        selected={draw_id(v) for v in stack.values() if float(v['strength'])>=1.}
        measured=[stack[k] for s,k in combined if s=='stack']
        assert all(float(v['strength'])>=1. for v in measured)
        assert {draw_id(v) for v in measured}==selected and len(measured)==len(selected)
        assert len(combined)==len(search)+len(lia)+len(selected)==1278
    for (s,k),r in combined.items():
        positive=int(r['sign'])==1
        if s=='stack':
            v=stack[k]
            assert positive==v['subset'].startswith('positive')
            assert key(r)[2:]==tuple(float(v[z]) for z in ['period','center','width'])
            wanted=index[key(r)]
        else:
            v=search[k] if s=='direct' else dict(lia[k],sign=1)
            assert key(r)==key(v)
            wanted={k}
        assert r['source_id']==v['source_id']
        assert set(r['exact_links'].split())==wanted
        link=r['link_id']
        assert (link in wanted) if wanted else not link
        if link in models:
            g=models[link]
            assert key(g)==key(r)
            for f in ('fixed_delta','constraint','central_converged','central_delta','free_chi2dof','valid_rv'):
                assert r[f]==g.get(f,'')
        else:
            assert not r['fixed_delta'] and not r['status']
        for f in ('epochs','checked','fewer','bright','dim','ensemble_peak'):
            assert coeval[s,k][f]==r['detector_'+f]
        valid=(r['constraint']=='fixed_clock' and r['status']=='measured'
               and all(r[f]=='True' for f in ('timing_checked','nested','fixed_ordered',
                                                'free_converged','fixed_converged')))
        assert valid==yes(r['comparable'])
        local=int(r['available'])>=2 and min(number(r,f) for f in ['snr','mask_pc4_snr'])>=3.
        remainder=min(number(r,f) for f in ['drop1','mask_pc4_other'])
        flanks=min(number(r,f) for f in ['near_pc4_lower_snr','far_pc4_lower_snr'])
        assert number(r,'support')==min(flanks,remainder)
        assert yes(r['joint3'])==local
        assert yes(r['repeat2'])==(local and remainder>=2.)
        assert yes(r['sides2'])==(local and min(flanks,remainder)>=2.)
        clock=valid and -1.e-4<=number(r,'fixed_delta')<=9.
        central=clock and r['central_converged']=='True' and -1.e-4<=number(r,'central_delta')<=9.
        assert yes(r['clock9'])==clock and yes(r['central9'])==central
        assert yes(r['repeat_clock9'])==(clock and local and remainder>=2.)
        assert yes(r['sides_clock9'])==(clock and local and min(flanks,remainder)>=2.)
        assert yes(r['sides_central9'])==(central and local and min(flanks,remainder)>=2.)
        r['remaining']=remainder
        r['flanks']=flanks
    grid=by_columns(base/'follow_sensitivity.csv','sample stage sign min_z max_delta')
    groups=defaultdict(list)
    for (s,k),v in combined.items():
        for sample in ['all','new','no_nss','no_astro','new_no_nss']:
            if sample.startswith('new') and not yes(v['new_source']):
                continue
            if sample.endswith('no_nss') and not yes(v['no_nss_solution']):
                continue
            if sample=='no_astro' and not yes(v['no_astro_two_body']):
                continue
            for branch in ('all',s):
                groups[sample,branch,v['sign']].append(v)
    assert len(grid)==20*len(groups)
    for (sample,s,sign),pool in groups.items():
        for z in (1.,1.5,2.,2.5,3.):
            joint=[x for x in pool if yes(x['joint3'])]
            repeat=[x for x in joint if x['remaining']>=z]
            sides=[x for x in repeat if x['flanks']>=z]
            rt=[x for x in repeat if yes(x['comparable'])]
            timed=[x for x in sides if yes(x['comparable'])]
            for cap in (4.,9.,16.,25.):
                m=grid[sample,s,sign,str(z),str(cap)]
                rc=[x for x in rt if -1.e-4<=number(x,'fixed_delta')<=cap]
                mc=[x for x in rc if x['flanks']>=z]
                cc=[x for x in mc if x['central_converged']=='True' and -1.e-4<=number(x,'central_delta')<=cap]
                for name,data in dict(total=pool,joint=joint,repeat=repeat,repeat_timed=rt,
                                      repeat_clock=rc,sides=sides,timed=timed,clock=mc,central=cc).items():
                    for field,count in counts(data).items():
                        assert int(m[name+'_'+field])==count
    return dict(**counts(combined.values()),lines=len(grid),positive=counts(groups['all','all','1']),
                consistent=counts([r for r in groups['all','all','1'] if yes(r['sides_clock9'])]))


def load_obs(sid,paths):
    """Recreate one Gaia visit per field crossing from the raw observations."""
    import numpy as np
    from astropy.table import Table
    from astropy.time import Time
    ast=Table.read(paths[sid,'epoch_astrometry.vot'],format='votable')
    def clock(t):
        t=Time(2455197.5,np.asarray(t),format='jd',scale='tcb').tdb
        return t.jd-2457000.
    series=[]
    for row in ast:
        assert str(row['source_id'])==sid
        if np.ma.is_masked(row['parallax_factor_al']) or not math.isfinite(row['parallax_factor_al']):
            continue
        cols=['obs_time_tcb','scan_pos_angle','centroid_pos_al','centroid_pos_error_al']
        data=np.array([row[k][1:10] for k in cols],float)
        keep=(np.asarray(row['used_by_agis_al'][1:10],bool)&np.isfinite(data).all(axis=0)&(data[3]>0.))
        if sum(keep)<4:
            continue
        time,angle,y,err=data[:,keep]
        a=(time+float(row['obs_time_bary_corr']))/86400.e9
        weights=1./err**2
        means=[np.average(v,weights=weights) for v in (a,angle,y)]
        series.append([*means,weights.sum()**-.5,float(row['parallax_factor_al'])])
    t,angle,obs,err,plx=np.array(series).T
    vel=[]
    if (sid,'epoch_rv.csv') in paths:
        for r in rows(paths[sid,'epoch_rv.csv']):
            assert r['source_id']==sid
            if r['rv_validity_flag'].lower()!='true' or r['rv_invalid_reason']!='0':
                continue
            v=[float(r[k] or 'nan') for k in ('obs_time_rv','radial_velocity','radial_velocity_error')]
            if np.isfinite(v).all() and v[2]>0:
                vel.append(v+[int(r['outlier_status'] or 0)])
    a,b,c,z=np.array(vel).reshape(-1,4).T
    return (clock(t),np.radians(angle),obs,err,plx),(clock(a) if len(a) else a,b,c,z)


def coords(t,q):
    """Bisection in eccentric anomaly, followed by a rotation through omega."""
    import numpy as np
    e,w,p,tp=[float(q[k]) for k in ('eccentricity','omega_rad','period_days','periastron_btjd')]
    phase=math.tau*np.remainder((t-tp)/p,1.)
    lo=np.zeros_like(t)
    hi=np.full_like(t,math.tau)
    for _ in range(55):
        u=(lo+hi)*.5
        first=u-e*np.sin(u)<phase
        lo[first]=u[first]
        hi[~first]=u[~first]
    x,y=np.cos(u)-e,np.sin(u)*np.sqrt(1.-e*e)
    return x*np.cos(w)-y*np.sin(w),x*np.sin(w)+y*np.cos(w)


def residuals(r,al,vel):
    """Evaluate the archived coefficients without the fitting code."""
    import numpy as np
    t,a,y,dy,pf=al
    tr,z,dz,flags=vel
    assert int(r['al_epochs'])==len(t) and int(r['valid_rv'])==len(tr)
    assert int(r['clean_rv'])==sum(flags==0)
    if r['velocity_mask']=='strict':
        tr,z,dz=[v[flags==0] for v in [tr,z,dz]]
    assert yes(r['velocity_fit'])==(len(tr)>=9) and int(r['velocities'])==len(tr)
    c=float(r['cos_i'])
    f,g=coords(t,r)
    ax,ay=float(r['east_coeff']),float(r['north_coeff'])
    close(math.hypot(ax,ay),r['axis'])
    dt=(t-900.)/365.25
    east=float(r['offset_east'])+float(r['pm_east'])*dt+ax*f+ay*c*g
    north=float(r['offset_north'])+float(r['pm_north'])*dt+ay*f-ax*c*g
    model=east*np.sin(a)+north*np.cos(a)+pf*float(r['parallax'])
    chk=np.sum(((model-y)/dy)**2)
    assert math.isclose(chk,float(r['al_chi2']),rel_tol=1.e-7,abs_tol=1.e-6),(r['prediction'],chk,r['al_chi2'])
    chi=float(r['al_chi2'])
    dof=len(t)-12+int(r['geometry']=='central')
    if len(tr)>=9:
        f,g=coords(tr,r)
        e,w=float(r['eccentricity']),float(r['omega_rad'])
        model=float(r['gamma'])+float(r['signed_k'])*(f/np.hypot(f,g)+e*np.cos(w))
        close(np.sum(((model-z)/dz)**2),r['rv_chi2'])
        chi+=float(r['rv_chi2'])
        dof+=len(tr)-2
    else:
        assert not r['rv_chi2'] and not r['signed_k']
    assert dof==int(r['fit_dof'])
    close(r['chi2'],chi)
    close(r['chi2dof'],chi/dof)


def geometry(q):
    import numpy as np
    p,e,w,tp,c,tc=map(float,[q[k] for k in ('period_days','eccentricity','omega_rad','periastron_btjd',
                                              'cos_i','center_btjd')])
    assert p>0 and .0<=e<.97
    assert abs(float(q['catalog_period'])-p)<=float(q['period_half_range'])+1.e-8
    close(math.cos(math.radians(float(q['inclination_deg']))),c)
    if q['geometry']=='central':
        close(c,0.)
    other=yes(q['reverse'])
    argument=w+int(other)*math.pi
    close(q['conjunction_omega'],argument)
    f,g=coords(np.array([tc]),q)
    close(f[0],0.)
    assert (g[0]<0.)==other
    plx=float(q['parallax'])-float(q['parallax_bias'])
    if plx>0.:
        k=math.tau*float(q['axis'])/plx*149597870.7/(86400.*p)*math.sqrt((1.-c*c)/(1.-e*e))
        close(k,q['astrometric_k'])
    else:
        assert not q['astrometric_k']
    if yes(q['velocity_fit']):
        close(abs(float(q['signed_k'])),q['expected_k'])
        assert q['node']==('foreground' if (float(q['signed_k'])<0.)==other else 'opposite')
    else:
        assert q['node']=='node'+str(int(other)) and q['expected_k']==q['astrometric_k']
    if yes(q['jac_ok']):
        sp,st,cov=map(float,[q[k] for k in ('sigma_period','sigma_tc','covariance_pt')])
        assert sp>0 and st>0 and abs(cov)<=sp*st*(1.+1.e-10)
    else:
        assert not q['sigma_period'] and not q['sigma_tc'] and not q['covariance_pt']
    width=float(q['central_width_days'] or 0.)
    if width:
        m,v,k,r=map(float,[q[a] for a in ('primary_mass_msun','companion_mass_msun','expected_k',
                                           'primary_radius_rsun')])
        close((v*math.sqrt(1.-c*c))**3/(m+v)**2,1.036149e-7*p*k**3*(1.-e*e)**1.5)
        radius=.004650467260962157*r
        sep=math.hypot(f[0],g[0])*((m+v)*(p/365.25)**2)**(1./3.)
        close(sep,q['separation_au'])
        b=abs(c)*sep/radius
        close(q['b'],b)
        close(width,p/math.pi*radius/sep*(1.-e*e)**1.5/(1.+e*math.sin(argument))**2)
        close(width*math.sqrt(max(0.,1.-b*b)),q['duration_days'])
        close(3650.5*v*sep/r**2,q['uniform_point_ppm'])
    ok=all(yes(q[f]) for f in ('converged','ordered','jac_ok')) and not yes(q['bound'])
    assert yes(q['eligible'])==(ok and .005<width<.12*p)


def predictions(preview=False,opportunity=False,wd=False):
    stage='wd_epochs' if wd else 'opportunity_epochs' if opportunity else 'predict_epochs'
    where=archive(preview,stage)
    inputs=load((where if preview else OUT/stage)/'checks.json')['inputs']
    files={}
    for name,h in inputs.items():
        path=ROOT/name
        if path.name in ('epoch_astrometry.vot','epoch_rv.csv'):
            assert sha(path)==h
            k=path.parent.name,path.name
            assert k not in files
            files[k]=path
    groups=defaultdict(set)
    if wd:
        data=table(where/'wd_predictions.csv.gz','prediction')
        for r in rows(CAT/'wd_panel.csv.gz'):
            if yes(r['selected']):
                groups[r['source_id']].add('wd')
        assert len(groups)==282
    elif opportunity:
        data=table(where/'opportunity_predictions.csv.gz','prediction')
        for r in rows(archive(preview,'opportunity_input')/'opportunity_input.csv'):
            if yes(r['ready']):
                groups[r['source_id']].add('opportunity')
        assert preview or len(groups)==636
    else:
        data=table(where/'gaia_predictions.csv.gz','prediction')
        for group,filename in [('direct','direct_targets.csv'),('lia','lia_follow.csv'),('repeat','repeat_support.csv')]:
            for r in rows(CAT/filename):
                groups[r['source_id']].add(group)
        assert len(groups)==1080
    check=defaultdict(dict)
    for k,q in data.items():
        sid=q['source_id']
        assert set(q['groups'].split())==groups[sid]
        assert k=='.'.join(q[f] for f in ('source_id','velocity_mask','geometry','node'))
        check[sid][q['velocity_mask'],q['geometry'],yes(q['reverse'])]=q
    if not preview:
        assert groups.keys()==check.keys()
    metrics=Counter(stars=len(check),predictions=len(data))
    for sid,fit in check.items():
        al,vel=load_obs(sid,files)
        masks=['valid']
        if len(vel[0])>=9 and any(vel[-1]!=0):
            masks.append('strict')
        assert len(fit)==len(masks)*4
        metrics['joint']+=int(len(vel[0])>=9)
        metrics['al']+=len(al[0])
        metrics['rv']+=len(vel[0])
        for mask in masks:
            d=float(fit[mask,'central',False]['chi2'])-float(fit[mask,'free',False]['chi2'])
            for mode in ('central','free'):
                first=fit[mask,mode,False]
                second=fit[mask,mode,True]
                assert float(first['center_btjd'])<float(second['center_btjd'])<(
                       float(first['center_btjd'])+float(first['period_days']))
                residuals(first,al,vel)
                for q in (first,second):
                    for field in ('period_days','eccentricity','omega_rad','periastron_btjd','chi2','cos_i',
                                  'sigma_period','signed_k','gamma','converged','bound','jac_ok'):
                        assert first[field]==q[field]
                    close(q['delta'],d)
                    geometry(q)
                    metrics['usable']+=int(yes(q['eligible']))
    return dict(metrics)


def weighted(data,amp='ppm',err='error'):
    if not data:
        return
    w=[float(r[err])**-2 for r in data]
    y=sum(v*float(r[amp]) for r,v in zip(data,w,strict=True))
    return y/sum(w),sum(w)**-.5,y/math.sqrt(sum(w))


def flux(preview=False,opportunity=False):
    if opportunity:
        base=archive(preview,'opportunity_flux')
        model=table(archive(preview,'opportunity_epochs')/'opportunity_predictions.csv.gz','prediction')
        summary=table(base/'opportunity_fixed.csv.gz','test_id')
        times=base/'opportunity_visits.csv.gz'
    else:
        base=archive(preview,'predicted_flux')
        model=table(archive(preview,'predict_epochs')/'gaia_predictions.csv.gz','prediction')
        summary=table(base/'predicted_summary.csv.gz','test_id')
        times=base/'predicted_visits.csv.gz'
    replaced={r['source_id']:set(r['tested'].split()) for r in rows(CAT/'detector_search.csv.gz')
              if int(r['direct'])}
    wanted={k+'.'+series+'.'+width for k,x in model.items()
            for series in (['supplied','hybrid'] if x['source_id'] in replaced else ['supplied'])
            for width in ('fixed','broadened')}
    assert wanted==summary.keys()
    selected=defaultdict(dict)
    hits=Counter()
    statuses=Counter()
    epochs=defaultdict(set)
    checked=0
    for v in rows(times):
        k=v['test_id']
        r=summary[k]
        q=model[r['prediction']]
        assert yes(q['eligible']) and v['mode']==r['mode']
        sid=r['source_id']
        assert (v['product']=='direct')==(r['series']=='hybrid' and v['sector'] in replaced[sid])
        n=int(v['cycle'])
        unique=v['sector'],n
        assert unique not in epochs[k]
        epochs[k].add(unique)
        hits[k]+=1
        statuses[v['status']]+=1
        close(float(q['center_btjd'])+n*float(q['period_days']),v['center_btjd'])
        sp,st,cov,red=[float(q[f]) for f in ['sigma_period','sigma_tc','covariance_pt','chi2dof']]
        variance=(st**2+n**2*sp**2+2.*n*cov)*max(red,1.)
        close(float(v['sigma_btjd'])**2,variance)
        width=float(q['duration_days']) or float(q['central_width_days'])
        close(v['nominal_days'],width)
        if r['mode']=='broadened':
            width=math.sqrt(width*width+12.*max(0.,variance))
        close(v['width_days'],width)
        if v['status']!='measured':
            assert not yes(v['used']) and not v['ppm']
            continue
        assert int(v['core'])>=3 and float(v['coverage'])>=.70-1.e-8 and int(v['controls'])>=20
        close(float(v['raw'])-float(v['offset']),v['ppm'])
        close(float(v['formal'])*max(1.,float(v['dispersion'])),v['error'])
        close(float(v['ppm'])/float(v['error']),v['snr'])
        for f in ('above','below'):
            assert 0<=int(v[f])<=int(v['controls'])
        if v['far_ppm']:
            assert 20<=int(v['far_controls'])<=int(v['controls'])
            close(float(v['far_ppm'])/float(v['far_error']),v['far_snr'])
        a=selected[k]
        if n not in a or (float(v['error']),int(v['sector']))<(float(a[n]['error']),int(a[n]['sector'])):
            assert n not in a or not yes(a[n]['used'])
            a[n]=v
        else:
            assert not yes(v['used'])
        checked+=int(yes(v['used']))
    assert checked==sum(len(items) for items in selected.values())
    for k,r in summary.items():
        q=model[r['prediction']]
        assert k=='.'.join([q['prediction'],r['series'],r['mode']])
        for field in ('source_id','tic_id','new_source','no_nss_solution','geometry','node','velocity_mask',
                      'eligible','period_days','center_btjd','duration_days','delta','chi2dof','b','expected_k'):
            assert r[field]==q[field]
        arr=[v for n,v in sorted(selected[k].items())]
        assert hits[k]==int(r['attempted']) and len(arr)==int(r['tested'])
        assert epochs[k]==epochs[k.rsplit('.',1)[0]+('.broadened' if r['mode']=='fixed' else '.fixed')]
        if not arr:
            assert not r['snr'] and not r['remote_n']
            continue
        assert all(yes(v['used']) for v in arr)
        assert int(r['sectors'])==len({v['sector'] for v in arr})
        assert int(r['positive'])==sum(float(v['ppm'])>0 for v in arr)
        assert int(r['negative'])==sum(float(v['ppm'])<0 for v in arr)
        ratios=[float(v['sigma_btjd'])/float(v['nominal_days']) for v in arr]
        close(median(ratios),r['median_ratio'])
        close(max(ratios),r['worst_ratio'])
        avg,err,z=weighted(arr)
        close(avg,r['amplitude'])
        close(err,r['error'])
        close(z,r['snr'])
        close(sum(((float(v['ppm'])-avg)/float(v['error']))**2 for v in arr),r['chi2'])
        for name,func,extreme in [('rise',max,'peak'),('dip',min,'trough')]:
            event=func(arr,key=lambda v:float(v['snr']))
            close(r[extreme],event['snr'])
            assert event['sector']==r[name+'_sector'] and event['cycle']==r[name+'_cycle']
            for suffix,field in (('drop','cycle'),('elsewhere','sector')):
                others=[v for v in arr if v[field]!=event[field]]
                col=name+'_'+suffix
                if others:
                    close(r[col],weighted(others)[-1])
                else:
                    assert not r[col]
        far=[v for v in arr if v['far_ppm']]
        assert len(far)==int(r['remote_n'])
        if far:
            val=weighted(far,'far_ppm','far_error')
            for field,x in zip(('remote_ppm','remote_error','remote_snr'),val,strict=True):
                close(x,r[field])
            assert int(r['remote_positive'])==sum(float(v['far_ppm'])>0 for v in far)
            if len(far)>=2:
                top=max(far,key=lambda v:float(v['far_snr']))
                close(r['remote_drop'],weighted([v for v in far if v is not top],'far_ppm','far_error')[-1])
        for name in ['left','right','far_left','far_right']:
            values=far if name.startswith('far') else arr
            if values and all(v[name+'_snr'] for v in values):
                close(r[name],sum(float(v[name+'_snr']) for v in values)/math.sqrt(len(values)))
            else:
                assert not r[name]
    return dict(tests=len(summary),attempted=sum(hits.values()),used=checked,status=dict(statuses))


def source_details(preview,lookup,stats):
    """Recreate the displayed physical fits by joining full-precision tables."""
    summary=Counter()
    cats={s:archive(preview,s) for s in ['lens_review','lens_search','lens_forecast','lead_dynamics',
                                         'gaia_light','arc_spectra','viewer']}
    for name in ('lens_review','lens_search','lens_forecast','lead_dynamics','arc_spectra'):
        cats[name]=CAT
    sources=table(cats['gaia_light']/'gaia_light_targets.csv.gz')
    assert {k for k,x in lookup.items() if 'gaia' in x}==sources.keys()
    assert len(sources)==stats['light']
    for sid,r in sources.items():
        assert lookup[sid]['gaia']==[int(r[f]) for f in ['g_use','bp_use','rp_use','clocks']]
    gaia={}
    for r in rows(CAT/'gaia_predictions.csv.gz'):
        sid=r['source_id']
        visits=[int(r[f]) for f in ['al_epochs','valid_rv','clean_rv']]
        assert lookup[sid]['gaia_epoch']==visits==gaia.setdefault(sid,visits)
    assert len(gaia)==stats['prediction']==1080
    assert {k for k,x in lookup.items() if 'gaia_epoch' in x}==gaia.keys()
    spectra={}
    for path in (CAT/'ca_orbits.csv.gz',cats['arc_spectra']/'arc_ca_orbits.csv.gz',
                 archive(preview,'aligned_spectra')/'aligned_ca_orbits.csv.gz',
                 archive(preview,'wd_spectra')/'wd_ca_orbits.csv.gz'):
        for r in rows(path):
            if r['mode']=='catalog':
                sid=r['source_id']
                used=int(r['used'])
                assert lookup[sid]['spectra']==used==spectra.setdefault(sid,used)
    assert len(spectra)==stats['spectra']
    assert {k for k,x in lookup.items() if 'spectra' in x}==spectra.keys()
    fields=defaultdict(list)
    for r in rows(cats['viewer']/'inspection.csv'):
        fields[r['source_id']].append([r[k] for k in ('method','label','atlas_file','page')])
    assert {k:x['survey'] for k,x in lookup.items() if 'survey' in x}==dict(fields)
    assert sum(map(len,fields.values()))==stats['survey']
    signed=by_columns(cats['lens_review']/'lens_review.csv.gz','source_id sign')
    src={k for k,x in lookup.items() if 'physics' in x}
    assert {(sid,s) for sid in src for s in ('1','-1')}==signed.keys()
    assert len(src)==stats['physics']
    def compare(a,k,r,field=None,precision=5):
        value=r[field or k]
        if not value:
            assert a[k] is None
        else:
            assert abs(float(value)-a[k])<=.501*10.**(-precision),(k,a[k],value)
    def add(d,r,epoch='center_btjd'):
        # Preserve sectors with distinct clocks even when the cycle is shared.
        d.append((int(r['sector']),int(r['cycle']),float(r[epoch]),
                  float(r['ppm']),float(r['error']),float(r['z'])))
    def same(a,label,trial):
        assert len(a[label])==a[('' if label=='full' else 'held_')+'measured']
        for item,target in zip(a[label],sorted(trial,key=lambda x:x[2]),strict=True):
            for value,num,tol in zip(item,target,[0.,0.,5.01e-7,.00501,.00501,.000501],strict=True):
                assert abs(value-num)<=tol
    visits=defaultdict(list)
    for label,stage,name in [('full','lens_search','lens_visits.csv.gz'),
                             ('held','lens_forecast','lens_predictions.csv.gz')]:
        for r in rows(cats[stage]/name):
            if r['status']=='measured':
                k=r['test_id'] if label=='full' else r['test_id'].rsplit('.',1)[0]
                add(visits[label,k],r)
    single=[]
    for sid in src:
        views=lookup[sid]['physics']
        if len(views)==3:
            single.append((sid,views[0]))
            views=views[1:]
        for index,sign in enumerate(('1','-1')):
            q=signed[sid,sign]
            if not yes(q['available']):
                assert not views
                continue
            a=views[index]
            assert a['sign']==int(sign) and a['key']==q['test_id']
            assert a['model']==q['model'] and a['node']==q['node']
            if sign=='1':
                summary['measured']+=1
            for k in ['baseline','scaled','forecast','clock9']:
                assert a[k]==yes(q[k])
                if sign=='1' and k!='clock9':
                    summary[k]+=int(a[k])
            for k in ('period_days center_btjd duration_days impact expected measured positive ppm error '
                      'z drop1 held_measured held_positive held_ppm held_error held_z held_drop1 '
                      'gain_tail tail fixed_delta central_delta fixed_mass projected_z separated_z '
                      'forecast_group_tail image_period_days image_projected_z image_tail forecast_rank '
                      'forecast_members').split():
                compare(a,k,q,precision=9 if k.endswith(('_days','_btjd','tail')) else 5)
            for label in ('full','held'):
                same(a,label,visits[label,a['key']])
                summary['lens_'+label]+=len(a[label])
    opportunity=by_columns(archive(preview,'opportunity_review')/'opportunity_review.csv.gz','source_id sign')
    selected={k for k,x in lookup.items() if 'opportunity' in x}
    assert {(sid,s) for sid in selected for s in ('1','-1')}==opportunity.keys()
    assert len(selected)==stats['opportunity']
    assert len(selected-set(gaia))==stats['additional_epoch']
    assert stats['opp_nss']==sum(yes(opportunity[sid,'1']['no_nss_solution']) for sid in selected)
    for r in rows(archive(preview,'opportunity_epochs')/'opportunity_predictions.csv.gz'):
        sid=r['source_id']
        if sid in selected:
            entry=lookup[sid]
            assert entry['additional_epoch']==(sid not in gaia)
            field='added_gaia' if sid not in gaia else 'gaia_epoch'
            assert entry[field]==[int(r[k]) for k in ['al_epochs','valid_rv','clean_rv']]
    for label,stage,file in [('full','opportunity_native','opportunity_native_visits.csv.gz'),
                             ('held','opportunity_forecast','opportunity_held.csv.gz')]:
        for r in rows(archive(preview,stage)/file):
            if r['status']=='measured':
                k=r['test_id'] if label=='full' else r['test_id'].rsplit('.',1)[0]
                add(visits[label,k],r)
    for sid in selected:
        recorded=lookup[sid]['opportunity']
        assert lookup[sid]['additional_epoch']!=yes(opportunity[sid,'1']['prior_epoch_search'])
        for j,sign in enumerate(('1','-1')):
            r=opportunity[sid,sign]
            if not yes(r['available']):
                assert not recorded
                continue
            assert len(recorded)==2
            item=recorded[j]
            assert item['sign']==int(sign) and item['key']==r['test_id'] and item['opportunity']
            assert item['node']==r['node'] and item['model']==r['model']
            assert item['number']==int(r['visits'])
            if sign=='1':
                summary['opportunity_measured']+=1
            for k in ('baseline','scaled','forecast','clock9','double_clean'):
                assert item[k]==yes(r[k])
                if sign=='1' and k!='clock9':
                    summary[k if k=='double_clean' else 'opportunity_'+k]+=int(item[k])
            for k in ('period_days center_btjd duration_days impact expected measured positive ppm error '
                      'z drop1 held_measured held_positive held_ppm held_error held_z held_drop1 '
                      'gain_tail tail fixed_delta central_delta fixed_mass projected_z separated_z '
                      'forecast_group_tail forecast_rank forecast_members binned_matching rank_family_tail '
                      'binned_tail fixed_snr').split():
                compare(item,k,r,precision=9 if k.endswith(('_days','_btjd','tail')) else 5)
            for label in ('full','held'):
                same(item,label,visits[label,item['key']])
                summary['opportunity_'+label]+=len(item[label])
    # Check both study subsets by their joins to the clock and star tables.
    wd=by_columns(archive(preview,'wd_review')/'wd_review.csv.gz','source_id sign')
    pool={sid for sid,d in lookup.items() if 'wd' in d}
    assert {(sid,sign) for sid in pool for sign in ('1','-1')}==wd.keys()
    assert len(pool)==stats['wd']
    combined=set(gaia)|selected
    for r in rows(archive(preview,'wd_epochs')/'wd_predictions.csv.gz'):
        sid=r['source_id']
        if sid in pool:
            assert lookup[sid]['wd_gaia']==[int(r[f]) for f in ['al_epochs','valid_rv','clean_rv']]
            combined.add(sid)
    assert len(combined)==stats['epoch_union']
    wd_visits=defaultdict(list)
    for k,stage,filename in [('full','wd_native','wd_native_visits.csv.gz'),('held','wd_forecast','wd_held.csv.gz')]:
        for r in rows(archive(preview,stage)/filename):
            if r['status']=='measured':
                stem=r['test_id']
                add(wd_visits[k,stem if k=='full' else stem.rsplit('.',1)[0]],r)
    for sid in pool:
        items=lookup[sid]['wd']
        for j,sign in enumerate(('1','-1')):
            r=wd[sid,sign]
            if not yes(r['available']):
                assert not items
                continue
            item=items[j]
            assert item['sign']==int(sign) and item['key']==r['test_id'] and item['wd']
            assert item['node']==r['node'] and item['model']==r['model']
            assert item['number']==int(r['visits'])
            if sign=='1':
                summary['wd_measured']+=1
            for k in ('baseline','scaled','forecast','clock9','double_clean'):
                assert item[k]==yes(r[k])
                if sign=='1' and k!='clock9':
                    summary['wd_double' if k=='double_clean' else 'wd_'+k]+=int(item[k])
            for k in ('period_days center_btjd duration_days impact expected measured positive ppm error '
                      'z drop1 held_measured held_positive held_ppm held_error held_z held_drop1 '
                      'gain_tail tail fixed_delta central_delta fixed_mass projected_z separated_z '
                      'forecast_group_tail forecast_rank forecast_members sampled_matching free_matching '
                      'sampled_z free_z').split():
                compare(item,k,r,precision=9 if k.endswith(('_days','_btjd','tail')) else 5)
            for k in ('full','held'):
                same(item,k,wd_visits[k,item['key']])
                summary['wd_'+k]+=len(item[k])
    grid=table(CAT/'dense_grid.csv.gz')
    old=table(CAT/'draw_sources.csv.gz')
    assert {sid for sid,x in lookup.items() if 'draws' in x}==grid.keys()
    assert grid.keys()>=old.keys()
    for sid,r in grid.items():
        h=old.get(sid,{})
        assert lookup[sid]['draws']==[int(h.get('covered_models',0)),int(h.get('repeat_models',0)),
                                     int(r['selected']),int(r['repeat_selected'])]
        if not r['control_tic']:
            summary['grid']+=1
            summary['repeat_grid']+=int(r['repeat_selected'])>0
    extra=table(archive(preview,'extra_light')/'extra_light_targets.csv.gz')
    assert {sid for sid,x in lookup.items() if 'extra_light' in x}==extra.keys()-sources.keys()
    for sid in extra.keys()-sources.keys():
        summary['phot_extra']+=1
        assert lookup[sid]['extra_light']==[int(extra[sid][k]) for k in ('g_use','bp_use','rp_use')]
    windows=defaultdict(list)
    cal=archive(preview,'pulse_calendar')
    for q in rows(cal/'pulse_calendar_windows.csv'):
        if yes(q['planned_detector']):
            windows[q['clock']].append([int(q['sector']),q['jst_geocenter'],yes(q['interior'])])
    ephem={}
    for q in rows(cal/'pulse_calendar_links.csv'):
        k=q['origin'],q['test_id']
        ephem[k]=windows[q['clock']]
        if k[0]!='pulse_review':
            matches=[x['windows'] for x in lookup[q['source_id']][k[0].split('_')[0]] if x['key']==k[1]]
            assert matches==[ephem[k]]
    data=table(archive(preview,'pulse_review')/'pulse_review.csv.gz','test_id')
    assert len(data)==stats['sampled_tests']==1059
    shown=defaultdict(list)
    for stage,filename in [('pulse_profiles','pulse_visits.csv.gz'),('wd_profiles','wd_clock_visits.csv.gz')]:
        for r in rows(archive(preview,stage)/filename):
            if r['status']=='measured' and yes(r['used']):
                add(shown[r['test_id'],r['mode']],r)
    for sid,group in lookup.items():
        if 'sampled' not in group:
            continue
        summary['sampled']+=1
        positive=[]
        for item in group['sampled']:
            key=item['key']
            q=data.pop(key)
            assert q['source_id']==sid
            assert item['windows']==ephem.get(('pulse_review',key))
            expect=[]
            for rule in ('repeat','free','all'):
                if q[rule+'_tail']:
                    prob=[round(float(q[rule+'_'+f]),9) if q[rule+'_'+f] else None for f in ('tail','family_tail')]
                    expect.append([rule,bool(q[rule+'_reason']),*prob])
            assert item['rules']==expect
            for k,v in item.items():
                if k in ['rules','windows','key','projection','deblended']:
                    continue
                if isinstance(v,str):
                    assert v==q[k]
                elif isinstance(v,bool):
                    assert v==yes(q[k])
                else:
                    compare(item,k,q,precision=9 if k.endswith(('_days','_btjd')) else 5)
            if not q['control_tic'] and q['sign']=='1' and yes(q['primary']):
                positive.append(item)
            for mode in ('projection','deblended'):
                target=shown.pop((key,mode),[])
                assert len(target)==int(q[mode+'_measured'] or '0')
                same({'full':item[mode],'measured':len(target)},'full',target)
                summary['sampled_'+mode]+=len(target)
        if positive:
            summary['sample_positive']+=1
            summary['sample_scaled']+=any(r['scaled'] for r in positive)
            summary['sample_field']+=any(r['windows'] for r in positive)
    assert not data and not shown and summary['sample_positive']==23
    assert all(stats[k]==v for k,v in summary.items())
    assert len(single)==1
    sid,a=single[0]
    assert sid=='1419782601691058304' and a['model']=='finite' and a['key']=='valid.dense.chord'
    folder=cats['lead_dynamics']
    fixed=table(folder/'lead_orbits.csv','model_id')[a['key']]
    held=by_columns(folder/'lead_orbit_held.csv','velocity prescription')['valid','chord']
    for label,r in [('',fixed),('held_',held)]:
        for field in ('measured','positive','ppm','error','z','drop1'):
            compare(a,label+field,r,'drop' if field=='drop1' else field)
    for k,f in [('duration_days','width'),('impact','b'),('period_days','period_days'),
                ('center_btjd','center_btjd'),('expected','expected'),('fixed_delta','delta'),
                ('fixed_mass','companion_mass')]:
        compare(a,k,fixed,f,9 if k.endswith(('_days','_btjd')) else 4)
    for label in ('full','held'):
        actual=[]
        for r in rows(folder/'lead_orbit_visits.csv'):
            key=r['model_id']
            if (key==a['key'] if label=='full' else key.startswith('valid.omit_') and key.endswith('.chord')):
                assert r['status']=='measured'
                add(actual,r,'btjd')
        same(a,label,actual)
        assert len(actual)==12
    return dict(physical=len(src),opportunity=len(selected),spectra=len(spectra),gaia=len(sources),**summary)


def offline(preview=False):
    folder=archive(preview,'dashboard')
    content=(folder/'index.html').read_text()
    start='<script id="payload" type="application/json">'
    assert content.count(start)==1
    data=json.loads(content.split(start)[1].split('</script>')[0])
    assert data['preview']==preview
    labels=data['fields']
    stats=data['stats']
    assert len(labels)==len(set(labels))
    lookup=data['detail']
    stars=set()
    tic=set()
    summary=Counter()
    for q,line in zip(rows(CAT/'census.csv.gz'),data['rows'],strict=True):
        r=dict(zip(labels,line,strict=True))
        sid=r['source_id']
        assert sid==q['source_id']==str(int(sid)) and sid not in stars
        assert r['tic_id']==q['tic_id'] and q['sample']==r['sample']
        stars.add(sid)
        if q['tic_id']:
            assert q['tic_id'] not in tic
            tic.add(q['tic_id'])
        for f,v in r.items():
            if f=='tic_match':
                assert v==(0 if not q['tic_id'] else 1 if q['tic_match']=='same Gaia ID' else 2)
            elif q[f] in ('True','False') and isinstance(v,int):
                assert v==int(yes(q[f]))
            elif v is None:
                assert not q[f]
            elif isinstance(v,(int,float)):
                tol=.000501 if f=='g_mag' else .000051 if 'inclination' in f else .00000051
                assert abs(float(q[f])-v)<tol,(f,q[f],v)
            else:
                assert q[f]==v
        summary['photometry']+=int(q['total_sectors'])>0
        summary['no_nss']+=yes(q['no_nss_solution'])
        summary['total']+=1
        summary['new']+=yes(q['new_source'])
        summary['sectors']+=int(q['total_sectors'])
    assert set(lookup)<=stars and len(stars)==74620
    assert all(stats[k]==v for k,v in summary.items())
    tracked=defaultdict(list)
    for q in rows(archive(preview,'track_review')/'track_review.csv.gz'):
        tracked[q['source_id']].append(q)
    assert set(tracked)=={sid for sid,d in lookup.items() if 'tracks' in d}
    assert len(tracked)==stats['tracks']
    assert sum(map(len,tracked.values()))==stats['track_windows']
    for k in ('directed','attenuated','persists'):
        assert sum(any(yes(q[k]) for q in g) for g in tracked.values())==stats['track_'+k]
    for sid,v in tracked.items():
        source=sorted(v,key=lambda t:(round(float(t['center_btjd']),6),t['sample_test'],t['event_id']))
        for q,x in zip(source,lookup[sid]['tracks'],strict=True):
            for k,col in [('stage','sample_test'),('event','event_id'),('group','group'),('obj','moving_name'),
                          ('number','number'),('sector','sector')]:
                assert str(x[k])==q[col]
            for flag in ('near','imaged','directed','attenuated','persists'):
                assert x[flag]==yes(q[flag])
            for key in ('center_btjd','duration_days','moving_snr','direction_snr','raw_snr',
                        'variable_snr','derivative_snr','control_offset_days'):
                if q[key]:
                    assert abs(x[key]-float(q[key]))<=.00000051
                else:
                    assert x[key] is None
    hl=table(folder/'highlights.csv')
    for sid,x in lookup.items():
        assert ('focus' in x)==(sid in hl)
        if sid in hl:
            assert hl[sid]['note_ja']==x['focus']['note'] and hl[sid]['label']==x['focus']['label']
            assert hl[sid]['files'].split()==x['focus']['files']
            if not preview:
                assert all((CAT/name.partition('#')[0]).is_file() for name in x['focus']['files'])
    parent=CAT
    used=by_columns(parent/'follow_review.csv.gz','stage test_id')
    visits={}
    for stage in ['direct','lia','stack']:
        loc=CAT
        for v in rows(loc/(stage+'_red_visits.csv.gz')):
            if yes(v['selected']):
                key=stage,v['test_id'],int(v['cycle'])
                assert key not in visits
                visits[key]=v
    trials=events=0
    for sid,x in lookup.items():
        for trial in x.get('tests',[]):
            k=trial['stage'],trial['test_id']
            q=used.pop(k)
            assert q['source_id']==sid
            for field in ['joint3','repeat2','sides2','clock9','comparable']:
                assert trial[field]==yes(q[field])
            for field in ['period_days','center_btjd','duration_days','snr','amplitude','uncertainty',
                          'mask_pc4_snr','drop1','mask_pc4_other','fixed_delta','central_delta']:
                val=trial[field]
                if q[field]:
                    assert abs(val-float(q[field]))<.000051
                else:
                    assert val is None
            trials+=1
            assert len(trial['epochs'])==int(q['available'])
            for sector,n,t,a,e,z,m in trial['epochs']:
                v=visits.pop((*k,n))
                assert int(v['sector'])==sector and int(yes(v['masked']))==m
                assert abs(t-float(v['center_btjd']))<.00000051
                assert abs(z-float(v['snr']))<.00051
                assert abs(a-float(v['ppm']))<.0051 and abs(e-float(v['error_ppm']))<.0051
                events+=1
    assert not used and not visits and trials==stats['trials'] and events==stats['visits']
    return dict(**summary,trials=trials,visits=events,highlighted=len(hl),**source_details(preview,lookup,stats))
