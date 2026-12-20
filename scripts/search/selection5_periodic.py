"""Review periodic Selection 5 triggers. All primary and alternative search data stay read-only."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from scripts.common.pulse_search import fit_pulse, robust_sigma, PROCESSED
from scripts.search.selection3_review import clean, sha, write_table

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/selection5_search_20261219'
WORK = ROOT/'results/selection5_periodic_20261220'
CAT = ROOT/'catalogs/selection5'
REC = ROOT/'mceg/evidence/20261220'
CACHE = WORK/'arrays'
PLOTS = WORK/'sheets'
VISUAL = Path(__file__).with_name('selection5_periodic_visual.csv')


def get(path):
    return json.loads(path.read_text())


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def dump(path, data):
    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False)+'\n')


def queue():
    catalog = {r['event_id']:r for r in read(CAT/'periodic.csv')}
    triggers = [r for r in read(OUT/'screen/triggers.csv') if r['kind']=='periodic']
    coverage = [r for r in read(CAT/'coverage.csv') if int(r['periodic'])]
    assert len(triggers)==len(coverage)==len({t['source_id'] for t in triggers})==684
    assert {r['source_id'] for r in triggers}=={r['source_id'] for r in coverage}
    assert not any(r['kind']=='periodic' for r in read(OUT/'late/triggers.csv'))
    assert len(catalog)==12 and catalog.keys() < {r['event_id'] for r in triggers}
    grid = {r['source_id']:r for r in read(OUT/'checks/period_grid.csv')}
    tasks = []
    for i,r in enumerate(sorted(triggers,key=lambda r:int(r['tic_id']))):
        prior = catalog.get(r['event_id'])
        assert prior or r['review_priority']=='standard'
        tasks.append((prior['disposition'] if prior else '', r, grid.get(r['source_id'])))
    # Alternate hypotheses can share a primary event ID and TESS exposures.
    alt = [r for r in read(OUT/'alternatives/triggers.csv') if r['kind']=='periodic']
    prev = {r['orbit_key']:r for r in read(CAT/'alternate_orbits.csv') if r['kind']=='periodic'}
    assert len(alt)==5 and len(prev)==2
    for r in sorted(alt,key=lambda r:(int(r['tic_id']),r['orbit_key'])):
        tasks.append((prev[r['orbit_key']]['disposition'] if r['orbit_key'] in prev else '', r, None))
    return tasks


def folded(phase, y, n):
    ix = np.minimum(n-1, np.floor(n*(phase+.5)).astype(int))
    ok = np.isfinite(y) & (ix>=0)
    ix,v = ix[ok],y[ok]
    counts = np.bincount(ix,minlength=n)
    bins = np.split(v[np.argsort(ix)],np.cumsum(counts)[:-1])
    return np.array([np.median(b) if len(b) else np.nan for b in bins]), counts


def summary(rows):
    if not rows:
        return dict(n=0, cycles=0, positive=0, sectors=0)
    a,e = np.array([[r['amplitude_ppm'],r['error_ppm']] for r in rows]).T
    w = e**-2
    avg = np.average(a,weights=w)
    err = w.sum()**-.5
    cyc = np.array([r['cycle'] for r in rows])
    sec = np.array([r['sector'] for r in rows])
    state = dict(n=len(rows),cycles=len(set(cyc)),sectors=len(set(sec)),
        positive=int((a>0).sum()),ppm=avg,err=err,snr=avg/err,peak_snr=max(a/e),
        chi2dof=sum(((a-avg)/e)**2)/(len(a)-1) if len(a)>1 else None,
        positive_fraction=np.mean(a>0),n3=int((a/e>=3).sum()))
    def score(use):
        if not use.any():
            return None
        return float(np.sum(w[use]*a[use])/np.sqrt(np.sum(w[use])))
    state['other_snr'] = score(cyc!=cyc[np.argmax(a/e)])
    if len(set(sec))>1:
        state['min_sector_snr'] = min(score(sec!=s) for s in set(sec))
    state['odd_snr'] = score(cyc%2==1)
    state['even_snr'] = score(cyc%2==0)
    return state


def orbit(sample, row, centers, raw):
    """One draw must cover all usable epochs, not only the discovery epoch."""
    with np.load(sample) as f:
        p,t0 = f['period'],f['t0']
        d = f['duration']
        central = f['duration_central'] if 'duration_central' in f else d
        valid = np.isfinite(p)&np.isfinite(t0)&(p>0)
        compact = valid & f['usable'].astype(bool)
        h = f['amplitude_point']*1.e6
        geom = valid & (f['impact']<1) & f['detached'].astype(bool) & np.isfinite(h) & (h>0)
    width = row['duration_days']
    def window(x):
        return .5*(max(.02,width)+np.maximum(.02,np.where(np.isfinite(x)&(x>0),x,width)))
    delta = np.zeros(len(p))
    for time in centers:
        delta = np.maximum(delta,abs((time-t0+p/2)%p-p/2))
    overlap = delta<window(d)
    a = dict(orbit_draws=int(valid.sum()),geometric_draws=int(geom.sum()),usable_draws=int(compact.sum()),
             point_q995_ppm=np.quantile(h[geom],.995) if geom.any() else None)
    if len(centers):
        a.update(timing_joint=sum(valid & (delta<window(central))),geometry_joint=sum(geom & overlap),
                 compact_joint=sum(compact & overlap))
        if raw['n']:
            shared = geom & overlap
            duration = (d>width/2.2) & (d<width/.4)
            high = 1.5*h>raw['ppm']-2*raw['err']
            a.update(duration_joint=int(sum(shared & duration)),height_joint=int(sum(shared & high)),
                     point_joint_scale=int(sum(shared & duration & high)))
    return a


def field(row, key):
    return {key+'_'+k:v for k,v in row.items()}


def diagnostics(task):
    prior,trigger,grid = task
    sid,tic,key = (trigger[k] for k in ['source_id','tic_id','event_id'])
    alt = trigger.get('orbit_key','')
    base = OUT/'alternatives'/alt.split('_')[-1] if alt else OUT
    processed = base/'processed' if alt else PROCESSED
    path = base/'screen/targets'/(sid+'.json')
    file = base/'targets'/(sid+'.json')
    t = get(file)
    scan = get(path)
    assert t['complete'] and scan['input_signature']==sha(file)
    if grid:
        path = OUT/'checks/grid'/(sid+'.json')
        scan = get(path)['review']
        assert np.isclose(scan['periodic']['period_days'],float(grid['refined_days']))
    e = scan['periodic']
    assert e['event_id']==key and e['tic_id']==tic and t['match']['source_id']==sid
    p,c,w = [e[k] for k in ('period_days','center_btjd','duration_days')]
    sample = ROOT/t['match']['orbit_sample_path']
    assert sha(sample)==t['match']['sample_sha256'] and t['match']['orbit_key']==(alt or sid)
    fits, = [g['fits'] for g in scan['repeated_local_fits'] if g['event_id']==key]
    primary = [r for r in fits if r['series']=='raw']
    residual = [r for r in fits if r['series']=='search']
    raw = summary(primary)
    assert raw['n']==e['raw_repeat_summary']['local_fits']
    if raw['n']:
        assert np.isclose(raw['snr'],e['raw_repeat_summary']['local_formal_snr'])
    times = np.unique([r['center_btjd'] for r in primary])
    geo = orbit(sample,e,times,raw)
    numbers = set(t['coverage']['footprint_sectors'])
    if len(numbers)!=t['requested_sectors']:
        numbers = {int(f.stem.split('_s')[-1]) for f in (base/'sectors').glob(sid+'_s*.json')}
    assert len(numbers)==t['requested_sectors']
    files = {str(x.relative_to(ROOT)):sha(x) for x in (sample,path,file)}
    parts,products,sapfits,windows = [],set(),[],[]
    for s in sorted(numbers):
        sector = base/'sectors'/f'{sid}_s{s:04}.json'
        info = get(sector)
        files[str(sector.relative_to(ROOT))]=sha(sector)
        if not info['complete']:
            continue
        m=info['sector']
        assert m['source_id']==sid and m['sector']==s
        f = processed/(m['label']+'.npz')
        files[str(f.relative_to(ROOT))]=sha(f)
        products.add(m['provenance'])
        with np.load(f) as z:
            time,flux,search = z['time'],z['flux'],z['search_flux']
            sap = z['sap'] if 'sap' in z else np.full(len(time),np.nan)
        phase = ((time-c)/p+.5)%1-.5
        parts.append(np.column_stack((phase,(flux-np.nanmedian(flux))*1e6,
                                       (search-np.nanmedian(search))*1e6,time,np.full(len(time),s))))
        for r in primary:
            if r['sector']!=s:
                continue
            local = dict(r)
            if np.isfinite(sap).sum()>=25 and m['flux_column']!='SAP_FLUX':
                sf=fit_pulse(time,sap,r['center_btjd'],w,bin_days=float(m['search_bin_days']))
                if sf:
                    cross=dict(cycle=r['cycle'],sector=s,amplitude_ppm=sf['amplitude_ppm'],error_ppm=sf['error_ppm'])
                    sapfits.append(cross)
                    local.update(sap_ppm=sf['amplitude_ppm'],sap_err=sf['error_ppm'])
            windows.append(local)
    assert len(parts)==t['searched_sectors'] and len(windows)==len(primary)
    phase,flux,search,time,sec = np.vstack(parts).T
    bins = 160
    med,n = folded(phase,flux,bins)
    resid,_ = folded(phase,search,bins)
    split = (time-np.min(time)) < .5*np.ptp(time)
    early,_ = folded(phase[split],flux[split],bins)
    late,_ = folded(phase[~split],flux[~split],bins)
    width = w/p
    center = abs(phase)<width/2
    x = phase/width
    use = abs(x)<2.5
    detail,k = folded(x[use]/5,flux[use],40)
    ss,_ = folded(x[use]/5,search[use],40)
    inside = abs(x)<.5
    outside = (abs(x)>.7)&(abs(x)<1.5)
    def contrast(v):
        if inside.any() and outside.any():
            return np.nanmedian(v[inside])-np.nanmedian(v[outside])
    epoch = np.rint((time-c)/p).astype(int)
    shape = [r['inside_residual_rms_over_noise'] for r in primary if r.get('inside_residual_rms_over_noise') is not None]
    result = dict(event_id=key,source_id=sid,tic_id=tic,orbit_key=alt or sid,alternate=bool(alt),
        previous=prior,solution=t['match']['solution_type'],channel=t['match']['channel'],hypothesis=e['hypothesis'],
        grid_refined=bool(grid),original_days=float(trigger['period_days']),period_days=p,gaia_days=e['gaia_period_days'],
        center_btjd=c, hours=w*24, width_phase=width,box_snr=e['formal_depth_snr'],box_ppm=e['amplitude_ppm'],
        expected_ppm=e['expected_amplitude_ppm'],expected_hours=e['expected_duration_days']*24,
        contact_fraction=e['all_orbit_contact_fraction'],compact_fraction=e['compact_contact_fraction'],
        repeat=e['repeat_priority'],timing_priority=e['rv_timing_priority'],scale=e['model_scale_priority'],
        sectors=len(parts),products='|'.join(sorted(products)),samples=len(time),cycles_sampled=len(set(epoch[center])),
        baseline_days=np.ptp(time),phase_bins=int(sum(n>0)),median_shape=np.median(shape) if shape else None,
        fold_span_ppm=np.nanpercentile(med,95)-np.nanpercentile(med,5),
        fold_low_ppm=np.nanmin(med),fold_high_ppm=np.nanmax(med),
        near_ppm=contrast(flux),residual_near_ppm=contrast(search),
        **field(raw,'raw'),**field(summary(residual),'removed'),**field(summary(sapfits),'sap'),**geo)
    name=result['orbit_key']
    np.savez_compressed(CACHE/(name+'.npz'),raw=med,residual=resid,count=n,early=early,late=late,
                        detail=detail,detail_count=k,detail_resid=ss)
    dump(CACHE/(name+'.json'),dict(metrics=result,windows=windows,inputs=files))
    return name


def measure(workers):
    CACHE.mkdir(exist_ok=True,parents=True)
    tasks = queue()
    with ProcessPoolExecutor(workers) as pool:
        names=[]
        for n,key in enumerate(pool.map(diagnostics,tasks),1):
            names.append(key)
            if n%50==0:
                print('Measured',n,flush=True)
    entries=[get(CACHE/(key+'.json'))['metrics'] for key in names]
    assert len(names)==len(set(names))
    write_table(WORK/'measurements.csv',entries)
    print('All',len(entries),Counter((r['alternate'],bool(r['previous'])) for r in entries))


def load_rows():
    rows = [get(CACHE/(r['orbit_key']+'.json'))['metrics'] for r in read(WORK/'measurements.csv')]
    return [r for r in rows if not r['previous'] and not r['alternate']],rows


def sheet(args):
    from matplotlib import use
    use('Agg')
    import matplotlib.pyplot as plt
    number,rows = args
    fig,axes=plt.subplots(7,8,figsize=(15.6,9.6))
    fig.subplots_adjust(left=.003,right=.999,bottom=.005,top=.976,wspace=.042,hspace=.28)
    for a in axes.flat:
        a.set(xticks=[],yticks=[])
        a.axis('off')
    for i,(a,r) in enumerate(zip(axes.flat,rows)):
        with np.load(CACHE/(r['orbit_key']+'.npz')) as z:
            y=z['raw']/1e3
            order=np.arange(len(y))
            a.axvspan(79.5-80*r['width_phase'],79.5+80*r['width_phase'],color='#ffedd9')
            a.axvline(79.5,color='#cf5925',lw=.75)
            a.axhline(0,color='#b3bcc9',lw=.5)
            a.plot(order,y,color='#13416a',lw=.9,ms=1.5,marker='.')
            a.set_xlim(-1,len(y))
            a.text(.01,1.01,f"{56*number+i+1}   {r['period_days']:.1f}d   {np.ptp(y[np.isfinite(y)]):.1f}ppt",
                   fontsize=9.8,color='#a93415' if r['repeat'] else '#153456',weight='bold',transform=a.transAxes)
    fig.savefig(PLOTS/f'sheet-{number+1:02d}.png',dpi=94)
    plt.close(fig)


def sheets(workers):
    PLOTS.mkdir(exist_ok=True)
    rows,_ = load_rows()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(sheet,[(i//56,rows[i:i+56]) for i in range(0,len(rows),56)]))


def focus(r):
    return r['repeat'] or ((r.get('raw_snr') or 0)>=3 and (r.get('point_joint_scale') or 0)>0) or (
        (r.get('raw_snr') or 0)>=4 and (r.get('raw_other_snr') or 0)>=3 and
        r['raw_ppm']<3*(r['point_q995_ppm'] or 0))


def rv_one(args):
    from scripts.fitting import fetch_candidate_epochs as fetch
    from scripts.search import selection4_epoch as epoch
    r,source = args
    sid=r['source_id']
    fetch.SID=sid
    folder=WORK/'followup'/sid
    folder.mkdir(exist_ok=True,parents=True)
    fetch.OUT=fetch.RAWOUT=folder
    epoch.OUT=WORK
    record = dict(source_id=sid,tic_id=r['tic_id'],event_id=r['event_id'])
    try:
        request=fetch.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')
        if not request['complete']:
            raise ValueError(request.get('error'))
        scan=get(OUT/'screen/targets'/(sid+'.json'))
        assert not r['grid_refined']
        e=scan['periodic']
        assert e['event_id']==r['event_id'] and e['period_days']==r['period_days']
        fits=[f for f in scan['repeated_local_fits'] if f['event_id']==r['event_id']]
        dump(WORK/'screen/targets'/(sid+'.json'),dict(periodic=e,repeated_local_fits=fits))
        epoch.test(source,dict(e,kind='periodic'))
        p=folder/'rv_phase_check.json'
        check=get(p)['results']['valid']
        record.update(rv_n=check['n'],rv_free_chi2=check['free']['chi2'],
                      rv_conjunction_chi2=check['foreground']['chi2'],
                      rv_delta=check['foreground']['chi2']-check['free']['chi2'],
                      rv_max_offset_d=check['free']['max_abs_offset_days'],
                      rv_converged=check['all_converged'],rv_sha256=sha(folder/'epoch_rv.csv'),
                      rv_check_sha256=sha(p))
    except Exception as exc:
        record['rv_error']=repr(exc)
    return record


def velocity(workers):
    rows,_=load_rows()
    targets={r['source_id']:r for r in rows if focus(r) and 'SB1' in r['solution']}
    solutions={}
    for name in get(OUT/'queries.json'):
        if name.startswith('supp_count'):
            continue
        for row in read(OUT/'archive'/(name+'.csv')):
            sid=row['source_id']
            if sid not in targets:
                continue
            if name.startswith('pair'):
                candidate=row
            elif row['solution_type'] in ('SB1','AstroSpectroSB1'):
                candidate=dict(source_id=sid,ref_epoch=row['ref_epoch'],**{'sb1_'+k:v for k,v in row.items()})
            else:
                continue
            gap=abs(float(candidate['sb1_period'])-targets[sid]['gaia_days'])
            if sid not in solutions or gap<solutions[sid][0]:
                solutions[sid]=(gap,candidate)
    assert targets.keys()==solutions.keys(),targets.keys()-solutions.keys()
    assert all(gap<.001*targets[sid]['gaia_days'] for sid,(gap,_) in solutions.items())
    (WORK/'screen/targets').mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(workers) as pool:
        out=list(pool.map(rv_one,[(r,solutions[sid][1]) for sid,r in targets.items()]))
    write_table(WORK/'velocity.csv',out)
    print('RV checks',len(out),Counter(r.get('rv_error','ok') for r in out))


def sidebands(data,p,center,width):
    """Independent cycle statistic with local flanks, checked on a uniform phase grid."""
    offsets=np.arange(64)/64
    numbers,profiles=[],[]
    for t,f,sector,cadence in data:
        first=int(np.floor((t[0]-center)/p))
        last=int(np.ceil((t[-1]-center)/p))
        cyc=np.arange(first,last+1)
        trials=center+p*(cyc[:,None]+offsets)
        # Use matched widths with a gap to the central pulse on either side.
        edges=trials[...,None]+width*np.array([-1.65,-.65,-.5,.5,.65,1.65])
        ix=np.searchsorted(t,edges)
        counts=ix[...,1::2]-ix[...,::2]
        integrated=np.r_[0.,np.cumsum(f-np.median(f))]
        totals=integrated[ix[...,1::2]]-integrated[ix[...,::2]]
        means=totals/np.maximum(counts,1)
        ok=counts.min(axis=-1)>=max(2,.55*width/cadence)
        heights=means[...,1]-.5*(means[...,0]+means[...,2])
        heights[~ok]=np.nan
        profiles.extend(heights)
        numbers.extend(cyc)
    # Collapse any duplicate sectors at a fixed cycle before the median.
    x=np.array(profiles)*1e6
    if len(set(numbers))<len(numbers):
        times,keep=np.unique(numbers,return_inverse=True)
        combined=np.full((len(times),64),np.nan)
        for i in range(len(times)):
            y=x[keep==i]
            num=np.isfinite(y).sum(axis=0)
            use=num>0
            combined[i,use]=np.nansum(y[:,use],axis=0)/num[use]
        x=combined
    valid=np.isfinite(x).sum(axis=0)
    score=np.full(64,np.nan)
    use=valid>0
    if use.any():
        score[use]=np.nanmedian(x[:,use],axis=0)
    m=valid[0]
    stats=dict(n=int(m),positive=int((x[:,0]>0).sum()),median_ppm=score[0])
    # Exclude overlapping controls and offsets supported by much less data.
    controls=(np.minimum(offsets,1-offsets)*p>2.15*width)&(valid>=max(3,.6*m))
    if m>=3 and controls.sum()>=8:
        stats['controls']=int(controls.sum())
        stats['ge']=int((score[controls]>=score[0]).sum())
        scale=robust_sigma(score[controls])
        if scale>0:
            stats['relative']=(score[0]-np.median(score[controls]))/scale
    return stats,score


def sensitivity(r):
    doc=get(CACHE/(r['orbit_key']+'.json'))
    data=[]
    period,mid,width=r['period_days'],r['center_btjd'],r['expected_hours']/24
    windows=[]
    for file,h in doc['inputs'].items():
        if '/sectors/' not in file or not file.endswith('.json'):
            continue
        obj=get(ROOT/file)
        if not obj['complete']:
            continue
        s=obj['sector']
        base=OUT/'alternatives'/r['orbit_key'].split('_')[-1]/'processed' if r['alternate'] else PROCESSED
        f=base/(s['label']+'.npz')
        assert sha(f)==doc['inputs'][str(f.relative_to(ROOT))]
        with np.load(f) as z:
            idx=np.isfinite(z['time'])&np.isfinite(z['flux'])
            t,y=z['time'][idx],z['flux'][idx]
        cadence=float(s['search_bin_days'])
        assert (np.diff(t)>=0).all()
        data.append((t,y,s['sector'],cadence))
        lo,hi=int(np.ceil((t.min()-mid)/period)),int(np.floor((t.max()-mid)/period))
        for j in range(lo,hi+1):
            fit=fit_pulse(t,y,mid+period*j,width,bin_days=cadence)
            if fit:
                windows.append(dict(cycle=j,sector=s['sector'],center_btjd=fit['center_btjd'],
                                    amplitude_ppm=fit['amplitude_ppm'],error_ppm=fit['error_ppm']))
    assert len(data)==r['sectors']
    alt=summary(windows)
    times=np.unique([x['center_btjd'] for x in windows])
    source=next(ROOT/k for k in doc['inputs'] if k.endswith('/'+r['orbit_key']+'.npz'))
    alt_joint=orbit(source,dict(duration_days=width),times,alt)
    b0,profile=sidebands(data,period,mid,r['hours']/24)
    b1,profile1=sidebands(data,period,mid,width)
    extra=dict(orbit_key=r['orbit_key'],**field(alt,'expected_fit'),
               **field(alt_joint,'expected_fit'),**field(b0,'flank'),**field(b1,'expected_flank'))
    dump(CACHE/(r['orbit_key']+'-test.json'),dict(metrics=extra,profile=profile.tolist(),
         expected_profile=profile1.tolist(),windows=windows))
    return extra


def robustness(workers):
    _,rows=load_rows()
    with ProcessPoolExecutor(workers) as pool:
        checks=list(pool.map(sensitivity,rows))
    write_table(WORK/'tests.csv',checks)
    print('Duration and local reference checks',len(checks))


def velocity_extra():
    """Add the expected-duration match and two targets with only astrometric orbits."""
    from scripts.fitting import fetch_candidate_epochs as fetch
    from scripts.search.selection4_epoch import rv, TCB_RATE
    from astropy.time import Time
    rows,_=load_rows()
    todo=[r for r in rows if r['tic_id'] in ('352777614','350654946','417382135')]
    assert len(todo)==3
    records=[]
    for r in todo:
        sid=r['source_id']
        matches=[item for name in get(OUT/'queries.json') if not name.startswith(('pair','supp_count'))
                 for item in read(OUT/'archive'/(name+'.csv'))
                 if item['source_id']==sid and item['solution_type']==r['solution']]
        star=min(matches,key=lambda m:abs(float(m['period'])-r['gaia_days']))
        if r['solution']=='SB1':
            src=dict(source_id=sid,ref_epoch=star['ref_epoch'],**{'sb1_'+k:v for k,v in star.items()})
            records.append(rv_one((r,src)))
            continue
        fetch.SID=sid
        dest=WORK/'followup'/sid
        dest.mkdir(exist_ok=True,parents=True)
        fetch.OUT=fetch.RAWOUT=dest
        m=fetch.fetch('epoch_rv','EPOCH_PARAMETERS_RVS_SINGLE','CSV')
        record={k:r[k] for k in ('source_id','tic_id','event_id')}
        records.append(record)
        if not m.get('complete'):
            record.update(rv_error=m.get('error','No velocities'))
            continue
        data=read(dest/'epoch_rv.csv')
        assert all(x['source_id']==sid for x in data)
        keys=['obs_time_rv','radial_velocity','radial_velocity_error']
        valid=[[float(x[k]) for k in keys] for x in data if x['rv_validity_flag'].lower()=='true'
               and int(x['rv_invalid_reason'])==0 and all(x[k] and np.isfinite(float(x[k])) for k in keys)
               and float(x['radial_velocity_error'])>0]
        if len(valid)<9:
            record.update(rv_error='Too few valid velocities',rv_n=len(valid))
            continue
        t,y,err=np.array(valid).T
        t=Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000
        p,e,om,ref,tp=[float(star[k]) for k in
                       ('period','eccentricity','arg_periastron','ref_epoch','t_periastron')]
        p*=TCB_RATE
        tp=Time(2451545.+(ref-2000)*365.25+tp,format='jd',scale='tcb').tdb.jd-2457000
        om=np.radians(om)
        f=rv([p,1.,e,om,tp,0.],t)
        X=np.column_stack([f,np.ones_like(t)])
        cov=np.linalg.inv((X.T/err**2)@X)
        pars=cov@((X.T/err**2)@y)
        # The sign of the fitted velocity amplitude selects the node branch.
        from scripts.search.selection4_epoch import fore
        front=tp+fore(p,e,om+(np.pi if pars[0]<0 else 0.))
        centers=np.array([x['center_btjd'] for x in get(CACHE/(sid+'.json'))['windows']])
        delta=abs((centers-front+p/2)%p-p/2)
        record.update(rv_n=len(y),rv_signed_k=pars[0],rv_k_err=np.sqrt(cov[0,0]),
                      rv_fixed_chi2=np.sum(((X@pars-y)/err)**2),
                      rv_fixed_min_d=min(delta),rv_fixed_max_d=max(delta),
                      rv_sha256=sha(dest/'epoch_rv.csv'))
    write_table(WORK/'extra_rv.csv',records)
    print(records)


DEST = CAT/'periodic_review'
MORPH = dict(M='Broad or irregular modulation', O='Several oscillations per fold',
             D='Prominent localized dip', E='Multiple eclipse-like minima',
             P='Possible excess near phase zero', U='No clear morphology',
             X='Sparse sampling or isolated excursions')
ALT_TAGS = {'3227540933648285440_alt1':'P','3798169910636154368_alt1':'X','3798169910636154368_alt2':'X'}
LABELS = dict(coverage='Fewer than three measurable cycles',
              weak='Combined S/N below four',
              dominant='S/N below three after removing the strongest cycle',
              timing='No shared timing or transit match',
              geometry='No shared transit match despite timing overlap',
              scale='Incompatible width or amplitude on shared transits',
              compatible='Passes the exploratory screen')


def assess(r, predicted=False):
    """Give the first limitation at one width. This cannot assign an SLC."""
    a,b=('expected_fit_','expected_fit_') if predicted else ('raw_','')
    if r[a+'cycles']<3:
        return 'coverage'
    if r[a+'snr']<4:
        return 'weak'
    if r[a+'other_snr']<3:
        return 'dominant'
    if not r[b+'geometry_joint']:
        return 'geometry' if r[b+'timing_joint'] else 'timing'
    return 'compatible' if r[b+'point_joint_scale'] else 'scale'


def collect():
    new,raw=load_rows()
    visual=read(VISUAL)
    assert len(new)==len(visual)==672
    for i,(r,v) in enumerate(zip(new,visual),1):
        assert (v['index'],v['event_id'])==(str(i),r['event_id']) and v['visual'] in MORPH
        r.update(visual=v['visual'])
    old=[r for r in raw if r['previous'] and not r['alternate']]
    alts=[r for r in raw if r['alternate']]
    assert {r['orbit_key'] for r in alts if not r['previous']}==ALT_TAGS.keys()
    old_by_key={r['source_id']:r for r in read(CAT/'periodic.csv')}
    old_by_key.update({r['orbit_key']:r for r in read(CAT/'alternate_orbits.csv') if r['kind']=='periodic'})
    rows=[]
    tasks={t.get('orbit_key') or t['source_id']:(prior,t) for prior,t,_ in queue()}
    assert len(tasks)==len(raw)==len({r['orbit_key'] for r in raw})
    for i,r in enumerate(new+old+alts,1):
        key=r['orbit_key']
        prior,t=tasks[key]
        assert (prior,t['event_id'],t['tic_id'])==(r['previous'],r['event_id'],r['tic_id'])
        check=get(CACHE/(key+'-test.json'))['metrics']
        assert check['orbit_key']==key
        r.update(check)
        if r['alternate'] and not prior:
            r['visual']=ALT_TAGS[key]
        first,second=assess(r),assess(r,True)
        if prior:
            assert prior==old_by_key[key]['disposition']
            disp=prior
            evidence=old_by_key[key]['evidence']
        else:
            disp='inspect' if 'compatible' in (first,second) else 'no_promotion'
            evidence=MORPH[r['visual']]+'. '+LABELS[first]+'.'
            if first!=second:
                evidence+=' Predicted width gives '+LABELS[second].lower()+'.'
        row=dict(review_id=f'P5-{i:04d}',tic_id=r['tic_id'],source_id=r['source_id'],
                 event_id=r['event_id'],orbit_key=key,alternate=r['alternate'],
                 previous=prior,disposition=disp,screen=first,predicted_screen=second,
                 visual=r.get('visual',''),evidence=evidence)
        row.update(r)
        rows.append(row)
    return rows


def render_page(pdf,rows,page,pages):
    from matplotlib import pyplot as plt
    navy,teal,rust,gray='#153b5e','#098371','#b1491f','#52687a'
    fig=plt.figure(figsize=(12.6,14.5))
    ax=fig.add_axes([.035,.035,.93,.93])
    ax.set(xlim=(0,1),ylim=(-1.05,21.65))
    ax.axis('off')
    def label(x,y,s,z=9,c=navy,bold=False,**kw):
        ax.text(x,y,s,fontsize=z,va='center',color=c,weight='bold' if bold else 'normal',**kw)
    label(.002,21.27,'Selection 5   /   Periodic signals',17,bold=True)
    label(.998,21.27,f'Gaia DR4 + TESS      {page:02d} / {pages:02d}',11,gray,ha='right')
    label(.002,20.79,'Blue shows prepared photometry. Green shows residuals after the orbital harmonics were removed. The orange band marks the search window.',9.7)
    label(.002,20.48,'Each pair of curves shares a vertical scale. Cycle bars show formal S/N in time order. Orange marks the cycle omitted for the second S/N.',9.7)
    for x,s in [(0,'TIC   /   Review ID'),(.136,'Period (d)'),(.23,'Phase   −0.5 to +0.5'),(.485,'Zoom   ±2.5 widths'),(.681,'Cycles'),(.81,'S/N'),(.902,'Assessment')]:
        label(x,20.05,s,9,teal,True)
    ax.axhline(19.83,color=teal,lw=1.1)
    for j,r in enumerate(rows):
        y=19.33-j
        if not j%2:
            ax.axhspan(y-.495,y+.495,color='#f3f7fa',lw=0)
        name=r['orbit_key']
        label(.002,y+.13,r['tic_id'],10,bold=True)
        label(.002,y-.18,r['review_id']+('  alt' if r['alternate'] else ''),8.7,gray)
        label(.136,y+.13,f"{r['period_days']:.5f}",9.2)
        label(.136,y-.18,f"{r['hours']:.2f} h",8.6,gray)
        with np.load(CACHE/(name+'.npz')) as z:
            for left,right,k,o,band in [(.23,.463,'raw','residual',r['width_phase']),(.485,.66,'detail','detail_resid',.2)]:
                mid=(left+right)/2
                half=(right-left)*band/2
                ax.fill_between([mid-half,mid+half],y-.398,y+.398,color='#ffe2c8',lw=0)
                ax.plot([left,right],[y,y],color='#a6b4bb',lw=.44)
                data=np.array([z[k],z[o]])
                scale=np.max(np.abs(data),initial=.001,where=np.isfinite(data))
                x=left+(np.arange(data.shape[1])+.5)*(right-left)/data.shape[1]
                for h,c in zip(data,(navy,teal)):
                    ax.plot(x,y+.40*h/scale,color=c,lw=.66,marker='.',ms=1.15)
        w=sorted(get(CACHE/(name+'.json'))['windows'],key=lambda v:v['center_btjd'])
        if w:
            sig=np.array([a['amplitude_ppm']/a['error_ppm'] for a in w])
            high=w[np.argmax(sig)]['cycle']
            x=.681+.107*(np.arange(len(w))+.5)/len(w)
            ax.plot([.681,.788],[y,y],color=gray,lw=.4)
            ax.vlines(x,y,y+.39*sig/max(3,np.max(abs(sig))),linewidth=min(2,64/len(w)),
                      colors=[rust if a['cycle']==high else navy for a in w])
        else:
            label(.681,y,'No fits',8.8,gray)
        for dy,k in [(.13,'raw_snr'),(-.18,'raw_other_snr')]:
            score=r.get(k)
            label(.81,y+dy,'—' if score is None else f'{score:.2f}',9,navy if dy>0 else rust)
        label(.902,y+.13,r['previous'] or r['screen'],8.9,teal if r['previous'] else navy,True)
        label(.902,y-.18,f"{r['raw_cycles']} cyc   "+r['visual'],8.5,gray)
    ax.axhline(-.22,color=teal,lw=.9)
    label(.002,-.49,'Assessments show the first limitation at the search width or an earlier decision in green. Alternate orbits reuse data. The ledger gives both widths.',9.3)
    label(.002,-.80,'M  broad modulation     O  oscillations     D  dip     E  several minima     P  possible excess     X  sparse or extreme points     U  unclear',9.3,gray)
    pdf.savefig(fig)
    plt.close(fig)


def atlas():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_pdf import PdfPages
    rows=collect()
    DEST.mkdir(exist_ok=True,parents=True)
    with PdfPages(DEST/'atlas.pdf',metadata=dict(Title='Selection 5 | Periodic review',CreationDate=None)) as pdf:
        for j in range(0,len(rows),20):
            render_page(pdf,rows[j:j+20],j//20+1,(len(rows)+19)//20)
    print('Atlas',len(rows))


def rv_comparison(folder):
    """Restart free and constrained fits from the local minima for the valid epochs."""
    from astropy.time import Time
    from scipy.optimize import least_squares
    from scripts.search.selection4_epoch import rv,fore
    s=get(folder/'rv_phase_check.json')
    base=s['results']['valid']
    keys=('obs_time_rv','radial_velocity','radial_velocity_error')
    data=read(folder/'epoch_rv.csv')
    t,y,err=np.array([[float(x[k]) for k in keys] for x in data
        if x['rv_validity_flag'].lower()=='true' and int(x['rv_invalid_reason'])==0
        and all(x[k] and np.isfinite(float(x[k])) for k in keys) and float(x[keys[-1]])>0]).T
    assert len(t)==base['n']
    t=Time(2455197.5,t,format='jd',scale='tcb').tdb.jd-2457000
    p=s['phot_period_days']
    half=s['pulse_days']/2
    epoch=np.array(s['centers'])
    start,end=min(epoch),max(epoch)
    span=max(1,round((end-start)/p))
    assert len(set(epoch))>=2
    guesses=[np.array(base[k]['theta']) for k in ('foreground','fixed_period','free','catalog')]

    def residual(u):
        return (rv(u,t)-y)/err

    def locked(x):
        k,e,o,g,a,b=x
        period=p+(b-a)/span
        peri=start+a-fore(period,e,o)
        return np.array([period,k,e,o,peri,g])

    def init(u):
        q,k,e,o,tp,g=u
        a,b=(np.array([start,end])-tp-fore(q,e,o)+q/2)%q-q/2
        return [k,e,o,g,*np.clip([-a,-b],-half,half)]

    def best(runs):
        keep=[res for res in runs if res.success]
        assert keep
        return min(keep,key=lambda v:v.cost)

    opts=dict(x_scale='jac',max_nfev=5000)
    b=best(least_squares(lambda x:residual(locked(x)),init(u),**opts,
        bounds=([.001,1e-6,-np.inf,-np.inf,-half,-half],[300,.97,np.inf,np.inf,half,half]))
        for u in guesses)
    lock=locked(b.x)
    guesses.append(lock)
    dp=max(.01*p,max(abs(u[0]-p) for u in guesses)+.0001)
    a=best(least_squares(residual,u,**opts,bounds=([p-dp,.001,1e-6,-np.inf,-np.inf,-np.inf],
        [p+dp,300,.97,np.inf,np.inf,np.inf])) for u in guesses)
    delta=2*(b.cost-a.cost)
    assert delta>=-.002
    result=dict(rv_free_chi2=2*a.cost,rv_conjunction_chi2=2*b.cost,rv_delta=delta,
                rv_max_offset_d=max(abs((epoch-a.x[4]-fore(*a.x[[0,2,3]])+a.x[0]/2)%a.x[0]-a.x[0]/2)),
                rv_converged=True,rv_valid_initial=base['all_converged'])
    data=dict(result=result,free=a.x.tolist(),locked=lock.tolist(),period_limit_days=dp,
              free_calls=a.nfev,locked_calls=b.nfev)
    dump(folder/'rv_restart.json',data)
    return dict(result,rv_restart_sha256=sha(folder/'rv_restart.json'))


def restart_one(d):
    if d.get('rv_delta'):
        folder=WORK/'followup'/d['source_id']
        d.update(rv_comparison(folder))
        zero=get(folder/'rv_phase_check.json')['results'].get('status_zero')
        if zero and zero['all_converged']:
            d['rv_initial_zero_delta']=zero['foreground']['chi2']-zero['free']['chi2']
    return d


def restarts(workers):
    records=read(WORK/'velocity.csv')+read(WORK/'extra_rv.csv')
    with ProcessPoolExecutor(workers) as pool:
        table=list(pool.map(restart_one,records))
    write_table(WORK/'rv_review.csv',table)
    print('Reviewed velocities',len(table),Counter(bool(t.get('rv_delta')) for t in table))


# Second look at the full fold, detail panel and individual windows.
NOTES = {
    '9789196':'The excess recurs in the only two usable windows. A broad trough and other peaks complicate the fold.',
    '22264874':'A local crest recurs on a much broader asymmetric wave.',
    '41778432':'Two sharp dips dominate. One falls just before the candidate window.',
    '55629237':'Peaks of similar size occur at other phases. One fitted cycle is strongly negative.',
    '56587417':'The trial window straddles a broad rising slope. The harmonic subtraction removes most of this rise.',
    '70358713':'Only three usable windows support the high significance. Other phases show larger excursions.',
    '73226684':'Most of the broad maximum disappears with the harmonic subtraction.',
    '79541748':'The selected peak resembles several other oscillation crests.',
    '80403409':'Several negative cycles accompany the peak and there is substantial structure at other phases.',
    '87194878':'A local rise spans the selected window but similar excursions occur elsewhere.',
    '93011251':'A deep minimum immediately precedes the window. The bright feature coincides with recovery from the dip.',
    '143583950':'The local maximum sits beside a deep narrow minimum. Two cycles dominate the signal.',
    '147795625':'The central peak is structured. Other phases have comparable short variations.',
    '156522428':'The peak lies on one of several broad crests and exceeds the sampled lens scale.',
    '178075380':'A rise near phase zero appears in four measurable cycles and other maxima are comparable.',
    '183492760':'A narrow dip near the candidate phase complicates the two strongest windows.',
    '199080687':'The excess forms part of a much broader peak. Harmonic subtraction suppresses that peak.',
    '199674843':'The trough immediately after the window and another deep minimum dominate the fold.',
    '237595924':'Several maxima and a large dip surround the trial peak.',
    '238360077':'A train of oscillations produces similar maxima at other phases.',
    '243278073':'The broad folded peak coexists with a sharp dip elsewhere and a group of negative cycles.',
    '268825364':'Comparable maxima repeat within a single folded orbit.',
    '273582097':'A high peak recurs in four windows among smaller oscillations. Its mean exceeds the 99.5th percentile point signal by over a factor of ten.',
    '284300873':'Several comparable crests appear away from phase zero. Only two cycles have usable baselines.',
    '303788113':'The peak is asymmetric and largely removed by harmonic subtraction. Individual amplitudes vary widely.',
    '303863204':'The excess overlaps broad modulation and the fitted amplitudes change sign between epochs.',
    '305253207':'A deep dip follows the window. At the predicted width the S/N drops to 1.92 after removing the best cycle.',
    '306771986':'There are many narrow peaks. The alternative aperture gives little support.',
    '314780409':'The RV fit can accommodate a phase shift, but the measured peak exceeds 23000 ppm versus a point estimate below 700 ppm at the 99.5th percentile.',
    '315273254':'Several crests in the oscillation train resemble the selected peak.',
    '321295900':'Both windows are positive. Other maxima in the fold and just two fitted cycles limit the interpretation.',
    '334211684':'One large excursion stands out among many small fits of both signs.',
    '341299496':'Many oscillations resemble the five fitted crests.',
    '342476241':'Dense, nearly sinusoidal oscillations dominate the fold. The RV fit required a restart.',
    '347000386':'Eleven of 55 comparison phases equal or exceed the local contrast.',
    '350654946':'The zoom shows repeated dips. The alternative aperture gives S/N 1.18 and the fixed astrometric orbit misses the windows.',
    '352777614':'At the predicted width one cycle drives much of the excess. Its omission leaves S/N 1.88.',
    '362613848':'Broad structured modulation remains visible after removing the first two harmonics.',
    '367097637':'Structured broad peaks recur across the fold and some cycle amplitudes are negative.',
    '371697345':'Four positive cycles can coincide with conjunction. The inferred height is about ten times the 99.5th percentile point prediction.',
    '374934684':'A possible excess overlaps broad modulation. The fit varies strongly across windows.',
    '391338398':'A short central crest appears among four unequal cycles and comparable variations elsewhere.',
    '395221260':'A few large positive cycles dominate a fold with many other oscillations.',
    '399862632':'Many peaks have comparable size. The positive cycle amplitudes recur away from the predicted conjunction.',
    '403523368':'Brightening extends well beyond the narrow window. Removing the harmonics changes the peak.',
    '417382135':'One of two fits dominates. The fixed astrometric orbit with the preferred RV sign misses both windows.',
    '420218219':'The narrow crest lies on broad structure with several comparable peaks.',
    '426973409':'Repeated sinusoidal crests dominate the fold. The RV penalty is sensitive to outlier flags.',
    '446774668':'A broad trough and asymmetric rise dominate. The peak changes when the harmonics are removed.',
}


def attach_velocities(rows):
    table=read(WORK/'rv_review.csv')
    new={r['source_id']:r for r in rows if not r['alternate'] and not r['previous']}
    expected={s for s,r in new.items() if focus(r) or
              ((r.get('expected_fit_snr') or 0)>=3 and r.get('expected_fit_point_joint_scale'))}
    assert {a['source_id'] for a in table}==expected and len(table)==len(expected)
    targets={new[s]['tic_id'] for s in expected}
    assert NOTES.keys()==targets|{r['tic_id'] for r in new.values() if r['screen']=='scale'}
    for a in table:
        sid=a['source_id']
        r=new[sid]
        assert a['event_id']==r['event_id'] and a['tic_id']==r['tic_id']
        folder=WORK/'followup'/sid
        if a.get('rv_sha256'):
            assert a['rv_sha256']==sha(folder/'epoch_rv.csv')
        if a.get('rv_delta'):
            assert a['rv_check_sha256']==sha(folder/'rv_phase_check.json')
            assert a['rv_restart_sha256']==sha(folder/'rv_restart.json')
        r.update({k:v for k,v in a.items() if k.startswith('rv_') and v})
    for r in new.values():
        if r['tic_id'] in NOTES:
            r['detail_note']=NOTES[r['tic_id']]
        if r['screen']=='scale' and not r['height_joint']:
            r['evidence']=MORPH[r['visual']]+'. The measured height exceeds the range of every shared transit draw.'
        if r['raw_n']:
            other=r.get('raw_other_snr')
            strength=f" Mean {r['raw_ppm']:.0f} +/- {r['raw_err']:.0f} ppm in {r['raw_cycles']} cycles."
            if other is not None:
                strength+=f" Remaining S/N {other:.2f}."
            r['evidence']+=strength
    return table


def cycle_rows(r):
    for version,suffix in [('search',''),('predicted','-test')]:
        fits=get(CACHE/(r['orbit_key']+suffix+'.json'))['windows']
        assert len(fits)==r['raw_n' if not suffix else 'expected_fit_n']
        if not fits:
            continue
        high=max(fits,key=lambda f:f['amplitude_ppm']/f['error_ppm'])['cycle']
        for a in sorted(fits,key=lambda v:v['center_btjd']):
            yield dict(review_id=r['review_id'],tic_id=r['tic_id'],orbit_key=r['orbit_key'],width=version,
                       hours=r['hours' if not suffix else 'expected_hours'],sector=a['sector'],cycle=a['cycle'],
                       center_btjd=a['center_btjd'],amplitude_ppm=a['amplitude_ppm'],error_ppm=a['error_ppm'],
                       omitted=a['cycle']==high,sap_ppm=a.get('sap_ppm'),sap_err=a.get('sap_err'))


def export():
    rows=collect()
    table=attach_velocities(rows)
    primary=[r for r in rows if not r['alternate']]
    new=[r for r in primary if not r['previous']]
    alt=[r for r in rows if r['alternate']]
    assert len(primary)==len({r['source_id'] for r in primary})==684
    assert {r['source_id'] for r in alt}<={r['source_id'] for r in primary}
    assert not any(r['disposition']=='inspect' for r in rows), 'Inspect all matches before release'
    paths={'all.csv':primary,'alternatives.csv':alt,'cycles.csv':[c for r in rows for c in cycle_rows(r)]}
    for name,data in paths.items():
        write_table(DEST/name,data)
    sources=[OUT/p for p in ('screen/triggers.csv','late/triggers.csv','checks/period_grid.csv',
                             'alternatives/triggers.csv','queries.json')]
    sources.extend(CAT/p for p in ('coverage.csv','periodic.csv','alternate_orbits.csv'))
    sources.extend([Path(__file__).resolve(),VISUAL,DEST/'README.md',
                    Path(__file__).with_name('test_selection5_periodic.py').resolve(),
                    ROOT/'scripts/common/pulse_search.py',ROOT/'scripts/search/selection4_epoch.py',
                    ROOT/'scripts/search/selection3_review.py',ROOT/'scripts/search/search_compact.py',
                    ROOT/'scripts/fitting/fetch_candidate_epochs.py'])
    parents={f'20261220/{k}.json':sha(REC/(k+'.json')) for k in
             ('pulse_catalog','selection5_review','selection5_search')}
    old=get(REC/'pulse_catalog.json')
    for name,h in old['ledgers'].items():
        assert sha(CAT/name)==h
    assert sha(CAT/'review.pdf')==old['atlas_sha256']
    checks={}
    for r in rows:
        key=r['orbit_key']
        checks[key]=get(CACHE/(key+'.json'))['inputs']
        checks[key].update({str(p.relative_to(ROOT)):sha(p) for p in
                            (CACHE/(key+'.npz'),CACHE/(key+'.json'),CACHE/(key+'-test.json'))})
    dump(WORK/'inputs.json',checks)
    sources.append(WORK/'inputs.json')
    counts=lambda records,k:dict(Counter(r[k] for r in records))
    previous=counts([r for r in primary if r['previous']],'previous')
    repeat=[r for r in new if r['repeat']]
    record=dict(schema=1,selection=5,status='Catalog v0.4.1',date='2026-12-20',
        recorded_utc=datetime.now(timezone.utc).isoformat(),
        scope='Periodic trigger assessment for Selection 5. Local catalog extension preserving all previous decisions.',
        parents=parents,review_complete=True,primary=len(primary),previous=previous,additional=len(new),
        additional_alternatives=sum(not r['previous'] for r in alt),alternatives=len(alt),
        new_candidates=[],candidates=get(REC/'selection5_review.json')['candidates'],
        primary_screen=counts(new,'screen'),predicted_screen=counts(new,'predicted_screen'),
        repeats=len(repeat),repeat_screen=counts(repeat,'screen'),morphology=counts(new,'visual'),
        limited_cycles=counts([r for r in new if r['raw_cycles']<3],'raw_cycles'),
        scale_without_height_match=sum(r['screen']=='scale' and not r['height_joint'] for r in new),
        sectors=sum(r['sectors'] for r in new),search_fits=sum(r['raw_n'] for r in new),
        predicted_fits=sum(r['expected_fit_n'] for r in new),grid_refined=sum(r['grid_refined'] for r in new),
        comparison_phases_available=sum('flank_ge' in r for r in new),
        sap_available=sum(bool(r['sap_n']) for r in new),detail_checks=len(NOTES),
        velocities=dict(requested=len(table),valid_epochs=sum(int(r.get('rv_n') or 0) for r in table),
            sb1_restarts=sum(bool(r.get('rv_delta')) for r in table),
            fixed_orbit=sum(bool(r.get('rv_signed_k')) for r in table),
            errors=[r['tic_id'] for r in table if r.get('rv_error')],
            initial_nonconvergence=[r['tic_id'] for r in table if r.get('rv_valid_initial')=='False']),
        screen_rules=dict(min_cycles=3,min_combined_snr=4,min_remaining_snr=3,
            condition='One detached transiting draw covers every fitted center at the same width.',
            width_ratio_open=[.4,2.2],height_condition='1.5 * point height > mean - 2 formal errors',
            widths=['search','predicted'],labels=LABELS),
        limitations=['Formal errors omit correlated noise and trial corrections.',
                     'Finite orbit draws give a compatibility test without calibrated completeness.',
                     'Alternate hypotheses reuse exposures. Only periodic triggers enter this extension.',
                     'Survey statistics include Sector 46 for TIC 63082902. The joint fit excludes the asteroid crossing.'],
        identification=dict(state='incomplete',
            reason='Candidate identities and the origin of many variable or poorly sampled peaks remain uncertain.',
            next_review='Revisit with additional conjunction coverage, improved orbital solutions or independent photometry.'),
        singles_added=0,inputs={str(p.relative_to(ROOT)):sha(p) for p in sources},
        outputs={name:sha(DEST/name) for name in [*paths,'atlas.pdf']},cycle_rows=len(paths['cycles.csv']))
    dump(REC/'selection5_periodic_review.json',record)
    print('Review',len(primary),len(alt),record['primary_screen'],record['velocities'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    argspec={'measure':measure,'robustness':robustness,'sheets':sheets,'velocity':velocity,
             'velocity_extra':velocity_extra,'restarts':restarts,'atlas':atlas,'export':export}
    parser.add_argument('stage',choices=argspec)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.stage in ('velocity_extra','atlas','export'):
        argspec[args.stage]()
    else:
        argspec[args.stage](args.workers)


if __name__=='__main__':
    main()
