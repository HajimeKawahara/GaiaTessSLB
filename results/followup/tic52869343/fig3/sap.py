"""Full-orbit SAP display and independent, sector-resolved amplitude tests."""
from beaming import *
from cut import cube,sectors
from scripts.common.pulse_search import robust_sigma
from itertools import product
import sys
from astropy.io import fits

def block(s,t,values,errors,cadence):
    good=np.isfinite(t)
    for v in [*values.values(),*errors.values()]:good&=np.isfinite(v)
    for k in errors:good&=(values[k]>0)&(errors[k]>0)
    norm={k:np.median(values[k][good]) for k in errors}
    for k in errors:
        values[k]=(values[k]/norm[k]-1.)*1.e6
        errors[k]=errors[k]/norm[k]*1.e6
    time,v,e,ex,count=core.bin_values(t[good],{k:a[good] for k,a in values.items()},
        {k:a[good] for k,a in errors.items()},cadence)
    assert np.all(np.diff(time)>0)
    return dict(sector=s,time=time,values=v,errors=e,exposure=ex,native_count=count,
        selection=dict(sector=s,cadence_minutes=1440*cadence,quality_zero_rows=len(t),usable_native=good.sum(),
            represented_native=count.sum(),binned_points=len(time),normalization=norm))

def qlp():
    source=json.loads(Path('aux/raw/mastcaom.json').read_text())
    assert source['status']=='COMPLETE' and len(source['data'])==source['paging']['rowsTotal']
    target=[r for r in source['data'] if r['target_name']=='52869343']
    assert not any(r['provenance_name'] in ('SPOC','TESS-SPOC') for r in target)
    selected=sorted([r for r in target if r['provenance_name']=='QLP'],key=lambda r:r['sequence_number'])
    assert [r['sequence_number'] for r in selected]==[6,7,33,34,87]
    for r in selected:
        path=Path('raw/lightcurves')/Path(r['dataURL']).name
        with fits.open(path) as h:
            assert h[0].header['TICID']==52869343
            s=h[0].header['SECTOR']
            assert s==r['sequence_number']
            d=h[1].data
            d=d[d['QUALITY']==0]
            column='KSPSAP_FLUX_ERR' if 'KSPSAP_FLUX_ERR' in d.names else 'DET_FLUX_ERR'
            assert len(np.unique(d[column]))==1
            fields=dict(sap='SAP_FLUX',background='SAP_BKG',cx='SAP_X',cy='SAP_Y')
            b=block(s,d['TIME'].astype(float),{k:d[v].astype(float) for k,v in fields.items()},
                {'sap':d[column].astype(float)},h[1].header['TIMEDEL'])
            b['selection'].update(path=str(path),sha256=sha(path),flux='SAP_FLUX',sector_scale_column=column,
                sector_scale=float(d[column][0]),source=r['dataURL'])
            b['native']=(d['TIME'].astype(float),d['SAP_FLUX'].astype(float),d[column].astype(float))
            yield b

def apertures(existing):
    for s in sectors:
        t,a,err,xy,_,h=cube(s)
        yy,xx=np.indices(a.shape[1:])
        dist=np.hypot(xx-xy[0],yy-xy[1])
        image=np.median(a,axis=0)
        bg=np.median(a[:,(dist>3.5)&(image<np.percentile(image,50))],axis=1)
        a-=bg[:,None,None]
        v={'background':bg};errors={}
        for name,rad in [('sap',1.6),('tight',1.1),('wide',2.1)]:
            mask=dist<rad
            v[name]=a[:,mask].sum(axis=1)
            errors[name]=np.sqrt((err[:,mask]**2).sum(axis=1))
        profile=np.maximum(np.median(a,axis=0),0)*(dist<2.4)/np.median(err,axis=0)**2
        v['profile']=a.reshape(len(t),-1)@profile.ravel()
        errors['profile']=np.sqrt((err.reshape(len(t),-1)**2)@(profile.ravel()**2))
        paired=None
        if s in existing:
            u,flux,err0=existing[s]['native']
            ix=np.clip(np.searchsorted(t,u),1,len(t)-1)
            ix-=abs(t[ix-1]-u)<abs(t[ix]-u)
            ok=abs(t[ix]-u)<.25*h['TIMEDEL']
            assert len(np.unique(ix[ok]))==ok.sum() and ok.mean()>.7
            pair=dict(sap=flux[ok],direct=v['sap'][ix[ok]],profile=v['profile'][ix[ok]])
            # All three series have identical within-sector weights on shared exposures.
            weights={k:err0[ok]*np.median(val) for k,val in pair.items()}
            paired=block(s,u[ok],pair,weights,h['TIMEDEL'])
            paired['selection']['max_time_mismatch_sec']=np.max(abs(t[ix[ok]]-u[ok]))*86400
            paired['selection']['qlp_time_matches']=ok.sum()
            paired['values']['difference']=paired['values']['direct']-paired['values']['sap']
            paired['errors']['difference']=paired['errors']['sap']
        b=block(s,t,v,errors,h['TIMEDEL'])
        b['paired']=paired
        b['selection'].update(path=f'raw/s{s}.zip',aperture_pixels=int((dist<1.6).sum()))
        yield b

def bin_index(pred,t,n):
    return (np.floor((t-pred.t0)/pred.period*n+.5).astype(int)+n//2)%n

def fold(blocks,pred,n=220):
    data=[]; predictions=[]; native=[]; points=[]
    for b in blocks:
        flux=core.Projection(b).flux(b['values']['sap'])
        ix=bin_index(pred,b['time'],n)
        w=b['errors']['sap']**-2
        den=np.bincount(ix,weights=w,minlength=n)
        def average(y):
            return np.divide(np.bincount(ix,weights=y*w,minlength=n),den,out=np.full(n,np.nan),where=den>0)
        data.append(average(flux))
        predictions.append(average(b['model'].sum(1)))
        native.append(np.bincount(ix,weights=b['native_count'],minlength=n))
        points.append(np.bincount(ix,minlength=n))
    data,predictions=map(np.asarray,(data,predictions))
    count=np.isfinite(data).sum(axis=0)
    assert count.min()>=2 and np.array_equal(np.isnan(data),np.isnan(predictions))
    assert np.sum(points)==sum(len(b['time']) for b in blocks)
    assert np.sum(native)==sum(np.sum(b['native_count']) for b in blocks)
    difference=data-predictions
    avg=lambda x:np.nanmean(x,axis=0)
    result=dict(phase=np.arange(n)/n-.5,data=avg(data),prediction=avg(predictions),residual=avg(difference),
        error=np.nanstd(difference,axis=0,ddof=1)/np.sqrt(count),sectors=count,
        binned_points=np.sum(points,axis=0),native_points=np.sum(native,axis=0))
    np.testing.assert_allclose(result['data']-result['prediction'],result['residual'],atol=1.e-9,rtol=0)
    assert result['phase'][n//2]==0 and np.isfinite(result['error']).all()
    return result,data,predictions

def amplitudes(blocks,pred,col='sap',mask=True,order=1,extra='',trim=False,sine=False):
    rows=[]
    stats=[];scores=[]; response=[];examples=[]
    for b in blocks:
        t=b['time']
        period=pred.period
        phase=(t-pred.t0)/period
        x=2*np.pi*phase
        v=b['values']
        y=v[col]
        sigma=b['errors'][col]
        keep=np.ones(len(x),bool)
        if mask:keep&=abs((t-pred.t0+.25*period)%(.5*period)-.25*period)>1.+b['exposure']/2
        if trim:keep&=abs(y-np.median(y))<8*robust_sigma(y)
        z=(t-t.mean())/np.ptp(t)
        cols=[z**i for i in range(order+1)]
        for k in {'':[''],'background':['background'],'instrument':['background','cx','cy']}[extra]:
            if k and np.std(v[k])>0:cols.append((v[k]-np.mean(v[k]))/np.std(v[k]))
        design=np.column_stack(cols)[keep]/sigma[keep,None]
        beam=b['model'][:,0]/pred.ab
        ellip=b['model'][:,1]/pred.ae
        if sine:beam,ellip=np.sin(x),-np.cos(2*x)
        X=np.column_stack([beam,np.cos(x),ellip,np.sin(2*x),y])[keep]/sigma[keep,None]
        res=X-design@np.linalg.lstsq(design,X,rcond=None)[0]
        G=res.T@res
        # Marginalize the other harmonics separately in each sector for the sign test.
        r=res[:,0]-res[:,1:4]@np.linalg.lstsq(res[:,1:4],res[:,0],rcond=None)[0]
        u=float(r@res[:,-1])
        w=float(r@r)
        stats.append(G);scores.append([u,w])
        response.append([G[0,0],X[:,0]@X[:,0]])
        beta=np.linalg.solve(G[:4,:4],G[:4,-1])
        rows.append(dict(sector=b['sector'],samples=int(keep.sum()),beam_ppm=u/w,white_error_ppm=1/np.sqrt(w),cos_ppm=beta[1],ellip_ppm=beta[2],
            sin2_ppm=beta[3],score=u,information=w,baseline_projection=G[0,0]/(X[:,0]@X[:,0])))
        # Recovery with an added physical signal and the same fixed nuisance projection.
        examples.append(res.T@(res[:,0]*pred.ab+res[:,2]*pred.ae))
    stats=np.asarray(stats)
    n=len(rows)
    rng=np.random.default_rng(52869352)
    idx=rng.integers(n,size=(20000,n))
    pooled=stats.sum(axis=0)
    def solution(g):return np.linalg.solve(g[...,:4,:4],g[...,:4,4:])[...,0]
    value=solution(pooled)
    boot=solution(stats[idx].sum(axis=1))
    leave=solution(pooled-stats)
    jack=np.std(leave,axis=0)*np.sqrt(n-1)
    recovered=np.linalg.solve(pooled[:4,:4],np.sum(examples,axis=0)[:4])
    np.testing.assert_allclose(recovered,[pred.ab,0.,pred.ae,0.],atol=1.e-7,rtol=0)
    u,w=np.array(scores).T
    sign=np.array(list(product([-1,1],repeat=n)))
    def flip(amplitude):
        z=u-w*amplitude
        total=z.sum()
        values=sign@z
        tol=1e-10*max(1.,np.max(abs(values)))
        return dict(amplitude_ppm=amplitude,positive=int((values>=total-tol).sum()),
            two_sided=int((abs(values)>=abs(total)-tol).sum()),configurations=len(values),
            p_upper=np.mean(values>=total-tol),p_two_sided=np.mean(abs(values)>=abs(total)-tol))
    transfer=np.sum(response,axis=0)
    return dict(rows=rows,n=sum(r['samples'] for r in rows),sectors=n,amplitude_ppm=value,
        formal_ppm=np.sqrt(np.diag(np.linalg.inv(pooled[:4,:4]))),sector_bootstrap_sd_ppm=np.std(boot,axis=0,ddof=1),
        bootstrap_percentiles_ppm=np.percentile(boot,[2.5,16,50,84,97.5],axis=0),jackknife_sd_ppm=jack,
        leave_one_out_ppm=leave,independent_nuisance_beam_ppm=u.sum()/w.sum(),
        weighted_transfer_factor=transfer[0]/transfer[1],null_sign_test=flip(0.),prediction_sign_test=flip(pred.ab),
        injected_ppm=recovered)

def dataset(out,pred,blocks,label):
    fine,data,model=fold(blocks,pred)
    coarse,_,_=fold(blocks,pred,44)
    for result,suffix in [(fine,'fold'),(coarse,'fold44')]:
        name=STEM+('_full_phase_' if label=='qlp' else '_aperture_')+suffix+'.csv'
        np.savetxt(out/name,np.column_stack(list(result.values())),delimiter=',',comments='',header=','.join(result))
    np.savez_compressed(out/(label+'_sectors.npz'),data=data,prediction=model,phase=fine['phase'],
        sectors=[b['sector'] for b in blocks])
    print(label,len(blocks),'220-bin data + errors',np.min(fine['data']-fine['error']),np.max(fine['data']+fine['error']),
           'residual + errors',np.min(fine['residual']-fine['error']),np.max(fine['residual']+fine['error']),flush=True)
    cases=dict(without_conjunctions={},all_phases=dict(mask=False),background=dict(extra='background'),
        quadratic=dict(order=2),circular=dict(sine=True),trim=dict(trim=True))
    if label=='qlp':
        cases['instrument']=dict(extra='instrument')
    else:
        for col in ['tight','wide','profile']:
            cases[col]=dict(col=col)
            cases[col+'_trim']=dict(col=col,trim=True)
        cases['profile_background']=dict(col='profile',extra='background')
    runs={name:amplitudes(blocks,pred,**args) for name,args in cases.items()}
    save(out/(label+'_tests.json'),runs)
    table(out/(label+'_amplitudes.csv'),[dict(case=case,**r) for case,q in runs.items() for r in q['rows']])
    stats=[]
    for name,r in runs.items():
        lo,hi=r['bootstrap_percentiles_ppm'][[0,4],0]
        data=r['leave_one_out_ppm'][:,0]
        stats.append(dict(source=label,case=name,n=r['n'],sectors=r['sectors'],beam_ppm=r['amplitude_ppm'][0],
            sector_sd_ppm=r['sector_bootstrap_sd_ppm'][0],jackknife_sd_ppm=r['jackknife_sd_ppm'][0],
            percentile025_ppm=lo,percentile975_ppm=hi,omission_min_ppm=data.min(),omission_max_ppm=data.max(),
            cosine_ppm=r['amplitude_ppm'][1],ellipsoidal_ppm=r['amplitude_ppm'][2],ellipsoidal_sd_ppm=r['sector_bootstrap_sd_ppm'][2],
            separate_nuisance_ppm=r['independent_nuisance_beam_ppm'],upper_tail=r['null_sign_test']['p_upper'],
            two_sided=r['null_sign_test']['p_two_sided']))
    return fine,stats

def evaluate(pred,blocks):
    for b in blocks:
        b['model']=pred.observed(b['time'],b['exposure'])
        assert b['model'].shape==(len(b['time']),2)
        print('evaluated',b['sector'],len(b['time']),flush=True)

def main(path,out):
    out.mkdir()
    pred=Prediction(path)
    pred.intrinsic(out)
    archive=list(qlp())
    evaluate(pred,archive)
    fine,stats=dataset(out,pred,archive,'qlp')
    series=[]
    for b in archive:
        t=b['time']
        y=b['values']['sap']
        detrended=core.Projection(b).flux(y)
        beam,ellip=b['model'].T
        series.append(np.column_stack([np.full(len(t),b['sector']),t,b['exposure'],b['native_count'],bin_index(pred,t,220),
            y,b['errors']['sap'],y-detrended,detrended,beam,ellip,detrended-beam-ellip]))
    names=['sector','btjd','exposure_days','native_count','bin_index','sap_ppm','sector_error_scale_ppm',
        'baseline_ppm','detrended_ppm','beaming_ppm','ellipsoidal_ppm','residual_ppm']
    np.savez_compressed(out/'qlp_series.npz',**dict(zip(names,np.vstack(series).T)))
    ap=list(apertures({b['sector']:b for b in archive}))
    evaluate(pred,ap)
    _,other=dataset(out,pred,ap,'aperture')
    table(out/'beaming_summary.csv',stats+other)
    pairs=[b['paired'] for b in ap if b['paired'] is not None]
    evaluate(pred,pairs)
    match={col:amplitudes(pairs,pred,col=col) for col in ('sap','direct','profile','difference')}
    np.testing.assert_allclose(match['direct']['amplitude_ppm']-match['sap']['amplitude_ppm'],
            match['difference']['amplitude_ppm'],atol=1.e-7)
    save(out/'matched.json',dict(selection=[b['selection'] for b in pairs],tests=match))
    rv=np.genfromtxt('raw/epoch_rv_valid.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    t=rv['btjd_tdb']
    v=rv['radial_velocity_kms']
    phase=2*np.pi*(t-pred.t0)/pred.period
    trial=np.linalg.lstsq(np.c_[np.ones(len(t)),np.sin(phase),np.cos(phase)],v,rcond=None)[0]
    assert trial[1]<0
    # Repeat the actual exposure calculation at five integration nodes to check the midpoint approximation.
    z,w=np.polynomial.legendre.leggauss(5)
    idx=np.linspace(0,len(archive[0]['time'])-1,25,dtype=int)
    t=archive[0]['time'][idx]
    ex=archive[0]['exposure'][idx]
    integral=sum(wi*pred.observed(t+.5*zi*ex,np.zeros_like(t))*.5 for zi,wi in zip(z,w))
    delta=np.max(abs(integral-archive[0]['model'][idx]),axis=0)
    assert delta[0]<.005 and delta[1]<1.e-6
    bounds=lambda v:np.ceil(1.04*max(abs(fine[v])+fine['error'])/250)*250
    display=dict(phase_bins=220,phase_range=[-.5,.5],primary_at_zero_bin_centre=True,
        title=None,main_y_limits=[-bounds('data'),bounds('data')],residual_y_limits=[-bounds('residual'),bounds('residual')],
        bin_width_days=pred.period/220,bin_width_hours=24*pred.period/220,
        minimum_sectors_per_bin=fine['sectors'].min(),maximum_sectors_per_bin=fine['sectors'].max(),
        minimum_points_per_bin=fine['binned_points'].min(),central_bin_data_ppm=fine['data'][110],central_bin_error_ppm=fine['error'][110])
    def photometry(bb):
        return dict(sectors=len(bb),binned_points=sum(len(b['time']) for b in bb),
            native_points=sum(b['selection']['represented_native'] for b in bb),
            full_quality_native=sum(b['selection']['quality_zero_rows'] for b in bb),selection=[b['selection'] for b in bb])
    packet=dict(target='TIC 52869343',period_days=pred.period,primary_epoch_btjd=pred.t0,
        scope='Kawahara et al. (2026) Figure 3 counterpart. A fixed intrinsic prediction against full-phase QLP SAP. A diagnostic fit is reported separately.',
        posterior=pred.mode,posterior_path=str(path),photometry=photometry(archive),aperture_control=photometry(ap),
        data_selection='All finite positive quality-zero SAP fluxes in the five QLP products. The uncertainty column provides one constant scale per sector. No flux clipping or eclipse mask in the display.',
        detrending='Per-sector weighted linear baseline. Arithmetic 10-minute bins for shorter exposures. Original cadence otherwise.',
        folding='Inverse variance inside each phase bin and sector. Equal weights across sectors. Residual predictions at actual epochs and exposures.',
        errorbars='Standard errors of sector residual means.',
        model='Photon-weighted CK04 at fixed metallicity, gravity and extinction. Opposite WD contribution with a blackbody derivative. Intrinsic curves and conditional 16 to 84 percent band. No crowding correction.',
        test_settings=dict(order=['beaming','cosine','ellipsoidal','sine_harmonic_2'],unit='ppm',bootstrap=20000,seed=52869352,
            test='Weighted nuisance projection of data and four templates. Default amplitude excludes one day around both conjunctions, with an exposure guard. Companion light treated consistently in the prediction.',
            sign_test='Exact sign flips of whole-sector scores with the other three harmonics marginalized separately per sector. Requires symmetric independent sector noise under the null.',
            controls='1.6 pixel simple aperture, 1.1 and 2.1 pixel radii, and a separate profile extraction on eight TESScut sectors. Shared TESS pixels.'),
        display=display,checks=dict(measured_rv_intercept_sine_cosine_kms=trial,midpoint_max_error_beam_ellip_ppm=delta,
            all_retained_data_assigned_once=True,all_phase_bins_populated=True,no_fit_in_prediction=True),
        inputs_sha256={p.name:sha(p) for p in sorted(out.iterdir())})
    save(out/(STEM+'_full_phase_data.json'),packet)
    print('RV check',trial,'midpoint',delta,'display',display,flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
