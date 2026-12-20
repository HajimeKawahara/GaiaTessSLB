"""Independently re-evaluate selected predictions and all residual identities."""
from posterior import *
from scripts.fitting.analyze_slb6_secondary import season_depths
import sys

def check(out):
    rec=json.loads((out/(STEM+'.json')).read_text())
    info=json.loads((out/'analysis.json').read_text())
    for file,h in rec['outputs_sha256'].items():assert sha(out/file)==h
    x=read_arrays(out/(STEM+'_display.npz'))
    sky=read_arrays(out/(STEM+'_sky_display.npz'))
    p=rec['representative']
    like=Target(ORDER).like
    ids=np.array(rec['selected_flat_indices'])
    if rec['run']=='pilot':
        with np.load('wd_samples.npz') as a:
            draws={k:a[k].reshape(600,2,4,16).transpose(2,0,1,3).reshape(-1)[ids] for k in KEYS}
        length=19200
    else:
        run=Path(rec['run'])
        assert rec['samples_sha256']==sha(run/'nuts_gpu_samples.npz')
        with np.load(run/'nuts_gpu_samples.npz') as a:
            draws={k:a[k].ravel()[ids] for k in KEYS}
            length=a['m2'].shape[1]
    assert len(set(ids))==512 and np.all(np.bincount(ids//length)==128)
    centers=rec['conjunction_btjd']
    stats={}
    for k in ('primary','secondary'):
        val=lambda suffix:x[k+'_'+suffix]
        grid,bands,pts=map(val,['grid','bands','points'])
        obs=val('observation_median')
        t=val('observation_time')
        events=[e for e in like.data['phot'] if e['kind']==k]
        assert len(events)==11
        np.testing.assert_array_equal(t,np.concatenate([e['time'] for e in events]))
        np.testing.assert_allclose(pts[:,1]+val('baseline_ppm'),np.concatenate([e['flux'] for e in events])*1.e6,atol=1.e-8,rtol=0)
        dt=t-centers[k]
        np.testing.assert_allclose(pts[:,0],dt-np.rint(dt/p['period'])*p['period'],atol=1.e-9,rtol=0)
        np.testing.assert_array_equal(pts[:,2],pts[:,1]-obs)
        np.testing.assert_array_equal(val('curve'),bands[2])
        assert np.all(np.diff(bands,axis=0)>=0) and np.all(np.diff(val('observation_bands'),axis=0)>=0)
        checks=[]
        for l in np.arange(-.34,.34,20/1440):
            b=pts[(pts[:,0]>=l)&(pts[:,0]<l+20/1440)]
            if len(b)<3:continue
            w=1/b[:,3]**2
            checks.append([*(w@b[:,:3]/w.sum()),1/np.sqrt(w.sum())])
        np.testing.assert_allclose(val('bins'),checks,atol=1.e-9,rtol=0)
        # Direct total signal, independent of the summation and component summaries in the renderer.
        i=np.unique(np.r_[0,200,300,320,340,380,400,420,460,480,500,600,800,np.argmax(abs(bands[2])),np.argmax(val('active_fraction'))])
        j=np.unique(np.r_[np.argmin(abs(pts[:,0])),np.argmax(abs(obs)),np.argmax(abs(pts[:,2])),np.argsort(abs(pts[:,0]))[::47],
            [np.argmin(abs(pts[:,0])+1.e4*(val('cycle')!=e['cycle'])) for e in events]])
        times=np.r_[centers[k]+grid[i],t[j]]
        exp=np.r_[np.full(len(i),10/1440),val('exposure_days')[j]]
        direct=shared.batch(lambda q:1.e6*(da.light_curve(times,q,exp,ORDER,40,'DA')-1),draws,16)
        pred=np.quantile(direct,LEVELS,axis=0)
        delta=pred-np.c_[bands[:,i],val('observation_bands')[:,j]]
        assert np.max(abs(delta))<1.e-6
        activity=np.mean(abs(direct[:,:len(i)])>1e-6,axis=0)
        np.testing.assert_allclose(activity,val('active_fraction')[i],atol=0,rtol=0)
        stats[k]=dict(recomputed_times=len(times),max_band_difference_ppm=np.max(abs(delta)),recomputed_bins=len(checks),
            max_active_fraction=np.max(val('active_fraction')),peak_median_ppm=np.max(abs(val('curve'))),
            binned_rms_ppm=np.sqrt(np.mean(val('bins')[:,2]**2)))
    seasons=season_depths(like,p)
    signed=info['signed_amplitudes']['secondary']['all']
    full=next(r for r in seasons['groups'] if r['group']=='All')
    np.testing.assert_allclose([full['depth_ppm'],full['error_ppm']],[signed['amplitude_ppm'],signed['error_ppm']],rtol=0,atol=1.e-5)
    ast=x['astrometry']
    assert len(ast)==101==len(np.unique(x['transit_ids']))
    np.testing.assert_array_equal(ast[:,2],x['astrometry_bands'][2])
    c=sky['constraints']
    csvsky=np.loadtxt(out/(STEM+'_sky.csv'),delimiter=',',skiprows=1)
    csvcons=np.loadtxt(out/(STEM+'_sky_constraints.csv'),delimiter=',',skiprows=1)
    np.testing.assert_array_equal(csvsky[:,1:],sky['sky'])
    np.testing.assert_array_equal(csvcons,c)
    assert len(csvsky)==1201
    al=np.sum((c[:,5:7]-c[:,1:3])*c[:,3:5],axis=1)
    err=np.sum(c[:,11:13]*c[:,3:5],axis=1)
    norm=np.sum((c[:,5:7]-c[:,1:3])*sky['ac_unit'],axis=1)
    np.testing.assert_allclose(np.c_[c[:,0],al,err,norm],np.c_[ast[:,0],ast[:,1]-ast[:,2],ast[:,3],np.zeros(len(ast))],rtol=0,atol=1.e-12)
    vals=like.data['rv']
    rv=x['rv_points']
    assert len(vals['time'])==len(rv)==52
    np.testing.assert_array_equal(rv[:,1],vals['velocity'])
    np.testing.assert_array_equal(rv[:,2],rv[:,1]-x['rv_observation_median'])
    np.testing.assert_array_equal(x['rv_curve'],x['rv_bands'][2])
    pred=shared.batch(lambda q:orbit.radial_velocity(vals['time'],q),draws,64)
    np.testing.assert_allclose(np.median(pred,axis=0),x['rv_observation_median'],rtol=0,atol=1.e-9)
    stats.update(secondary_signed_replay_ppm=full['depth_ppm'],scan_residual_max_error_mas=np.max(abs(al-ast[:,1]+ast[:,2])),
        across_scan_max_error_mas=np.max(abs(norm)),scan_sigma_max_error_mas=np.max(abs(err-ast[:,3])),
        rv_rms_kms=np.sqrt(np.mean(rv[:,2]**2)),rv_max_standardized=np.max(abs(rv[:,2]/rv[:,3])),
        astrometry_rms_mas=np.sqrt(np.mean(al**2)),astrometry_max_standardized=np.max(abs(al/ast[:,3])))
    write(out/'display_checks.json',stats)
    print('Display checks',stats,flush=True)
if __name__=='__main__':check(Path(sys.argv[1]))
