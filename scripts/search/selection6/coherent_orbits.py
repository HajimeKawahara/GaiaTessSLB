"""Joint Gaia clock and image checks for selected repeat terms with epoch RV."""
import argparse
from .additional_fields import additional_fields
from scripts.search.selection3_review import clean

from . import OUT,CAT,load,dump,sha
from . import dynamics,rv,prf
from .catalog import write
from .diagnose import sectors,period_check
from .roster import BATCHES


def measure(sid,smoke):
    croot=OUT/'coherent'
    src=OUT/'smoke/coherent_review' if smoke else croot
    root=OUT/('smoke/coherent_orbits' if smoke else 'coherent_orbits')
    source=croot/'targets'/(sid+'.json')
    info=load(source)
    row=info['source']
    assert row['source_id']==sid and row['status']=='evaluated'
    key=sid+'_coherent'
    base=BATCHES[row['sample']]
    t=base/'targets'/source.name
    star=load(t)['match']
    assert star['source_id']==sid and star['tic_id']==row['tic_id']
    velocity=src/'velocity/events'/(key+'.json')
    fit=load(velocity)['fit']
    assert fit['event_id']==key and fit['source_id']==sid and fit['valid']['n']>=9
    assert row['up_period']==fit['period'] and row['up_width']==fit['duration']
    assert fit['centers']==[r['tc'] for r in info['visits'] if r['sign']=='up']
    assert row['up_center']==min(fit['centers'])
    rv.FOLDER=croot/'followup'
    dynamics.FOLDER=base/'followup'
    al=dynamics.astrometric_epochs(sid)
    spectra=rv.read_velocity(sid)
    assert sha(rv.FOLDER/sid/'epoch_rv.csv')==fit['sha256']
    summary=dict(event_id=key,source_id=sid,tic_id=star['tic_id'],period_days=fit['period'],
          center_btjd=row['up_center'],duration_days=fit['duration'],
          expected_duration_days=float(star['duration_days']))
    data=dict(event=summary,source_sha256=sha(source),target_sha256=sha(t),rv_sha256=sha(velocity))
    data['valid']=dynamics.solve(star,fit,al,spectra)
    if spectra[3].sum()>=9:
        data['status_zero']=dynamics.solve(star,fit,al,spectra,True)
    a=data['valid']
    f=a['fits']
    free=f['free']
    print(star['tic_id'],'orbits',[(k,round(v['delta'],3),round(v['b'],2)) for k,v in f.items()])
    output=root/key
    refkey=key+'_gaia'
    epoch=dict(summary,event_id=refkey,period_days=free['theta'][0],
               center_btjd=free['t0_btjd'],duration_days=free['central_width_days'])
    dump(output/'screen/targets'/source.name,dict(events=[summary,epoch],input_sha256=sha(source)))
    series=[(r['sector'],z) for r,z in sectors(load(t),base)]
    data['phase_tests']={}
    for mode in ('free','within','exact'):
        v=f[mode]
        results={}
        for width,w in [('measured',row['up_width']),('central',v['central_width_days'])]:
            tests=period_check(star,series,v['t0_btjd'],w,v['theta'][0])
            results[width]=dict(duration=w,raw=tests['raw'],sap=tests['sap'])
        data['phase_tests'][mode]=results
    prf.FIELDS=base/'imaging'
    with additional_fields():
        prf.assess(sid,key,output,row['up_width'])
        prf.assess(sid,refkey,output,epoch['duration_days'])
    ref_path=output/'prf'/refkey/'result.json'
    ref_data=load(ref_path)
    ref=ref_data['stack']['prf']
    result_path=output/'prf'/key/'result.json'
    photo=load(result_path)
    pr=photo['stack']['prf']
    pos=photo['position']
    q=dict(**summary,score=row['up_score'],al_transits=a['transits'],valid_rv=a['spectra'],
           free_chi2dof=free['chi2']/a['dof_free'],free_period=free['theta'][0],
           free_first_offset=free['first_offset_days'],free_last_offset=free['last_offset_days'],
           free_impact=free['b'],free_inclination=free['i_deg'],free_i_error=free['i_error'],
           companion_mass=free['companion_mass_msun'],point_ppm=free['uniform_point_ppm'],
           wd_ppm=free.get('uniform_wd_ppm'),central_days=free['central_width_days'],
           within=f['within']['delta'],exact=f['exact']['delta'],edge=f['edge_on']['delta'],
           prf_visits=pr['n'],prf_positive=pr['positive'],prf_ppm=pr['height'],prf_err=pr['error'],
           offset_arcsec=pos['radial_offset'],as_far=pos['as_far'],trials=pos['injections'],
           prf_sha256=sha(result_path),gaia_prf_sha256=sha(ref_path),
           gaia_prf_visits=ref['n'],gaia_prf_positive=ref['positive'],
           gaia_prf_ppm=ref['height'],gaia_prf_err=ref['error'])
    q.update(prf_reduction=photo['reduction'],gaia_prf_reduction=ref_data['reduction'])
    for mode,out in data['phase_tests'].items():
        for label,stats in out.items():
            for k in ('cycles','positive','ppm','err','snr','other_snr'):
                q[mode+'_'+label+'_'+k]=stats['raw'].get(k)
    if data.get('status_zero'):
        for k in ('within','exact','edge_on'):
            q['clean_'+k]=data['status_zero']['fits'][k]['delta']
    data.update(result=q)
    dump(root/(key+'.json'),clean(data))
    print('SUMMARY',star['tic_id'],q['free_impact'],q['within'],q['exact'],q['edge'],
          q['prf_visits'],q['prf_ppm'],q['prf_err'],q['offset_arcsec'],q['as_far'])
    return q


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('identifiers',nargs='+')
    parser.add_argument('--smoke',action='store_true')
    conf=parser.parse_args()
    info=[measure(k,conf.smoke) for k in conf.identifiers]
    if not conf.smoke:
        write(CAT/'coherent_orbits.csv',clean(info))
