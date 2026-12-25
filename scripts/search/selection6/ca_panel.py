"""Fixed orbital predictions for independent light and coadded-line diagnostics.

Free and central fits used a dark-photocentre hypothesis in the absence of
usable epoch velocities. Use the OpenOrbit bias as a sensitivity correction,
without re-fitting the photocentre. Also keep any spectroscopic amplitudes.
"""
from collections import defaultdict
import gzip
import json
import math
from astropy.io import fits
import numpy as np
from . import FITS,CAT,OUT,load
from . import gaia_rvs
from .census import BATCH,source
from .epoch_checks import pin
from .roster import BATCHES
from .rv import BT,TCB_RATE,rv

AU_DAY=149597870.7/86400.


def amplitude(p,e,inc,a,plx):
    if not (plx>0. and a>0.):
        return None
    return 2.*math.pi*AU_DAY/p*(a/plx)*math.sin(math.radians(inc))/math.sqrt(1.-e**2)


def trial(info,key,mode,p,e,w,tp,inc,a,plx,vel=None,gamma=None,delta=None):
    signed=float(vel) if vel is not None else None
    uncorrected=amplitude(p,e,inc,a,plx)
    amp=amplitude(p,e,inc,a,plx-info['bias_mas'])
    name=key+'.'+mode
    return dict(info,model=name,origin=key,mode=mode,period_days=p,eccentricity=e,omega_rad=w,
                periastron_btjd=tp,inclination_deg=inc,axis_mas=a,parallax_mas=plx,
                uncorrected_k=uncorrected,dark_k=amp,velocity_k=signed,gamma=gamma,
                expected_k=signed if signed is not None else amp,delta_chi2=delta)


def orbit_fit(info,key,mode,f):
    if 'theta' in f:
        p,k,e,w,tp,g=f['theta']
    elif 'eccentricity' in f:
        p,k,e,w,tp,g=[f[x] for x in ('period','K','eccentricity','omega','tp','gamma')]
    else:
        p,e,w,tp=[f[x] for x in ('p','e','omega','tp')]
        k=g=None
    return trial(info,key,mode,p,e,w,tp,f['i_deg'],f['axis_mas'],f['parallax_mas'],k,g,f['delta'])


def selected(star,fits,clock):
    sid=star['source_id']
    info={k:star[k] for k in ('source_id','tic_id','sample','flag_bits','has_epoch_rvs',
                               'no_nss_solution','new_source','control_tic')}
    info.update(bias_mas=float(fits['parallax_bias_mas']),teff=float(fits['teff']),
                catalog_rv=float(fits['radial_velocity']),catalog_rv_error=float(fits['radial_velocity_error']))
    assert sid==str(fits['source_id'])
    p=float(star['period_days'])
    assert abs(p/float(fits['period_days'])-TCB_RATE)<1.e-10
    yield trial(info,sid,'catalog',p,float(fits['eccentricity']),math.radians(float(fits['arg_periastron_deg'])),
                BT+float(fits['t_periastron_days'])*TCB_RATE,float(fits['inclination_deg']),
                float(fits['a0_mas']),float(fits['parallax_fitted_mas']))
    for i,(key,r) in enumerate(clock):
        assert sid in key
        if 'joint' in r:
            main=r['joint']['valid']['fits']
            fix=main['edge_on']
        else:
            main=r['gaia']['fits']
            fix=r.get('fixed_clock',main)['central']
        if i==0:
            yield orbit_fit(info,key,'free',main['free'])
        yield orbit_fit(info,key,'central',fix)


def elements(pins,available,preview=False):
    stars={s['source_id']:s for s in gaia_rvs.panel(pins,preview) if s['source_id'] in available}
    assert stars.keys()==available
    direct=OUT/('smoke/direct_orbits' if preview else 'direct_orbits')
    cat=direct if preview else CAT
    chosen=defaultdict(list)
    for r in source(cat/'direct_orbits.csv',pins):
        sid=r['source_id']
        if sid not in available or r['status']!='measured':
            continue
        file=direct/'fits'/(r['test_id']+'.json.gz')
        pin(pins,file)
        with gzip.open(file) as f:
            v=json.load(f)
        assert v['test_id']==r['test_id'] and v['source_id']==sid
        chosen[sid].append((v['test_id'],v))
    # The earlier survey periods for 232617745, 274625582 and 425703690
    # need not have a positive counterpart in the direct-image search.
    prior=OUT/'repeat_orbits/fits.json'
    pin(pins,prior)
    data=load(prior)
    for r in source(CAT/'repeat_epochs.csv',pins):
        sid=r['source_id']
        if sid in stars and stars[sid]['tic_id'] in ('232617745','274625582','425703690'):
            k=r['event_id']
            chosen[sid].append((k,data[k]))
    for r in source(CAT/'dispositions.csv',pins):
        if r['tic_id']=='425703690' and r['kind']=='single' and r['source_id'] in stars:
            file=OUT/'solo'/r['event_id']/'result.json'
            pin(pins,file)
            chosen[r['source_id']].append((r['event_id'],load(file)))
    pin(pins,FITS)
    with fits.open(FITS) as hd:
        table=hd[1].data.view(np.recarray)
        for sid,star in stars.items():
            base=BATCHES.get(star['sample']) or BATCH[star['sample']][1]
            path=base/'targets'/(sid+'.json')
            pin(pins,path)
            m=load(path)['match']
            assert m['source_id']==sid
            x=table[int(m['row_index'])]
            yield sid,star,list(selected(star,x,chosen[sid]))


def waveform(row,t):
    p,e,w,tp=[float(row[k]) for k in ('period_days','eccentricity','omega_rad','periastron_btjd')]
    return rv([p,1.,e,w,tp,0.],np.asarray(t,float))
