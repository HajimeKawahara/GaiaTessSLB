"""Local RV checks for selected repeaters. Use the native DR4 barycentric RV times."""
import argparse
import csv
import json

import numpy as np
from scipy.optimize import least_squares
from astropy.time import Time

from scripts.search.selection3_orbits import TCB_RATE
from scripts.search.selection4_parent import OUT, dump, read, sha
from scripts.search.selection3_review import clean


def rv(theta, t):
    p,k,e,omega,tp,gamma = theta
    mean = 2*np.pi*((t-tp+p/2)%p-p/2)/p
    E = mean+.8*e*np.sign(mean)
    for _ in range(10):
        E -= (E-e*np.sin(E)-mean)/(1-e*np.cos(E))
    nu = 2*np.arctan2(np.sqrt(1+e)*np.sin(E/2),np.sqrt(1-e)*np.cos(E/2))
    return gamma+k*(np.cos(nu+omega)+e*np.cos(omega))


def fore(p, e, omega):
    v = np.pi/2-omega
    E = 2*np.arctan2(np.sqrt(1-e)*np.sin(v/2),np.sqrt(1+e)*np.cos(v/2))
    return p*(E-e*np.sin(E))/(2*np.pi)


def test(source, record):
    sid = source['source_id']
    path = OUT/'followup'/sid
    file = path/'epoch_rv.csv'
    request = json.loads((path/'epoch_rv.request.json').read_text())
    assert request['complete'] and request['sha256']==sha(file)
    data = read(file)
    assert all(r['source_id']==sid for r in data)
    assert len({r['transit_id'] for r in data})==len(data)
    data = [r for r in data if r['rv_validity_flag'].lower()=='true' and int(r['rv_invalid_reason'])==0
            and all(r[k] and np.isfinite(float(r[k])) for k in
                    ('obs_time_rv','radial_velocity','radial_velocity_error')) and float(r['radial_velocity_error'])>0]
    # Times include the barycentric correction already.
    t = Time(2455197.5,np.array([float(r['obs_time_rv']) for r in data]),format='jd',scale='tcb').tdb.jd-2457000
    y = np.array([float(r['radial_velocity']) for r in data])
    sigma = np.array([float(r['radial_velocity_error']) for r in data])
    p,k,e,omega,tp,gamma = [float(source['sb1_'+x]) for x in
        ('period','semi_amplitude_primary','eccentricity','arg_periastron','t_periastron','center_of_mass_velocity')]
    p *= TCB_RATE
    omega = np.deg2rad(omega)
    tp = Time(2451545.+(float(source['ref_epoch'])-2000)*365.25+tp,format='jd',scale='tcb').tdb.jd-2457000
    orbit = np.array([p,k,e,omega,tp,gamma])
    fit_period = float(record['period_days'] or p)
    width = float(record['duration_days'])
    t0 = float(record['center_btjd'])
    screen_path = OUT/'aperture_review/screen'/(sid+'.json')
    if not screen_path.exists() or record['kind']=='single':
        screen_path = OUT/'screen/targets'/(sid+'.json')
    screen = json.loads(screen_path.read_text())
    if record['kind']=='periodic':
        fit_period = screen['periodic']['period_days']
        width = screen['periodic']['duration_days']
        t0 = screen['periodic']['center_btjd']
    fits = next(x['fits'] for x in screen['repeated_local_fits'] if x['event_id']==record['event_id'])
    centers = np.array([a['center_btjd'] for a in fits if a['series']=='raw'])
    lo,hi = min(centers),max(centers)
    span = max(1,round((hi-lo)/fit_period))
    dp = max(8*float(source['sb1_period_error']),abs(fit_period-p)+.01)
    out = dict(tic_id=record['tic_id'],source_id=sid,rows=request['rows'],valid=len(t),centers=centers.tolist(),
               event_id=record['event_id'],pulse_days=width,phot_period_days=fit_period,phot_t0=t0,results={},
               columns=['period_days','K_kms','eccentricity','omega_rad','periastron_btjd','gamma_kms'],
               scope='Local least squares near the catalog period, using formal RV errors. The foreground model allows each end of the observed ephemeris to move by half a measured pulse width. The single-event repeat times are extrapolated, not independently measured. No jitter fit or trial correction.')
    for label,sel in [('valid',np.ones(len(t),bool)),('status_zero',np.array([int(r['outlier_status'] or 0)==0 for r in data]))]:
        if sel.sum()<9:
            continue
        report = dict(n=int(sel.sum()),median_error_kms=float(np.median(sigma[sel])))
        def residual(u):
            return (rv(u,t[sel])-y[sel])/sigma[sel]
        def info(u):
            v = residual(u)
            q = u[4]+fore(u[0],u[2],u[3])
            dt = (centers-q+u[0]/2)%u[0]-u[0]/2
            return dict(theta=u.tolist(),chi2=float(v@v),rms_kms=float(np.std(v*sigma[sel])),
                        offsets_days=dt.tolist(),max_abs_offset_days=float(max(abs(dt))))
        report['catalog']=info(orbit)
        lower = [p-dp,.001,.000001,omega-3.14,tp-.45*p,gamma-250]
        upper = [p+dp,300.,.97,omega+3.14,tp+.45*p,gamma+250]
        a = least_squares(residual,orbit,bounds=(lower,upper),x_scale='jac')
        report['free'] = info(a.x)
        def fixed(x):
            return np.r_[fit_period,x]
        b = least_squares(lambda x:residual(fixed(x)),a.x[1:],bounds=(lower[1:],upper[1:]),x_scale='jac')
        report['fixed_period'] = info(fixed(b.x))
        def locked(x):
            amp,ec,om,g,d0,d1 = x
            period = fit_period+(d1-d0)/span
            peri = lo+d0-fore(period,ec,om)
            peri += round((tp-peri)/period)*period
            return np.array([period,amp,ec,om,peri,g])
        fit=[]
        for shift in [0.,-.6,.6]:
            init = np.r_[k,e,omega+shift,gamma,0.,0.]
            bounds=([.001,.000001,omega-3.14,gamma-250,-width/2,-width/2],
                    [300.,.97,omega+3.14,gamma+250,width/2,width/2])
            fit.append(least_squares(lambda x:residual(locked(x)),init,bounds=bounds,x_scale='jac'))
        best=min(fit,key=lambda z:z.cost)
        report['foreground'] = info(locked(best.x))
        report['all_converged']=bool(a.success and b.success and best.success)
        out['results'][label]=report
        print(out['tic_id'],label,report['n'],[round(report[h]['chi2'],1) for h in
              ('catalog','free','fixed_period','foreground')],round(a.x[0],6),round(report['free']['max_abs_offset_days'],3),report['all_converged'])
    dump(path/'rv_phase_check.json',clean(out))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tics',nargs='+')
    args=parser.parse_args()
    events = read(OUT/'screen/priority.csv')+read(OUT/'screen/supplement.csv')
    chosen = {}
    for r in events:
        if r['tic_id'] in args.tics and (r['kind']=='periodic' or r['tic_id']=='165313195'):
            chosen[r['source_id']]=r
    for r in events:
        if r['tic_id'] in args.tics and r['source_id'] not in chosen:
            d = json.loads((OUT/'screen/targets'/(r['source_id']+'.json')).read_text())
            if d['periodic']:
                chosen[r['source_id']]=dict(d['periodic'],kind='periodic')
    assert len(chosen)==len(args.tics)
    with (OUT/'new_sources.csv').open() as f:
        for source in csv.DictReader(f):
            if source['source_id'] in chosen:
                test(source,chosen[source['source_id']])


if __name__=='__main__':
    main()
