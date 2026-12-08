"""Rank a bounded Gaia pilot under a dark-companion hypothesis.

Approximate Gaussian orbital draws use the published covariance. Both conjunction
branches are searched with equal weight; this does not identify which body is
foreground. Stellar mass/radius uncertainty floors are exploratory assumptions.
"""
import csv
import json
import numpy as np
from scripts.common.archive import ROOT, RAW

RESULTS = ROOT / 'results'
RESULTS.mkdir(exist_ok=True)
SAMPLES = ROOT / 'data' / 'orbit_samples'
SAMPLES.mkdir(exist_ok=True)
RSUN_AU = 0.004650467260962157
REFERENCE_BTJD = 2451545.0 + 17.5 * 365.25 - 2457000.0
ORDERS = {
 'Orbital': ['ra','dec','parallax','pmra','pmdec','semi_major_axis','arg_periastron',
             'pos_ascending_node','inclination','eccentricity','period','t_periastron'],
 'AstroSpectroSB1': ['ra','dec','parallax','pmra','pmdec','semi_major_axis','arg_periastron',
                    'pos_ascending_node','inclination','semi_amplitude_primary',
                    'center_of_mass_velocity','eccentricity','period','t_periastron'],
}
USED = ['parallax','semi_major_axis','inclination','eccentricity','period','arg_periastron','t_periastron']


def number(row, key, default=np.nan):
    try: return float(row[key])
    except (KeyError,TypeError,ValueError): return default


def mass_root(f, m1):
    lo, hi = np.zeros_like(f), np.full_like(f, 20.)
    for _ in range(45):
        mid=(lo+hi)/2
        below=mid**3/(m1+mid)**2 < f
        lo=np.where(below,mid,lo); hi=np.where(below,hi,mid)
    return (lo+hi)/2


def draws(row, n=4096):
    order = ORDERS[row['solution_type']]
    size=len(order)
    corr=np.eye(size)
    values=np.fromstring(row['correlations'].strip('()'),sep=',')
    if len(values) != size*(size-1)//2: raise ValueError('Correlation size mismatch')
    k=0
    for j in range(1,size):
        for i in range(j):
            corr[i,j]=corr[j,i]=values[k] if np.isfinite(values[k]) else 0.
            k+=1
    indices=[order.index(k) for k in USED]
    means=np.array([number(row,k) for k in USED])
    if not np.all(np.isfinite(means)):raise ValueError('Missing orbital phase or astrometric parameter')
    errors=np.array([number(row,k+'_error',0.) for k in USED])
    errors=np.nan_to_num(errors)
    cov=corr[np.ix_(indices,indices)]*np.outer(errors,errors)
    if np.linalg.eigvalsh(cov).min() < -1e-4:raise ValueError('Invalid covariance')
    rng=np.random.default_rng(int(row['source_id']) % (2**32))
    sample=rng.multivariate_normal(means,cov,n,check_valid='raise',tol=1e-4)
    parallax,axis,inc,e,p,omega,tp=sample.T
    parallax=parallax-number(row,'tentative_parallax_bias',0.)
    m1=number(row,'mass_flame');radius=number(row,'radius_flame')
    m1s=rng.normal(m1,max(.15*m1,(number(row,'mass_flame_upper',m1)-number(row,'mass_flame_lower',m1))/2),n)
    radii=rng.normal(radius,max(.15*radius,(number(row,'radius_flame_upper',radius)-number(row,'radius_flame_lower',radius))/2),n)
    valid=(parallax>0)&(axis>0)&(p>0)&(e>=0)&(e<.95)&(inc>0)&(inc<180)&(m1s>0)&(radii>0)
    if valid.sum()<n/3:raise ValueError('Too many unphysical Gaussian draws')
    parallax,axis,inc,e,p,omega,tp,m1s,radii=[x[valid] for x in [parallax,axis,inc,e,p,omega,tp,m1s,radii]]
    f=(axis/parallax)**3/(p/365.25)**2
    m2=mass_root(f,m1s)
    a=((m1s+m2)*(p/365.25)**2)**(1/3)
    # Zero-temperature CO WD radius is used only for approximate detectability.
    ratio=np.clip(m2/1.44,1e-4,.99999)
    rwd=.0112*np.sqrt(ratio**(-2/3)-ratio**(2/3))
    output=[]
    for branch in [0,1]:
        nu=np.pi/2+branch*np.pi-np.deg2rad(omega)
        E=2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2),np.sqrt(1+e)*np.cos(nu/2))
        mean=(E-e*np.sin(E))%(2*np.pi)
        t0=REFERENCE_BTJD+tp+p*mean/(2*np.pi)
        separation=a*(1-e*e)/(1+e*np.cos(nu))
        impact=separation*np.abs(np.cos(np.deg2rad(inc)))/(radii*RSUN_AU)
        duration=p/np.pi*radii*RSUN_AU/a*np.sqrt(np.maximum(0,1-impact**2))*np.sqrt(1-e*e)/(1+e*np.cos(nu))/np.sin(np.deg2rad(inc))
        # 8 GM_sun AU / (c^2 R_sun^2), with lengths converted to solar radii.
        amplitude=(0.0036505*m2*separation-rwd**2)/radii**2
        usable=(m2>=.3)&(m2<=1.4)&(impact<1)&(amplitude>0)
        output.append(dict(period=p,t0=t0,duration=duration,amplitude=amplitude,
                           usable=usable,impact=impact,m2=m2,
                           random_geometry=np.minimum(1.,radii*RSUN_AU/separation),
                           branch=np.full(len(p),branch)))
    return {k:np.concatenate([x[k] for x in output]) for k in output[0]},float(valid.mean())


def load_rows():
    rows=[]
    for source in ['main','supp']:
        for row in csv.DictReader((RAW/f'pilot_{source}.csv').open()):
            row['catalogue']=source;rows.append(row)
    # The control is included separately from the magnitude-limited pilot.
    control=json.loads((RAW/'control_orbit.json').read_text())
    rows.append(control)
    return rows


def rank_rows(rows,keep_cached=False):
    ranked=[];skipped=[]
    for row in rows:
        m=number(row,'mass_flame');r=number(row,'radius_flame')
        if not(.5<m<2.5 and .4<r<3):continue
        parallax=number(row,'parallax')-number(row,'tentative_parallax_bias',0.)
        f=(number(row,'semi_major_axis')/parallax)**3/(number(row,'period')/365.25)**2
        m2=float(mass_root(np.array([f]),np.array([m]))[0])
        if not(.3<m2<1.4):continue
        try:sample,physical_fraction=draws(row)
        except (ValueError,np.linalg.LinAlgError) as exc:
            skipped.append({'source_id':row['source_id'],'reason':str(exc)});continue
        good=sample['usable'];prob=float(good.mean())
        if not good.any():continue
        amplitude=float(np.median(sample['amplitude'][good]))
        duration=float(np.median(sample['duration'][good]))
        # G is a temporary brightness proxy. Actual TESS noise is measured later.
        sigma=.0004*10**(.2*(number(row,'phot_g_mean_mag')-10.5))
        expected_snr=amplitude/sigma*np.sqrt(duration*48)
        score=prob*min(1.,50/number(row,'period'))*min(1.,(expected_snr/8)**2)
        info={'source_id':row['source_id'],'catalogue':row['catalogue'],
              'solution_type':row['solution_type'],'ra':row['ra'],'dec':row['dec'],
              'g_mag':row['phot_g_mean_mag'],'period_days':row['period'],'eccentricity':row['eccentricity'],
              'inclination_deg':row['inclination'],'inclination_error_deg':row['inclination_error'],
              'primary_mass_msun':m,'primary_radius_rsun':r,'dark_companion_mass_msun':m2,
              'transit_positive_fraction':prob,'physical_draw_fraction':physical_fraction,
              'pulse_ppm':amplitude*1e6,'duration_days':duration,'rough_snr':expected_snr,
              'preliminary_score':score,'nss_flags':row['flags'],'stellar_flags':row.get('flags_flame','')}
        ranked.append(info)
        path=SAMPLES/f"{row['source_id']}.npz"
        if not keep_cached or not path.exists():np.savez_compressed(path,**sample)
    ranked.sort(key=lambda x:x['preliminary_score'],reverse=True)
    return ranked,skipped


def main():
    ranked,skipped=rank_rows(load_rows())
    with (RESULTS/'ranked_candidates.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=ranked[0].keys());w.writeheader();w.writerows(ranked)
    (RESULTS/'ranking_rejections.json').write_text(json.dumps(skipped,indent=2)+'\n')
    print('Ranked',len(ranked),'including control; rejected covariance/draws',len(skipped))
    for row in ranked[:15]:print({k:row[k] for k in ['source_id','catalogue','g_mag','period_days','eccentricity','dark_companion_mass_msun','pulse_ppm','duration_days','transit_positive_fraction','rough_snr','preliminary_score']})

if __name__=='__main__':main()
