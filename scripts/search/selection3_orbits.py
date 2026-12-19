"""Catalogue-Gaussian RV/inclination predictions for Selection 3.

These are uncertainty-propagation diagnostics, not companion-type posteriors.
Unweighted ordinary draws are retained even when no draw has a positive transit.
"""
import numpy as np
from astropy.time import Time

RSUN_AU = 0.004650467260962157
TCB_RATE = 1 - 1.550519768e-8
ORDERS = {
    'SB1': ['center_of_mass_velocity', 'period', 'semi_amplitude_primary',
            'eccentricity', 'arg_periastron', 't_periastron'],
    'Orbital': ['ra', 'dec', 'parallax', 'pmra', 'pmdec', 'semi_major_axis',
                'arg_periastron', 'pos_ascending_node', 'inclination',
                'eccentricity', 'period', 't_periastron'],
    'AstroSpectroSB1': ['ra', 'dec', 'parallax', 'pmra', 'pmdec', 'semi_major_axis',
        'arg_periastron', 'pos_ascending_node', 'inclination',
        'semi_amplitude_primary', 'center_of_mass_velocity', 'eccentricity',
        'period', 't_periastron'],
}
RV_NAMES = ['period', 'semi_amplitude_primary', 'eccentricity',
            'arg_periastron', 't_periastron']


def number(row, name, default=np.nan):
    try:
        return float(row[name])
    except (KeyError, ValueError, TypeError):
        return default


def covariance(row, prefix, names):
    """Extract a marginal covariance, preserving bit-index fixed parameters."""
    order = ORDERS[row[prefix + 'solution_type']]
    dimension = len(order)
    bits = int(row[prefix + 'bit_index'])
    if bits.bit_length() != dimension + 1:
        raise ValueError('Unexpected bit-index length')
    fitted = np.array([bool(bits & (1 << (dimension-1-j))) for j in range(dimension)])
    values = np.fromstring(row[prefix + 'correlations'].strip('()'), sep=',')
    if len(values) != dimension*(dimension-1)//2:
        raise ValueError('Unexpected covariance size')
    corr = np.eye(dimension)
    corr[np.tril_indices(dimension, -1)] = values
    corr += np.tril(corr, -1).T
    indices = [order.index(name) for name in names]
    fitted = fitted[indices]
    mean = np.array([number(row, prefix + name) for name in names])
    errors = np.array([number(row, prefix + name + '_error') for name in names])
    # Keep the stored fixed value, including pseudo-circular catalogue values.
    errors[~fitted] = 0.
    if not np.all(np.isfinite(mean)):
        raise ValueError('Missing orbital mean')
    if np.any(~np.isfinite(errors[fitted])) or np.any(errors[fitted] <= 0):
        raise ValueError('Missing or nonpositive error for a fitted parameter')
    corr = corr[np.ix_(indices, indices)]
    active = fitted[:, None] & fitted[None, :]
    if np.any(~np.isfinite(corr[active])):
        raise ValueError('Missing correlation between fitted parameters')
    corr = np.where(active, corr, 0.)
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    minimum = float(eigenvalues.min())
    if minimum < -1e-5:
        raise ValueError('Indefinite correlation matrix')
    # Only floating-point roundoff is clipped; record the adjustment explicitly.
    factor = errors[:, None] * eigenvectors * np.sqrt(np.maximum(eigenvalues, 0.))[None, :]
    return mean, factor, {'minimum_correlation_eigenvalue': minimum,
                          'roundoff_eigenvalue_clipped': minimum < 0,
                          'fixed_parameters': [name for name, fit in zip(names, fitted) if not fit]}


def mass_root(f, m1):
    lo = np.zeros_like(f)
    hi = f + 2*m1 + 1
    for _ in range(60):
        mid = (lo + hi)/2
        below = mid**3/(m1 + mid)**2 < f
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return (lo + hi)/2


def gaussian_primary(row, name, rng, n):
    mean = number(row, name)
    lo, hi = number(row, name+'_lower'), number(row, name+'_upper')
    sigma = max(.15*mean, (hi-lo)/2) if np.isfinite(lo+hi) else .15*mean
    return rng.normal(mean, sigma, n)


def conjunction(p, e, inc, omega, tp, semimajor, radius, reference, branch=0):
    """Minimize sky separation near conjunction; branch 0 has foreground lens."""
    angle = np.deg2rad(omega)
    sine = np.sin(np.deg2rad(inc))
    center = np.pi/2 + branch*np.pi - angle
    nu = center.copy()
    si2 = sine*sine
    def derivative(v):
        u = v + angle
        return e*np.sin(v)/(1+e*np.cos(v))*(1-si2*np.sin(u)**2)-si2*np.sin(u)*np.cos(u)
    for _ in range(8):
        curvature = (derivative(nu+1e-5)-derivative(nu-1e-5))/2e-5
        step = np.divide(derivative(nu), curvature, out=np.zeros_like(nu), where=abs(curvature)>1e-9)
        nu = center + np.clip(nu-center-np.clip(step, -.1, .1), -.3, .3)
    eccentric = 2*np.arctan2(np.sqrt(1-e)*np.sin(nu/2), np.sqrt(1+e)*np.cos(nu/2))
    phase = (eccentric-e*np.sin(eccentric)) % (2*np.pi)
    t0 = Time(reference+tp+p*phase/(2*np.pi), format='jd', scale='tcb').tdb.jd-2457000
    separation = semimajor*(1-e*e)/(1+e*np.cos(nu))
    u = nu + angle
    impact = separation*np.sqrt(np.maximum(0, 1-si2*np.sin(u)**2))/(radius*RSUN_AU)
    central_duration = (p/np.pi*radius*RSUN_AU/semimajor*np.sqrt(1-e*e)
                        /(1+e*np.cos(nu))/sine)*TCB_RATE
    duration = central_duration*np.sqrt(np.maximum(0, 1-impact*impact))
    line_of_sight = separation*np.abs(sine*np.sin(u))
    return t0, impact, duration, central_duration, separation, line_of_sight


def sample_orbit(row, n=4096):
    """Return unweighted prediction arrays and JSON-serializable diagnostics."""
    rng = np.random.default_rng(int(row['source_id']) % 2**32)
    joint = row['astro_solution_type'] == 'AstroSpectroSB1'
    if joint:
        names = RV_NAMES + ['inclination']
        mean, factor, covariance_record = covariance(row, 'astro_', names)
        draws = mean + rng.standard_normal((n, len(names))) @ factor.T
        p, k, e, omega, tp, inc = draws.T
        covariance_basis = 'Joint astrospectroscopic marginal covariance; independent SB1 row not reused.'
        prefix = 'astro_'
    else:
        mean, factor, covariance_record = covariance(row, 'sb1_', RV_NAMES)
        draws = mean + rng.standard_normal((n, len(RV_NAMES))) @ factor.T
        p, k, e, omega, tp = draws.T
        inc = rng.normal(number(row, 'astro_inclination'), number(row, 'astro_inclination_error'), n)
        covariance_basis = ('SB1 marginal covariance plus measured astrometric inclination marginal, '
                            'treated as independent; other astrometric orbital constraints not combined.')
        prefix = 'sb1_'
    m1 = gaussian_primary(row, 'mass_flame', rng, n)
    radius = gaussian_primary(row, 'radius_flame', rng, n)
    valid = ((p>0) & (k>0) & (e>=0) & (e<.99) & (inc>0) & (inc<180)
             & (m1>0) & (radius>0))
    if valid.sum() < 32:
        raise ValueError('Too few physical orbital draws; retain target with unavailable prediction status')
    p, k, e, omega, tp, inc, m1, radius = [x[valid] for x in (p,k,e,omega,tp,inc,m1,radius)]
    f = 1.036149e-7*k**3*p*(1-e*e)**1.5
    m2 = mass_root(f/np.sin(np.deg2rad(inc))**3, m1)
    semimajor = ((m1+m2)*(p/365.25)**2)**(1/3)
    q13 = (m1/m2)**(1/3)
    roche = semimajor*(1-e)*.49*q13*q13/(.6*q13*q13+np.log1p(q13))
    detached = radius*RSUN_AU < .9*roche
    epoch = number(row, 'ref_epoch')
    if not np.isfinite(epoch):
        raise ValueError('Verified Gaia source ref_epoch is required')
    reference = 2451545.0 + (epoch-2000)*365.25
    t0, impact, duration, central, separation, line_of_sight = conjunction(
        p,e,inc,omega,tp,semimajor,radius,reference)
    point_amplitude = .0036505*m2*line_of_sight/radius**2
    ratio = np.clip(m2/1.44, 1e-4, .99999)
    wd_radius = .0112*np.sqrt(ratio**(-2/3)-ratio**(2/3))
    wd_amplitude = point_amplitude-(wd_radius/radius)**2
    wd_mass = (m2>=.3) & (m2<=1.4)
    nsbh_mass = (m2>=1.2) & (m2<=100)
    geometry = detached & (impact<1)
    usable_wd = geometry & wd_mass & (wd_amplitude>0)
    usable_nsbh = geometry & nsbh_mass & (point_amplitude>0)
    usable = usable_wd | usable_nsbh
    # A union envelope supports ranking; retain both physical hypotheses separately.
    amplitude = np.where(nsbh_mass, point_amplitude, wd_amplitude)
    sample = dict(period=p*TCB_RATE, t0=t0, duration=duration, usable=usable,
        amplitude=amplitude, impact=impact, m2=m2, branch=np.zeros(len(p),dtype=np.int8),
        detached=detached, random_geometry=np.minimum(1.,radius*RSUN_AU/separation),
        usable_wd=usable_wd, usable_nsbh=usable_nsbh,
        amplitude_wd=wd_amplitude, amplitude_point=point_amplitude,
        duration_central=central, inclination=inc)
    fallback = not usable.any()
    search_duration = float(np.median(central[detached] if detached.any() else central)) if fallback else float(np.median(duration[usable]))
    if not np.isfinite(search_duration) or search_duration <= 0:
        raise ValueError('Invalid central-duration fallback')
    amp = 0. if fallback else float(np.median(amplitude[usable]))
    details = dict(requested_draws=n,physical_draws=len(p),physical_draw_fraction=float(valid.mean()),
        covariance_basis=covariance_basis,covariance_validation=covariance_record,
        ref_epoch=epoch,foreground_branch='RV omega: primary behind, lens in front at nu+omega=pi/2.',
        time_system='Gaia TCB reference epoch converted to BTJD TDB; period rate converted to TDB.',
        wd_mass_draw_fraction=float(wd_mass.mean()),nsbh_mass_draw_fraction=float(nsbh_mass.mean()),
        low_mass_unmodelled_draw_fraction=float((m2<.3).mean()),
        gaia_geometry_fraction=float(geometry.mean()),
        wd_positive_transit_fraction=float(usable_wd.mean()),nsbh_positive_transit_fraction=float(usable_nsbh.mean()),
        transit_positive_fraction=float(usable.mean()),zero_usable_draws=fallback,
        search_duration_days=search_duration,duration_fallback_used=fallback,
        pulse_ppm=amp*1e6,central_point_lens_ppm=float(np.median(point_amplitude))*1e6,
        companion_mass_msun_median=float(np.median(m2)),
        period_days=number(row,prefix+'period')*TCB_RATE,
        period_error_days=number(row,prefix+'period_error')*TCB_RATE,
        interpretation=('Catalogue-Gaussian draw fractions, not companion-type probabilities. '
          'Zero usable draws do not reject the source or establish impossible geometry. '
          'Cold ordinary-WD radii are approximate; masses below 0.3 Msun lack a WD-radius model here. '
          'All sources, including unsupported mass/geometry draws, remain eligible for blind TESS searches.'))
    return sample, details


def build_target(row, n=4096):
    """Return (search target fields, NPZ arrays, prediction diagnostics)."""
    sample, diagnostics = sample_orbit(row, n=n)
    duration = diagnostics['search_duration_days']
    amplitude = diagnostics['pulse_ppm']/1e6
    probability = diagnostics['transit_positive_fraction']
    period = diagnostics['period_days']
    g = number(row,'phot_g_mean_mag')
    sigma = .0004*10**(.2*(g-10.5))
    snr = amplitude/sigma*np.sqrt(duration*48)
    repeated = snr*np.sqrt(max(1.,50/period))
    target = dict(source_id=row['source_id'], orbit_key=row['source_id']+'_S3',
        catalogue=row['astro_catalogue'],
        solution_type='AstroSpectroSB1' if row['astro_solution_type']=='AstroSpectroSB1' else 'SB1+Orbital',
        ra=row['ra'],dec=row['dec'],g_mag=g,
        period_days=period,period_error_days=diagnostics['period_error_days'],
        inclination_deg=number(row,'astro_inclination'),inclination_error_deg=number(row,'astro_inclination_error'),
        primary_mass_msun=number(row,'mass_flame'),primary_radius_rsun=number(row,'radius_flame'),
        primary_logg=number(row,'logg'),duration_days=duration,pulse_ppm=diagnostics['pulse_ppm'],
        transit_positive_fraction=probability,physical_draw_fraction=diagnostics['physical_draw_fraction'],
        gaia_geometry_fraction=diagnostics['gaia_geometry_fraction'],
        conditional_sampled_companion_mass_msun=diagnostics['companion_mass_msun_median'],
        lens_hypothesis='WD / NS / BH hypotheses; identity unconfirmed',mode='S3_RV_ASTRO',
        rough_snr=snr,rough_repeated_snr=repeated,
        preliminary_score=probability*min(1.,50/period)*min(1.,(repeated/8)**2),
        zero_usable_draws=diagnostics['zero_usable_draws'],duration_fallback_used=diagnostics['duration_fallback_used'],
        previously_assessed=False)
    return target, sample, diagnostics
