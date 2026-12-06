"""Independent physical and numerical checks; run python -m joint_slb.test_model.

The ppm thresholds measure integration accuracy within the documented
inverted-transit approximation, not the error of that approximation itself.
"""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import brentq
from .model import (EPOCH, AU_KMS, C_AUDAY, derived, orbit,
                    apparent_positions, radial_velocity, blocked_flux, light_curve)
from .wd import radius_solar, flux_ratio

METRICS = {}


def example():
    return dict(period=79.60225, lambda0=np.pi/2, h=0., k=0., node=0.,
                cosi=.00135, m1=1.031, m2=.6233, r1=.939, t1=5522.,
                t2=7000., gamma=49.7, q1=.4, q2=.35, parallax=8.1428,
                third_light=0.)


def circle_overlap(z, k):
    """Analytic two-circle intersection, normalized to the unit disk area."""
    z, k = np.broadcast_arrays(np.asarray(z, float), np.asarray(k, float))
    area = np.zeros_like(z)
    inside = z <= np.abs(1-k)
    area[inside] = np.minimum(1, k[inside])**2
    partial = (z > np.abs(1-k)) & (z < 1+k)
    a, b = z[partial], k[partial]
    A = np.arccos(np.clip((a*a+1-b*b)/(2*a), -1, 1))
    B = np.arccos(np.clip((a*a+b*b-1)/(2*a*b), -1, 1))
    radical = np.maximum(0, (-a+1+b)*(a+1-b)*(a-1+b)*(a+1+b))
    area[partial] = (A+b*b*B-.5*np.sqrt(radical))/np.pi
    return area


class ModelValidation(unittest.TestCase):
    def test_uniform_disk_analytic_overlap(self):
        small_errors = []
        all_errors = []
        for k in [0., .001, .013, .025, .2, .8, 1., 1.5]:
            z = np.r_[0., np.linspace(max(0, abs(1-k)-.05), 1+k+.05, 401)]
            error = np.max(abs(blocked_flux(z, k, n=96)-circle_overlap(z, k)))
            all_errors.append(error)
            if k <= .025:
                small_errors.append(error)
        METRICS['small_occultor_overlap_max_error_ppm'] = max(small_errors)*1e6
        METRICS['all_overlap_max_error_ppm'] = max(all_errors)*1e6
        self.assertLess(max(small_errors), .02e-6)
        self.assertLess(max(all_errors), 1e-6)

    def test_zero_and_small_radius_limits(self):
        z = np.linspace(0, 2, 51)
        np.testing.assert_array_equal(blocked_flux(z, 0., .4, .2), np.zeros_like(z))
        np.testing.assert_allclose(blocked_flux([0., .2, .6], .001, n=96), 1e-6, atol=1e-11, rtol=0)
        self.assertAlmostEqual(float(blocked_flux(0., 2., .4, .2)), 1., places=13)
        self.assertEqual(float(blocked_flux(1.1, .05, .4, .2)), 0.)

    def test_limb_darkening_small_occulter(self):
        # For a very small disk, occulted flux/area tends to local I/<I>.
        z = np.array([0., .2, .5, .8])
        u1, u2, k = .4, .2, .0001
        mu = np.sqrt(1-z*z)
        expected = (1-u1*(1-mu)-u2*(1-mu)**2)/(1-u1/3-u2/6)
        np.testing.assert_allclose(blocked_flux(z, k, u1, u2, 96)/k**2, expected, atol=1e-6, rtol=0)

    def test_rv_is_primary_velocity_away(self):
        p = example();p.update(h=.15, k=-.12, node=.8, cosi=.2)
        t = EPOCH+np.linspace(-.4, .6, 47)*p['period'];step=1e-4
        d = derived(p)
        dz = (orbit(t+step, p)[0][:, 2]-orbit(t-step, p)[0][:, 2])/(2*step)
        geometric = d['a_au']*d['B']*dz*AU_KMS
        error = np.max(abs(radial_velocity(t, p, light_time=False)-p['gamma']-geometric))
        METRICS['rv_geometric_derivative_max_error_kms'] = float(error)
        self.assertLess(error, 2e-6)

    def test_retarded_conjunction_and_rv_sign(self):
        p = example();p['cosi'] = 0.;d = derived(p)
        def relative_x(t):
            one, two = apparent_positions(t, p, d, light_time=True)
            return float(one[0]-two[0])
        pulse = brentq(relative_x, EPOCH-.01, EPOCH+.01, xtol=1e-11)
        secondary = brentq(relative_x, EPOCH+p['period']/2-.01, EPOCH+p['period']/2+.01, xtol=1e-11)
        expected_primary = (2*d['B']-1)*d['a_au']/C_AUDAY
        expected_separation = p['period']/2+2*(1-2*d['B'])*d['a_au']/C_AUDAY
        self.assertAlmostEqual(pulse-EPOCH, expected_primary, delta=1e-7)
        self.assertAlmostEqual(secondary-pulse, expected_separation, delta=2e-7)
        one, two = apparent_positions(pulse, p, d)
        self.assertGreater(one[2], two[2])  # WD is nearer the observer.
        before, after = radial_velocity([EPOCH-.02, EPOCH+.02], p)
        self.assertGreater(before, p['gamma']);self.assertLess(after, p['gamma'])
        crossing = brentq(lambda t:float(radial_velocity(t, p)-p['gamma']), EPOCH-.01, EPOCH+.01)
        self.assertAlmostEqual(crossing-EPOCH, d['a_au']*d['B']/C_AUDAY, delta=1e-7)
        METRICS['binary_light_travel_primary_shift_seconds'] = (pulse-EPOCH)*86400
        METRICS['binary_light_travel_secondary_minus_half_period_seconds'] = (secondary-pulse-p['period']/2)*86400

    def test_temperature_couples_radius_pulse_and_secondary(self):
        cold = example();cold['t2']=6000.
        warm = dict(cold, t2=20000.)
        self.assertGreater(radius_solar(warm['m2'], warm['t2']), radius_solar(cold['m2'], cold['t2']))
        t = np.array([EPOCH, EPOCH+cold['period']/2])
        fc = light_curve(t, cold, light_time=False)
        fw = light_curve(t, warm, light_time=False)
        self.assertGreater(fc[0], 1.);self.assertGreater(fw[0], 1.)
        self.assertLess(fw[0], fc[0]);self.assertLess(fw[1], fc[1])
        f = flux_ratio(cold['m1'],cold['r1'],cold['t1'],cold['m2'],cold['t2'])
        self.assertAlmostEqual(1-fc[1], f/(1+f), delta=2e-8)
        METRICS['temperature_coupling_test_K'] = [6000., 20000.]
        METRICS['temperature_coupling_primary_ppm'] = ((np.array([fc[0],fw[0]])-1)*1e6).tolist()
        METRICS['temperature_coupling_secondary_ppm'] = ((1-np.array([fc[1],fw[1]]))*1e6).tolist()

    def test_radial_and_exposure_quadrature_convergence(self):
        p = example();t=EPOCH+np.linspace(-.17,.17,501)
        hi = light_curve(t,p,oversample=1,nrad=384,light_time=False)
        lo = light_curve(t,p,oversample=1,nrad=48,light_time=False)
        radial_error = np.max(abs(hi-lo))*1e6
        METRICS['radial_48_vs_384_max_error_ppm'] = float(radial_error)
        self.assertLess(radial_error,.02)
        exposure_errors={}
        for minutes in [10,30]:
            reference=light_curve(t,p,minutes/1440,oversample=127,nrad=192,light_time=False)
            model=light_curve(t,p,minutes/1440,oversample=31,nrad=48,light_time=False)
            error=np.max(abs(model-reference))*1e6
            exposure_errors[str(minutes)] = float(error)
            self.assertLess(error,.2)
        METRICS['exposure_31_vs_127_max_error_ppm_by_minutes'] = exposure_errors


def main():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ModelValidation)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    root=Path(__file__).resolve().parents[1]
    out=root/'results/full_sample/candidate_272090787/joint_model'
    out.mkdir(parents=True,exist_ok=True)
    record={'status':'passed' if result.wasSuccessful() else 'failed','tests_run':result.testsRun,
            'failures':len(result.failures),'errors':len(result.errors),'metrics':METRICS,
            'limitations':['Numerical ppm convergence is conditional on the small-Einstein-radius inverted-transit approximation; exact finite-source lensing was not tested.',
                           'Exposure-convergence scan uses the representative TIC 272090787 parameters, not a global parameter-space guarantee.'],
            'code_sha256':{f:hashlib.sha256((root/f).read_bytes()).hexdigest() for f in ['joint_slb/model.py','joint_slb/wd.py','joint_slb/test_model.py']}}
    (out/'validation.json').write_text(json.dumps(record,indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
