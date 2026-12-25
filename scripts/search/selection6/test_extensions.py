"""Regression tests for the extension searches and follow-up measurements."""
import unittest

import numpy as np

from scripts.pixels.tic52869343 import pulse
from .census import sector_set, yes
from .continuum import contrasts, measure
from .deep_eclipses import channels, clock
from .dip_masks import exclusion
from .extra import broad
from .faint_epochs import batches
from .repeat_objects import include
from .repeat_orbits import ordered
from .swept import nearest
from .swept_tracks import operator


class CoverageTests(unittest.TestCase):
    def test_bright_boundaries(self):
        data = dict(period_days=np.array([.5, 3000., .49, 2999., 5., 5., 5., 5.]),
                    phot_g_mean_mag=np.array([13., 10., 12., 13., 14., 9., 11., 11.]),
                    inclination_deg=np.array([90., 88., 89., 99., 90., 80., 85., 90.]),
                    sigma_inclination_deg=np.array([3., 3., 4., 9., 2., 3., 10., 2.]),
                    logg=np.array([3.5]*7+[3.49]))
        np.testing.assert_array_equal(broad(data), [True, False, False, True, False, False, False, False])

    def test_exact_source_keys(self):
        ids = ['1100000000000000001', '1100000000000000000', '1000000000000000000']
        self.assertEqual(float(ids[0]), float(ids[1]))
        self.assertEqual(batches(ids+ids, 2), [[ids[2], ids[1]], [ids[0]]])

    def test_labels_do_not_conflate_missing_and_false(self):
        self.assertTrue(yes('True'))
        self.assertFalse(yes('False'))
        with self.assertRaises(AssertionError):
            yes('')
        self.assertEqual(sector_set(''), set())
        self.assertEqual(sector_set('1 111 1751'), {1,111,1751})
        for label in ('0', '112', '31 6 31'):
            with self.assertRaises(AssertionError):
                sector_set(label)

    def test_constrained_fits(self):
        fits = {k: dict(chi2=20+i) for i,k in enumerate(['free','within','exact','central','edge_on'])}
        self.assertTrue(ordered(fits))
        fits['central']['chi2'] = 21.98
        self.assertFalse(ordered(fits))
        fits.pop('exact')
        self.assertTrue(ordered(fits))


class DimmingTests(unittest.TestCase):
    def test_protected_core(self):
        t = np.array([-.15, -.10, 0., .10, .11, .15, .39])
        np.testing.assert_array_equal(exclusion(t, .2, .14, .2),
                                      [False,False,False,False,True,True,False])

    def test_signal_and_dip(self):
        t = np.arange(-1., 1., .01)
        width = .18
        h = pulse(t, width, .01)
        y = 712*h + 117 + 200*t + 256*t*t - 7.e4*(abs(t-.23)<.09)
        out = channels(t, y[:,None], None, .01, width, .75, .10, .23)
        signal, norm, keep = out[0]
        self.assertAlmostEqual(signal/norm, 712., places=7)
        self.assertAlmostEqual(keep, 1.)
        self.assertIsNone(channels(t, y[:,None], None, .01, width, .75, .10, .02))

    def test_dip_ephemeris(self):
        period, center, dt = 7.134, 3.625, .002
        t = np.arange(0., 43., dt)
        phase = (t-center+.5*period)%period - .5*period
        y = 1.-.045*(abs(phase)<.070)
        rows = clock({}, {42:dict(time=t, sap=y, cad=dt)}, 'primary',
                     (center+.004, period+.001, .01, .105, .50))
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(v['full'] for v in rows))
        self.assertAlmostEqual(rows[0]['period_days'], period, delta=.0005)
        self.assertAlmostEqual(rows[0]['t0_btjd'], center, delta=dt)

    def test_both_continua(self):
        t = np.arange(-500,501)*.002
        flux = np.where(abs(t)<.09, 78., np.where(t>0., 44., 36.))
        val = contrasts(t, flux, .002, np.array([0., .88]), .2)
        np.testing.assert_allclose(val[0], [42., 34., 38.])
        self.assertTrue(np.isnan(val[1]).all())
        unavailable = measure(t, flux*np.nan, .002, [0.], np.array([.4]), .2, 4.)
        self.assertEqual(unavailable, [{}])


class MovingLightTests(unittest.TestCase):
    def test_boundary_and_stationary(self):
        self.assertEqual(nearest(45.,0.,-10.,0.,1.), (1.,35.))
        self.assertEqual(nearest(45.,0.,10.,0.,1.), (-1.,35.))
        self.assertEqual(nearest(3.,4.,0.,0.,20.), (0.,5.))
        self.assertEqual(nearest(6.,8.,3.,4.,4.), (-2.,0.))

    def test_overlapping_tracks(self):
        h = np.linspace(-.8,.8,33)
        x = np.arange(-4.,5.)[None,:]
        a = np.exp(-.5*(x-4*h[:,None])**2)
        b = np.exp(-.5*(x+2*h[:,None]+.8)**2)
        frames = 2.5*a+6.8*b+15.-2.3*h[:,None]+.15*h[:,None]**2*x
        op = operator(np.eye(9), [a,b], h, None)
        np.testing.assert_allclose(np.einsum('ntp,tp->n', op, frames), [2.5,6.8], atol=1.e-10)

    def test_queries_by_visit(self):
        v = dict(pc4_snr='', local_snr='2.')
        r = dict(sample='edge', period_days='10', new_source='True', tic_id='100000000',
                 warnings='', no_nss_solution='False')
        self.assertFalse(include(v, r))
        self.assertTrue(include(v, dict(r, sample='faint')))
        self.assertTrue(include(v, dict(r, no_nss_solution='True')))
        self.assertTrue(include(dict(v, pc4_snr='3.'), r))
        self.assertFalse(include(dict(v, pc4_snr='3.'), dict(r, warnings='dip')))


if __name__ == '__main__':
    unittest.main()
