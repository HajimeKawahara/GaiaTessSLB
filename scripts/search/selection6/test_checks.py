"""Tests for the repeat checks and aperture-to-TIC flux comparison."""
import math
import unittest

from .flux_scale import combine, convert, expected
from .repeat_support import flags, tally, value


def point(magnitude, contrast=1000., sector=1):
    return dict(tmag=magnitude, sector=sector, cycle=sector-1, reason='measured',
                fixed_baseline_eps=4., median_baseline_eps=2.,
                fixed_ppm=contrast, median_ppm=2*contrast,
                fixed_error=250., median_error=500.)


def clock(sid, z=2., wings=2., cost=9., known=False, converged=True):
    return dict(source_id=sid, new_source=str(not known), no_nss_solution=str(not known),
                masked_other_snr=z, both_sides_snr=wings, both_other_snr=1.,
                fixed_delta=cost, orbit_converged=converged)


class ApertureTest(unittest.TestCase):
    def test_inverse_scale(self):
        self.assertAlmostEqual(expected(20.44), 1.)
        self.assertAlmostEqual(expected(15.44), 100.)
        a = point(17.94)
        r = convert(a)
        self.assertEqual(a, point(17.94))
        for method, ratio in [('fixed', .4), ('median', .2)]:
            self.assertAlmostEqual(r[method+'_delta_eps'], .004)
            self.assertAlmostEqual(r[method+'_sigma_eps'], .001)
            self.assertAlmostEqual(r[method+'_total_ratio'], ratio)
            self.assertAlmostEqual(r[method+'_target_ppm'], 400.)
            self.assertAlmostEqual(r[method+'_target_error'], 100.)

    def test_missing(self):
        bad = dict(reason='lost pixels')
        self.assertEqual(convert(bad), bad)
        v = convert(point(None))
        self.assertAlmostEqual(v['median_delta_eps'], .004)
        self.assertNotIn('median_target_ppm', v)
        self.assertEqual(combine(dict(tmag=None),[v, bad]),
                         dict(tmag=None, visits=2, measured=1))

    def test_sign_and_uncertainty(self):
        q = dict(tmag=20.44, point_q995_ppm=1200.)
        v = [convert(point(q['tmag'], sector=s)) for s in (1,2)]
        result = combine(q, v)
        self.assertAlmostEqual(result['median_ppm'], 4000.)
        self.assertAlmostEqual(result['fixed_err'], 1000./math.sqrt(2))
        self.assertAlmostEqual(result['fixed_stress'], (4000.-1000.*math.sqrt(2))/(1200.*10**.2))
        self.assertTrue(result['both_high'])
        v[1] = convert(point(q['tmag'], contrast=-1000., sector=2))
        mixed = combine(q, v)
        self.assertAlmostEqual(mixed['median_ppm'], 0.)
        self.assertFalse(mixed['both_high'])
        self.assertNotIn('both_high', combine(dict(q, point_q995_ppm=None), v))

    def test_both_sky_models(self):
        q = dict(tmag=20.44, point_q995_ppm=1200.)
        v = [convert(dict(point(q['tmag'], sector=s), median_ppm=100.)) for s in (1,2)]
        result = combine(q, v)
        self.assertGreater(result['fixed_stress'], 1.)
        self.assertLess(result['median_stress'], 1.)
        self.assertFalse(result['both_high'])


class DiagnosticTest(unittest.TestCase):
    def test_combine_same_clock(self):
        rows = [clock('a', wings=1.), clock('a', z=1.), clock('b', known=True),
                clock('b', known=True), clock('c', cost=9.01), clock('d')]
        z = tally(rows, 2., 9.)
        self.assertEqual((z['all_sources'],z['all_clocks']), (4,6))
        self.assertEqual((z['sides_sources'],z['sides_clocks']), (3,4))
        self.assertEqual((z['combined_sources'],z['combined_clocks']), (2,3))
        self.assertEqual((z['extra_sources'],z['extra_clocks']), (2,3))
        self.assertEqual(z['new_sources'], 1)
        self.assertEqual(z['listed_clocks'], 2)
        self.assertEqual(z['no_nss_sources'],1)
        self.assertEqual(tally(rows, 1., 16.)['combined_sources'], 4)

    def test_finite_and_missing(self):
        self.assertIsNone(value(dict(x=''), 'x'))
        self.assertIsNone(value({}, 'x'))
        self.assertEqual(value(dict(x='0.'), 'x'), 0.)
        for x in ['nan','inf','-inf']:
            with self.assertRaises(AssertionError):
                value(dict(x=x), 'x')
        self.assertEqual(flags(clock('a', z=None, wings=None, cost=None), 2., 9.),
                         (False, False, False))
        self.assertFalse(flags(clock('a', cost=-.01), 2., 9.)[2])
        self.assertTrue(flags(clock('a', cost=-1.e-7), 2., 9.)[2])
        self.assertFalse(flags(clock('a', converged=False), 2., 9.)[2])

    def test_exclusivity(self):
        with self.assertRaises(AssertionError):
            tally([clock('a'),clock('a', known=True)], 2., 9.)
