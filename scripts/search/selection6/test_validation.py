"""Checks for the low-score companion table and independent audit."""
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np

from .weak_singles import consensus, expected, phase_volume, relevance
from .validate import precision_weighted, table
from .motion import spatial, coefficients
from .ccd import choose, flags
from .triage import camera_summary, union_flags


class AlignmentTests(unittest.TestCase):
    def test_zero_wrap_and_coincident_endpoints(self):
        lengths = phase_volume(np.array([0., .25, .25]), np.array([.125, .125, .125]))
        np.testing.assert_allclose(lengths, [.5, .25, .25, 0.])

    def test_nested_windows_and_common_rotation(self):
        center = np.array([-.49, .48, .01, 0., .7])
        radius = np.array([.02, .03, .03, .12, .17])
        volume = phase_volume(center, radius)
        t = (np.arange(10000) + .5) / 10000
        k = (abs((center[:, None] - t + .5) % 1 - .5) < radius[:, None]).sum(axis=0)
        np.testing.assert_allclose(volume, np.bincount(k, minlength=6)/len(t), atol=1.e-12)
        np.testing.assert_allclose(volume, phase_volume(center - .123, radius), atol=1.e-12)

    def test_timing_and_flux_must_work_together(self):
        z = dict(duration=np.ones(3), period=np.full(3, 100.), t0=np.array([0., 4., 0.]),
                 usable_wd=np.array([True, True, False]), usable_nsbh=np.array([False, False, True]),
                 amplitude_wd=np.array([.00001, .001, -.001]), amplitude_point=np.full(3, .001))
        near, white, massive, volume = consensus(z, 100., 1., 1100., 120.)
        np.testing.assert_array_equal(near, [False, False, True])
        self.assertFalse((near & white).any())
        self.assertEqual((near & massive).sum(), 1)
        np.testing.assert_allclose(volume, [.98, .02, 0])

    def test_tail_is_inclusive_and_counts_peaks(self):
        ranks, total = expected([(np.array([5., 8.]), np.array([.1, .2])),
                                (np.array([8.]), np.array([.3]))])
        self.assertAlmostEqual(total[np.searchsorted(ranks, 8.)], .5)
        self.assertAlmostEqual(total[np.searchsorted(ranks, 9.)], 0.)
        self.assertAlmostEqual(total[0], .6)
        self.assertAlmostEqual(float(relevance(5., 32, 32)), 25.)


class ComparisonTests(unittest.TestCase):
    def test_distinct_targets(self):
        target = dict(source_id='1', tic_id='101', xyz=np.array([1., 0., 0.]))
        refs = [dict(source_id=str(i), tic_id=t) for i, t in enumerate(
            ['103', '104', '101', '104', '104', '103', ''], 0)]
        delta = np.radians([.01, .5, .6, .4, .9, .2, .7])
        xyz = np.column_stack([np.cos(delta), np.sin(delta), np.zeros(len(refs))])
        selected = choose(target, refs, xyz)
        self.assertEqual([r['source_id'] for r, sep in selected], ['5', '3', '6'])

    def test_coincidence_is_counted_once(self):
        legacy = dict(source_id='1', event_id='z', sector=111, kind='single', btjd=1.1, width=.5,
                      common_positive=True, camera_n=13)
        current = {k: str(v) for k, v in legacy.items()}
        current.update(previous='True', bright='True', ccd_n='24', ccd_pos='7',
                       product_n='0', ccd_median='.35')
        union_flags(legacy, current)
        report = camera_summary([legacy])
        self.assertEqual(report['common_events'], 1)
        self.assertEqual(report['historical_common'], report['s6_common'])
        self.assertEqual(report['s6_ccd_pos'], 7)
        self.assertFalse(flags(dict(n=11, median=5., pos=10), 1))
        self.assertTrue(flags(dict(n=12, median=-.7, neg=0), -1))


class MovingSourceTests(unittest.TestCase):
    def test_separate_moving_and_static(self):
        t = np.linspace(-.25, .25, 64)
        star = np.array([.1, .2, .4, .2, .1])
        moving = np.exp(-.5*((np.arange(5)[None, :]-2-8*t[:, None])/.7)**2)
        projection = np.eye(5) - np.ones((5, 5))/5
        perp = spatial(projection, star)
        k = coefficients(perp, moving, t)
        image = moving * 1682 + np.cos(10*t[:, None]) * 9000 * star
        image += 721 * np.sin(t[:, None]) + t[:, None] * np.arange(5)
        self.assertAlmostEqual(np.sum(k * image), 1682.)
        self.assertAlmostEqual(np.sum(k * star), 0.)


class AuditTests(unittest.TestCase):
    def test_inverse_variance(self):
        result = precision_weighted([dict(amplitude_ppm='200', error_ppm='100'),
                                     dict(amplitude_ppm='-50', error_ppm='200')])
        self.assertAlmostEqual(result['ppm'], 150.)
        self.assertAlmostEqual(result['snr'], 1.5*np.sqrt(1.25))

    def test_same_double_kept_distinct(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'sources.csv'
            path.write_text('source_id\n2151064040113974272\n2151064040113974273\n')
            self.assertEqual(len(table(path)), 2)
            path.write_text('source_id\n2151064040113974272\n2151064040113974272\n')
            with self.assertRaises(AssertionError):
                table(path)


if __name__ == '__main__':
    unittest.main()
