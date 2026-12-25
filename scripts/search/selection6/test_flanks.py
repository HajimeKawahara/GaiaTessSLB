import unittest

import numpy as np
from scripts.pixels.tic52869343 import pulse

from .flanks import GRID, measure, assess, train
from .revisited import fit_shape


class NeighborTest(unittest.TestCase):
    def setUp(self):
        self.dt = .006
        self.time = np.arange(-1., 1., self.dt)
        self.width = .35
        self.apparent = np.array([.7, .3])*self.width
        self.signal = pulse(self.time, self.width, self.dt)
        self.dimming = pulse(self.time-self.apparent[0], self.apparent[1], self.dt)

    def value(self, center=0., delta=300.):
        flux = 1200. - 55.*self.time + 180.*self.time**2 + delta*self.signal - 2700.*self.dimming
        visit = dict(duration_days=self.width, center_btjd=center, noise_ppm=155., sector=1, cycle=int(center/10))
        return measure(self.time+center, 1e-6*flux, self.dt, visit, 10.)

    def test_biased_baseline(self):
        values = [self.value(10*n, 0.) for n in range(5)]
        results, visits, _ = assess(values)
        self.assertGreater(results['before'], 300.)
        self.assertAlmostEqual(results['after'], 0., places=6)
        self.assertEqual(len(visits),5)
        self.assertAlmostEqual(results['depth'],2700.,places=6)
        self.assertGreater(results['after_err'], results['before_err'])

    def test_real_increase(self):
        values = [self.value(10*n) for n in range(4)]
        results, visits, _ = assess(values)
        self.assertAlmostEqual(results['after'],300.,places=6)
        self.assertAlmostEqual(visits[0]['offset'],self.apparent[0])

    def test_no_leakage_from_test_cycle(self):
        values = [self.value(10*n) for n in range(3)]
        j = train(values)[0]
        values[0]['score'] = np.linspace(-400,400,len(GRID))
        values[0]['good'][:] = False
        self.assertEqual(j,train(values)[0])
        self.assertIsNone(train(values[:2])[1])
        self.assertEqual(assess(values[:2]),({},[],[]))

    def test_empty_coverage(self):
        self.assertIsNone(measure(self.time, self.time, self.dt, dict(center_btjd=-2., duration_days=.21), 5.))

    def test_profile(self):
        y = self.signal*2000 + np.random.default_rng(74).normal(0, 80, size=len(self.time))
        bright, _ = fit_shape(self.time, y, self.dt, 'pulse', 2)
        flare, _ = fit_shape(self.time, y, self.dt, 'flare', 2)
        self.assertLess(bright['loss'],flare['loss'])
        self.assertAlmostEqual(bright['height_ppm'],2000,delta=80)
        self.assertAlmostEqual(bright['duration'],self.width,delta=.02)
