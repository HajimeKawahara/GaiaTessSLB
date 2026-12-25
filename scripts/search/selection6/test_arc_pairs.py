"""Leakage of one signed pulse into the other's local baseline."""
import unittest
import numpy as np
from scripts.pixels.tic52869343 import pulse
from . import arc_leakage as model


class Responses(unittest.TestCase):
    def test_null(self):
        t=np.arange(-1.,1.,.005)
        h=pulse(t,.2,.005)
        e=pulse(t-.29,.25,.005)
        pc=np.random.default_rng(8).normal(size=(len(t),4))
        y=np.column_stack((t,290.*h-420.*e-80.*t,170.*h+870.*e+230.*pc[:,0],pc))
        v=model.condition(y,.005,0.,.2,.75,.29,.25)
        self.assertAlmostEqual(v[0]/v[4],290.-420.*v[8])
        self.assertAlmostEqual(v[1]/v[5],170.+870.*v[8])
        self.assertAlmostEqual(v[2]/v[6],290.)
        self.assertAlmostEqual(v[3]/v[7],170.)
        self.assertLess(v[8],0.)
        self.assertLess(v[6],v[4])
        self.assertIsNone(model.condition(y,.005,0.,.2,.75,0.,.2))
        far=model.condition(y,.005,0.,.2,.75,1.2,.2)
        self.assertEqual(far[8],0.)
        np.testing.assert_array_equal(far[:2],far[2:4])
