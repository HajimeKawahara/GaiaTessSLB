"""Tests of the field regressors and same-visit comparison."""
import unittest
from types import SimpleNamespace

import numpy as np
from scripts.pixels.tic52869343 import contrast
from .repeat_images import prepare, orthogonal, regression, one, compile_summary


class RepeatImagesTests(unittest.TestCase):
    def test_arbitrary_target_flux_has_no_effect_on_regressors(self):
        rng = np.random.default_rng(11)
        t = np.linspace(-1.,1.,100)
        star = np.exp(-np.arange(-6,7)**2/1.9)
        data = rng.normal(size=(len(t),len(star)))
        noise = np.linspace(.2,1.5,len(star))
        shift = np.exp(-np.abs(t-.2)*25)*600.
        a = orthogonal(data,star,noise)
        b = orthogonal(data+np.outer(shift,star),star,noise)
        np.testing.assert_allclose(a,b,atol=1.e-11)

    def test_unit_response_and_precision(self):
        rng = np.random.default_rng(2)
        t = np.arange(-1.,1.,1./144)
        c = 0.
        h = np.sin(t*5.)
        a = SimpleNamespace(times=t,cad=1./144,stable=(t<0.),level=800.)
        a.flux = 8*t+.2+3*t*t + 140.*h
        a.components = rng.normal(size=(len(t),8))
        a.components[:,1] = h
        m,counts = contrast(t,c,a.cad,.18,.7)
        a.flux[m.sl] += 851.*m.h
        val = regression(m,a.flux,a.components)
        np.testing.assert_allclose(val[1:,0],851.,atol=1.e-8)
        self.assertTrue(np.all(np.diff(val[:,1])<=1.e-9))
        ctrl = dict(bias=np.ones(3),scale=np.ones(3)*10.,values=np.zeros((31,3)),time=np.arange(31))
        row,_ = one(a,dict(center_btjd=c),ctrl,.18,.7)
        self.assertEqual(row['status'],'measured')
        self.assertAlmostEqual(row['pc4_height'],851.)
        self.assertAlmostEqual(row['pc4_ppm']+row['pc4_offset'],851.)
        self.assertAlmostEqual(row['pc4_ppm']/row['pc4_snr'],row['pc4_error'])
        self.assertLess(row['stable_core'],counts['core'])

    def test_identical_field_variation_is_uninformative(self):
        t = np.arange(-1.,1.,1./144)
        m,_ = contrast(t,0.,1./144,.18,.7)
        comps = np.zeros((len(t),8))
        comps[m.sl,0] = m.h
        self.assertIsNone(regression(m,np.ones_like(t),comps))

    def test_small_frame_count(self):
        rng = np.random.default_rng(9)
        t = np.arange(55)
        u = np.exp(-np.arange(-5,6)**2)
        a = SimpleNamespace(raw=(t,rng.normal(size=(len(t),11))),prf=u,t=t[1:],ref=np.zeros(11),
                            op=dict(prf=[u/(u@u)]),noise=np.ones(11),units=1.e6)
        prepare(a)
        self.assertEqual(a.components.shape,(len(t),8))
        self.assertEqual(a.stable.sum(),54)
