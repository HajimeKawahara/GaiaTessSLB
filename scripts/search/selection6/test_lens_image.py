"""Check the full temporal projection and spatial response on synthetic images."""
from types import SimpleNamespace
import unittest

import numpy as np

from . import lens_image as li,lens_curve as lc
from .chord_test import chord
from .difference_map import residual


class ImageTests(unittest.TestCase):
    def test_continuous_linear_image(self):
        rng=np.random.default_rng(1302)
        t=np.sort(rng.uniform(0.,11.5,1100))
        x=np.column_stack([t,np.sin(t),0.*t,np.cos(1.2*t),np.sin(3.*t)])
        c,_=lc.make(x,.01,(.18,1.4,2.5))
        g=lc.map_times(c,5,.22,.8,40.)
        when=g.center[len(g.center)//2]
        pulse=chord(t,when,.22,.01,.8)
        amp=rng.normal(0.,10.,11)
        y=pulse[:,None]*amp+lc.design(x)@rng.normal(0.,5.,(lc.design(x).shape[1],len(amp)))
        values,formal,_=li.operator(c,g,when,y)
        np.testing.assert_allclose(values[0],amp,atol=1.e-9)
        self.assertGreater(formal[0],0.)
        np.testing.assert_allclose(values[1+len(g.center)//2],amp,atol=1.e-9)

    def test_spatial_null(self):
        rng=np.random.default_rng(303)
        a=SimpleNamespace(shape=(5,5),noise=np.linspace(.6,1.,25))
        a0=li.flat(a)
        x=rng.normal(size=(250,25))
        y=rng.normal(size=(4,25))
        y[1]=.7*y[0]+.3*y[1]
        keep=np.arange(1,81)
        q=li.regularized(x,a0,np.arange(101,250),.25)
        np.testing.assert_allclose(q@np.ones(25),0.,atol=1.e-10)
        def measure(x):
            out=li.calibrate(x,np.ones(len(x)),y,1.e6,q,keep,local=True)
            return residual(out,0,1)[0]
        before=measure(x)
        x[0]+=123.*y[1]+48.*y[0]
        self.assertAlmostEqual((measure(x)-before)[0],48.,places=7)
