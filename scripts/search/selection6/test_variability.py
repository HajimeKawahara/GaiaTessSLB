"""Out-of-window variability fits cannot learn an injected pulse."""
import unittest

import numpy as np

from scripts.pixels.tic52869343 import pulse
from .variability import predict,activity
from .rv import wrap
from .coherent_review import flanks


class ProtectedTests(unittest.TestCase):
    def test_no_training_on_signal(self):
        dt=.02
        t=1335.+np.arange(1400)*dt
        c,p,w=1338.,10.,.24
        x=np.sin(2*np.pi*1.74*t)*250+np.cos(2*np.pi*.44*t)*310
        y=x+np.random.default_rng(3).normal(0.,100.,len(t))
        stronger=y+1000.*pulse(wrap(t-c,p),w,dt)
        aa,a=predict(t,y,dt,c,p,w)
        bb,b=predict(t,stronger,dt,c,p,w)
        self.assertEqual(aa,bb)
        self.assertTrue(aa['withheld']>0)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
        self.assertLess(np.std(a[2]-x),np.std(x)/4.)
        before,_=activity(t,y,dt,1,[('test',c,p,w,False)])
        after,_=activity(t,stronger,dt,1,[('test',c,p,w,False)])
        self.assertEqual(len(before),12)
        for r,q in zip(before,after,strict=True):
            self.assertAlmostEqual(q['height']-r['height'],1000.,places=6)
            self.assertEqual(q['model'],r['model'])

    def test_two_sides(self):
        t=(np.arange(2600)+.5)*.01
        c,p,w=3.,8.,.24
        phase=wrap(t-c,p)
        y=np.zeros(len(t))
        y[abs(phase)<w/2]=.001
        y[(phase>0.6*w)&(phase<1.7*w)]=-.002
        r=flanks([(t,y,1,.01)]*2,p,c,w)
        self.assertEqual(r['flanks'],3)
        self.assertAlmostEqual(r['left_ppm'],1000.)
        self.assertAlmostEqual(r['right_ppm'],3000.)
        self.assertEqual(r['both_above'],3)
