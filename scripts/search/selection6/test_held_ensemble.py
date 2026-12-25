"""Synthetic aperture and time-contrast checks without target data."""
import unittest

import numpy as np

from scripts.pixels.tic52869343 import pulse
from . import held_apertures as ap,held_ensemble as ens


class HeldPhotometryTests(unittest.TestCase):
    def test_source_and_planar_sky(self):
        y,x=np.indices((9,9))
        pos=(4.31,3.63)
        f=np.exp(-.52*((x-pos[0])**2+(y-pos[1])**2)).ravel()
        f/=f.sum()
        noise=np.linspace(.8,1.3,x.size)
        signal=23.*f+(2.5-.7*x+.12*y).ravel()
        small,large=[ap.integrate(x.shape,pos,f,noise,r)[0] for r in ap.RADII.values()]
        np.testing.assert_allclose([small@signal,large@signal,(small-large)@signal],[23.,23.,0.],atol=1.e-10)
        self.assertGreater(abs((small-large)@np.roll(f,2)),.05)
        with self.assertRaises(ValueError):
            ap.integrate((5,5),(2.,2.),np.ones(25),np.ones(25),1.25)

    def test_time_filter(self):
        t=np.arange(-2.,2.,.005)
        c,w,h=.015,.23,1.05
        y=pulse(t-c,w,.005)*365.+100.*(1-t+t*t)
        op,norm=ens.matrix(t,.005,c,w,h)
        self.assertAlmostEqual(op@y/norm,365.)
        self.assertIsNone(ens.matrix(t[abs(t)<.1],.005,c,w,h))
        self.assertIsNone(ens.matrix(t[abs(t)>.09],.005,c,w,h))

    def test_off_time_scale(self):
        x=np.arange(24,dtype=float).reshape(12,2)
        original,units=ens.scores(x)
        x[0]=5000.
        later,sigma=ens.scores(x)
        np.testing.assert_allclose(units,sigma)
        np.testing.assert_allclose(original[1:],later[1:])
        self.assertGreater(later[0].min(),100.)
        with self.assertRaises(ValueError):
            ens.scores(np.zeros((8,2)))

    def test_same_quiet_subset(self):
        data=[]
        for key in ens.PRODUCTS:
            for i in range(4):
                r=dict(source_id='3',tic_id='7',test_id='abc',product=key,cycle=i,sector=i+3,
                       status='measured',common=float(i==2 and key=='projection'))
                for a in ('raw','trained','median'):
                    r[a+'_ppm']=10. if i!=2 else 100.
                    r[a+'_error']=5.
                data.append(r)
        outputs=list(ens.combine(data))
        self.assertEqual(len(outputs),4)
        for r in outputs:
            self.assertEqual(r['quiet'],3)
            self.assertAlmostEqual(r['quiet_ppm'],10.)
            self.assertAlmostEqual(r['raw_ppm'],32.5)
            self.assertAlmostEqual(r['quiet_away'],2.*np.sqrt(2.))
            self.assertAlmostEqual(r['quiet_z'],r['raw_away'])
