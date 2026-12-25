"""Numerical and data-contract checks for the observer-centered screen."""
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from astropy.time import Time

from . import crossings
from .motion import spatial,coefficients


class TestCrossing(TestCase):
    def test_state_clock(self):
        epoch = Time(2459000.,format='jd',scale='tdb')
        def reply(seconds):
            text = ('TESS (spacecraft) (-95) Earth (399)\n$$SOE\n'
                    f'{epoch.jd+seconds/86400:.10f},UT, 1,2,3,-4,5,-6,\n$$EOE')
            return dict(reply=dict(result=text))
        for seconds in [0.,.0432,-.0432]:
            with patch.object(crossings,'load',return_value=reply(seconds)):
                self.assertEqual(crossings.vec(None,epoch),'1,2,3,-4,5,-6')
        with patch.object(crossings,'load',return_value=reply(.5)):
            with self.assertRaises(AssertionError):
                crossings.vec(None,epoch)

    def test_response(self):
        stamp = dict(signature=dict(source='NASA/JPL Small-Body Identification API'))
        with self.assertRaises(AssertionError):
            crossings.table(stamp)
        self.assertFalse(crossings.table(dict(stamp,warning='no matching records')))
        rows = [[str(i),'','','','',str(d),'17.3','0','0'] for i,d in enumerate([60,42,2])]
        doc = dict(stamp,fields_second=['']*5+['Norm','Visual magnitude'],
                   data_second_pass=rows,n_second_pass=3)
        pairs = [r[0] for r in crossings.table(doc) if float(r[5])<=crossings.RADIUS]
        self.assertEqual(pairs,['2','1'])
        with self.assertRaises(AssertionError):
            crossings.table(dict(doc,n_second_pass=4))

    def test_constant_motion_rejects_stellar_flares(self):
        t = np.linspace(-.25,.25,41)
        x = np.arange(9)-4
        star = np.exp(-x**2/1.3)
        moving = np.exp(-(x[None,:]-t[:,None]*10)**2/1.3)
        power = np.sin(80*t)+4*np.exp(-t*t/.00001)
        scene = (np.outer(power,star)+.121*moving+np.outer(t,x**2)+x)
        projector = spatial(np.eye(9),star)
        k = coefficients(projector,moving,t)
        self.assertAlmostEqual(float(np.sum(k*scene)),.121,places=12)
        self.assertAlmostEqual(float(np.sum(k*np.outer(power,star))),0.,places=13)
        kr = coefficients(projector,moving[::-1],t)
        self.assertGreater(np.sum((k-kr)*scene),0.)
