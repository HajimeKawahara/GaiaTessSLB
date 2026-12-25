"""Synthetic photometric checks for the independent Doppler diagnostic."""
import math
import unittest

import numpy as np
from .beam_math import solve
from .passbands import coefficient


class BeamTests(unittest.TestCase):
    def test_counts(self):
        for t in (4270.,8650.):
            x=np.arange(380.,1100.,3.)
            y=np.exp(-.5*((x-690.)/240.)**2)
            def photons(temp):
                return np.trapezoid(y/x**4/np.expm1(1.4387768775e7/(x*temp)),x)
            delta=.00001
            derivative=math.log(photons(t*math.exp(delta))/photons(t*math.exp(-delta)))/(2.*delta)
            self.assertAlmostEqual(derivative,coefficient((x,y),t),places=7)

    def test_annual(self):
        t=np.arange(1024,dtype=float)/2
        q=np.pi*2*t/128.
        b=300*np.sin(q)
        tide=np.cos(2*q)
        extra=np.column_stack([np.cos(q/2),np.sin(q/4)])
        y=1.e6+3*b+tide*200.+extra@np.array([342.,550.])
        obj=np.zeros(len(t))
        z,d=solve(t,y,np.full_like(y,140.),obj,b,tide,extra)
        self.assertEqual(z['status'],'measured')
        self.assertAlmostEqual(z['beta'],3.,delta=.002)
        self.assertAlmostEqual(z['tidal_ppm'],200.,delta=.2)
        self.assertEqual(z['blocks'],512)
        self.assertLess(z['cluster'],1.e-7)
        self.assertAlmostEqual(z['uncertainty'],z['formal'])

    def test_different_zero_points_and_outliers(self):
        t=np.arange(1024,dtype=float)
        b=310.*np.sin(t*math.pi/16.)
        group=np.repeat([1,2,3,4],256)
        y=group*(1.e6-5.*b)
        err=group*400.
        y[28:32]+=1.e6
        z,d=solve(t,y,err,group,b)
        self.assertEqual(z['status'],'measured')
        self.assertLess(abs(z['beta']+5.),.1)
        self.assertGreaterEqual(z['downweighted'],4)
        self.assertGreaterEqual(z['uncertainty'],z['cluster'])

    def test_rank(self):
        x=np.arange(80,dtype=float)
        base=np.ones_like(x)
        z,_=solve(x,base,base,base,base)
        self.assertEqual(z['status'],'rank')
