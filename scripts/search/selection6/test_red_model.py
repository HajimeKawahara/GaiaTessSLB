"""Noise fit, integration and analytic pulse-recovery checks."""
import unittest
from types import SimpleNamespace

import numpy as np
from scripts.pixels.tic52869343 import pulse
from . import red_model as model


class NoiseTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(467)
        self.w=.197
        self.c=.2
        self.p=17.
        delta=1./432
        t=np.arange(-12.,12.,delta)
        u=rng.normal(0.,1.,size=(len(t),8))
        y=rng.normal(0.,.04,len(t))+u[:,0]*.16+.1*np.sin(t*9.+.02)
        self.h=pulse(t-self.c,self.w,delta)
        self.x=SimpleNamespace(times=t,cad=delta,flux=y,components=u)

    def design(self,mask=None):
        return model.local(self.x,self.c,self.w,*model.sampling(self.x,self.p,self.w),mask)

    def test_invariant(self):
        mask=dict(masked=True,offset=-.28,span=.19)
        window=self.design(mask)
        noise=model.learn(window)
        ref=model.fit(window,noise,trace=True)
        self.x.flux+=self.h*.537
        fit=self.design(mask)
        k=model.learn(fit)
        after=model.fit(fit,k,trace=True)
        self.assertEqual(k,noise)
        self.assertGreater(k['ratio'],0.)
        self.assertAlmostEqual(after['rate']-ref['rate'],.537,places=9)
        self.assertAlmostEqual(after['err'],ref['err'])
        self.assertTrue((fit.h[fit.train]==0.).all())

    def test_normal_equations(self):
        w=self.design()
        k=dict(ratio=2.,length=.5,noise=.027)
        r=model.fit(w,k,True)
        K=(np.diag(w.e**2)+4.*model.ker(np.subtract.outer(w.t,w.t),.5))*.027**2
        X=np.column_stack([w.h,w.X])
        a=X.T@np.linalg.inv(K)
        self.assertAlmostEqual(r['rate'],(np.linalg.solve(a@X,a@w.y))[0])
        self.assertAlmostEqual(r['err'],np.sqrt(np.linalg.inv(a@X)[0,0]))

    def test_white(self):
        self.x.components[:,3]=self.x.components[:,2]
        w=self.design()
        k=dict(ratio=0.,length=0.,noise=.04)
        r=model.fit(w,k,True)
        X=np.column_stack([w.h,w.X])
        self.assertAlmostEqual(r['rate'],np.linalg.lstsq(X/w.e[:,None],w.y/w.e,rcond=1.e-10)[0][0])

    def test_sparse(self):
        self.assertIsNone(model.local(self.x,12.,self.w,.8,10))
        self.assertIsNone(model.local(self.x,16.,self.w,.8,10))

    def test_controls(self):
        self.x.flux+=2.1*self.h
        r,s=model.check(self.x,self.c,self.p,self.w,self.c,{},True)
        self.assertEqual(r['status'],'measured')
        self.assertGreater(r['comparisons'],30)
        self.assertGreater(r['snr'],10.)
        self.assertAlmostEqual(r['rate'],2.1,delta=.07)
        self.assertGreaterEqual(r['uncertainty'],r['err'])
        self.assertEqual(len(s['time']),r['samples'])


if __name__=='__main__':
    unittest.main()
