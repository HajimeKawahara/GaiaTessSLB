"""Recovery and sign of the fixed-time scene measurements."""
import unittest
from types import SimpleNamespace

import numpy as np
from scripts.pixels.tic52869343 import pulse
from . import profile_math as pm, differential as df, scene_fit as scene


class ShapeTests(unittest.TestCase):
    def setUp(self):
        t=np.arange(-12.,12.,1./144)
        self.w=.24
        rng=np.random.default_rng(642)
        y=rng.normal(0,.03,len(t))+pulse(t,self.w,1./144)
        self.a=SimpleNamespace(times=t,cad=1./144,flux=y,components=rng.normal(size=(len(t),8)))
        self.info=dict(test_id='test',sector=13,cycle=0,center_btjd=0.,sign=1)

    def profile(self,sign=1):
        return pm.contrast(self.a,pm.prepare(self.a),dict(self.info,sign=sign),1.,80.,self.w,0.)

    def test_match_photo(self):
        models,sides,bins=self.profile()
        a=self.a
        ctrl=df.stats(a,0.,80.,self.w,.75)
        raw=df.photo(a,0.,self.w,.75,ctrl)
        self.assertEqual(raw['status'],'measured')
        for mode in models:
            self.assertEqual(mode['status'],'measured')
            self.assertAlmostEqual(mode['pc4_eps'],1.,delta=.04)
        for method in pm.NAMES:
            for what in ('eps','err','snr'):
                key=method+'_'+what
                self.assertAlmostEqual(models[0][key],raw[key],places=7)
        self.assertTrue(all(min(s['pc4_left_snr'],s['pc4_right_snr'])>10 for s in sides))
        self.assertGreater(len(bins),55)

    def test_control(self):
        raw,_,_=self.profile()
        self.a.flux*=-1
        reverse,_,_=self.profile(-1)
        self.assertAlmostEqual(raw[1]['pc4_eps'],reverse[1]['pc4_eps'])
        self.assertEqual(reverse[1]['sign'],-1)
        self.assertLess(self.profile()[0][0]['pc4_eps'],-.9)

    def test_adjacent_dip(self):
        a=self.a
        a.flux-=2.*pulse(a.times+.29,.22,a.cad)
        pre,masked,ramp=self.profile()[0]
        self.assertTrue(masked['masked'])
        self.assertGreater(masked['excluded'],0)
        self.assertGreater(abs(pre['pc4_eps']-1.),.12)
        self.assertAlmostEqual(masked['pc4_eps'],1.,delta=.04)
        self.assertAlmostEqual(ramp['pc4_eps'],1.,delta=.04)

    def test_sloped_step(self):
        t=self.a.times
        self.a.flux+=3.*np.clip(t/self.w+.5,0.,1.)
        self.assertAlmostEqual(self.profile()[0][2]['pc4_eps'],1.,delta=.05)

    def test_duplicate_epoch(self):
        r=self.profile()[0][0]
        b=dict(r,pc4_err=2*r['pc4_err'])
        v=dict(r,cycle=2,sector=12,pc4_eps=0.,pc4_snr=0.)
        out=pm.combine([b,v,r],1.)
        self.assertTrue(r['selected'] and v['selected'] and not b['selected'])
        self.assertEqual(out['measured'],2)
        self.assertEqual(out['pc4_other'],0.)
        self.assertAlmostEqual(out['pc4_ppm'],.5*r['pc4_eps']*1.e6)

    def test_scene_injection(self):
        rng=np.random.default_rng(814)
        a=self.a
        a.noise=rng.uniform(.7,3.,36)
        a.proj=np.diag(1./a.noise)
        a.ref=np.ones(36)
        a.pixels=rng.normal(size=(len(a.times),36))
        design=rng.uniform(0.,1.,(36,4))
        x,r,_,_,_=scene.fit(a,design)
        curve=rng.normal(size=(len(a.times),4))
        curve[:,1:]*=20.
        a.pixels+=curve@design.T
        other,u,_,_,_=scene.fit(a,design)
        np.testing.assert_allclose(u-r,curve,atol=1.e-9)
        np.testing.assert_allclose(np.abs(x.components),np.abs(other.components),atol=1.e-8)


if __name__=='__main__':
    unittest.main()
