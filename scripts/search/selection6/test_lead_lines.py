"""Calcium-line response and nuisance projection checks."""
import unittest
import numpy as np
from . import lead_lines as li
from . import rvs_score as score


class Composite(unittest.TestCase):
    def test_profile(self):
        x=np.linspace(-1.,1.,13)
        wave=li.gaia_rvs.WAVE
        base=score.TRIPLET[1]
        primary=-9.+27.*x
        secondary=-9.-41.*x
        c=(score.C*np.log(wave/base))/li.WINDOW
        cont=1.+x[:,None]*c*.01+(x[:,None]*c)**2*.005
        signal=cont-.5*score.lines(wave,primary,base)
        for e in (.0,.012,-.007):
            mixed=signal-e*score.lines(wave,secondary,base)
            inputs=li.whiten(mixed,np.ones_like(signal)*.05,primary,secondary[:,None],1,'baseline')
            for ok in (x>=-1.,abs(x)>.4):
                a,n,info=li.profile(inputs,ok)
                self.assertAlmostEqual(a[0]/n[0],e,places=9)
                self.assertAlmostEqual(info['injected'],e+.01,places=9)
                self.assertGreater(info['dof'],0)

    def test_project(self):
        rng=np.random.default_rng(44)
        a=rng.normal(size=(51,4))
        a=np.column_stack([a,a[:,0]+.65*a[:,3]])
        y=rng.normal(size=(51,3))
        r,k=li.residual(a,y)
        self.assertEqual(k,4)
        np.testing.assert_allclose(a.T@r,0.,atol=1.e-11)
        np.testing.assert_allclose(r,y-a@np.linalg.lstsq(a,y,rcond=1.e-10)[0],atol=1.e-11)
