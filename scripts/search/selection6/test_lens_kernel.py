import math
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np

from . import lens_kernel as lk


class LensScores(unittest.TestCase):
    def test_mixture(self):
        for z in (-300.,-3.,0.,1.,8.,500.):
            c=.01/(math.pi*5)/(1.+(z/5)**2)
            normal=lambda d:.99/math.sqrt(2*math.pi)*math.exp(-.5*d*d)
            for h in (0.,1.5,6.,120.):
                self.assertAlmostEqual(lk.evidence(z,h),math.log((normal(z-h)+c)/(normal(z)+c)))

    def test_peak(self):
        rng=np.random.default_rng(560)
        tests=np.array([[10.,.2,.36],[10.2,.1,.12],[10.4,.1,.59],[22.,1.,.4]])
        maps=[]
        rolls={}
        for s in (1,7):
            times=np.arange(1.5*(s-1),1.5*(s-1)+9.,.05)
            n=len(times)
            g=SimpleNamespace(sector=s,start=times[0],step=.05,valid=np.ones(n,bool),
                    index=np.arange(n),scores=np.zeros((n,2)),y=rng.normal(size=n),error=rng.uniform(.6,1.2,n))
            maps.append(g)
            rolls[s]=np.r_[0.,rng.random(64)]
        opts=[(None,tests,None,maps,lk.contrasts(maps,h)) for h in (.6,1.6)]
        with tempfile.TemporaryDirectory() as tmp:
            lib=lk.build(Path(tmp))
            best=lk.winner(lib,opts,rolls)
        e=lk.rk.lookup(maps,tests)
        for trial in range(65):
            for col in (0,1):
                peak=np.full((2,3),-np.inf)
                for j,(_,_,_,_,v) in enumerate(opts):
                    for test in range(len(tests)):
                        a=[]
                        for m,_,i,r,n,_ in e:
                            if m==test:
                                s=maps[r].sector
                                a.append(v[r][(i+math.floor(rolls[s][trial]*n))%n,col])
                        if len(a)<2:
                            continue
                        for h,z in enumerate(lk.score(a,tests[test,2])[:2]):
                            if z>peak[h,0]:
                                peak[h]=z,test,j
                np.testing.assert_allclose(peak,best[trial,col],atol=1.e-12)
