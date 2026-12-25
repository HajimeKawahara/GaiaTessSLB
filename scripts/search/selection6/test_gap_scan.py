"""Compare the accelerated Gaia phase test with unbinned direct sums."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import gap_scan as scan


def brute(t,z,models,shifts):
    out=np.full((4,len(shifts)),scan.FLOOR)
    totals=np.zeros(2,dtype=int)
    best=np.full(4,-1,dtype=int)
    for n,(p,c,w) in enumerate(models):
        for j,x in enumerate(shifts):
            diff=(t-c)/p-x
            full=np.rint(diff).astype(int)
            hit=abs(diff-full)<.5*(w/p)
            if not hit.any():
                continue
            values=np.array([np.mean(z[hit&(full==k)]) for k in np.unique(full[hit])])
            m=len(values)
            if j==0:
                totals[0]+=1
                totals[1]+=m>=2
            raw=[max(values),-min(values),scan.FLOOR,scan.FLOOR]
            if m>=2:
                for u,v in enumerate([values,-values]):
                    raw[2+u]=min(sum(v)/np.sqrt(m),np.sqrt(2)*(sum(v)-max(v))/np.sqrt(m-1))
            for k,score in enumerate(raw):
                if score>out[k,j]:
                    out[k,j]=score
                    if not j:
                        best[k]=n
    return out,best,totals


class GaiaSparseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.lib=scan.build(Path(cls.tmp.name))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self,t,z,models,shifts):
        expected=brute(t,z,models,shifts)
        actual=scan.scan(self.lib,t,z,models,shifts)
        for x,y in zip(expected,actual):
            np.testing.assert_allclose(x,y,atol=1.e-10)

    def test_bounds(self):
        t=np.asarray([-10.125,-10.,-9.875,-8.,-.0000004,.0000002,.124,9.95,10.,20.])
        z=np.arange(len(t),dtype=float)-3.
        models=np.asarray([[10.,0.,.25],[10.,.02,.15],[9.99,-10.,.31]])
        shifts=np.asarray([0.,.98,.77,.99,.013,.000001,.1,.99999999999,.00000000001])
        self.check(t,z,models,shifts)

    def test_empty(self):
        for n in (0,2):
            self.check(np.arange(n),np.arange(n),np.empty((0,3)),np.asarray([0.,.2,.5]))
        self.check(np.empty(0),np.empty(0),np.asarray([[3.,1.,.2]]),np.asarray([0.,.2,.5]))

    def test_random(self):
        rng=np.random.default_rng(790)
        p=rng.uniform(1.,180.,size=23)
        c=rng.uniform(-1000.,1000.,size=len(p))
        models=np.column_stack([p,c,p*rng.uniform(.001,.119,len(p))])
        t=np.sort(rng.uniform(-2000.,1500.,size=198))
        z=rng.normal(size=len(t))
        self.check(t,z,models,np.r_[0.,rng.random(119)])
