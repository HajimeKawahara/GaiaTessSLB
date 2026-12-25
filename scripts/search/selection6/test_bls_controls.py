"""Independent tests for blind-period fit holdouts and null rotations."""
import unittest

import numpy as np
from . import bls_controls as null,bls_series as s


class PeriodControl(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(137)
        self.clock=dict(center=.358,period=3.83,width=.341)
        self.series=[]
        for j,start in enumerate([0.,25.,410.,712.]):
            t=np.arange(start,start+22.,.03)
            t=t[(t<start+10)|(t>start+10.51)]
            y=self.rng.normal(size=len(t))*.001
            self.series.append((t,y,.03,j+10))

    def test_groups(self):
        iso=list(s.groups(self.series))
        self.assertEqual(len(iso),7)
        for label,key,training,test in iso:
            keys={r[3] for r in training}
            exclude={r[3] for r in test}
            self.assertFalse(keys&exclude)
            self.assertEqual(keys|exclude,{10,11,12,13})
        _,_,train,block=iso[4]
        self.assertEqual([x[3] for x in block],[10,11])

    def test_pulses(self):
        test=self.clock
        p,c,w=test['period'],test['center'],test['width']
        phases=np.arange(100)/100.
        for curve in self.series:
            t,y,dt,_=curve
            z,sig,n=s.box(curve,test,phases)
            for i,phase in enumerate(phases):
                # Independent count, including boxes that wrap through phase zero.
                use=np.abs((t-c-phase*p+p/2)%p-p/2)<w/2
                self.assertEqual(np.sum(use),n[i])
                self.assertAlmostEqual(z[i]/sig[i],np.mean(y[use])-np.mean(y[~use]),places=8)
            y[abs((t-c+p/2)%p-p/2)<w/2]+=.003
        a=s.predict(self.series,test,test,1)
        b=s.predict(self.series,test,test,-1)
        self.assertGreater(a['snr'],8.)
        self.assertAlmostEqual(a['snr'],-b['snr'])
        self.assertAlmostEqual(a['ppm'],3000.,delta=350.)
        self.assertEqual(a['aligned'],a['cycles'])

    def test_resampling(self):
        t=np.concatenate([x[0] for x in self.series])
        y=np.concatenate([x[1] for x in self.series])
        for mode in null.SCHEMES:
            shifted,flux=null.translate(self.series,self.rng,mode,3.83)
            self.assertTrue(np.all(np.diff(shifted)>0.))
            if mode=='rotate':
                np.testing.assert_array_equal(t,shifted)
                np.testing.assert_array_equal(np.sort(y),np.sort(flux))
                self.assertGreater(np.std(y-flux),.001)
            else:
                self.assertGreater(np.max(abs(t-shifted)),.1)
                np.testing.assert_array_equal(y,flux)
                self.assertTrue(np.all(abs(t-shifted)<3.83/2))

    def test_direction(self):
        a=[]
        peak={}
        for k in (1,-1):
            for j,x in enumerate([1.,3.,5.,7.]):
                a.append(dict(source_id='5',tic_id='6',series='direct',sign=k,scheme='shift',replicate=j,score=x+k))
            peak['5','direct',k]=dict(score=5)
        result=list(null.summarize(peak,a))
        self.assertEqual([(v['ge'],v['opposite_ge']) for v in result],[(2,1),(1,2)])
        self.assertEqual([v['tail'] for v in result],[.6,.4])
