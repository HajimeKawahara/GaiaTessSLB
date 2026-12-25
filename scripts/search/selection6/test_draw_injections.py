import unittest

import numpy as np

from . import draw_injections as di, epoch_contrast as ec
from .chord_test import chord


class IndependentDrawTests(unittest.TestCase):
    def test_unequal_epoch_counts(self):
        truth=[dict(center_btjd=x) for x in [0.,1.,2.,3.,4.]]
        self.assertEqual(di.alignment([1.,2.,3.,4.1],truth,.25),(4,True))
        self.assertEqual(di.alignment([1.,2.,3.,4.15],truth,.25),(3,False))
        self.assertEqual(di.alignment([1.,2.,3.,4.1,6.,7.],truth,.25),(4,False))
        self.assertEqual(di.alignment([1.,1.01,1.02],truth,.25),(1,False))

    def test_integrated_signal(self):
        t=np.arange(-7.,7.,1./720.)
        y=np.sin(3.*t)*.0005
        cad=1./720.
        v=ec.series(t,y,cad)
        series=[(5,'direct',v)]
        params=dict(period_days=4.,center_btjd=0.,duration_days=.18,mu=.5,peak=1241.)
        before=di.perturb(series,params,0.)
        after=di.perturb(series,params,2.)
        self.assertIs(before,series)
        change=np.diff(after[0][2][1]-before[0][2][1])
        expected=2482.*sum(chord(t,c,.18,cad,.5) for c in (-4.,0.,4.))
        np.testing.assert_allclose(change,expected,rtol=1.e-7,atol=1.e-6)
        clocks=di.windows(series*2,4.,0.,.18,.5)
        self.assertEqual([q['cycle'] for q in clocks],[-1,0,1])
        self.assertTrue(all(abs(v['coverage']-1.)<1.e-9 for v in clocks))
        left=t[np.abs(t)>.2]
        series=[(6,'direct',ec.series(left,np.sin(left),cad))]
        self.assertEqual([v['cycle'] for v in di.windows(series,4.,0.,.18,.5)],[-1,1])

    def test_different_seed(self):
        seed=[1234567890123456789,20261223]
        trial=di.SeparateDraws()
        a=trial.random.default_rng(seed).normal(size=12)
        b=trial.random.default_rng(seed).normal(size=12)
        self.assertTrue(np.array_equal(a,b))
        self.assertFalse(np.array_equal(a,np.random.default_rng(seed).normal(size=12)))
        self.assertIs(trial.linalg,np.linalg)

    def test_preexisting(self):
        cases=[dict(group='one')]*4
        results=[]
        for scale in (0.,1.):
            for trigger,matched,already in [(1,1,True),(1,scale==1.,False),(0,1,False)]:
                results.append(dict(group='one',status='tested',trigger=bool(trigger),match=bool(matched),
                                    recovered=bool(trigger and matched),preexisting=already,scale=scale))
        item=next(r for r in di.summarize(cases,results) if r['group']=='one' and r['scale']==1.)
        self.assertEqual(item['selected'],4)
        self.assertEqual(item['trials'],2)
        self.assertEqual(item['injectable'],3)
        self.assertEqual(item['recovered'],1)
