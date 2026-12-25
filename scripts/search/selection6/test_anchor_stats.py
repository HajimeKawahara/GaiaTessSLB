"""Direct enumerations for the shifted, fixed-event period scan."""
import unittest

import numpy as np
from . import anchor_stats as calc


class AnchorSearchTests(unittest.TestCase):
    def test_endpoints(self):
        p=calc.period_grid(100.,2.,.4,1040.)
        self.assertEqual(p[0],96.)
        self.assertEqual(p[-1],104.)
        self.assertEqual(p[len(p)//2],100.)
        self.assertLessEqual(np.max(np.diff(p))*11,.048+1.e-9)
        np.testing.assert_array_equal(calc.period_grid(10.,0.,1.,100.),[10.])

    def test_gap_seed_cycle(self):
        t=np.arange(90.,111.)
        z=np.arange(len(t),dtype=float)
        z[1]=np.nan
        ps=np.array([9.,10.])
        a=list(calc.pieces(2,100.,ps,(t,z,.4)))
        b=list(calc.pieces(1,100.,ps,(t,z,.5)))
        entries=list(calc.unique(a+b,len(ps)))
        self.assertEqual([q.sector for q in entries],[1,1])
        self.assertEqual([q.cycle for q in entries],[-1,1])
        self.assertEqual(len(calc.at_peak(entries,0,100.,9.)),1)
        events=calc.at_peak(entries,1,100.,10.)
        self.assertEqual([q['observed'] for q in events],[0.,20.])

    def test_independent_slow(self):
        t=np.arange(5.,55.,.5)
        z=np.sin(t*.25)+np.cos(t*.817)
        z[[8,14,22,29,50]]=np.nan
        p=np.arange(7.,17.,.8)
        pieces=list(calc.pieces(1,5.,p,(t,z,.1)))
        pieces+=list(calc.pieces(2,5.,p,(t+50,z[::-1],.1)))
        blocks=list(calc.unique(pieces,len(p)))
        rng=np.random.default_rng(41820)
        rolls={s:np.r_[0.,rng.random(51)] for s in [1,2]}
        chosen,top,tally=calc.maxima(blocks,len(p),rolls,52)
        for i in range(52):
            expected={k:[] for k in top}
            for j,period in enumerate(p):
                records=[]
                for b in blocks:
                    if j not in b.periods:
                        continue
                    idx=list(b.periods).index(j)
                    at=(b.location[idx]+int(rolls[b.sector][i]*len(b.scores)))%len(b.scores)
                    records.append(b.scores[at])
                self.assertEqual(len(records),tally[j])
                for name,sign,repeat in [('bright',1.,'repeat'),('dim',-1.,'eclipse')]:
                    full=np.asarray(records)*sign
                    all_value=sum(full)/np.sqrt(len(full))
                    drop=sum(sorted(full)[:-1])/np.sqrt(len(full)-1)
                    expected[name].append(all_value)
                    expected[repeat].append(min(all_value,np.sqrt(2.)*drop))
            for k,v in expected.items():
                self.assertAlmostEqual(max(v),top[k][i])
                if not i:
                    best=chosen[k]
                    rows=calc.at_peak(blocks,best,5.,p[best])
                    result=calc.describe(k,rows)
                    self.assertAlmostEqual(result['merit'],max(v))

    def test_sparse(self):
        self.assertEqual(calc.maxima([],7,{},5)[1],{})
        b=calc.Block(3,np.array([0]),1,np.array([1]),np.array([-3.,2.]),np.array([108.]),.5)
        choice,top,n=calc.maxima([b],3,{3:np.array([0.,.6])},2)
        self.assertEqual(set(choice),{'bright','dim'})
        np.testing.assert_allclose(top['bright'],[2.,-3.])
        np.testing.assert_allclose(top['dim'],[-2.,3.])
        np.testing.assert_array_equal(n,[1,0,0])


if __name__=='__main__':
    unittest.main()
