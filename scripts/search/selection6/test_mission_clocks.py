"""Cross-program kernel tested against direct clock enumeration."""
from itertools import combinations
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import mission_kernel as mk,pair_kernel as pk,test_archival_pairs as ap


def reference(grids,period,sigma,sign,shifts,seeds,r):
    width=grids[0].width
    low=max(period*.5,period-3*sigma,width/.12)
    high=min(period*1.5,period+3*sigma)
    phase=[int(len(q.center)*shifts[q.sector][r]) for q in grids]
    peaks=[g.center[(k-phase[s])%len(g.center)] for s,k in seeds for g in (grids[s],)]
    best=pk.FLOOR
    recovered=0
    for i,j in combinations(range(len(peaks)),2):
        if grids[seeds[i,0]].sector>=0 or grids[seeds[j,0]].sector<0:
            continue
        a,b=peaks[i],peaks[j]
        u,v=sorted((a,b))
        for n in range(1,2+math.ceil((v-u+.5*width)/low)):
            p=min(max((v-u)/n,low),high)
            c=(u+v-n*p)/2.
            if low>high or width>=.12*p or abs(v-u-p*n)>.5*width:
                continue
            visits={}
            for j,g in enumerate(grids):
                end=g.start+g.step*(len(g.valid)-1)
                for t in range(math.floor((g.start-c)/p),math.ceil((end-c)/p)+1):
                    when=c+t*p
                    if when<g.start-1.e-9 or when>end+1.e-9 or t in visits:
                        continue
                    k=int(math.floor((when-g.start+1.e-9)/g.step+.5))
                    if not g.valid[k]:
                        continue
                    index=(g.index[k]+phase[j])%len(g.center)
                    visits[t]=(sign*g.scores[index,0],g.sector)
            if 0 not in visits or n not in visits or visits[0][1]>0 or visits[n][1]<0:
                continue
            if min(visits[0][0],visits[n][0])<2.:
                continue
            recovered+=1
            z=sorted(max(-12.,min(12.,h)) for h,_ in visits.values())
            result=min(sum(z)/math.sqrt(len(z)),math.sqrt(2./(len(z)-1))*sum(z[:-1]))
            for mission in (True,False):
                x=[max(-12.,min(12.,v)) for v,g in visits.values() if (g<0)==mission]
                result=min(result,math.sqrt(2./len(x))*sum(x))
            best=max(best,result-((p-period)/sigma)**2/8.)
    return best,recovered


class Joint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=TemporaryDirectory()
        cls.lib=mk.build(Path(cls.folder.name))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    grid=ap.PeakPairs.grid

    def test_distinct_anchors(self):
        rng=np.random.default_rng(113)
        grids=[self.grid(i-2,x,rng) for i,x in enumerate([-10.,0.,8.,17.])]
        for j,g in enumerate(grids):
            if g.sector>=0:
                g.sector+=1
                g.scores[:]=0.
        seeds,s,m,n=mk.peaks(grids,1)
        self.assertEqual(n,0)
        self.assertGreater(m,0)
        h=mk.search(self.lib,grids,(9.,1.),1,{g.sector:[0.,.5] for g in grids},seeds,s)
        self.assertTrue(np.all(h[:,0]==pk.FLOOR))

    def test_agree_both_missions(self):
        rng=np.random.default_rng(17)
        grids=[self.grid(i,x,rng) for i,x in zip([-9,-5,-2,1,4,8],[-18.,-16.,0.,8.,19.,24.])]
        for g in grids:
            g.scores[:]=0.
        grids[2].scores[30,0]=4.
        grids[3].scores[30,0]=15.
        seeds,s,m,n=mk.peaks(grids,1)
        self.assertEqual((m,n),(1,1))
        r=mk.search(self.lib,grids,(8.,.01),1,{g.sector:[0.] for g in grids},seeds,s)
        # Both earliest sections contain cycle -2. Count that epoch only once.
        self.assertEqual(r[0,6],4)
        self.assertAlmostEqual(r[0,0],mk.score([0.,4.],[15.,0.],0.),places=10)
        self.assertEqual(r[0,5],1)

    def test_joint_aliases_shifts_and_gaps(self):
        rng=np.random.default_rng(7324)
        grids=[self.grid(i,x,rng) for i,x in zip([-7,-5,-2,1,4,8],
                         [-1003.987,-10.,-7.,16.,54.512,66.875],strict=True)]
        shifts={g.sector:np.r_[0.,rng.uniform(0.,1.,6)] for g in grids}
        for sign in [1,-1]:
            seeds,s,m,n=mk.peaks(grids,sign)
            self.assertLessEqual(len(seeds),32)
            self.assertEqual(len(seeds),min(16,m)+min(16,n))
            self.assertTrue(all(j<3 for j,k in seeds[:min(16,m)]))
            for p,sigma in [(24.3,.621),(82.,.023)]:
                record=mk.search(self.lib,grids,(p,sigma),sign,shifts,seeds,s)
                for i,r in enumerate(record):
                    a,n=reference(grids,p,sigma,sign,shifts,seeds,i)
                    self.assertEqual(n,r[-1])
                    self.assertAlmostEqual(r[0],a,places=9)
                if p<25:
                    self.assertGreater(sum(record[:,-1]),0)
