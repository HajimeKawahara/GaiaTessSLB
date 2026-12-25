"""Reference tests for period pairing and the two earlier space missions."""
from itertools import combinations
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from . import OUT
from . import kepler_targets as kt,kepler_light as kl,kepler_raw as raw
from . import kepler_events as ke,pair_kernel as pk


def reference(grids,period,sigma,sign,shifts,seeds,r):
    width=grids[0].width
    low=max(period*.5,period-3*sigma,width/.12)
    high=min(period*1.5,period+3*sigma)
    phase=[int(len(q.center)*shifts[q.sector][r]) for q in grids]
    peaks=[g.center[(k-phase[s])%len(g.center)] for s,k in seeds for g in (grids[s],)]
    best=pk.FLOOR
    recovered=0
    for a,b in combinations(peaks,2):
        u,v=sorted((a,b))
        m=max(1,math.floor((v-u)/period+.5))
        for n in range(max(m-1,1),m+2):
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
                    visits[t]=sign*g.scores[index,0]
            if min(visits.get(0,0.),visits.get(n,0.))<2.:
                continue
            recovered+=1
            z=sorted(max(-12.,min(12.,h)) for h in visits.values())
            result=min(sum(z)/math.sqrt(len(z)),math.sqrt(2./(len(z)-1))*sum(z[:-1]))
            best=max(best,result-((p-period)/sigma)**2/8.)
    return best,recovered


class PeakPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder=TemporaryDirectory()
        cls.lib=pk.build(Path(cls.folder.name))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def grid(self,s,first,rng):
        t=first+np.arange(384)/64.
        valid=np.ones(384,bool)
        valid[151:171]=False
        x=rng.normal(0.,.72,valid.sum())
        x[37::59]=rng.uniform(3.,7.,len(x[37::59]))
        x[11::63]=-rng.uniform(3.,7.,len(x[11::63]))
        x[214]=99.
        return SimpleNamespace(sector=s,step=1./64.,width=.25,start=first,valid=valid,
                              index=valid.cumsum()-1,center=t[valid],scores=np.column_stack((x,-x)))

    def test_full_kernel_against_independent_orbits(self):
        rng=np.random.default_rng(91)
        grids=[self.grid(i,t,rng) for i,t in enumerate((-1003.987,13.875,15.393,52.627))]
        shifts={g.sector:np.r_[0.,rng.uniform(0.,1.,15)] for g in grids}
        for sign in (1,-1):
            seeds,eligible=pk.peaks(grids,sign)
            self.assertLessEqual(eligible,24)
            result=pk.search(self.lib,grids,(19.62,.527),sign,shifts,seeds)
            for i,r in enumerate(result):
                a,n=reference(grids,19.62,.527,sign,shifts,seeds,i)
                self.assertEqual(n,r[-1])
                self.assertAlmostEqual(r[0],a,places=9)
            self.assertGreater(sum(result[:,-1]),0.)

    def test_half_width_tolerance_and_edge(self):
        rng=np.random.default_rng(11)
        grids=[self.grid(i,i*7.,rng) for i in range(2)]
        for g in grids:
            g.scores[:]=0.
            g.scores[0,0]=4.
            g.scores[-1,0]=3.
        seeds,n=pk.peaks(grids,1)
        self.assertEqual(n,4)
        shifts={h:np.array([0.]) for h in (0,1)}
        good=pk.search(self.lib,grids,(7.,.00002),1,shifts,seeds)[0]
        self.assertAlmostEqual(good[0],4*math.sqrt(2.))
        self.assertEqual(good[6],2)
        self.assertEqual(good[7],2)
        bad=pk.search(self.lib,grids,(8.,.00002),1,shifts,seeds)[0]
        self.assertEqual(bad[0],pk.FLOOR)

    def test_one_peak_is_not_a_repeat(self):
        g=self.grid(0,-10.,np.random.default_rng(90))
        g.scores[:]=0.
        g.scores[43,0]=24.
        seeds,n=pk.peaks([g],1)
        self.assertEqual(n,1)
        x=pk.search(self.lib,[g],(80.,3.),1,{0:[0.,.5]},seeds)
        np.testing.assert_array_equal(x[:,0],[pk.FLOOR]*2)

    def test_guard_invalid_rank(self):
        g=self.grid(0,0.,np.random.default_rng(13))
        with self.assertRaises(AssertionError):
            pk.prepare([g],(15.,1.),1,{0:[0.]},np.array([[0,len(g.center)]],np.int32))


class KeplerCatalog(unittest.TestCase):
    def test_motion_wrap_and_high_declination(self):
        vec=kt.direction([.0001,90.],[0.,89.99],[150.,-100.],[0.,0.])
        xy=kt.unit([.0001,90.],[0.,89.99])
        angles=np.rad2deg(np.arccos((vec*xy).sum(axis=1)))*3600.
        np.testing.assert_allclose(angles,[2.625,1.75],atol=2.e-5)
        self.assertLess(vec[0,1],0.)

    def test_duplicate_campaign_and_any_ambiguity(self):
        def entry(s,i,m=0.):
            return dict(mission='K2',source_id=s,number=i,close=True,offset=.2,dm=m,magnitude_ok=abs(m)<=2.)
        rows=[entry(1,1),entry(1,1),entry(2,2),entry(2,3),entry(4,3),entry(5,5,3.)]
        kt.classify(rows)
        self.assertEqual([q['matched'] for q in rows],[True,True,False,False,False,False])

    def test_split_campaign_links(self):
        q=dict(mission='K2',number='211327206',campaign='11')
        a,b=raw.catalog(q)
        self.assertEqual(a[1],'k2/lightcurves/c111/211300000/27000/')
        self.assertEqual(b[0],'112')
        f='ktwo211327206-c111_llc.fits'
        h=''.join('<a href="'+x+'">' for x in (f,f,f.replace('111','112'),f.replace('llc','slc')))
        self.assertEqual(raw.links(h,a[-1]),[f])

    def test_common_quality_and_negative_btjd(self):
        q=dict(time=np.arange(84)-1920.,cadence=np.arange(84),flags=np.zeros(84,dtype=int),
               sap=np.arange(84)+1.,pdc=np.arange(84)+2.,esap=np.ones(84),epdc=np.ones(84))
        q['flags'][0]=128
        q['time'][1]=np.nan
        q['sap'][2]=np.nan
        q['epdc'][3]=0.
        self.assertEqual(kl.assess(q)['retained'],80)
        self.assertEqual(kl.assess(q)['last'],-1837.)
        q['pdc'][4]=np.nan
        self.assertEqual(kl.assess(q)['status'],'short')

    @unittest.skipUnless((OUT / 'local_snr.so').is_file(), 'build the optional native scanner')
    def test_symmetric_blind_scan(self):
        t=np.arange(0.,18.,1./48.)-2000.
        x=np.random.default_rng(8).normal(0.,.00005,len(t))
        x[abs(t+1994.)<.2]+=.001
        x[abs(t+1988.)<.2]-=.001
        a,b=ke.found(t,x,[.4],1./48.,5.)
        m,n=ke.found(t,-x,[.4],1./48.,5.)
        self.assertEqual({r['sign'] for r in a},{1,-1})
        self.assertEqual(len(a),len(m))
        for left,right in zip(a,m):
            self.assertAlmostEqual(left['z'],-right['z'])
            self.assertEqual(left['center_btjd'],right['center_btjd'])


if __name__=='__main__':
    unittest.main()
