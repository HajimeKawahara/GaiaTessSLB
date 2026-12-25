"""Numerical checks for the gravity templates and phase comparisons."""
import math
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from . import gravity_grid as gravity, gaia_phase as phase


class GravityTemplates(unittest.TestCase):
    def test_catalog_gravity_is_a_surface_acceleration(self):
        # Recover acceleration from nominal solar GM and radius in cgs.
        gm=1.3271244e26
        rsun=6.957e10
        for logg in (2.1,4.438,5.):
            row={'logg':str(logg)}
            for k in range(8):
                m,r=gravity.template(row,'g'+str(k))
                self.assertEqual(m,2.**(k-1))
                self.assertAlmostEqual(math.log10(gm*m/(rsun*r)**2),logg,places=10)
        self.assertEqual(gravity.template({},'solar'),(1.,1.))

    def test_fixed_primary_does_not_leak_into_other_draws(self):
        fn=gravity.orbits.gaussian_primary
        def mock_sample(r,star):
            self.assertEqual(r,'target')
            return tuple(gravity.orbits.gaussian_primary(star,k,None,13)
                         for k in ('mass_flame','radius_flame'))
        with patch.object(gravity.dg,'resample',mock_sample):
            m,r=gravity.sample_at('target',1.73,2.64)
        np.testing.assert_array_equal(m,np.full(13,1.73))
        np.testing.assert_array_equal(r,np.full(13,2.64))
        self.assertIs(gravity.orbits.gaussian_primary,fn)

    def test_families_exclude_controls_and_keep_counter_signs(self):
        controls={'1':np.array([[8,6],[7,8],[8,7],[2,1]]),
                  '2':np.array([[6,9],[0,7],[4,4],[0,5]]),
                  '3':np.full((4,2),50)}
        tests=[]
        for sid,array in controls.items():
            for sign,score in zip((1,-1),array[0]):
                tests.append(dict(source_id=sid,rule='repeat',sign=sign,score=score,
                                  test_id=sid+str(sign),control_tic='c' if sid=='3' else '',
                                  trials=3,tail=.02,measured=2,selected=2,ratio=1.1,sum_gain=1.,
                                  z=5.,drop1=2.,away=2.,near_min=1.,far_min=1.,local_snr=3.,
                                  local_remote_snr=3.))
        gravity.review(tests,{'repeat':controls})
        self.assertEqual(tests[0]['family_stars'],2)
        self.assertEqual(tests[0]['family_ge'],1)
        self.assertAlmostEqual(tests[0]['family_tail'],.5)
        self.assertAlmostEqual(tests[0]['either_tail'],.75)
        self.assertTrue(tests[0]['review'])
        self.assertFalse(tests[1]['sides'])
        self.assertAlmostEqual(tests[3]['family_tail'],.25)
        self.assertNotIn('family_ge',tests[-1])


def direct(t,w,shift,z):
    by_cycle=defaultdict(list)
    for x,y in zip(t,z):
        n=round(x-shift)
        if abs(x-shift-n)<w/2:
            by_cycle[n].append(y)
    visits=[sum(v)/len(v) for v in by_cycle.values()]
    n=len(visits)
    if n<2:
        return n,[phase.FLOOR]*2
    out=[]
    for s in (1,-1):
        v=sorted(s*a for a in visits)
        out.append(min(sum(v)/math.sqrt(n),math.sqrt(2./(n-1))*sum(v[:-1])))
    return n,out


class GaiaPhase(unittest.TestCase):
    def test_coincidences_do_not_increase_precision_or_chain(self):
        data=[(t/86400.,100.+i,3.+2*i,True,str(i)) for i,t in enumerate((0,50,90))]
        data.extend((float(i),100.,3.,True,str(i+2)) for i in range(1,11))
        q,(t,y,e,z,ids)=phase.merged(data,'use')
        self.assertEqual((q['combined'],q['unique']),(1,12))
        self.assertAlmostEqual(t[0]*86400.,25.)
        self.assertAlmostEqual(y[0],5000.)
        self.assertAlmostEqual(e[0],40000.)
        self.assertAlmostEqual(z[0],.125)
        self.assertEqual(ids[:2],['0 1','2'])

    def test_mask_precedes_merging_and_minimum_coverage(self):
        data=[(-1./86400.,300.,2.,True,'A'),(0.,120.,2.,True,'B'),
              (1./86400.,9.,1.,False,'C')]
        data.extend((float(i),100.,2.,True,str(i)) for i in range(1,10))
        self.assertEqual(phase.merged(data,'use')[0]['combined'],2)
        self.assertEqual(phase.merged(data,'strict')[0]['combined'],1)
        q,x=phase.merged(data,'late')
        self.assertEqual(q['combined'],0)
        self.assertEqual(x[-1][0],'B')
        self.assertEqual(x[-2][0],7.)
        self.assertIsNone(phase.merged(data[:-1],'late')[1])
        self.assertIsNone(phase.merged([],'use')[1])

    def test_constant_cells_signed_statistics_and_wrapping(self):
        rng=np.random.default_rng(9028)
        t=np.sort(np.r_[-3.,-2.02,-2.,-1.992,0.,.5,1.,rng.uniform(-7.,7.,59)])
        z=rng.uniform(-6.,6.,len(t))
        for width in (.004,.043,.55):
            e,n,stats=phase.phase_bank(t,width,z)
            self.assertEqual((e[0],e[-1]),(0.,1.))
            # Probe away from the cell midpoints and include the recorded time.
            for k,u in enumerate(np.r_[0.,.8*e[:-1]+.2*e[1:]]):
                if k and e[k]-e[k-1]<1.e-12:
                    continue
                count,scores=direct(t,width,u,z)
                self.assertEqual(count,n[k])
                np.testing.assert_allclose(scores,stats[:,k],atol=1.e-12)

    def test_repeat_coverage_and_a_single_large_cycle(self):
        t=np.array([-1.,0.,1.,1.015,1.035])
        z=np.array([1.,2.,6.,6.,6.])
        e,count,scores=phase.phase_bank(t,.1,z)
        self.assertAlmostEqual(np.diff(e)[count[1:]>1].sum(),.1)
        self.assertEqual(count[0],3)
        self.assertAlmostEqual(scores[0,0],3.)
        one,none=phase.levels(t[2:],.1,np.array([0.,.5]),z[2:])
        np.testing.assert_array_equal(one,[1,0])
        np.testing.assert_array_equal(none,np.full((2,2),phase.FLOOR))

    def test_one_phase_per_source_negative_control_and_empty_tests(self):
        sid='5427290900569734364'
        samples=[(float(i),110. if i%11==0 else 100.,2.,True,str(i)) for i in range(23)]
        def event(index,center):
            return dict(source_id=sid,tic_id='1',phase_id='A'+str(index),period_days=11.,
                        center_btjd=center,width_days=.5,kinds={'rise','dip'})
        tests=[event(1,0.),event(2,11.),event(3,.5)]
        def run(events):
            return phase.evaluate(((sid,['all','without_nss'],events,samples),63))
        rows,ea,peaks,ext=run(tests)
        _,_,_,a=run(tests[:1])
        self.assertEqual(len(rows),9)
        self.assertEqual(len(ea),18)
        self.assertTrue(all(q['eligible']==2 for q in peaks))
        self.assertEqual(rows[0]['visits'],3)
        self.assertAlmostEqual(rows[0]['rise_score'],5.*math.sqrt(3.))
        self.assertEqual(rows[2]['visits'],0)
        self.assertNotIn('rise_score',rows[2])
        for key in a:
            self.assertTrue((a[key]<=ext[key]).all())
        _,_,_,dup=run(tests[:2])
        for key in a:
            np.testing.assert_allclose(a[key],dup[key])
        result=phase.combine(peaks,{('all',)+key:value for key,value in ext.items()},63)
        self.assertEqual(len(result),6)
        for q in result:
            self.assertEqual(q['eligible_stars'],1)
            self.assertAlmostEqual(q['tail'],(1+q['ge'])/64)


if __name__=='__main__':
    unittest.main()
