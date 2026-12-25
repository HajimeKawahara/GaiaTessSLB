"""Timing, selection and sign checks for held-out light curves."""
from types import SimpleNamespace
import unittest

import numpy as np

from . import earlier_panel,earlier_native,earlier_findings
from . import mission_transfer as mt,pair_findings


class MissionTests(unittest.TestCase):
    def test_fixed_single_epoch(self):
        q=dict(source_id='901',tic_id='33',number='63',reference='False',sign='1',new_source='True',
               no_nss_solution='True',duration_days='.3',p='130',center_btjd='-15',dt_a='-.06',
               direct='True',event='test',amplitude_ppm='1000',z='4')
        r=mt.forecast(q,'single','to_tess')
        self.assertEqual(r['test_id'],'test')
        self.assertAlmostEqual(r['center_btjd'],-15.06)
        self.assertEqual(r['period_days'],130.)
        self.assertEqual(r['impact'],.5)
        self.assertFalse(mt.keep(dict(q,direct='False'),'single'))

    def test_missing_grid(self):
        shifts=np.array([0.,.5,.999])
        g=SimpleNamespace(center=np.array([-1.,-.5,.5,1.]),step=.25)
        self.assertIsNone(mt.sample_grid(g,0.,shifts))
        np.testing.assert_array_equal(mt.sample_grid(g,.99,shifts),[3,1,2])

    def test_transfer_on_either_sign(self):
        trial=dict(status='ranked',train_support=True,measured=1,z=3.,grid_z=2.5,tail=.01)
        for sign in (1,-1):
            r=dict(trial,sign=str(sign),local_snr=sign*3,local_remote_snr=sign*2)
            self.assertTrue(mt.confirm(r))
            self.assertFalse(mt.confirm(dict(r,sign=str(-sign))))
            self.assertFalse(mt.confirm(dict(r,local_remote_snr=None)))
            self.assertFalse(mt.confirm(dict(r,status='outside grid')))
            self.assertFalse(mt.confirm(dict(r,train_support=False)))
            self.assertFalse(mt.confirm(dict(r,tail=.01001)))

    def test_control_extreme(self):
        common=dict(status='ranked',train_support=True,measured=1,sign='1',local_snr=5.,
                    z=4.,local_remote_snr=3.,tail=.01,band='tess',new_source='True',no_nss_solution='True')
        items=[dict(common,test_id=str(i),grid_z=z,reference=str(i==2),source_id=str(11+i),tic_id=str(i))
               for i,z in enumerate((4.,3.,8.))]
        controls={'0.tess':np.array([4.,1.,0.,0.]),'1.tess':np.array([3.,0.,4.,4.]),
                  '2.tess':np.array([8.,9.,9.,9.])}
        a=mt.summarize(items,controls)
        summary,=[q for q in a if q['band']=='tess' and q['sign']=='1' and q['group']=='all']
        self.assertEqual(summary['high'],4.)
        self.assertEqual(summary['tail'],.75)
        self.assertEqual(items[0]['all_ge'],2)
        self.assertNotIn('all_ge',items[2])

    def test_pointing_correction(self):
        rng=np.random.default_rng(42)
        x,y,b=rng.normal(size=(3,200))
        q=dict(dx=x,dy=y,background=b)
        u=earlier_native.components(q)
        self.assertEqual(u.shape,(200,4))
        np.testing.assert_allclose(u.T@u,np.eye(4),atol=1.e-13)
        flux=110.+.002*x-.01*b+.003*(x*x+y*y)
        flux[30]+=1.5
        fitted=earlier_native.residual(flux,u)
        self.assertAlmostEqual(fitted[30],1.5)
        self.assertLess(np.max(np.abs(fitted[:29])),1.e-9)
        for k in q:
            q[k].fill(np.nan)
        self.assertEqual(earlier_native.components(q).shape,(200,0))

    def test_cycles_across_zero(self):
        q=dict(test_id='x',kind='single',seed_section='5',period_days='12',
               center_btjd='-8',duration_days='.25',cycles='0')
        curves={s:dict(time=np.arange(c-1.,c+1.,step)) for s,c,step in
                [(5,-8,.02),(6,-8,.04),(2,-20,.02),(9,4,.02)]}
        a=list(earlier_native.anchors(q,curves))
        self.assertEqual([x['cycle'] for x in a],[-1,0,1])
        self.assertEqual([x['original'] for x in a],[False,True,False])
        self.assertEqual([x['sector'] for x in a],[2,5,9])

    def test_archive_is_held_only(self):
        r=dict(shape='True',matched='True',winner='True',strict='True',reference='False',z='12',tail='.001')
        self.assertFalse(earlier_panel.choices('archive',r))
        self.assertEqual(earlier_panel.choices('joint',r),['strict','direct','strong'])

    def test_isolated_is_not_fixed_clock(self):
        r=dict(kind='single',duration_days='.2',orbit_central_width='.25',orbit_central_mass='.65',
               orbit_timing_checked='True',orbit_constraint='fixed_epoch',orbit_central_delta='2',
               orbit_fixed_delta='1',orbit_central_wd_ppm='380',pdc_seed_snr='4',pdc_seed_eps='400',
               sap_seed_snr='6',large_shift='1')
        for curve in ('sap_','pdc_'):
            r.update({curve+k:v for k,v in dict(measured=2,positive=2,z=3,drop1=2,near_adjusted_lower_snr=1,
                                                 far_adjusted_lower_snr=1).items()})
        earlier_findings.flags(r)
        self.assertTrue(r['single_both'] and r['both'] and r['weak_single'] and r['centroid_flag'])
        self.assertFalse(r['consistent'] or r['proportional'])
        r.update(kind='kepler',orbit_constraint='fixed_clock',pdc_amplitude=400)
        earlier_findings.flags(r)
        self.assertTrue(r['proportional'])
        r['sap_far_adjusted_lower_snr']=.9
        earlier_findings.flags(r)
        self.assertFalse(r['proportional'])

    def test_dip_control_and_motion(self):
        r=dict(sign='-1',projection_ppm='-200',orbit_constraint='fixed_clock',orbit_timing_checked='True',
               orbit_fixed_delta='4',orbit_central_delta='6',duration_days='.3',orbit_central_width='.4',
               orbit_central_mass='.62',orbit_central_wd_ppm='350',loc_radius='.15',loc_fit_r90='.21',
               loc_edge='False',loc_z=5,projection_local_near_pc4_lower_snr=2,projection_local_far_pc4_lower_snr=2)
        for curve in ('projection_','projection_local_','deblended_'):
            r.update({curve+k:v for k,v in dict(measured=3,positive=2,z=4,drop1=2,away=2).items()})
        pair_findings.flags(r)
        self.assertTrue(r['both'])
        r['moving_attenuated']=1
        pair_findings.flags(r)
        self.assertTrue(r['scaled'] and r['lost'])
        self.assertFalse(r['localized'] or r['both'])
        r['orbit_fixed_delta']=9.1
        pair_findings.flags(r)
        self.assertFalse(r['timed'])
